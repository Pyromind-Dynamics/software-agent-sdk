# Pyromind Knowledge Index

Search agents must read this index before scanning the knowledge tree. Select the
smallest relevant set of pages from the title, summary, and tags, then open the
original pages before answering.

## Directory map

| Directory | Scope |
|---|---|
| `basic/` | Platform basics, accounts, storage, sandbox, inference, and quick start |
| `studio/` | Studio workflows for training, evaluation, inference, and datasets |
| `sdk/` | Python SDK installation, APIs, workflows, storage, and custom nodes |
| `jupyterlab/` | JupyterLab access, SSH, Slurm, and startup configuration |
| `nodes/` | System-node contracts, inputs, outputs, parameters, and examples |
| `business-domain/` | Shared business-domain knowledge for data understanding, processing, synthesis, and annotation |
| repository root | Standalone workflow DSL examples |

## Business Domain

| Page | Summary | Tags |
|---|---|---|
| [PCB 裸板 AVI/AOI](business-domain/pcb-avi-aoi.md) | 多铜/少铜缺陷、成像与标签语义、复判及过假率口径；区分通用依据与现场约定 | business-domain, pcb, avi, aoi, 缺陷, 假点, 过假率 |

## Basic

| Page | Summary | Tags |
|---|---|---|
| [QuickStart](basic/QuickStart.mdx) | Pyromind QuickStart 基础使用说明 | basic, quickstart |
| [Echo Mind](basic/echo-mind.mdx) | Pyromind Echo Mind 基础使用说明 | basic, echo-mind |
| [Inference](basic/inference.mdx) | Pyromind Inference 基础使用说明 | basic, inference |
| [Sandbox](basic/sandbox.mdx) | Pyromind Sandbox 基础使用说明 | basic, sandbox |
| [Signup Login](basic/signup_login.mdx) | Pyromind Signup Login 基础使用说明 | basic, signup-login |
| [Storage](basic/storage.mdx) | Pyromind Storage 基础使用说明 | basic, storage |
| [User Profile](basic/user_profile.mdx) | Pyromind User Profile 基础使用说明 | basic, user-profile |

## Studio

| Page | Summary | Tags |
|---|---|---|
| [Custom Nodes](studio/custom-nodes.mdx) | Pyromind Studio Custom Nodes 操作与流程说明 | studio, custom-nodes |
| [Dpo Training](studio/dpo-training.mdx) | Pyromind Studio Dpo Training 操作与流程说明 | studio, dpo-training |
| [Grpo Training](studio/grpo-training.mdx) | Pyromind Studio Grpo Training 操作与流程说明 | studio, grpo-training |
| [How To Use](studio/how-to-use.mdx) | Pyromind Studio How To Use 操作与流程说明 | studio, how-to-use |
| [Index](studio/index.mdx) | Pyromind Studio Index 操作与流程说明 | studio, index |
| [Load Preprocess Dataset](studio/load-preprocess-dataset.mdx) | Pyromind Studio Load Preprocess Dataset 操作与流程说明 | studio, load-preprocess-dataset |
| [Model Inference Deployment](studio/model-inference-deployment.mdx) | Pyromind Studio Model Inference Deployment 操作与流程说明 | studio, model-inference-deployment |
| [Model Validation](studio/model-validation.mdx) | Pyromind Studio Model Validation 操作与流程说明 | studio, model-validation |
| [Preview Dataset](studio/preview-dataset.mdx) | Pyromind Studio Preview Dataset 操作与流程说明 | studio, preview-dataset |
| [Reward Function](studio/reward-function.mdx) | Pyromind Studio Reward Function 操作与流程说明 | studio, reward-function |
| [Sft Training](studio/sft-training.mdx) | Pyromind Studio Sft Training 操作与流程说明 | studio, sft-training |
| [System Nodes](studio/system-nodes.mdx) | Pyromind Studio System Nodes 操作与流程说明 | studio, system-nodes |

## SDK

| Page | Summary | Tags |
|---|---|---|
| [SDK 方法手册](sdk/agent-operations.mdx) | 会话使用的 SDK 方法、参数和示例 | sdk, agent, studio, storage, sandbox |
| [Custom Nodes](sdk/custom-nodes.mdx) | Pyromind SDK Custom Nodes 接口与使用说明 | sdk, custom-nodes |
| [Echo Mind](sdk/echo-mind.mdx) | Pyromind SDK Echo Mind 接口与使用说明 | sdk, echo-mind |
| [SDK 任务索引](sdk/index.mdx) | SDK 按任务渐进查阅入口；先选择能力，再读取精确文档 | sdk, index, progressive-disclosure |
| [Inference](sdk/inference.mdx) | Pyromind SDK Inference 接口与使用说明 | sdk, inference |
| [Installation](sdk/installation.mdx) | Pyromind SDK Installation 接口与使用说明 | sdk, installation |
| [Jupyterlab](sdk/jupyterlab.mdx) | Pyromind SDK Jupyterlab 接口与使用说明 | sdk, jupyterlab |
| [More](sdk/more.mdx) | Pyromind SDK More 接口与使用说明 | sdk, more |
| [CUSTOM 沙箱 SDK](sdk/sandboxes.mdx) | 沙箱生命周期、等待就绪、二进制文件读写、命令退出码与超时 | sdk, sandbox, custom, exec, files |
| [Storage](sdk/storage.mdx) | Pyromind SDK Storage 接口与使用说明 | sdk, storage |
| [Training Workflow](sdk/training-workflow.mdx) | Pyromind SDK Training Workflow 接口与使用说明 | sdk, training-workflow |
| [User Profile](sdk/user-profile.mdx) | Pyromind SDK User Profile 接口与使用说明 | sdk, user-profile |

## JupyterLab

| Page | Summary | Tags |
|---|---|---|
| [How To Use Slurm](jupyterlab/how-to-use-slurm.mdx) | Pyromind JupyterLab How To Use Slurm 使用说明 | jupyterlab, how-to-use-slurm |
| [How To Use](jupyterlab/how-to-use.mdx) | Pyromind JupyterLab How To Use 使用说明 | jupyterlab, how-to-use |
| [Ssh Combined Login](jupyterlab/ssh-combined-login.mdx) | Pyromind JupyterLab Ssh Combined Login 使用说明 | jupyterlab, ssh-combined-login |
| [Start Hook Init User.Sh](jupyterlab/start-hook-init-user.sh.mdx) | Pyromind JupyterLab Start Hook Init User.Sh 使用说明 | jupyterlab, start-hook-init-user.sh |

## Nodes

| Page | Summary | Tags |
|---|---|---|
| [AccelerateConfigBuilderNode](nodes/AccelerateConfigBuilderNode/AccelerateConfigBuilderNode.md) | AccelerateConfigBuilderNode 节点的功能、输入输出、参数与运行说明 | nodes, accelerateconfigbuildernode |
| [AccelerateGpuNode](nodes/AccelerateGpuNode/AccelerateGpuNode.md) | AccelerateGpuNode 节点的功能、输入输出、参数与运行说明 | nodes, accelerategpunode |
| [AnythingToString](nodes/AnythingToString/AnythingToString.md) | AnythingToString 节点的功能、输入输出、参数与运行说明 | nodes, anythingtostring |
| [CheckUrlNode](nodes/CheckUrlNode/CheckUrlNode.md) | CheckUrlNode 节点的功能、输入输出、参数与运行说明 | nodes, checkurlnode |
| [CloneAndCacheDataset](nodes/CloneAndCacheDataset/CloneAndCacheDataset.md) | CloneAndCacheDataset 节点的功能、输入输出、参数与运行说明 | nodes, cloneandcachedataset |
| [CloneAndCacheModel](nodes/CloneAndCacheModel/CloneAndCacheModel.md) | CloneAndCacheModel 节点的功能、输入输出、参数与运行说明 | nodes, cloneandcachemodel |
| [ContentPreview](nodes/ContentPreview/ContentPreview.md) | ContentPreview 节点的功能、输入输出、参数与运行说明 | nodes, contentpreview |
| [CustomCommandCPUNode](nodes/CustomCommandCPUNode/CustomCommandCPUNode.md) | 使用 CPU 和内存执行自定义命令，返回命令输出 | nodes, customcommandcpunode |
| [CustomCommandNode](nodes/CustomCommandNode/CustomCommandNode.md) | 按 CPU、内存和 GPU 资源执行自定义 shell 命令并返回输出 | nodes, customcommandnode, 自定义命令 |
| [DataPreprocessLabelNode](nodes/DataPreprocessLabelNode/DataPreprocessLabelNode.md) | DataPreprocessLabelNode 节点的功能、输入输出、参数与运行说明 | nodes, datapreprocesslabelnode |
| [DataPreprocessMergeNode](nodes/DataPreprocessMergeNode/DataPreprocessMergeNode.md) | DataPreprocessMergeNode 节点的功能、输入输出、参数与运行说明 | nodes, datapreprocessmergenode |
| [DataPreprocessPromptExpandNode](nodes/DataPreprocessPromptExpandNode/DataPreprocessPromptExpandNode.md) | DataPreprocessPromptExpandNode 节点的功能、输入输出、参数与运行说明 | nodes, datapreprocesspromptexpandnode |
| [DataPreprocessReasoningNode](nodes/DataPreprocessReasoningNode/DataPreprocessReasoningNode.md) | DataPreprocessReasoningNode 节点的功能、输入输出、参数与运行说明 | nodes, datapreprocessreasoningnode |
| [DataPreprocessSplitNode](nodes/DataPreprocessSplitNode/DataPreprocessSplitNode.md) | DataPreprocessSplitNode 节点的功能、输入输出、参数与运行说明 | nodes, datapreprocesssplitnode |
| [DatasetConfigBuilderMessageNode](nodes/DatasetConfigBuilderMessageNode/DatasetConfigBuilderMessageNode.md) | DatasetConfigBuilderMessageNode 节点的功能、输入输出、参数与运行说明 | nodes, datasetconfigbuildermessagenode |
| [DatasetConfigBuilderNode](nodes/DatasetConfigBuilderNode/DatasetConfigBuilderNode.md) | DatasetConfigBuilderNode 节点的功能、输入输出、参数与运行说明 | nodes, datasetconfigbuildernode |
| [DatasetConfigBuilderTextNode](nodes/DatasetConfigBuilderTextNode/DatasetConfigBuilderTextNode.md) | DatasetConfigBuilderTextNode 节点的功能、输入输出、参数与运行说明 | nodes, datasetconfigbuildertextnode |
| [DatasetConfigBuilderVisionNode](nodes/DatasetConfigBuilderVisionNode/DatasetConfigBuilderVisionNode.md) | DatasetConfigBuilderVisionNode 节点的功能、输入输出、参数与运行说明 | nodes, datasetconfigbuildervisionnode |
| [DatasetExtraConfigBuilderNode](nodes/DatasetExtraConfigBuilderNode/DatasetExtraConfigBuilderNode.md) | DatasetExtraConfigBuilderNode 节点的功能、输入输出、参数与运行说明 | nodes, datasetextraconfigbuildernode |
| [DatasetToJsonlNode](nodes/DatasetToJsonlNode/DatasetToJsonlNode.md) | DatasetToJsonlNode 节点的功能、输入输出、参数与运行说明 | nodes, datasettojsonlnode |
| [DatasetValidatorNode](nodes/DatasetValidatorNode/DatasetValidatorNode.md) | DatasetValidatorNode 节点的功能、输入输出、参数与运行说明 | nodes, datasetvalidatornode |
| [DownloadAndCacheDataset](nodes/DownloadAndCacheDataset/DownloadAndCacheDataset.md) | DownloadAndCacheDataset 节点的功能、输入输出、参数与运行说明 | nodes, downloadandcachedataset |
| [DownloadAndCacheModel](nodes/DownloadAndCacheModel/DownloadAndCacheModel.md) | DownloadAndCacheModel 节点的功能、输入输出、参数与运行说明 | nodes, downloadandcachemodel |
| [DownloadURLNode](nodes/DownloadURLNode/DownloadURLNode.md) | 从 URL 下载文件并返回工作区路径，支持断点续传与校验 | nodes, downloadurlnode |
| [EarlyFusionConfigBuilderNode](nodes/EarlyFusionConfigBuilderNode/EarlyFusionConfigBuilderNode.md) | 为 YOLO 多视图训练生成 Early Fusion 通道配置 | nodes, earlyfusionconfigbuildernode, yolo, 多视图 |
| [GRPOTrainingExtraConfigBuilderNode](nodes/GRPOTrainingExtraConfigBuilderNode/GRPOTrainingExtraConfigBuilderNode.md) | GRPOTrainingExtraConfigBuilderNode 节点的功能、输入输出、参数与运行说明 | nodes, grpotrainingextraconfigbuildernode |
| [Inference](nodes/Inference/Inference.md) | Inference 节点的功能、输入输出、参数与运行说明 | nodes, inference |
| [LLMConfigBuilderNode](nodes/LLMConfigBuilderNode/LLMConfigBuilderNode.md) | 生成 LLM 配置 YAML；TokenPlan 自动填 Key，经 AnythingToString 连线到自定义命令 | nodes, llmconfigbuildernode, tokenplan, dataflow |
| [LoadAnythingFromFileNode](nodes/LoadAnythingFromFileNode/LoadAnythingFromFileNode.md) | LoadAnythingFromFileNode 节点的功能、输入输出、参数与运行说明 | nodes, loadanythingfromfilenode |
| [LoadDataset](nodes/LoadDataset/LoadDataset.md) | LoadDataset 节点的功能、输入输出、参数与运行说明 | nodes, loaddataset |
| [LoadImage](nodes/LoadImage/LoadImage.md) | LoadImage 节点的功能、输入输出、参数与运行说明 | nodes, loadimage |
| [LoadModel](nodes/LoadModel/LoadModel.md) | LoadModel 节点的功能、输入输出、参数与运行说明 | nodes, loadmodel |
| [LoraConfigBuilderNode](nodes/LoraConfigBuilderNode/LoraConfigBuilderNode.md) | LoraConfigBuilderNode 节点的功能、输入输出、参数与运行说明 | nodes, loraconfigbuildernode |
| [MetricsConfigBuilderCustomNode](nodes/MetricsConfigBuilderCustomNode/MetricsConfigBuilderCustomNode.md) | MetricsConfigBuilderCustomNode 节点的功能、输入输出、参数与运行说明 | nodes, metricsconfigbuildercustomnode |
| [MetricsConfigBuilderNode](nodes/MetricsConfigBuilderNode/MetricsConfigBuilderNode.md) | MetricsConfigBuilderNode 节点的功能、输入输出、参数与运行说明 | nodes, metricsconfigbuildernode |
| [ModelConfigBuilderNode](nodes/ModelConfigBuilderNode/ModelConfigBuilderNode.md) | ModelConfigBuilderNode 节点的功能、输入输出、参数与运行说明 | nodes, modelconfigbuildernode |
| [ModelEvalApiNode](nodes/ModelEvalApiNode/ModelEvalApiNode.md) | ModelEvalApiNode 节点的功能、输入输出、参数与运行说明 | nodes, modelevalapinode |
| [ModelInferYoloNode](nodes/ModelInferYoloNode/ModelInferYoloNode.md) | 使用 YOLO 权重对测试 JSONL 执行推理并输出预测结果 | nodes, modelinferyolonode, yolo, inference |
| [ModelMergeLoraNode](nodes/ModelMergeLoraNode/ModelMergeLoraNode.md) | ModelMergeLoraNode 节点的功能、输入输出、参数与运行说明 | nodes, modelmergeloranode |
| [ModelTrainDPONode](nodes/ModelTrainDPONode/ModelTrainDPONode.md) | ModelTrainDPONode 节点的功能、输入输出、参数与运行说明 | nodes, modeltraindponode |
| [ModelTrainGRPONode](nodes/ModelTrainGRPONode/ModelTrainGRPONode.md) | ModelTrainGRPONode 节点的功能、输入输出、参数与运行说明 | nodes, modeltraingrponode |
| [ModelTrainOPDNode](nodes/ModelTrainOPDNode/ModelTrainOPDNode.md) | ModelTrainOPDNode 节点的功能、输入输出、参数与运行说明 | nodes, modeltrainopdnode |
| [ModelTrainSFTNode](nodes/ModelTrainSFTNode/ModelTrainSFTNode.md) | ModelTrainSFTNode 节点的功能、输入输出、参数与运行说明 | nodes, modeltrainsftnode |
| [ModelTrainYoloNode](nodes/ModelTrainYoloNode/ModelTrainYoloNode.md) | 使用共享训练配置执行单视图或 Early Fusion 多视图 YOLO 训练 | nodes, modeltrainyolonode, yolo, training |
| [ModelValidateGRPODataloaderNode](nodes/ModelValidateGRPODataloaderNode/ModelValidateGRPODataloaderNode.md) | ModelValidateGRPODataloaderNode 节点的功能、输入输出、参数与运行说明 | nodes, modelvalidategrpodataloadernode |
| [ModelValidateRewardNode](nodes/ModelValidateRewardNode/ModelValidateRewardNode.md) | ModelValidateRewardNode 节点的功能、输入输出、参数与运行说明 | nodes, modelvalidaterewardnode |
| [PathJoinNode](nodes/PathJoinNode/PathJoinNode.md) | PathJoinNode 节点的功能、输入输出、参数与运行说明 | nodes, pathjoinnode |
| [PreviewFile](nodes/PreviewFile/PreviewFile.md) | PreviewFile 节点的功能、输入输出、参数与运行说明 | nodes, previewfile |
| [PreviewImageEx](nodes/PreviewImageEx/PreviewImageEx.md) | PreviewImageEx 节点的功能、输入输出、参数与运行说明 | nodes, previewimageex |
| [PyroMindWandbConfigBuilderNode](nodes/PyroMindWandbConfigBuilderNode/PyroMindWandbConfigBuilderNode.md) | PyroMindWandbConfigBuilderNode 节点的功能、输入输出、参数与运行说明 | nodes, pyromindwandbconfigbuildernode |
| [PythonFileProcessorNode](nodes/PythonFileProcessorNode/PythonFileProcessorNode.md) | PythonFileProcessorNode 节点的功能、输入输出、参数与运行说明 | nodes, pythonfileprocessornode |
| [RewardConfigBuilderNode](nodes/RewardConfigBuilderNode/RewardConfigBuilderNode.md) | RewardConfigBuilderNode 节点的功能、输入输出、参数与运行说明 | nodes, rewardconfigbuildernode |
| [RewardItemBuilderCustomNode](nodes/RewardItemBuilderCustomNode/RewardItemBuilderCustomNode.md) | RewardItemBuilderCustomNode 节点的功能、输入输出、参数与运行说明 | nodes, rewarditembuildercustomnode |
| [RewardItemBuilderNode](nodes/RewardItemBuilderNode/RewardItemBuilderNode.md) | RewardItemBuilderNode 节点的功能、输入输出、参数与运行说明 | nodes, rewarditembuildernode |
| [SaveAnythingToFileNode](nodes/SaveAnythingToFileNode/SaveAnythingToFileNode.md) | SaveAnythingToFileNode 节点的功能、输入输出、参数与运行说明 | nodes, saveanythingtofilenode |
| [SaveModel](nodes/SaveModel/SaveModel.md) | SaveModel 节点的功能、输入输出、参数与运行说明 | nodes, savemodel |
| [SleepNode](nodes/SleepNode/SleepNode.md) | SleepNode 节点的功能、输入输出、参数与运行说明 | nodes, sleepnode |
| [StringToAnything](nodes/StringToAnything/StringToAnything.md) | StringToAnything 节点的功能、输入输出、参数与运行说明 | nodes, stringtoanything |
| [TestLLMNode](nodes/TestLLMNode/TestLLMNode.md) | TestLLMNode 节点的功能、输入输出、参数与运行说明 | nodes, testllmnode |
| [TrainingConfigBuilderNode](nodes/TrainingConfigBuilderNode/TrainingConfigBuilderNode.md) | TrainingConfigBuilderNode 节点的功能、输入输出、参数与运行说明 | nodes, trainingconfigbuildernode |
| [VLLMInference](nodes/VLLMInference/VLLMInference.md) | VLLMInference 节点的功能、输入输出、参数与运行说明 | nodes, vllminference |
| [YoloTrainingExtraConfigBuilderNode](nodes/YoloTrainingExtraConfigBuilderNode/YoloTrainingExtraConfigBuilderNode.md) | 生成 YOLO 训练及推理使用的专用配置 | nodes, yolotrainingextraconfigbuildernode, yolo, training |

## Examples

| Page | Summary | Tags |
|---|---|---|
| [Dataset Processing Workflow](dataset_processing_workflow.py) | Pyromind Dataset Processing Workflow 示例 | examples, dataset-processing-workflow |
