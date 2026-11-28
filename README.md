# 端侧大模型压缩评测工具

本项目用于在统一的单卡 RTX 4090 环境下，对 LLaMA3-8B 与 Qwen3-8B 的稀疏化、量化、精度、部署能力和推理资源消耗进行可复现评测。

项目包含三类工具：

1. **精度评测**：输出 MMLU、ARC、HellaSwag、PIQA、WinoGrande 等任务的准确率。
2. **端侧部署能力评测**：输出推理峰值显存和生成速度（tokens/s）。
3. **推理资源评测**：输出 checkpoint 物理存储、参数量、稀疏率以及 FLOPs/MACs。

> 当前维护分支为 `main`/`master` 的最新内容。实验必须使用本 README 中的仓库本地 `.llmcbench/` 工作目录，不再依赖 `/data`。

## 目录

- [1. 支持范围](#1-支持范围)
- [2. 标准硬件与软件环境](#2-标准硬件与软件环境)
- [3. 仓库本地工作目录](#3-仓库本地工作目录)
- [4. 从零开始：完整流程](#4-从零开始完整流程)
- [5. 模型来源与压缩方式](#5-模型来源与压缩方式)
- [6. 量化 bit 口径](#6-量化-bit-口径)
- [7. 数据集说明](#7-数据集说明)
- [8. 运行命令](#8-运行命令)
- [9. 单独运行某个评测工具](#9-单独运行某个评测工具)
- [10. 输出文件](#10-输出文件)

## 1. 支持范围

### 1.1 模型

- `LLaMA3-8B`
- `Qwen3-8B`

### 1.2 压缩方法

- 剪枝：Wanda、SparseGPT
- 量化：GPTQ、AWQ、SmoothQuant、OmniQuant
- 对照组：Dense FP16

每个模型对应 1 个 Dense 基线和 6 个压缩模型，共 14 个评测槽位。

### 1.3 数据集

- MMLU：57 个子科目
- ARC-Challenge（同时缓存 ARC-Easy）
- HellaSwag
- PIQA
- WinoGrande XL

完整数据准备共生成 62 个可离线重载的数据配置。

## 2. 标准硬件与软件环境

### 2.1 推荐硬件

| 项目 | 要求 |
| --- | --- |
| GPU | 1 张 NVIDIA RTX 4090 24GB |
| CPU | 至少 8 核，推荐多核工作站 CPU |
| 内存 | 256GB |
| 存储 | NVMe SSD，建议至少 1TB 可用空间 |
| 供电/散热 | 稳定供电和良好散热，评测期间 GPU 独占 |

### 2.2 推荐系统

- Ubuntu 22.04 LTS 64-bit
- NVIDIA 驱动 550 或更高
- Python 3.10
- PyTorch 2.6.0 + CUDA 12.4 wheel
- cuDNN（随 PyTorch CUDA wheel 安装并在脚本中验证）
- Transformers 4.57.6
- bitsandbytes 0.50.1

无需额外安装完整 CUDA Toolkit；PyTorch cu124 wheel 已包含运行所需 CUDA Runtime 和 cuDNN。宿主机必须先安装可识别 RTX 4090 的 NVIDIA 驱动。

## 3. 仓库本地工作目录

环境、模型、数据和结果全部默认保存在当前代码仓库内：

```text
compression-evaluation/
├── .llmcbench/
│   ├── venv/                         # Python 3.10 虚拟环境
│   ├── models/
│   │   ├── Meta-Llama-3-8B/
│   │   ├── Qwen3-8B/
│   │   └── precompressed/            # 12 个压缩 checkpoint
│   ├── hf_cache/                     # Hugging Face 缓存
│   ├── datasets/
│   │   ├── snapshots/                # 五类数据集的本地快照
│   │   └── llmcbench_datasets.json   # 数据完整性清单
│   ├── calibration/
│   ├── prompts/
│   └── outputs/
│       └── llmcbench_edge_4090/
├── edge_benchmark/
├── scripts/
├── tools/
└── configs/
```

`.llmcbench/` 已加入 `.gitignore`，不会误提交模型、数据或结果。

如确实需要使用外置数据盘，可显式设置：

```bash
export LLMCBENCH_ROOT=/mnt/nvme/llmcbench
```

不设置时始终使用当前仓库的 `.llmcbench/`。

## 4. 从零开始：完整流程

### 4.1 安装系统依赖

```bash
sudo apt update
sudo apt install -y git git-lfs build-essential python3.10 python3.10-venv tmux
```

检查 GPU：

```bash
nvidia-smi
```

应看到 NVIDIA GeForce RTX 4090 和约 24GB 显存。

### 4.2 拉取代码

实验室网络推荐使用 Gitee：

```bash
git clone https://gitee.com/aboveparadise/compression-evaluation.git
cd compression-evaluation
```

GitHub 地址：

```text
https://github.com/AboveParadise/compression-evaluation
```

### 4.3 配置国内镜像

```bash
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
export PIP_TRUSTED_HOST=pypi.tuna.tsinghua.edu.cn
export PIP_DEFAULT_TIMEOUT=600
export PIP_RETRIES=20

# 已确认包含 torch/torchvision/torchaudio 的 Python 3.10 + cu124 wheel
export PYTORCH_INDEX_URL=https://mirror.sjtu.edu.cn/pytorch-wheels/cu124
```

这些变量只对当前终端有效，不会永久修改系统 pip 配置。

### 4.4 安装并验证软件环境

正式安装：

```bash
bash scripts/install_4090_environment.sh
```

脚本默认创建仓库本地 venv：

```bash
source .llmcbench/venv/bin/activate
```

验证环境：

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version(), torch.cuda.get_device_name())"
```

预期类似：

```text
2.6.0+cu124 12.4 9xxxx NVIDIA GeForce RTX 4090
```

环境报告保存在：

```text
.llmcbench/outputs/llmcbench_edge_4090/edge_env_report.json
```

安装器对每个 pip 阶段强制使用 `constraints-cu124.txt`，防止可选依赖把 Torch 2.6.0 升级成未经验证的新版本。

### 4.5 准备数据集

```bash
source .llmcbench/venv/bin/activate
python scripts/prepare_4090_datasets.py
```

脚本行为：

1. 每个数据集仓库只下载一次完整 snapshot。
2. 从本地 snapshot 构建全部 MMLU 子科目和其他任务。
3. 开启离线模式重新加载所有配置。
4. 写入机器可读 manifest。

成功输出：

```text
{
  "ok": true,
  "entries": 62
}
```

数据 manifest：

```text
.llmcbench/datasets/llmcbench_datasets.json
```

只准备某一类数据时：

```bash
python scripts/prepare_4090_datasets.py --family piqa
python scripts/prepare_4090_datasets.py --family mmlu
```

支持的 `--family`：`mmlu`、`arc`、`hellaswag`、`piqa`、`winogrande`。

### 4.6 准备 Base 模型和压缩模型

先确保 GPU 空闲：

```bash
nvidia-smi
```

建议在 tmux 中运行：

```bash
tmux new -s llmcbench
source .llmcbench/venv/bin/activate
bash scripts/prepare_4090_models.sh 2>&1 | tee .llmcbench/outputs/prepare_models.log
```

模型准备可能持续数小时。下载失败时可重跑，完整 checkpoint 会自动跳过；不完整下载会移动到带时间戳的隔离目录，避免污染本地压缩输出。

成功结束时应看到：

```text
Quantization alignment verified: GPTQ/AWQ/OmniQuant=W4G128; SmoothQuant=W8A8
Prepared model config: .../edge_4090_prepared_models.json
```

生成的最终矩阵配置：

```text
.llmcbench/outputs/llmcbench_edge_4090/edge_4090_prepared_models.json
```

该配置已经写入所有 Base、压缩 checkpoint、数据、缓存、prompt、calibration 和输出的仓库内绝对路径。之后的评测不会再次压缩。

只验证已有资产：

```bash
VERIFY_ONLY=1 bash scripts/prepare_4090_models.sh
```

强制重新生成某个已有输出前，建议先备份；全局强制模式为：

```bash
FORCE=1 bash scripts/prepare_4090_models.sh
```

## 5. 模型来源与压缩方式

### 5.1 Base 模型

| 模型 | 来源 | 获取方式 |
| --- | --- | --- |
| LLaMA3-8B | ModelScope `LLM-Research/Meta-Llama-3-8B` | 下载 |
| Qwen3-8B | ModelScope `Qwen/Qwen3-8B` | 下载 |

下载完成后会记录来源、revision 以及关键配置文件 SHA256。

### 5.2 压缩模型

| 模型 | 方法 | 获取方式 | 默认配置 |
| --- | --- | --- | --- |
| LLaMA3-8B | Wanda | 本地压缩 | 50% 非结构化、C4 128×2048、seed 0 |
| LLaMA3-8B | SparseGPT | 本地压缩 | 50%、完整二阶、block 128、damp 0.01 |
| LLaMA3-8B | GPTQ | 优先下载，失败后本地压缩 | W4G128 |
| LLaMA3-8B | AWQ | 优先下载，失败后本地压缩 | W4G128 |
| LLaMA3-8B | SmoothQuant | 本地压缩 | W8A8 工程适配 |
| LLaMA3-8B | OmniQuant | 本地压缩 | W4A16G128 工程适配 |
| Qwen3-8B | Wanda | 本地压缩 | 50% 非结构化、C4 128×2048、seed 0 |
| Qwen3-8B | SparseGPT | 本地压缩 | 50%、完整二阶、block 128、damp 0.01 |
| Qwen3-8B | GPTQ | 优先下载，失败后本地压缩 | W4G128 |
| Qwen3-8B | AWQ | 优先下载，失败后本地压缩 | W4G128 |
| Qwen3-8B | SmoothQuant | 本地压缩 | W8A8 工程适配 |
| Qwen3-8B | OmniQuant | 本地压缩 | W4A16G128 工程适配 |

默认下载源已固定 revision：

- LLaMA3 GPTQ：`Ksgk-fy/Meta-Llama-3-8B-4bit-GPTQ`
- LLaMA3 AWQ：`solidrust/Meta-Llama-3-8B-hf-AWQ`
- Qwen3 GPTQ：`kaitchup/Qwen3-8B-autoround-4bit-gptq`
- Qwen3 AWQ：`Qwen/Qwen3-8B-AWQ`

Wanda、SparseGPT 必须从当前统一 Base 生成。SmoothQuant、OmniQuant 不使用之前的 fake-quant 或错误底座公共 checkpoint，而是从同一 Base 生成可追溯工程 checkpoint。

## 6. 量化 bit 口径

主矩阵采用：

| 方法 | 权重 bit | 激活 bit | group size |
| --- | ---: | ---: | ---: |
| GPTQ | 4 | 16 | 128 |
| AWQ | 4 | 16 | 128 |
| OmniQuant | 4 | 16 | 128 |
| SmoothQuant | 8 | 8 | per-channel/per-token |

SmoothQuant 保持标准 W8A8。把它强行改为 W4 weight-only 会变成“SmoothQuant 平滑 + 额外 INT4 权重量化器”的混合方法，不能再作为标准 SmoothQuant 报告。

因此本项目保证：

- GPTQ、AWQ、OmniQuant 在两个 Base 模型上统一 W4G128。
- SmoothQuant 在两个 Base 模型上统一 W8A8。
- 输出表同时记录真实 weight/activation bit、物理存储、显存和精度，避免把不同格式误标为相同 bit。
- checkpoint 若为 fake quant、bit 不符或 group size 不符，模型准备脚本直接失败。

## 7. 数据集说明

| 评测任务 | 本地 snapshot | 评测名称 |
| --- | --- | --- |
| MMLU | `cais/mmlu` | `mmlu` 及 57 个 `mmlu_*` 子任务 |
| ARC | `allenai/ai2_arc` | `arc_challenge`；同时缓存 ARC-Easy |
| HellaSwag | `Rowan/hellaswag` | `hellaswag` |
| PIQA | `baber/piqa` | `piqa` |
| WinoGrande | `allenai/winogrande` | `winogrande` / `winogrande_xl` |

最终精度矩阵默认任务：

```text
mmlu,arc_challenge,hellaswag,piqa,winogrande
```

MMLU 最终结果要求完整子科目覆盖，不能用单个 smoke 子任务代替。

## 8. 运行命令

```bash
bash scripts/run_edge_4090_full.sh
```

脚本将自动执行：

1. 资产审计
2. 环境和模型前向预检
3. 数据集预热
4. 两模型 × Dense/六方法矩阵
5. 精度、部署和资源评测
6. JSON/CSV 收集与一致性验证
7. Markdown 报告和 scorecard
8. 完成审计
9. 结果 bundle 导出与校验


## 9. 单独运行某个评测工具

以下示例使用已准备的 Qwen3 AWQ checkpoint。

```bash
source .llmcbench/venv/bin/activate

export MODEL_PATH="$PWD/.llmcbench/models/precompressed/Qwen3-8B-awq"
export MODEL_NAME=Qwen3-8B
export COMPRESSION_METHOD=awq
export HF_CACHE_DIR="$PWD/.llmcbench/hf_cache"
export DATA_DIR="$PWD/.llmcbench/datasets"
export CUDA_VISIBLE_DEVICES=0
```

### 9.1 精度评测

```bash
export TASKS=mmlu,arc_challenge,hellaswag,piqa,winogrande
export BATCH_SIZE=1
bash scripts/run_edge_accuracy.sh
```

### 9.2 部署能力评测

```bash
export INPUT_LENGTH=2048
export MAX_NEW_TOKENS=128
export DEPLOYMENT_BATCH_SIZE=1
export REPEAT=3
bash scripts/run_edge_deploy.sh
```

### 9.3 推理资源评测

```bash
export SEQLEN=2048
export QUANT_BITS=4
export GROUP_SIZE=128
bash scripts/run_edge_resource.sh
```

三个工具也可直接调用：

```bash
python -m edge_benchmark accuracy --help
python -m edge_benchmark deploy --help
python -m edge_benchmark resource --help
```

## 10. 输出文件

默认结果目录：

```text
.llmcbench/outputs/llmcbench_edge_4090/
```

关键文件：

| 文件 | 作用 |
| --- | --- |
| `edge_env_report.json` | Python/CUDA/cuDNN/GPU 环境报告 |
| `edge_4090_prepared_models.json` | Base 和 12 个压缩 checkpoint 的最终矩阵配置 |
| `edge_handoff_manifest.json` | 代码版本、配置和运行命令交接清单 |
| `edge_target_paths_report.json` | 模型、数据、prompt、calibration 路径准备报告 |
| `edge_optional_backends_report.json` | 可选压缩后端解析报告 |
| `edge_quant_runtime_report.json` | GPTQ/AWQ 等量化 checkpoint 加载与生成 probe |
| `edge_preflight_report.json` | 正式运行前预检 |
| `edge_prewarm_report.json` | 数据集和任务预热结果 |
| `matrix_run_report.json` | 每个模型/方法任务状态 |
| `matrix_finalize_report.json` | 收集、验证和报告渲染步骤状态 |
| `matrix_results.json` | 完整机器可读结果 |
| `matrix_results.csv` | 表格结果 |
| `edge_report.md` | 可读实验报告 |
| `edge_scorecard.json` | 综合评分和 Pareto 信息 |
| `edge_scorecard.md` | 可读 scorecard |
| `completion_audit.json` | 完成性与一致性审计 |
| `target_readiness.json` | 目标机就绪状态 |
| `edge_results_bundle.tar.gz` | 可搬运结果包 |
| `edge_results_bundle/RESULTS_BUNDLE_MANIFEST.json` | 结果包文件大小与 SHA256 清单 |
| `edge_results_bundle_verify.json` | 结果包 hash/结构验证 |
| `edge_delivery_verify.json` | 根目录、bundle 和压缩包的最终一致性裁决 |

每个模型/方法子目录包含：

```text
compression.json
accuracy.json
deployment.json
resource.json
summary.json
job.log
```
