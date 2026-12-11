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
- [5. 运行命令](#5-运行命令)
- [6. 单独运行某个评测工具](#6-单独运行某个评测工具)
- [7. 输出文件](#7-输出文件)
- [8. 模型来源与压缩方式](#8-模型来源与压缩方式)
- [9. 量化 bit 口径](#9-量化-bit-口径)
- [10. 数据集说明](#10-数据集说明)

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

### 1.4 部署与资源指标口径

- `tokens/s`：每条 prompt 强制生成恰好 128 个新 token（`min_new_tokens=max_new_tokens=128`）。完成 warmup 后，用正式 `repeat` 轮生成的 token 总数除以 CUDA 同步后的生成耗时；不包含模型加载、tokenization 和 warmup。
- 峰值显存：正式生成阶段由 PyTorch CUDA allocator 记录的 `max(max_memory_allocated, max_memory_reserved)`；包含常驻模型权重和生成时 KV cache，不包含压缩过程与模型加载瞬时峰值。
- `FLOPs/MACs`：统一计算 batch 1、配置序列长度（默认 2048）的理论矩阵乘加次数（浮点等价 FLOPs），包含 Q/K/V/O 投影、完整 QKᵀ/AV 矩阵、门控 MLP 和输出头，并考虑 GQA 的 KV 头数。每次 MAC 计 2 FLOPs；不计 softmax、归一化、反量化、kernel padding 等实现开销。
- Wanda/SparseGPT 的 50% 稀疏率按理想值折算为 Dense 的一半 FLOPs 和一半 MACs。这里按全模型统一折算，实际仍使用 dense kernel 时不会自动获得一半运行时间。
- GPTQ/AWQ/OmniQuant/SmoothQuant 改变数值位宽，模型矩阵尺寸和乘加次数保持不变，因此同结构、同序列长度下的理论 FLOPs/MACs 与 Dense 相同。位宽成本应使用 BOPs 等独立指标，不能用 `4/16` 或 `8/16` 比例缩放 FLOPs。

理论 Dense MACs 使用 `L*S*(2*H*(Q+K) + 3*H*I + 2*S*Q) + S*H*V`：`L` 为层数，`S` 为序列长度，`H` 为 hidden size，`I` 为 MLP intermediate size，`V` 为词表大小，`Q = query_heads * head_dim`，`K = kv_heads * head_dim`。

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

## 4. 配置与运行流程

### 4.1 已有环境快速运行

适用于当前仓库已有 `.llmcbench/venv`、依赖已安装的情况。在代码仓库目录更新代码并激活环境：

```bash
git pull --ff-only
source .llmcbench/venv/bin/activate
```

如果模型和数据集尚未准备，先执行：

```bash
bash scripts/prepare_4090_datasets.sh
bash scripts/prepare_4090_models.sh
```

模型和数据集已准备好后，按顺序运行三个工具，依次评测稀疏量化精度、部署能力和推理资源：

```bash
bash scripts/run_edge_accuracy.sh
bash scripts/run_edge_deploy.sh
bash scripts/run_edge_resource.sh
```

三个单项脚本默认评测 `Qwen3-8B/AWQ`，结果写入 `.llmcbench/outputs/standalone/Qwen3-8B/awq/`。如需对两个模型的全部方法连续评测三个指标，运行：

```bash
bash scripts/run_edge_4090_full.sh
```

旧版 SmoothQuant 的 A8 配置升级与重新评测命令见第 9 章。首次配置环境时，从下面第 4.2 节开始。

### 4.2 安装系统依赖

```bash
sudo apt update
sudo apt install -y git git-lfs build-essential python3.10 python3.10-venv python3.10-dev tmux
```

`python3.10-dev` 是必需的系统依赖，提供 AWQ/Triton 编译使用的 `Python.h`。创建虚拟环境和安装 pip 包后，仍需确保这项系统依赖已安装。

检查 GPU：

```bash
nvidia-smi
```

应看到 NVIDIA GeForce RTX 4090 和约 24GB 显存。

### 4.3 拉取代码

实验室网络推荐使用 Gitee：

```bash
git clone https://gitee.com/aboveparadise/compression-evaluation.git
cd compression-evaluation
```

GitHub 地址：

```text
https://github.com/AboveParadise/compression-evaluation
```

### 4.4 配置国内镜像

安装程序已内置清华 PyPI 镜像、上海交大 PyTorch cu124 镜像、超时和重试配置，不需要手动设置环境变量。

### 4.5 安装并验证软件环境

正式安装：

```bash
bash scripts/install_4090_environment.sh
```

脚本默认创建仓库本地 `.llmcbench/venv`；后续命令会自动使用该环境，不需要手动激活。

安装前会检查 C 编译器和 `Python.h`，安装后会实际编译并加载 Triton 的 CUDA 驱动辅助模块。`python3.10-dev` 提供 AWQ/Triton 编译所需的 Python 头文件。

验证环境：

```bash
bash scripts/install_4090_environment.sh --verify-only
```

预期类似：

```text
环境验证通过： 3.10.x 2.6.0+cu124 NVIDIA GeForce RTX 4090
```

只有看到“环境验证通过”后，才继续运行评测。

如果已有环境在 AWQ 评测时出现 `fatal error: Python.h: 没有那个文件或目录`（或 `Python.h: No such file or directory`），说明缺少 Python 3.10 开发头文件。在仓库目录补装并验证：

```bash
sudo apt update
sudo apt install -y python3.10-dev
bash scripts/install_4090_environment.sh --verify-only
```

验证通过后继续运行：

```bash
bash scripts/run_edge_4090_full.sh
```

默认运行会复用已完成的精度结果，并重新执行失败的 AWQ 部署评测。

环境报告保存在：

```text
.llmcbench/outputs/llmcbench_edge_4090/edge_env_report.json
```

安装器对每个 pip 阶段强制使用 `constraints-cu124.txt`，防止可选依赖把 Torch 2.6.0 升级成未经验证的新版本。

### 4.6 准备数据集

```bash
bash scripts/prepare_4090_datasets.sh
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
bash scripts/prepare_4090_datasets.sh --family piqa
```

支持的 `--family`：`mmlu`、`arc`、`hellaswag`、`piqa`、`winogrande`。

### 4.7 准备 Base 模型和压缩模型

```bash
bash scripts/prepare_4090_models.sh
```

模型准备可能持续数小时。下载失败时可重跑，完整 checkpoint 会自动跳过；不完整下载会移动到带时间戳的隔离目录，避免污染本地压缩输出。

成功结束时应看到：

```text
模型准备完成：.../edge_4090_prepared_models.json
```

生成的最终矩阵配置：

```text
.llmcbench/outputs/llmcbench_edge_4090/edge_4090_prepared_models.json
```

该配置已经写入所有 Base、压缩 checkpoint、数据、缓存、prompt、calibration 和输出的仓库内绝对路径。之后的评测不会再次压缩。

只验证已有资产：

```bash
bash scripts/prepare_4090_models.sh --verify-only
```

强制重新生成某个已有输出前，建议先备份；全局强制模式为：

```bash
bash scripts/prepare_4090_models.sh --force
```

## 5. 运行命令

先完成第 4.5 节的环境验证，确认输出“环境验证通过”。

```bash
bash scripts/run_edge_4090_full.sh
```

脚本默认读取已准备好的模型配置，直接运行两模型的评测矩阵，不再先执行 optional backend resolution、数据预热或整套 preflight。整个评测在同一个 Python 程序中严格串行执行，每个 checkpoint 只加载一次模型，在精度、部署和资源三个阶段复用。每个模型结束或异常退出时，先清理 ExLlama 原生量化矩阵和缓冲区，再释放模型引用与 CUDA 缓存，完成后才加载下一个模型。五个精度任务完成后立即显示精度表，部署完成后立即显示 tokens/s 与峰值显存，资源阶段完成后立即显示存储、稀疏率与 FLOPs/MACs；完整 JSON 仅写入结果文件。

模型切换时还会解除 lm-eval 包装器的模型引用、清除 Triton 自动调优器保存的张量参数以及编译缓存和 cuBLAS 工作区。清理后若模型仍有引用，或当前 Python 的已分配显存比进入该模型前多出 128MiB 以上，程序会报错停止。`job.log` 中的 `LLMCBENCH_GPU_MEMORY` 记录切换前后的 PID、空闲显存、当前程序已分配和已保留显存，用于定位残留；这些诊断记录不会刷到正常评测终端。

Dense、剪枝模型和工程适配模型保留 20GiB 启动门槛。已验证为 W4 packed 格式的本地 GPTQ/AWQ checkpoint，会按权重文件大小、FP16 KV cache 和每个 batch 4GiB 计算余量估算启动门槛，最高采用配置中的固定门槛；估算不足时仍会拦截。这个预算是启动估算，实际峰值显存仍由部署评测记录。旧的已准备模型配置也会自动使用该策略，更新代码后直接运行即可。

再次运行默认命令会直接显示并跳过已有完整结果；若上次中断，则复用 checkpoint 和已完成任务，从缺失任务继续。只重新评测全部指标、不重新压缩模型时运行：

```bash
bash scripts/run_edge_4090_full.sh --rerun
```

`--rerun` 会覆盖原有 accuracy/deployment/resource JSON 与 `job.log`，但不会改动任何压缩 checkpoint；不要用 `--force` 代替它，`--force` 包含重新生成压缩模型的语义。

运行结束后直接汇总所有已保存结果，输出精度、部署能力和推理资源三张表，以及 CSV、JSON 和 Markdown 报告。缺失指标显示为 `-`，未完成或失败项标明状态；不要求所有模型和任务跑齐，也不执行一致性验证、完成性审计或 checkpoint 检查。即使部分评测失败，已有结果仍会汇总。

只汇总已有结果时运行：

```bash
bash scripts/run_edge_4090_full.sh --summary-only
```

这个命令直接读取结果文件，不加载模型。没有 `summary.json` 的任务也会从已有单项结果和 `accuracy_tasks/` 中收集成绩；MMLU 子科目不全时在表中标明已完成数量。

汇总表、CSV 和 JSON 都先列出 Dense 基线，再列其他方法。汇总时会用已保存的架构信息或本地 `config.json` 重算理论 FLOPs/MACs；文件缺失时使用已保存的 Dense 理论值，仍输出已有结果。旧计算值保留在 `recorded_flops*`/`recorded_macs` 字段中，显存与速度的实测值不会改写。

部署表的“运行方式”区分 FP16 反量化/仿真、GPTQ/AWQ 内核和 PyTorch 反量化回退。量化模型的速度取决于当前内核、反量化开销和 CPU offload 等实现因素。新部署结果会保存实际量化模块类型、后端和注册张量的存储 dtype，便于定位速度差异。


## 6. 单独运行某个评测工具

三个脚本默认评测已准备好的 `Qwen3-8B/AWQ`，自动从最终矩阵配置读取 checkpoint、缓存路径和全部评测参数。Shell 文件只负责启动 Python，默认值与运行逻辑统一放在 `tools/run_edge_standalone.py`。

### 6.1 精度评测

```bash
bash scripts/run_edge_accuracy.sh
```

### 6.2 部署能力评测

```bash
bash scripts/run_edge_deploy.sh
```

### 6.3 推理资源评测

```bash
bash scripts/run_edge_resource.sh
```

## 7. 输出文件

默认结果目录：

```text
.llmcbench/outputs/llmcbench_edge_4090/
```

关键文件：

| 文件 | 作用 |
| --- | --- |
| `edge_env_report.json` | Python/CUDA/cuDNN/GPU 环境报告 |
| `edge_4090_prepared_models.json` | Base 和 12 个压缩 checkpoint 的最终矩阵配置 |
| `matrix_run_report.json` | 每个模型/方法任务状态 |
| `matrix_finalize_report.json` | 已有结果汇总状态、条目数量和无法读取的文件 |
| `matrix_results.json` | 已有机器可读结果，包含缺失与失败状态 |
| `matrix_results.csv` | 表格结果 |
| `edge_report.md` | 可读实验报告 |

每个模型/方法子目录包含：

```text
compression.json
accuracy.json
deployment.json
resource.json
summary.json
job.log
```

## 8. 模型来源与压缩方式

### 8.1 Base 模型

| 模型 | 来源 | 获取方式 |
| --- | --- | --- |
| LLaMA3-8B | ModelScope `LLM-Research/Meta-Llama-3-8B` | 下载 |
| Qwen3-8B | ModelScope `Qwen/Qwen3-8B` | 下载 |

下载完成后会记录来源、revision 以及关键配置文件 SHA256。

### 8.2 压缩模型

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
| Qwen3-8B | GPTQ | 固定 checkpoint 下载，不支持 AutoGPTQ 本地回退 | W4G128 |
| Qwen3-8B | AWQ | 优先下载，失败后本地压缩 | W4G128 |
| Qwen3-8B | SmoothQuant | 本地压缩 | W8A8 工程适配 |
| Qwen3-8B | OmniQuant | 本地压缩 | W4A16G128 工程适配 |

默认下载源已固定 revision：

- LLaMA3 GPTQ：`Ksgk-fy/Meta-Llama-3-8B-4bit-GPTQ`
- LLaMA3 AWQ：`solidrust/Meta-Llama-3-8B-hf-AWQ`
- Qwen3 GPTQ：`kaitchup/Qwen3-8B-autoround-4bit-gptq`
- Qwen3 AWQ：`Qwen/Qwen3-8B-AWQ`

Wanda、SparseGPT 必须从当前统一 Base 生成。SmoothQuant、OmniQuant 从同一 Base 生成可追溯工程 checkpoint。

## 9. 量化 bit 口径

| 方法 | 权重 bit | 激活 bit | group size |
| --- | ---: | ---: | ---: |
| GPTQ | 4 | 16 | 128 |
| AWQ | 4 | 16 | 128 |
| OmniQuant | 4 | 16 | 128 |
| SmoothQuant | 8 | 8 | per-channel/per-token |

上表描述数值量化口径。GPTQ/AWQ 使用各自加载后端；OmniQuant 工程权重现在直接转换为 AWQ 的 W4G128 推理布局，保留原量化整数、scale 和 zero point，不重新执行 AWQ 量化。GPU 线性层保持 INT4 打包权重，使用 AWQ CUDA/Triton 内核。

旧版工程运行路径会把 OmniQuant/SmoothQuant 权重反量化为 FP16，因此旧显存记录接近 Dense。旧 SmoothQuant（schema 1）激活也未量化，实际为 W8A16；已有精度结果会标明“旧 W8A16”。新版本 SmoothQuant（schema 2）在 GPU 上直接加载原 INT8 权重与量化 scale，使用 bitsandbytes INT8 矩阵乘法，激活按逐 token INT8 量化，关闭 FP16 权重副本和离群值混合精度分支。CPU 参考运行仍可使用 FP16 数值仿真。

更新排序和理论指标只需运行 `--summary-only`，不会修改已有精度、显存和速度实测数据。要测量新的低比特 GPU 运行路径，先复用旧 SmoothQuant 权重升级 A8 配置，再重新评测两种工程方法：

```bash
bash scripts/prepare_4090_models.sh --upgrade-smoothquant
bash scripts/run_edge_4090_full.sh --only-method smoothquant --only-method omniquant --rerun
bash scripts/run_edge_4090_full.sh --summary-only
```

升级只修改 SmoothQuant 的激活运行配置和元数据，原量化权重文件保持不变；其他 checkpoint 不重做。模型准备脚本仍核验权重 bit、激活数值 bit 和 group size；旧 W8A16 不能当作 W8A8 验证通过。若明确需要重新量化某个方法，可使用 `--only-method smoothquant --force`。

## 10. 数据集说明

| 评测任务 | 本地 snapshot | 评测名称 |
| --- | --- | --- |
| MMLU | `cais/mmlu` | `mmlu` 及 57 个 `mmlu_*` 子任务 |
| ARC | `allenai/ai2_arc` | `arc_challenge`；同时缓存 ARC-Easy |
| HellaSwag | `Rowan/hellaswag` | `hellaswag` |
| PIQA | `baber/piqa` | `piqa` |
| WinoGrande | `allenai/winogrande` | `winogrande` / `winogrande_xl` |

最终精度任务为：

```text
mmlu,arc_challenge,hellaswag,piqa,winogrande
```

MMLU 最终结果要求完整子科目覆盖，不能用单个 smoke 子任务代替。

正式评测会把 lm-eval 使用的数据集 ID 自动映射到 `.llmcbench/datasets/snapshots/`，并启用离线模式；准备完成后不会再次访问 Hugging Face 或镜像站生成同一批 split。
