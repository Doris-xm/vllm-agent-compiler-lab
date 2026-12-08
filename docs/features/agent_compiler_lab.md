# Agent Compiler Lab Triton 算子替换

本 fork 提供 DeepSeek V4.1 Flash 在 H20 上的 Triton 计算配置。
`engine_kwargs()` 默认返回原生配置；传入 `"triton"` 启用替换。
基线为 vLLM `v0.32.0`，提交 `5df63a7203cdb9328d824a27b682e77c7b9928be`。

## 安装与启用

在 CUDA 机器的 fork 根目录创建环境并安装。现有实验环境为 Python 3.12、
PyTorch 2.13.0+cu130、Triton 3.7.1；算子沿用 checkpoint 的 MXFP8/MXFP4
权重格式，在 H20 使用 W8A16/W4A16 路径。

```bash
uv venv --python 3.12
source .venv/bin/activate
VLLM_USE_PRECOMPILED=1 uv pip install -e . --torch-backend=auto
.venv/bin/python examples/agent_compiler_lab/scripts/install_liger.py \
  --source-dir /data/dxm/deps/Liger-Kernel
.venv/bin/python examples/agent_compiler_lab/scripts/install_flaggems.py \
  --source-dir /data/dxm/deps/FlagGems
.venv/bin/python examples/agent_compiler_lab/scripts/install_flaggems.py \
  --library flaggems-vllm --source-dir /data/dxm/deps/FlagGems-vllm
```

安装脚本校验 Liger 提交 `85a9c40f1f5f9bb39cf74e70ccbc3d416479ee42`、
版本 `0.8.5` 和使用到的源码文件，采用 editable 安装以包含 experimental embedding。
FlagGems 固定到提交 `3755a33df548015a91cd660326786f01f7c9feb2`。
FlagGems-vllm 固定到提交 `9be8a1effe0144bc2d2118ceeb5a75230de0f56e`。
MXFP8 使用镜像自带的 `triton_kernels.matmul_ogs`（3.5.1 API），在 H20 上按调用
选择 non-persistent kernel，调用结束后恢复原配置。
库的原版 kernel 通过依赖导入。来源和许可证记录在
`examples/agent_compiler_lab/configs/`。

```python
from vllm import LLM
from vllm.agent_compiler_lab import engine_kwargs

llm = LLM(
    model="/data/dxm/models/DeepSeek-V4.1-Flash",
    tensor_parallel_size=8,
    tokenizer_mode="deepseek_v41",
    language_model_only=True,
    max_model_len=2048,
    max_num_batched_tokens=2048,
    max_num_seqs=4,
    enable_prefix_caching=False,
    gpu_memory_utilization=0.9,
    seed=0,
    engram_config={"cpu_offload": True, "use_thp": True},
    **engine_kwargs("triton"),
)
```

使用 `engine_kwargs("native")` 可运行原生对照。
Triton 配置显式选择 eager 模式和自定义 Worker，在进程内注册算子与函数入口。
MXFP8 linear 在构造模型前注册，其他替换在加载模型后、内存测量前启用。
每个 Worker 的 `full_triton_status` RPC 返回实际后端和调用计数。

也可以通过示例入口选择同一配置的计算后端：

```bash
.venv/bin/python examples/agent_compiler_lab/run_inference.py \
  --backend triton --model /data/dxm/models/DeepSeek-V4.1-Flash
```

## 算子映射

`library_group_engine_kwargs("vllm")` 和实验脚本的 `--library-group vllm`
对应三项替换：Paged MQA logits 的 FP8 路径、独立 K cache 解量化与 gather、
Indexer Q RoPE + Quant。该组采用原生 MoE、linear 和 FlashMLA 后端。

`--library-group liger` 对应 7 项，`--library-group liger_vllm` 对应相同的 7＋3 项。
这两组及 `vllm` 组支持在同一个原生权重后端上切换；`full` 组需要通过
`--baseline-run` 指定独立原生测量。

下表列出完整 Triton 配置的映射。

| 主要计算块 | 原生路径 | 替换实现 |
| --- | --- | --- |
| MXFP8 投影 | Humming 等原生 linear 后端 | triton_kernels 原版 matmul_ogs，packed MXFP8 W8A16 |
| MXFP4 routed MoE | 原生专家后端 | vLLM 原版 `UnfusedOAITritonExperts` |
| mHC delayed pre / post-pre / post | TileLang、DeepGEMM 等 | Liger matmul/norm、Sinkhorn、collapse、post 组件和接口适配 |
| 稀疏 MLA prefill / decode | FlashMLA | vLLM 原版 XPU Triton sparse 接口，加 FP32 sink、长度、out 和 FP8 gather 适配 |
| BF16 投影、路由 | cuBLAS / CuTe | FlagGems mm_out，覆盖 mm/addmm 的 dtype/out 重载 |
| FP8 indexer logits | DeepGEMM | FlagGems dense logits、vLLM 原版 paged Triton |
| Indexer RoPE/quant、cache gather | CuTe 等 | vLLM 原版 Triton 路径 |
| Query RoPE / FP8 cache insert | 原生融合 CUDA | FlagGems interleaved RoPE、vLLM 原版 cache writer |
| RMSNorm、SwiGLU/clamp、Embedding | 原生 CUDA | Liger 原版 kernel 和接口适配 |
| Attention O projection BMM | 原生 BMM | FlagGems bmm_out |
| 基础计算、归约、索引、填充、通用 TopK | ATen CUDA | FlagGems，覆盖 31 项表格入口及 out 适配 |
| 稀疏索引 TopK | vLLM CUDA 扩展 | FlagGems-vllm cooperative_topk、top_k_per_row_prefill |

默认配置的主要计算使用 Liger、FlagGems、vLLM 和 triton_kernels 的现成 Triton 实现。
适配代码保留输出类型、缓冲区、量化布局和模型调用语义。项目算子通过 `provider="project"` 保留为可选对照。
通信、CPU 运算、分配、拷贝及剩余元数据辅助计算沿用原实现。
当前验证范围为 SM90 H20、FP8 584-byte cache record、上述 checkpoint 和 eager 推理。

## 服务推理

通过 `vllm serve --worker-cls` 选择以下 Worker，在模型加载后自动启用对应替换：

| 配置 | 入口数 | Worker |
| --- | --- | --- |
| Liger | 7 | `vllm.agent_compiler_lab.serving_worker.LigerServingWorker` |
| vLLM Triton | 3 | `vllm.agent_compiler_lab.library_group_worker.VllmGroupWorker` |
| Liger＋vLLM Triton | 10 | `vllm.agent_compiler_lab.library_group_worker.LigerVllmGroupWorker` |

Liger mHC 的三个 kernel 将 token 行数 `N` 作为运行时参数，避免动态调度的每种行数
触发独立编译。适配层保留库内 kernel 的计算主体及精度处理。

2026-12-05 的单节点八卡 H20 测量使用 `vllm bench serve`、冻结 ShareGPT 请求池、
24 req/s 和 14,400 个请求。两个配置均完整测量一次，请求全部成功。

| 配置 | 输出 tokens/s | P99 TTFT（秒） | P99 TPOT（毫秒） |
| --- | --- | --- | --- |
| vLLM Triton（3项） | 4220.17 | 0.871 | 173.80 |
| Liger＋vLLM Triton（10项） | 3980.94 | 24.672 | 216.19 |

## Engram THP 注册

Engram 的每块 offload 表约 11.8 GiB。在当前 5.4 内核上，一次注册整块内存会使
长期锁页路径申请高阶连续内核内存。2026-11-23 的失败日志记录了 order-10
（4 MiB）分配失败，当时两个 NUMA 节点均没有空闲的 4 MiB 块。

`use_thp=True` 保留大页映射，CUDA 注册改为每次 64 MiB。复用 vLLM 的
`host_register` / `host_unregister` 清理 CUDA 错误状态；中途失败时注销已成功的
分块，再使用原有 pinned-memory 回退。Tensor 最后一个所有者释放后注销全部分块。

单卡八进程、每进程两块真实大小内存的验证覆盖注册、注销及跨分块边界的 UVA
读取。整模型实验和该内存注册验证分别记录；此前关闭 THP 的端到端数据保留原配置。

## 验证

配置选择检查可在 CPU 环境运行：

```bash
.venv/bin/python tests/config/test_agent_compiler_lab.py -v
```

以下检查在一张空闲 H20 上运行，输出目录使用 `/data/dxm`：

```bash
mkdir -p /data/dxm/agent-compiler-artifacts/fork-checks
.venv/bin/python -m pytest tests/kernels/test_engram.py -k use_thp -q
.venv/bin/python examples/agent_compiler_lab/checks/test_mm_dtype_replacement.py \
  --specs examples/agent_compiler_lab/configs/residual-mm-specs.json \
  --output /data/dxm/agent-compiler-artifacts/fork-checks/mm.json
.venv/bin/python examples/agent_compiler_lab/checks/test_v41_liger_mhc.py \
  --output /data/dxm/agent-compiler-artifacts/fork-checks/mhc.json
.venv/bin/python examples/agent_compiler_lab/checks/test_quant_triton_blocks.py \
  --output /data/dxm/agent-compiler-artifacts/fork-checks/quant.json
.venv/bin/python examples/agent_compiler_lab/checks/test_full_triton_blocks.py \
  --output /data/dxm/agent-compiler-artifacts/fork-checks/attention.json
.venv/bin/python examples/agent_compiler_lab/checks/test_library_adapters.py \
  --output /data/dxm/agent-compiler-artifacts/fork-checks/adapters.json
.venv/bin/python examples/agent_compiler_lab/checks/test_basic_ops.py \
  --output /data/dxm/agent-compiler-artifacts/fork-checks/basic.json
.venv/bin/python examples/agent_compiler_lab/checks/test_worker_rpc.py \
  --full-profile --output-dir /data/dxm/agent-compiler-artifacts/fork-checks/worker
```

整模型采集使用 `scripts/run_full_triton.py`，传入 `--source-run`、`--run-dir`
和 `--native-reference`。前者提供 `config.json`；原生对照目录提供包含
`variant="native"` 的 `measurements.jsonl`。六种工况各测量三次，
首尾工况采集所有 Worker 的 GPU trace，检查目标原生 kernel 与 cuBLAS/nvjet 残留。

基础算子对照使用 `scripts/run_basic_ab.py --profile native`，在同一个已加载模型上
交替启用和关闭这 33 项替换。`--profile full` 在已有大算子 Triton 配置上重复对照。
两种模式均要求 `--source-run`（提供 `config.json`）和独立的 `--run-dir`，六种工况
各测三轮，记录时延、输出 token 和逐 Worker 调用计数；`--trace` 另采集短请求 trace。
`basic_configure` RPC 负责切换，`basic_status` 返回实际调用次数。

## 源码来源与运行产物

`examples/agent_compiler_lab/configs/migration-provenance.json` 记录基线提交、
迁移来源和算子源码校验值。Liger 和其他复用实现的来源分别记录在对应的 provenance 配置中。

运行入口、数值检查、后端配置和真实矩阵规格随代码版本管理。
历史结果保存在本机 `examples/agent_compiler_lab/results/`；新实验的模型权重、缓存、
trace 和运行日志输出到 `/data/dxm` 下的独立目录。
