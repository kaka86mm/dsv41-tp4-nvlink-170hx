<p align="center">
  <img src="assets/dsv41/hero-banner.svg" alt="dsv41-tp4-nvlink-170hx — DeepSeek-V4.1-Flash 双 NV12 TP=4（4× CMP 170HX 80GB）" width="100%"/>
</p>

<p align="center">
  <a href="README.md"><strong>English</strong></a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="https://github.com/kaka86mm/dsv41-tp4-nvlink-170hx/releases"><img alt="Release" src="https://img.shields.io/github/v/release/kaka86mm/dsv41-tp4-nvlink-170hx?style=flat-square&amp;label=release&amp;labelColor=0f172a&amp;color=10b981"/></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-38bdf8?style=flat-square&amp;labelColor=0f172a"/></a>
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-4x%20CMP%20170HX%2080GB%20Dual--NV12-f59e0b?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Model" src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash%20(MXFP4%2FFP8)-a78bfa?style=flat-square&amp;labelColor=0f172a"/>
</p>

<p align="center">
  面向 <b>4× NVIDIA CMP 170HX 80GB（双 NV12 孤岛 + 跨路 QPI）</b>的官方未改动 <b>DeepSeek-V4.1-Flash</b>（<code>MXFP4/FP8 · 1M 上下文 · DSpark k=5 · 原生多模态</code>）生产级 <b>Pure TP4</b> 方案与 3 文件只读 <b>HierNv12 v6</b> Overlay。<br/>
  基于 <a href="https://github.com/canoziia/vllm-sm80">canoziia/vllm-sm80</a> 免重编镜像直接挂载——实测 <b>10,289 tok/s</b> 冷预填（<code>128K</code>）、单流 <b>525.3 / 576.9 / 211.9 tok/s</b>、<code>c=32</code> 高并发 <b>3,005 / 3,395 / 1,698 tok/s</b>，配备 <b>三层 KV 缓存池</b>（<code>1.41M GPU + 64 GiB 内存 + 500 GiB NVMe</code>），全程 <b>0 OOM / 0 Xid</b>。
</p>

---

## 核心优化一览

在双路 Xeon 服务器上部署 4 张解锁 NVLink 的 CMP 170HX 80GB 时，拓扑天然形成**两个 NV12 P2P 孤岛**（NUMA 0：`GPU 0↔1`；NUMA 1：`GPU 2↔3`），跨路之间走无 P2P 的 QPI/UPI 总线（`can_device_access_peer=0`）。原生 PyNCCL 在此拓扑下受制于跨路 Host SHM 通信瓶颈。

- **3 文件只读 `HierNv12 v6` Overlay（免重编 Docker 镜像）**：
  - [`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py)：由 [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx) 移植并适配 Python 3.14 / PyTorch 2.14 / CUDA 13.2（`-std=c++20`、`<c10/cuda/CUDAStream.h>`）。相对 PyNCCL 位级完全一致（`rank_bit_diff=0`），微基准提速：**10 KB `4.59×`**、**60 KB `2.97×`**、**20–30 MB `2.02×`**，AllGather 16 KB/rank **`3.00×`**。
  - [`overlays/cuda_communicator.py`](overlays/cuda_communicator.py)：将 `HostShmAllreduce` 接入 TP4 `CudaCommunicator`（`all_reduce` / `all_gather` / `destroy`）。
  - [`overlays/model.py`](overlays/model.py)：将 `hostshm` 接入 `_run_layers_prefill_ar_overlap` 的 `comm_stream` 原地归约，实现预填计算与跨路通信重叠。
  - **Decode 100% 无损 BF16 + Prefill INT8 压缩（`VLLM_HIER_AR_H2_INT8=1`）**：仅对 `>1 MiB` 的 Prefill AllReduce 启用 Block-32 对称 INT8 + FP16 scale 打包（跨 QPI 流量降 **1.882×**），Decode（`<=1 MiB`）全程无损；81K 与 105K 大海捞针 100% 精准召回。
- **密集 CUDA Graph 分桶（+0.23 GiB 显存，彻底消除非 2 次幂并发断崖）**：
  - 默认 2 次幂分桶（`1,2,4,8,16,32`）会导致真实业务常见并发严重向上 padding（实测 `c=24` pad 到 `c=32` 后竟比 `c=16` 慢 **12.5%–18.3%**）。
  - 扩展为 `1,2,3,4,6,8,12,16,24,32` × 宽度 `2–6`（50 组主图 + 10 组 DSpark 图，显存仅多占 `+0.23 GiB`），`c=24` 直接反超并提速 **+11.1% ~ +16.5%**。
- **严丝合缝的三层 KV 池（精准贴合 `79.30 GiB` 实际可用显存）**：
  - **L0 GPU HBM**（`1.21 GiB/卡`）：**`1.19M–1.41M` 活跃 tokens**（`1.14×–1.35×` 1M 窗口）。
  - **L1 LMCache 内存 SHM**（`64 GiB`，每 GiB 约占 `~4.2 MiB/卡` GPU MMU 页表）：约 **`~77M` tokens**，多轮前缀命中 TTFT 从 `4.106s → 0.302s`（**13.6×**）。
  - **L2 LMCache 本地 NVMe**（`500 GiB`）：约 **`~600M` tokens**，整机重启后仍可命中（105,650 tokens 仅 **`1.87 s` / `56,574 tok/s`** 召回）。
- **零显存常驻的原生多模态视觉**：`tp4_fused` 默认开启 `VLLM_DSV41_OFFLOAD_VISION_EMBED=1`，按 ViT block 逐层流式搬到 GPU 计算，精度 0 损失、冷启首图 **`0.98 s`**，算完即释放。

<p align="center">
  <img src="assets/dsv41/architecture.svg" alt="双 NV12 TP=4 架构图" width="100%"/>
</p>

---

## 实测性能基准（`v0.1.0`）

<p align="center">
  <img src="assets/dsv41/bench-zh.svg" alt="DeepSeek-V4.1-Flash 双 NV12 TP=4 性能对比" width="100%"/>
</p>

> [!NOTE]
> **测试平台与口径**：双路 Intel Xeon E5-2687W v4（48 逻辑核，499 GiB RAM）+ **4× NVIDIA CMP 170HX 80GB**（解锁 `122/128/128/124` SMs，可用显存 `79.30 GiB/卡`，`4× PCIe Gen3 x16`，双 `NV12` 孤岛，`270 W` 功耗墙，默认 V/F，满载峰值温度 `73–76°C`，温控降频 `0 us`）。模型为官方未改动 `DeepSeek-V4.1-Flash-1017`（`474 GiB` MXFP4/FP8），`1M` 上下文，`DSpark k=5` 自适应验证。全部数据由 `canoziia/vllm-sm80` 标准脚本 `scripts/run-standard-benchmark.sh` 实测（`max_tokens=500`，冷预填 `cached_tokens=0`）。

### 1. Cold Prefill 冷预填（`c=1`, `cached_tokens=0`, `tok/s`）

| Prompt 长度 | 原始基线 (`230W` PyNCCL) | `230W` HierNv12 (BF16, `8G` L1) | `270W` (BF16, `64G` L1) | **`270W` + 密集分桶 + `H2_INT8` (当前)** | 相对基线 |
|---:|---:|---:|---:|---:|---:|
| **64K** (`53,669` tok) | 7,448 | 9,663 | 9,974 | **9,803** *(230W H2_INT8 实测 10,095)* | **+31.6%** |
| **128K** (`107,334` tok) | 7,819 | 9,999 | 9,509 | **10,289** | **+31.6%** |
| **256K** (`214,719` tok) | 7,610 | 9,542 | 8,539 | **9,570** | **+25.7%** |
| **512K** (`429,644` tok) | 7,221 | 8,931 | 8,504 | **8,371** *(230W H2_INT8 实测 8,840)* | **+15.9%** |

### 2. 非 2 次幂并发 Padding 断崖消除（`270W` 旧分桶 → `270W` 密集分桶，`full_batch_tok_s`）

| 并发 `c` | `prose` (旧 → **新**) | `code` (旧 → **新**) | `counting` (旧 → **新**) | 提升 |
|---:|---:|---:|---:|---:|
| **c=3** | 444.1 → **518.5** | 974.6 → **972.0** | 1,182.0 → **1,255.6** | prose **+16.8%**, counting **+6.2%** |
| **c=6** | 735.4 → **800.8** | 1,378.7 → **1,502.1** | 1,798.8 → **1,922.2** | **+6.9% ~ +9.0%** |
| **c=12** | 1,008.4 → **1,084.0** | 1,947.2 → **2,183.3** | 2,386.5 → **2,623.7** | **+7.5% ~ +12.1%** |
| **c=24** | 1,363.2 → **1,514.0** | 2,178.2 → **2,494.2** | 2,487.5 → **2,898.5** | **+11.1% ~ +16.5%** *(彻底消除倒挂)* |

### 3. 全并发 Decode 总吞吐（`full_batch_tok_s` / `step_ms`, `max_tokens=500`）

| 并发 `c` | `prose` (基线 → **当前**) | `code` (基线 → **当前**) | `counting` (基线 → **当前**) |
|---:|---:|---:|---:|
| **1** | 189.3 → **211.9** (`9.65 ms`) | 435.6 → **525.3** (`10.79 ms`, **+20.6%**) | 485.6 → **576.9** (`10.30 ms`, **+18.8%**) |
| **2** | 328.9 → **385.1** (`11.50 ms`) | 674.0 → **765.8** (`14.23 ms`) | 815.6 → **948.5** (`12.59 ms`) |
| **4** | 501.4 → **598.1** (`13.47 ms`) | 1,038.8 → **1,139.8** (`19.07 ms`) | 1,303.7 → **1,542.8** (`15.52 ms`) |
| **8** | 634.5 → **944.5** (`17.04 ms`, **+48.9%**) | 1,521.4 → **1,811.8** (`24.50 ms`) | 1,932.2 → **2,292.1** (`20.92 ms`) |
| **16** | 957.0 → **1,234.3** (`21.52 ms`, **+29.0%**) | 2,068.9 → **2,393.2** (`35.73 ms`) | 2,431.4 → **2,982.5** (`31.58 ms`) |
| **32** | 1,324.1 → **1,697.8** (`31.20 ms`, **+28.2%**) | 2,476.0 → **3,004.8** (`57.87 ms`, **+21.4%**) | 2,816.6 → **3,395.2** (`55.49 ms`, **+20.5%**) |

---

## 快速部署

```bash
git clone https://github.com/kaka86mm/dsv41-tp4-nvlink-170hx.git
cd dsv41-tp4-nvlink-170hx

# 校验 3 个只读 overlay 文件哈希
(cd overlays && sha256sum -c SHA256SUMS)

# 配置模型路径与 API Key
cp ops/env.example .env
$EDITOR .env

# 启动 LMCache（64G L1 + 500G L2）+ vLLM TP4（自动清理残留 /dev/shm）
bash ops/start-tp4.sh

# 等待约 9 分钟加载权重与捕获 50 组 CUDA Graph，运行文本 + 105K 大海捞针 + 多模态验收
VLLM_BASE_URL=http://127.0.0.1:8000 VLLM_API_KEY=<your-key> \
  python3 benchmarks/verify_needle_multimodal.py
```

---

## 诚实的负向实验与硬件边界

完整显存账本与排坑记录见 [`docs/OPTIMIZATION.zh-CN.md`](docs/OPTIMIZATION.zh-CN.md)（[English](docs/OPTIMIZATION.md)）：

- **`VLLM_DSV41_HOST_KV_OFFLOAD=1`**：在 PCIe Gen3 + QPI 上冷预填反而慢 **-22% ~ -24%**，且混合并发报 `CUDA error: unknown error`；**保持关闭 (`0`)**。
- **`MAX_NUM_BATCHED_TOKENS=4096`**：即便把 GPU KV 压到接近 1M 校验下限（`1.40 GB`），4K 预填峰值激活仍 OOM；**`3072` 是 80G 纯 TP4 的物理分块上限**。
- **`LMCACHE_L1_SIZE_GB=128`**：`engine_driven` SHM 模式每 1 GiB L1 内存需在每张卡消耗约 **`4.2 MiB` GPU MMU 页表**（`128 GiB` 占 `~536 MiB/卡`），会压穿安全余量；**`64 GiB` 是零 OOM 最优甜点**。
- **解锁 128-SM 卡降压超频（`170tune`）**：四卡虽以 16/16 零错通过 `+225/1590` 热机全显存 + 329,360 次位级 GEMM 过门，但上 vLLM 真实混合算子后，其中一张解锁 128-SM 卡在 `+225/1590` 和降档 `+150/1560` 均触发不可纠正 GPC SRAM ECC 错（`Xid 172/48`）。受 TP=4 同步木桶效应制约，**维持默认 V/F + 270W** 是零 Xid 最稳的生产解。

---

## 致谢

本项目基于 [`canoziia/vllm-sm80`](https://github.com/canoziia/vllm-sm80)、[`vLLM`](https://github.com/vllm-project/vllm)、[`LMCache`](https://github.com/LMCache/LMCache) 以及我们的双 NV12 解锁项目 [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx) 构建。
