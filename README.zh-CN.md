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
  面向 <b>4× NVIDIA CMP 170HX 80GB（双 NV12 孤岛 + 跨路 QPI）</b>的官方未改动 <b>DeepSeek-V4.1-Flash</b>（<code>MXFP4/FP8 · 1M 上下文 · DSpark k=5 · 原生多模态</code>）生产级 <b>Pure TP4</b> 方案与 3 文件只读 <b>HierNv12 v7</b> 零溢出全双工 Overlay。<br/>
  基于 <a href="https://github.com/canoziia/vllm-sm80">canoziia/vllm-sm80</a> 免重编镜像直接挂载——实测 <b>10,684 tok/s</b> 冷预填（<code>128K</code>，<code>64K–256K</code> 全线破万）、单流 <b>526.3 / 579.2 / 227.3 tok/s</b>、<code>c=32</code> 高并发 <b>3,467 / 4,038 / 1,878 tok/s</b>（首破 4K），配备 <b>三层 KV 缓存池</b>（<code>1.41M GPU + 64 GiB 内存 + 500 GiB NVMe</code>），全程 <b>0 OOM / 0 Xid</b>。
</p>

---

## 核心优化一览

在双路 Xeon 服务器上部署 4 张解锁 NVLink 的 CMP 170HX 80GB 时，拓扑天然形成**两个 NV12 P2P 孤岛**（NUMA 0：`GPU 0↔1`；NUMA 1：`GPU 2↔3`），跨路之间走无 P2P 的 QPI/UPI 总线（`can_device_access_peer=0`）。原生 PyNCCL 在此拓扑下受制于跨路 Host SHM 通信瓶颈。

- **3 文件只读 `HierNv12 v7` 零溢出全双工 Overlay（免重编 Docker 镜像，`+0.0 MiB` 额外显存）**：
  - [`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py)：全部新内核通过 `-Xptxas -v`（**`0 bytes stack / 0 bytes spill`**）与 23 种尺寸全矩阵 `rank_bit_diff == 0` + 40 轮错峰竞态压测：
    - **`<= 16 KiB` (`M=1`)**：`flat_oneshot_4_v7`（标量寄存器缓存 + NUMA 本地 flag + L1 合并读 + `BF16x8` + 紧轮询），**`10.65 us`**（`-16.8%` vs v6）。
    - **`240 KiB – 1.5 MiB` (`M=24..144`)**：`hier_striped_int8_v7`（单核零拷贝 Block-32 对称 INT8，32 blocks，superblock 严格对齐消除跨块竞态），`M=144` 从 **`213.4 → 103.7 us` (`-51.4%`)**。
    - **`1.5 – 2.0 MiB` (`M=192`)**：`hier_striped_int8_fd_v7`（Warp-Specialized **全双工** PCIe TX/RX 单核并发 + 显式 PTX CTA release/acquire），`M=192` 从 **`212.6 → 127.2 us` (`-40.1%`)**。
    - **`> 2.0 MiB` (`10–30 MiB` Prefill)**：`H2_INT8`（`24 blk / 6 chunks`），并修复跨岛 1-ULP 不对称实现全路径 `bd == 0`。
    - **纯无损模式一键切换**：设置 `VLLM_HIER_AR_H1_INT8_MIN=0` 即可令全部 `<= 2 MiB` Decode 走 100% 无损全双工 BF16（`hier_striped_bf16_fd_v7`）。
  - [`overlays/cuda_communicator.py`](overlays/cuda_communicator.py)：将 `HostShmAllreduce` 接入 TP4 `CudaCommunicator`（`all_reduce` / `all_gather` / `destroy`）。
  - [`overlays/model.py`](overlays/model.py)：将 `hostshm` 接入 `_run_layers_prefill_ar_overlap` 的 `comm_stream` 原地归约，实现预填计算与跨路通信重叠。
- **密集 + 混合宽度 CUDA Graph 分桶（`1.60 GiB`，61 组图）**：
  - 结合密集分桶（`1,2,3,4,6,8,12,16,24,32` × 宽度 `2–6`）与 `VLLM_DSV41_MIXED_SPEC_FULL_GRAPH=1`（`16..192` 混合宽度图），彻底消除非 2 次幂 padding 断崖与自适应宽度 eager 回退（`prose c=8` 首破 `1,028 tok/s`，`c=12` 飙升 `+18.5%`）。
- **严丝合缝的三层 KV 池（精准贴合 `79.30 GiB` 实际可用显存）**：
  - **L0 GPU HBM**（`1.21 GiB/卡`）：**`1.19M–1.41M` 活跃 tokens**（`1.14×–1.35×` 1M 窗口）。
  - **L1 LMCache 内存 SHM**（`64 GiB`，每 GiB 约占 `~4.2 MiB/卡` GPU MMU 页表）：约 **`~77M` tokens**，多轮前缀命中 TTFT 从 `4.106s → 0.302s`（**13.6×**）。
  - **L2 LMCache 本地 NVMe**（`500 GiB`）：约 **`~600M` tokens**，整机重启后仍可命中（105,650 tokens 仅 **`1.87 s` / `56,574 tok/s`** 召回）。
- **零显存常驻的原生多模态视觉**：`tp4_fused` 默认开启 `VLLM_DSV41_OFFLOAD_VISION_EMBED=1`，按 ViT block 逐层流式搬到 GPU 计算，精度 0 损失、冷启首图 **`0.98 s`**，算完即释放。

<p align="center">
  <img src="assets/dsv41/architecture.svg" alt="双 NV12 TP=4 架构图" width="100%"/>
</p>

---

## 实测性能基准（`v0.2.0`）

<p align="center">
  <img src="assets/dsv41/bench-zh.svg" alt="DeepSeek-V4.1-Flash 双 NV12 TP=4 性能对比" width="100%"/>
</p>

> [!NOTE]
> **测试平台与口径**：双路 Intel Xeon E5-2687W v4（48 逻辑核，499 GiB RAM）+ **4× NVIDIA CMP 170HX 80GB**（解锁 `122/128/128/124` SMs，可用显存 `79.30 GiB/卡`，`4× PCIe Gen3 x16`，双 `NV12` 孤岛，`270 W` 功耗墙，默认 V/F，满载峰值温度 `70–73°C`，温控降频 `0 us`）。模型为官方未改动 `DeepSeek-V4.1-Flash-1017`（`474 GiB` MXFP4/FP8），`1M` 上下文，`DSpark k=5` 自适应验证。全部数据由 `canoziia/vllm-sm80` 标准脚本 `scripts/run-standard-benchmark.sh` 实测（`max_tokens=500`，冷预填 `cached_tokens=0`）。

### 1. Cold Prefill 冷预填（`c=1`, `cached_tokens=0`, `tok/s`）

| Prompt 长度 | 原始基线 (`230W` PyNCCL) | `v0.1.0` (`270W` HierNv12 v6) | **`v0.2.0` (`270W` HierNv12 v7)** | 相对原始基线 |
|---:|---:|---:|---:|---:|
| **64K** (`53,669` tok) | 7,448 | 9,803 | **10,320** (`5.20s`) | **+38.6%** |
| **128K** (`107,334` tok) | 7,819 | 10,289 | **10,684** (`10.05s`) | **+36.6%** |
| **256K** (`214,719` tok) | 7,610 | 9,570 | **10,145** (`21.17s`) | **+33.3%** *(256K 破万)* |
| **512K** (`429,644` tok) | 7,221 | 8,371 | **9,258** (`46.41s`) | **+28.2%** |

### 2. 全并发 Decode 总吞吐（`full_batch_tok_s` / `step_ms`, `max_tokens=500`）

| 并发 `c` | `prose` (`v0.1.0` → **`v0.2.0`**) | `code` (`v0.1.0` → **`v0.2.0`**) | `counting` (`v0.1.0` → **`v0.2.0`**) | 相对原始基线（230W PyNCCL） |
|---:|---:|---:|---:|---:|
| **1** | 211.9 → **227.3** (`9.72 ms`) | 525.3 → **526.3** (`10.77 ms`) | 576.9 → **579.2** (`10.26 ms`, acc 5.88) | `+20.1% / +20.8% / +19.3%` |
| **2** | 385.1 → **357.0** (`11.41 ms`) | 765.8 → **792.0** (`13.91 ms`) | 948.5 → **955.7** (`12.49 ms`, acc 5.88) | `+8.5% / +17.5% / +17.2%` |
| **3** | 518.5 → **470.0** (`13.09 ms`) | 972.0 → **1,090.5** (`15.69 ms`) | 1,255.6 → **1,272.4** (`14.10 ms`, acc 5.88) | 密集分桶 + v7 |
| **4** | 598.1 → **595.8** (`13.79 ms`) | 1,139.8 → **1,202.6** (`18.66 ms`) | 1,542.8 → **1,562.9** (`15.32 ms`, acc 5.88) | `+18.8% / +15.8% / +19.9%` |
| **6** | 800.8 → **813.8** (`14.87 ms`) | 1,502.1 → **1,552.9** (`21.06 ms`) | 1,922.2 → **2,062.2** (`17.43 ms`, acc 5.88) | `count` 首破 2K |
| **8** | 944.5 → **1,028.1** (`15.58 ms`) | 1,811.8 → **1,899.2** (`22.77 ms`) | 2,292.0 → **2,472.6** (`19.39 ms`, acc 5.88) | **`+62.0% / +24.8% / +28.0%`** |
| **12** | 1,084.0 → **1,284.3** (`16.52 ms`) | 2,183.3 → **2,382.1** (`27.35 ms`) | 2,623.7 → **2,843.5** (`25.20 ms`, acc 5.88) | `prose` **+18.5%** vs v0.1.0 |
| **16** | 1,234.3 → **1,314.8** (`20.23 ms`) | 2,393.2 → **2,654.5** (`31.98 ms`) | 2,982.5 → **3,292.3** (`28.61 ms`, acc 5.81) | **`+37.4% / +28.3% / +35.4%`** |
| **24** | 1,514.0 → **1,645.1** (`24.02 ms`) | 2,494.2 → **3,113.2** (`41.68 ms`) | 2,898.5 → **3,570.5** (`39.57 ms`, acc 5.81) | **`code` +24.8% / `count` +23.2% vs v0.1.0** |
| **32** | 1,697.8 → **1,878.2** (`28.10 ms`) | 3,004.8 → **3,467.0** (`49.46 ms`) | 3,395.2 → **4,037.7** (`47.55 ms`, acc 5.88) | **`+41.8% / +40.0% / +43.4%` (破 4K!)** |

### 3. 精度与稳定性门禁
- **4 卡位级一致性**：23 种尺寸（`M=1..3072`）+ 40 轮错峰正负号交替竞态压测 + 50 轮跨路径 CUDA Graph 交替回放全部 `rank_bit_diff == 0`、`error_flags == [0,0,0,0]`。
- **高并发精确算术（实测 `H1_INT8`）**：`c=6` **6/6 PASS**、`c=24` **24/24 PASS**。
- **长上下文大海捞针（`H2_INT8`, `bd=0`）**：81K、105K、**115K（`115,252` tok, `7.32s`）** 均 100% 精准召回。
- **多模态与满载遥测**：视觉冷启 **`0.98 s`**，满载峰值显存 `81.0 / 81.9 GiB`，**0 OOM / 0 Xid**。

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

# 等待约 9 分钟加载权重与捕获 61 组 CUDA Graph，运行文本 + 105K 大海捞针 + 多模态验收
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
- **融合 `HierNv12` + `mhc_post_collapse` 内核**：即便做到 `0 bytes spill`，把逐行 `mhc_post_collapse` 塞进通信块会导致多行串行化并拖慢 NV12 广播，实测反慢 `+0.8–10 us`（原 `ampere/mhc.py` 并行 `M`-CTA 仅 `5.2 us`）。数据说话，果断保留非融合 `HierNv12 v7`。

---

## 致谢

本项目基于 [`canoziia/vllm-sm80`](https://github.com/canoziia/vllm-sm80)、[`vLLM`](https://github.com/vllm-project/vllm)、[`LMCache`](https://github.com/LMCache/LMCache) 以及我们的双 NV12 解锁项目 [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx) 构建。
