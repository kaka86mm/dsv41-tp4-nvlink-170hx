<p align="center">
  <img src="assets/dsv41/hero-banner.svg" alt="dsv41-tp4-nvlink-170hx — DeepSeek-V4.1-Flash-1214 双 NV12 TP=4 on 4x CMP 170HX 80GB" width="100%"/>
</p>

<p align="center">
  <a href="README.md"><strong>English</strong></a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="https://github.com/kaka86mm/dsv41-tp4-nvlink-170hx/releases"><img alt="Release" src="https://img.shields.io/github/v/release/kaka86mm/dsv41-tp4-nvlink-170hx?style=flat-square&amp;label=release&amp;labelColor=0f172a&amp;color=10b981"/></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-38bdf8?style=flat-square&amp;labelColor=0f172a"/></a>
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-4x%20CMP%20170HX%2080GB%20Dual--NV12-f59e0b?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Model" src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash--1214%20(MXFP4%2FFP8)-a78bfa?style=flat-square&amp;labelColor=0f172a"/>
</p>

<p align="center">
  面向四张 <b>NVIDIA CMP 170HX 80GB</b>（<b>270 W</b> 功限）的生产级 <b>Dual-NV12 TP=4</b> 部署栈、<b>64/64 全零溢出 SM80 算子栈（51 个启用；另含 10 个独立零溢出验证核）</b>与 24 个只读 Overlay 套件，运行官方未魔改 <b>DeepSeek-V4.1-Flash-1214</b>（<code>MXFP4/FP8 · 1M 上下文 · DSpark k=5 · 原生视觉</code>）。<br/>
  基于 <a href="https://github.com/canoziia/vllm-sm80">canoziia/vllm-sm80</a> 零镜像重建 —— 实测冷预填刷新历史新高：<b>14,980 / 14,540 / 13,802 / 12,432 tok/s</b>（<code>32K–256K</code>）及 <b>14,023 tok/s</b> <code>32×120K</code> 并发预热；满 <b>32 × 120K</b>（<code>3.84M</code> 独立前缀、<code>99.7–99.8%</code> 命中）并发解码达 <b>3,537 / 2,039 / 1,660 tok/s</b>（<code>T=0</code>；<code>T=1.0, p=0.95</code> 达 <b>3,508 / 1,951 / 1,612</b>）且 120K <code>C=1</code> 全线刷新至 <code>10.68–11.04 ms</code>；短上下文 <code>C=32</code> 达 <b>4,329 / 2,992 / 1,954 tok/s</b>（<code>prose C=32</code> 低至 <b>36.76 ms</b>，<code>C=1</code> 低至 <b>9.59 ms</b>）；加固版 Dual-NV12 NUMA 镜像 HostKV 提供 <b>3.46M–7.64M 活跃 KV</b>，重压后仍余 <b>373–445 MiB/GPU</b> 显存，全程 <code>0</code> 抢占、<code>0</code> OOM、<code>0</code> Xid。
</p>

---

## `v0.7.0` 核心升级（位级精确 `BF16x2` Indexer `MqaLogits` + 中等批量 `M=80..127` 混合 TP=4 MoE + `v0.6.1` 安全 HostKV 全量基准）

在 `v0.6.1` 生产加固底座之上，`v0.7.0` 完成**四条 SM80 算子级优化赛道**的源码实现、全零溢出编译（`ptxas -v`）与实机 A/B 裁决 —— **严格只将两条明确正收益赛道部署上线**，其余四项实测负向实验如实留档并默认关闭（零线上显存/调度开销）：

- **Track 2A — 位级精确向量化 `BF16x2` Indexer `MqaLogits`（`VLLM_DSV41_MQA_FAST_DECODE=1`, [`overlays/mqa_logits.py`](overlays/mqa_logits.py), [`overlays/ampere_indexer.py`](overlays/ampere_indexer.py), [`verification/verify_indexer_v070.py`](verification/verify_indexer_v070.py)）**：
  - 将 `mqa_logits.py` 中逐元素标量 MXFP4 键解码与逐 key 页表查表重构为向量化 `BF16x2` 解码（`e2m1x2_bf16`、`ue8m0_bf16x2`）、批量 `issue_u32`/`issue_s32` 预取及 `block_size % 64 == 0` 单页 tile 查表外提。
  - **GPU-0 100% 位级一致（`max_abs = 0.0`）**，覆盖 `120K/256K` 解码（`group=1/6`）、变长预填、`candidate_mqa_logits` 及 CUDA Graph（`137/137` CPU 自检全过）。
  - GPU-0 2×2 消融：120K 解码 **`-16.6%`（`1.20×`）**（`0.682 → 0.569 ms/层`）、256K 解码 **`-21.0%`（`1.27×`）**（`1.411 → 1.114 ms/层`）、120K/256K 预填 **`-6.7% ~ -7.2%`（`1.07–1.08×`）**；推动线上冷预填全面刷新历史新高（**`64K: 14,540`、`128K: 13,802`、`256K: 12,432 tok/s`**，较 `v0.6.0 hyb1` 提升 **`+2.26% ~ +2.96%`**），120K `C=1` 三项全线创历史新高（`532.3 / 320.6 / 265.0 tok/s`, `10.68–11.04 ms`）。
- **Track 4B — 中等批量（`M=80..127`）混合 TP=4 冷热拆分 MoE（`VLLM_OPT_TP4_HYBRID_MID_MIN_M=80`, `MID_BM=32`, `MID_THRESH=8`, `VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M=128`, [`overlays/dsv4_mxfp4_decode.py`](overlays/dsv4_mxfp4_decode.py)）**：
  - 将混合 TP=4 MoE（冷专家 `dec2` + 热专家并发 0-spill `BF16-TC BM=32`）从 `M >= 128` 扩展至 `M=80..127`（GPU-0 冷 L2 实测 `M=80` `1.04×`、`M=96` `1.02×`、`M=112` **`1.17× / -2.08 ms/步`**；`M=48/64` 保持原生 `c1`）。
  - 将 `prose C=32`（`M=96`）步耗时压至短上下文 **`36.76 ms`（`-3.01 ms`, `1,954.1 tok/s`）**与 120K **`43.05–49.05 ms`（`1,611.9–1,660.1 tok/s`, `-1.86 ~ -3.19 ms`）**，并将 120K `code C=32 T=1.0 p=0.95` 推至 **`1,951.4 tok/s（+1.95%, -0.53 ms）`**。
- **四项实测负向实验（全零溢出验证，如实默认关闭）**：
  - **Track 1（`VLLM_HIER_V9_INT6_FD=0`）**：2 个 0-spill 全双工 PCIe INT6 核（`96/95` regs），4 卡 Tier-1/Tier-2/图重放全过（`bd=0`），但 `M=48..192` 下为半双工的 `0.55×–0.95×`（有效 warp 减半 + HBM `local_q_scratch` 往返代价超过 `<= 33 µs` PCIe 重叠收益）。
  - **Track 2B（`VLLM_DSV41_INDEXER_FUSED_BLKMAX=0`）**：位级一致（`max_abs=0.0`），120K 预填小胜 `+8%`，但解码受内循环占用率下降拖累在 120K 退步 `-4%`、256K 退步 `-17%`。
  - **Track 3（`VLLM_OPT_DENSE_WIDE_M192=0`）**：8 个 0-spill `S=1` 稠密 MXFP8 核（`1,152/1,152` 精度全过、`worst cos=0.999998`），冷 L2 扫描 **`0/108` 胜率**（`0.42×–0.98×`），因 `S=1` 仅发射 `27–84` CTA 无法填满 122 SM（`tp4-270w-1214-v070-dense-wide-sweep.json`）。
  - **Track 4A（`VLLM_OPT_BF16TC_W2_FUSED_SUM=0`）**：9 个 0-spill `w2` 融合直归约核（`libmxfp4_bf16tc.so` 共 `22/22` 全 0 spill），`12/12` 精度全过，但 SM80 跨 CTA L2 原子写为 `STG.128 + ops.moe_sum` 的 `0.86×–0.95×`。

### 完整继承 `v0.6.x` + `v0.5.0` + `v0.4.0` + `v0.3.0` 全零溢出底座

双路 Xeon 服务器搭载 4 张解锁 NVLink 的 CMP 170HX 80GB 会构成**两个 NV12 P2P 孤岛**（NUMA 0：`GPU 0↔1`；NUMA 1：`GPU 2↔3`），跨路 QPI/UPI 不支持 GPU P2P（`can_device_access_peer=0`）。`v0.7.0` 完整继承并叠加强化：

- **`v0.6.0 / v0.6.1` 混合 MoE、Dense 实测表、LMCache 短路与 HostKV 加固**：混合 TP=4 MoE（`M >= 128`, `sm80_align_hybrid_tp4`）、170HX 实测 `KSPLIT_NOBAR` 与 `ksplit_nobarrier_split`（`(1280,12288)` 提速 `3.67×–6.10×`）、零显存 `hier_ag_h1_4`（`1.81×–1.92×`）、变长分组 `paged_mqa_logits`（`2.48×`）、LMCache 本地覆盖 `lookup`/`end_session` 短路（热 TTFT `-14% ~ -34%`）、`17.6 µs` `nv12_island_barrier`、`model.py` Engram 前提前释放（峰值省 `200 MiB/GPU`）、显式 `VLLM_DSV41_COST_MS_FUSED=tp4`，以及 `v0.6.1` 热修 `VLLM_DSV41_HOST_KV_NVLINK_DECODE=0`（解码走本卡 `hisparse_gather_compact` 直读 NUMA 本地镜像，彻底消除上游 `hisparse_resolve_residency` 跨卡 LRU 非确定性死锁）。

- **`v0.5.0` 预填与零同步底座**：`HierNv12 H2_INT6` 6-bit 紧致预填 AllReduce（跨路 DMA `-23.5%`，较 `H2_INT8` 快 `1.16–1.18×`，`bd == 0`, `cos = 0.999757`）、HostKV 1-warp 零 miss 解码早退 + 设备端零同步预填 `sm80_prefill_gather_nv12_split_dev`、混合占用率 `BM=64 w2`（`4 CTAs/SM`, `0 B spill`）及 `VLLM_OPT_DENSE_HDLAB_SEL=0` / `VLLM_DSV41_SPARSE_MLA_HEAD32=0`。
- **`v0.4.0` 长上下文容量与生产 `top_p` 底座**：Dual-NV12 NUMA 本地双镜像 HostKV 卸载（每岛 `5.28 GiB`, `mbind=True`, **`3,459,085–7,643,462` 活跃 KV** = 1M 的 `3.30×–7.29×`）、5 核 IEEE-754 认证精确 TP 本地异步 `top_p/top_k` 采样（`VLLM_OPT_TP_LOCAL_TOP_P_ASYNC=1`）、`HierNv12 v9` 紧致 `INT6` 解码通信（跨岛流量再降 `25%`）、加固版动态 YOCO skip-tail（`6/6` 单测）、原地 Engram（`-160 MiB/GPU`）及 `LMCACHE_L2_MAX_GB=120` LRU 封顶。
- **`v0.3.0` 全零溢出核心**：原创 12 核 BF16-TC MoE、Track A `HierNv12-RS/AG-INT8`、Track D-v2 单项 BF16 `mHC`、Track E `T > 0` 概率采样 + 分块 AG、共享 `INT8-g128` Marlin `lm_head`、分段预填图及零显存 HDLAB `_ext` cuBLAS/cuBLASLt 句柄复用。

<p align="center">
  <img src="assets/dsv41/architecture.svg" alt="Dual-NV12 TP=4 v0.6.0 架构图" width="100%"/>
</p>

---

## 实测性能（`v0.7.0` — `DeepSeek-V4.1-Flash-1214`）

<p align="center">
  <img src="assets/dsv41/bench-zh.svg" alt="DeepSeek-V4.1-Flash-1214 Dual-NV12 TP=4 基准对比" width="100%"/>
</p>

> [!NOTE]
> **测试平台与口径**：双路 Intel Xeon E5-2687W v4（48 线程，499 GiB 内存）+ **4× NVIDIA CMP 170HX 80GB**（`122/128/128/124` SM，`79.30 GiB` 可用显存，`4× PCIe Gen3 x16`，Dual-NV12 `48/48 @ 25 GB/s`，**`270 W` 功限**，默认 V/F，`0 µs` 降频）。官方未改权重 **`DeepSeek-V4.1-Flash-1214`**，`1M` 上下文，`DSpark k=5`，`HostKV=1`（`3.46M–7.64M` 活跃 KV，含 `v0.6.1` 安全热修 `HOST_KV_NVLINK_DECODE=0`），`MQA_FAST_DECODE=1`，`HYBRID_MID_MIN_M=80`，`ar_dtype=int6`，`H2_INT6=1`，`HYBRID_MOE=1`，`TP4_KSPLIT_NOBAR=1`，`AG_H1=1`，`LMCACHE_SKIP_LOCAL=1`，`COST_MS_FUSED=tp4`，全程 `running=0->0` 零干扰实测。以下 `v0.7.0` 数据逐字来自 [`benchmarks/results/tp4-270w-1214-v070-prefill-exact.json`](benchmarks/results/tp4-270w-1214-v070-prefill-exact.json)、[`benchmarks/results/tp4-270w-1214-v070-track-e-steady.jsonl`](benchmarks/results/tp4-270w-1214-v070-track-e-steady.jsonl) 与 [`benchmarks/results/tp4-270w-1214-v070-longctx-120k.jsonl`](benchmarks/results/tp4-270w-1214-v070-longctx-120k.jsonl)。

### 1. 冷预填（`cached_tokens=0`, `running=0->0`, `HostKV=1`）—— `64K–256K` 全线历史新高

| 场景 | Prompt Tokens | `v0.5.0` | `v0.6.0`（`hyb0` 冷态） | `v0.6.0`（`hyb1` 热态） | **`v0.7.0` 终态** | **相对 `v0.6.0`（`hyb1` / `hyb0`）** |
|---|---:|---:|---:|---:|---:|---:|
| **32K 冷预填**（`c=1`） | 44,420 | 14,925.9 | 15,100.3 | 14,811.8 | **14,980.2 tok/s（`2.965 s`）** | **+1.14%** / -0.80% |
| **64K 冷预填**（`c=1`） | 86,280 | 14,260.6 | 14,415.3 | 14,122.5 | **14,540.0 tok/s（`5.934 s`）** | **+2.96%** / **+0.87%** |
| **128K 冷预填**（`c=1`） | 172,518 | 13,396.3 | 13,625.7 | 13,496.5 | **13,802.1 tok/s（`12.499 s`）** | **+2.26%** / **+1.29%** |
| **256K 冷预填**（`c=1`） | 332,540 | 11,858.2 | 12,277.8 | 12,135.9 | **12,432.3 tok/s（`26.748 s`）** | **+2.44%** / **+1.26%**（较 `v0.5.0` `+4.84%`） |
| **32 × 120K 并发预热**（`wave=4`） | 3,842,528 | 14,069.2 | 14,026.7 | 13,928.0 | **14,023.1 tok/s（`274.0 s`）** | **+0.68%** / -0.03%（`0` 抢占） |

### 2. 120K 满槽纯并发解码（`32 × 120.1K = 3.84M` 独立前缀，`99.7–99.8%` 命中，`run0=0.0`，`0` 抢占）

| 负载 | 并发 `C` | 采样参数 | **聚合吞吐（tok/s）** | 单路速度（tok/s） | 步耗时 Mean / Med（ms） | **热 TTFT（s）** | `est_acc` | **相对 `v0.6.0`** |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`counting`** | 1 | `T=1.0, p=0.95` | **532.3** | 532.3 | **`11.04 / 11.00`** | `0.63` | 5.88 | **`+1.58%`（`-0.18 ms`）** |
| **`code`** | 1 | `T=1.0, p=0.95` | **320.6** | 320.6 | **`10.68 / 10.61`** | `0.61` | 3.42 | **`+17.22%`（`-0.26 ms`）** |
| **`prose`** | 1 | `T=1.0, p=0.95` | **265.0** | 265.0 | `10.91 / 10.91` | `0.61` | 2.89 | **`+18.62%`** |
| **`counting`** | 8 | `T=1.0, p=0.95` | 2,138.1 | 267.3 | `21.77 / 21.79` | `1.66` | 5.88 | `-0.87%`（`+0.20 ms`*） |
| **`code`** | 8 | `T=1.0, p=0.95` | 1,066.4 | 133.3 | `24.78 / 25.01` | `1.70` | 3.31 | `-0.07%` |
| **`prose`** | 8 | `T=1.0, p=0.95` | **846.4** | 105.8 | `24.02 / 23.74` | `1.69` | 2.54 | **`+4.55%`** |
| **`counting`** | **32** | `T=0.0, p=1.00` | 3,536.6 | 110.5 | `52.53 / 52.58` | **`4.97`** | 5.88 | `-1.12%`（`+0.57 ms`*, TTFT `-30.3%`） |
| **`counting`** | **32** | **`T=1.0, p=0.95`** | 3,507.7 | 109.6 | `52.96 / 52.89` | `5.04` | 5.88 | `-0.95%`（`+0.53 ms`*） |
| **`code`** | **32** | `T=0.0, p=1.00` | 2,039.1 | 63.7 | `51.97 / 61.40` | `4.98` | 3.33 | `-0.83%` |
| **`code`** | **32** | **`T=1.0, p=0.95`** | **1,951.4** | **61.0** | **`50.87 / 41.73`** | `4.93` | 3.11 | **`+1.95%`（`-0.53 ms`）** |
| **`prose`** | **32** | **`T=0.0, p=1.00`** | **1,660.1** | **51.9** | **`49.05 / 41.84`** | `4.82` | 2.55 | **`+4.12%`（`-3.19 ms` / med `-18.43 ms`）** |
| **`prose`** | **32** | **`T=1.0, p=0.95`** | **1,611.9** | **50.4** | **`43.05 / 41.28`** | `4.66` | 2.18 | **`+0.34%`（`-1.86 ms`）** |

*\*`v0.7.0` 叠加了 `v0.6.1` 安全热修 `HOST_KV_NVLINK_DECODE=0`（本卡 `hisparse_gather_compact` 消除跨卡 LRU 死锁，在 `M=192` `counting` 约增 `+0.2–0.5 ms`）；Track 2A + Track 4B 仍推动 120K 拿下 `7/12` 胜率、`C=1` 三项全创历史新高、`prose C=32` 与 `code C=32 T=1.0 p=0.95` 全面刷新纪录。*

### 3. 短上下文解码（`v0.7.0`, 333K 预填后热态, `NVLINK_DECODE=0`, `max_tokens=500`）

| 负载 | 并发 `C` | **`T=0.0, top_p=1.00`**（tok/s / step） | **`T=1.0, top_p=0.95`**（tok/s / step） | `est_acc`（`T=1.0, p=0.95`） | 关键变化（vs `v0.6.0`） |
|---|---:|---:|---:|---:|---:|
| **`counting`** | 1 | **`612.7`（`9.59 ms`）** | `596.2`（`9.85 ms`） | 5.88 | **`+2.12%`（`-0.20 ms`）** @ `T=0`；`T=1,p=1`: `603.7（9.74 ms）` |
| **`counting`** | 8 | `2,549.4`（`18.27 ms`） | `2,510.8`（`18.56 ms`） | 5.88 | `T=1,p=1`: `2,570.2（18.12 ms）` |
| **`counting`** | **32** | `4,282.3`（`43.02 ms`） | `4,265.8`（`43.53 ms`） | 5.84 | `T=1,p=1`: `4,328.6（42.84 ms）`（热态/安全解码仅 `+0.17 ms`） |
| **`code`** | 1 | **`464.2`（`9.97 ms`）** | **`402.9`（`10.09 ms`）** | 4.07 | **`+1.82%`** @ `p=0.95`；`T=1,p=1`: `444.8（10.13 ms）` |
| **`code`** | 8 | `1,691.7`（`21.24 ms`） | `1,393.9`（`23.04 ms`） | 4.03 | `T=0` 步耗时 **`-0.50 ms`** |
| **`code`** | **32** | **`2,992.3`（`48.95 ms`）** | **`2,532.5`（`53.29 ms`）** | 4.23 | 刷新纪录：**`2,992.3`**（`T=0`）与 **`2,532.5`**（`+0.80%` @ `p=0.95`） |
| **`prose`** | 1 | **`290.3`（`9.67 ms`）** | `249.4`（`9.59 ms`） | 2.39 | **`+5.91%`** @ `T=0`；`T=1,p=1`: `251.5（9.42 ms）` |
| **`prose`** | 8 | **`1,009.9`（`19.92 ms`）** | `914.8`（`21.49 ms`） | 2.46 | **`-1.28 ms`** @ `T=0` |
| **`prose`** | **32** | **`1,954.1`（`36.76 ms`）** | `1,809.6`（`40.03 ms`） | 2.27 | **Track 4B `M=96`**：`T=0` 步耗时 **`-3.01 ms`**（`39.77 → 36.76 ms`） |

### 4. 质量、精度与稳定性门禁
- **全核零溢出**：全部 **64/64** 个编译自研/定制 SM80 算子栈核（**51 个启用** + **13 个环境变量关闭**：C `fp4` 2 + Track #5a `flat_int6` 2 + `v0.7.0` Track 4A `w2_reduce` 9）外加 **10** 个独立负向实验核（Track 1 `v9 FD` 2 + Track 3 `dense wide` 8）= **`74/74` 全部经 `ptxas -v` 验证 `0 bytes stack frame / 0 bytes spill`**。
- **自动化验证套件**：`verify_indexer_v070.py` **`137/137` CPU + GPU-0 位级一致（`max_abs=0.0`, 解码 `-16.6%/-21.0%`, 预填 `-7%`）**、`bench_bf16tc_occ.py` **`184/184` CPU + GPU（`--w2-reduce-test` `12/12` + `--mid-m-bench` `M=80..112` 胜出）**、`patch_tp4_hybrid_moe.py` **`69/69`**、`verify_hier_v9_fd.py` **CPU + 4 卡通过（`bd=0`, `cos >= 0.99986`）**、`verify_dense_wide_m192.py` **`4,976` CPU + `1,152/1,152` GPU 精度全过**、`verify_host_kv_overlay.py` **`59/59`**、`verify_hostkv_sm80.py` **`13/13` CPU + `33/33` 4 卡**、`verify_hier_v9_ext.py` **CPU + 4 卡**、`verify_h2_int6.py` **CPU + 4 卡**、`sweep_dense_ksplit.py` + `patch_dense_tp4_ksplit.py` **`16/16 + 28/28`**、`verify_track_e_topp.py` **`32/32`**、`verify_track_e_prob_sample.py` **`119/119` CPU + `165/165` 4 卡**、`test_yoco_skip_tail.py` **`6/6`**、`stress_32way_longctx.py` **`4/4`** 全绿。
- **线上生产门禁（`benchmarks/verify_1214_gates.py`）**：**`8/8` 全过**（`T=1.0` 思考+数学、并行 3-Tool Calling 与多轮合成、严格 JSON、原生视觉 `carrots.jpeg` + ViT 卸载、147K 冷预填 Needle **`14,205 tok/s`** 创新高、147K 热复用 **`0.65 s / 99.6%`**、Seeded `T=1.0` `exact_match=True`）。
- **硬件健康**：启动后空闲显存 **`1,117–1,189 MiB/GPU`**，`333K + 2×(32×120K)` 重压后仍余 **`373–445 MiB/GPU`**（`0` OOM、`0` `expandable_segments` 告警、`0` 粘性 NV12 标志），**`0` 条 LMCache `Session not found` 告警**，**`0` Xid / `0` 抢占**，**`48/48` NVLink Active（`+0` recovery 增量）**，`270.00 W` 功限不变。

---

## 快速开始

### 环境准备
- 4× NVIDIA CMP 170HX 80GB（或 SM80 80GB GPU），Dual-NV12 拓扑（无刷 VBIOS 解锁补丁见 [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx)），宿主机内存 `>= 256 GiB`，`/dev/shm >= 128 GiB`。
- Docker + NVIDIA Container Toolkit，及 `canoziia/vllm-sm80` 基础镜像：
  - `ghcr.io/canoziia/vllm-sm80:latest`
  - `ghcr.io/canoziia/vllm-sm80/lmcache-server:latest`
- 官方未改 `DeepSeek-V4.1-Flash-1214` 权重（`MXFP4/FP8`）。

### 从源码构建算子并启动

```bash
git clone https://github.com/kaka86mm/dsv41-tp4-nvlink-170hx.git
cd dsv41-tp4-nvlink-170hx

# 1. 校验 24 个只读 Python overlay 的 SHA256
(cd overlays && sha256sum -c SHA256SUMS)

# 2. 从源码编译全部 4 个 0-spill SM80 动态库（默认调用 $VLLM_IMAGE 容器编译并做严格 ptxas 门禁）
bash kernels/build.sh

# 3. 配置模型路径与 API Key
cp ops/env.example .env
$EDITOR .env

# 4. 一键启动 LMCache（64 GiB L1 + 120 GiB L2 LRU）+ vLLM TP4 v0.7.0 全栈
bash ops/start-tp4.sh

# 5. 等待约 10 分钟完成权重加载与 CUDA Graph 捕获后运行 8/8 线上质量门禁
VLLM_BASE_URL=http://127.0.0.1:8000 VLLM_API_KEY=<your-key> \
  python3 benchmarks/verify_1214_gates.py

# 可选：本地零 GPU 运行全部 CPU 自检
python3 verification/verify_indexer_v070.py --cpu-selftest
python3 verification/verify_hier_v9_fd.py --cpu-selftest
python3 verification/verify_dense_wide_m192.py --cpu-selftest
python3 verification/bench_bf16tc_occ.py --cpu-selftest
python3 verification/patch_tp4_hybrid_moe.py --cpu-selftest
python3 verification/verify_host_kv_overlay.py --cpu-selftest
python3 verification/verify_hostkv_sm80.py --cpu-selftest
python3 verification/verify_h2_int6.py --cpu-selftest
python3 verification/verify_hier_v9_ext.py --cpu-selftest
python3 verification/sweep_dense_ksplit.py --cpu-selftest
python3 verification/verify_track_e_topp.py --cpu-selftest
python3 verification/verify_track_e_prob_sample.py --cpu-selftest
python3 benchmarks/stress_32way_longctx.py --selftest
```

---

## 仓库目录结构

```text
dsv41-tp4-nvlink-170hx/
├── README.md                              # 英文主说明与 v0.7.0 基准表
├── README.zh-CN.md                        # 简体中文说明与全量基准
├── CHANGELOG.md                           # 版本记录（v0.1.0 – v0.7.0）
├── LICENSE                                # Apache License 2.0
├── NOTICE                                 # 上游归属声明（canoziia、pora1245/hdlab、vLLM、LMCache）
├── assets/dsv41/                          # Hero 横幅、拓扑图与中英文基准 SVG
├── kernels/
│   ├── build.sh                           # 一键 4 库 SM80 源码构建 + 严格 0-spill ptxas 门禁
│   ├── hostkv_sm80_kernels.cu             # Dual-NV12 HostKV gather/dedup/零miss早退/gather_dev/岛内屏障（10 个 0-spill 核）
│   ├── tp_local_topp_sm80.cu              # 认证 TP 本地异步 top_p/top_k（5 个 0-spill 核）
│   ├── mxfp4_bf16tc_sm80.cu               # 混合占用率 BF16-TC MoE + sm80_align_hybrid_tp4 + w2 reduce（22 个 0-spill 核）
│   └── hdlab_sm80/                        # 最小化 Apache-2.0 SM80 子集（pora1245/hdlab-vllm-sm80 + _ext ABI）
├── overlays/
│   ├── SHA256SUMS                         # 全部 24 个只读 Python overlay 校验和
│   ├── dsv4_mxfp4_decode.py               # Track #7 + v0.7.0 中等批量混合 TP=4 MoE（M=80..127 & M>=128）
│   ├── dsv41_dense_mxfp8.py               # Track #2 170HX 实测 TP=4 KSPLIT_NOBAR 与 ksplit_nobarrier_split 调度表
│   ├── host_kv_offload.py                 # NUMA 双镜像 + NV12 预填拆分 + 本卡安全解码 + 零同步 gather_dev + 岛内屏障
│   ├── host_shm_all_reduce.py             # HierNv12 v8.1 + v9（int8/int6/fp4）+ H2_INT6 + Track #3 ag_h1 + RS/AG-INT8
│   ├── ampere_indexer.py / mqa_logits.py  # v0.7.0 位级精确 BF16x2 解码 + 单页外提 + 变长分组 + C=1 行分片 + ag_h1
│   ├── lmcache_mp_connector.py / lmcache_mq.py # LMCache 本地覆盖 lookup & end_session 短路 + L2 封顶
│   ├── model.py                           # engram 前提前释放已死 mhc_post_tilelang 张量（峰值省 200 MiB/GPU）+ 共享 INT8 头
│   ├── model_runner.py / model_state.py   # 认证 TP 本地异步 top_p/top_k + prob_sample + 动态 YOCO skip-tail
│   ├── engram.py / dsv41_measured_policy.py / dflash_speculator.py / row_shard.py / cudagraph_utils.py
│   └── cuda_communicator.py / ampere_mhc.py / mhc.py / marlin_moe.py / marlin_utils_fp8.py / attention.py / dspark.py / dspark_fp8_head.py
├── ops/
│   ├── env.example                        # 脱敏的 v0.7.0 生产环境变量模板
│   ├── start-tp4.sh                       # 一键启动脚本（24 overlays + 4 编译库 + 120 GiB L2 上限）
│   └── cap-refresh.sh                     # 270W 功限持久化脚本
├── verification/                          # v0.7.0 Indexer/Mid-M/HierFD/DenseWide + HostKV/top_p/YOCO/H2_INT6/Track A-E 校验套件
├── benchmarks/
│   ├── verify_1214_gates.py               # 8/8 线上质量门禁（147K Needle、视觉、并发 Tool、确定性）
│   ├── bench_longctx_decode.py            # 32×120K 独立前缀纯并发解码 + 热 TTFT 基准
│   ├── stress_32way_longctx.py            # 32 路长上下文零排队/Passkey/零抢占压测工具
│   ├── bench_track_e_steady.py            # 27 点 (t0, t1] 短上下文稳态 A/B 基准
│   └── results/                           # summary.json 及提交的 v0.3.0 – v0.7.0 原始 JSON/JSONL
└── docs/
    ├── OPTIMIZATION.md                    # 英文全量工程账本、双屋顶模型与负向实验（v0.1–v0.7）
    └── OPTIMIZATION.zh-CN.md              # 显存账本、物理天花板归因、负向实验与硬件排坑详解（v0.1–v0.7）
```

---

## 工程取舍与 270 W 物理天花板

完整显存账本、负向实验与排坑记录见 [`docs/OPTIMIZATION.zh-CN.md`](docs/OPTIMIZATION.zh-CN.md)（[English](docs/OPTIMIZATION.md)）：

- **为何 `v0.6.0` 混合 MoE（`VLLM_OPT_TP4_HYBRID_MOE=1`）能在 `C=32` 再赢 `+5.2% ~ +5.6%`**：`v0.3.0` 全量切 `BF16-TC BM=32` 失败是因为 384 专家中大量冷专家仅分配 1–4 个 token、Tensor Core 填充浪费严重；`sm80_align_hybrid_tp4_kernel` 将 `<16` token 的冷专家留给 `dec2`、`>=16` token 的热专家并发交由 0-spill `BF16-TC BM=32`，仅增 `+20 MiB` 图池即在 `C=32` 稳定省下 **`-1.3 ~ -2.45 ms/步`**。
- **为何必须显式设置 `VLLM_DSV41_COST_MS_FUSED=tp4`（既不能是 `tp4_nv12` 也不能是 `0`）**：设 `0` 会覆盖 `VLLM_DSV41_OPT_PROFILE=auto` 退回单卡 `COST_MS_BASE`（`prose C=32` 回退 `-11.6%`），而更平缓的 `tp4_nv12` 会使 `prose C=32` 过度投机（`-4.5%`）；显式指定 `tp4` 可将 `prose C=32` 锁定在统一 `k=2` 满图（`37.57–39.77 ms`）。
- **270 W 物理天花板**：Broadwell-EP PCIe Gen3 + 4× CMP 170HX 在 `4096` 预填块下已顶满 `270 W` TDP（32K `14.8–15.1K tok/s`、256K `12.1–12.3K tok/s`），`C=32` 解码在 384 专家 MXFP4 HBM2e 带宽 + 80 次跨岛 `INT6` AllReduce 屋顶内推进至短上下文 **`4,433 tok/s（41.89 ms）`** 与 120K **`3,577 tok/s（51.96 ms）`**。

---

## 致谢

本项目直接构建于 [`canoziia/vllm-sm80`](https://github.com/canoziia/vllm-sm80)、[`pora1245/hdlab-vllm-sm80`](https://github.com/pora1245/hdlab-vllm-sm80)（Apache-2.0 SM80 算子库）、[`vLLM`](https://github.com/vllm-project/vllm)、[`LMCache`](https://github.com/LMCache/LMCache) 以及姊妹仓库 [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx) 之上。
