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
  面向四张 <b>NVIDIA CMP 170HX 80GB</b>（<b>270 W</b> 功限）的生产级 <b>Dual-NV12 TP=4</b> 部署栈、<b>55/55 全零溢出 SM80 CUDA 算子（51 个上线启用）</b>与 24 个只读 Overlay 套件，运行官方未魔改 <b>DeepSeek-V4.1-Flash-1214</b>（<code>MXFP4/FP8 · 1M 上下文 · DSpark k=5 · 原生视觉</code>）。<br/>
  基于 <a href="https://github.com/canoziia/vllm-sm80">canoziia/vllm-sm80</a> 零镜像重建 —— 实测短上下文 <code>C=32</code> 解码达 <b>4,433 / 2,990 / 1,936 tok/s</b>（<code>T=0</code>；<code>T=1.0, p=0.95</code> 达 <b>4,334 / 2,512 / 1,840</b>），满 <b>32 × 120K</b> 并发解码达 <b>3,577 / 3,541 tok/s</b> 且热 TTFT 压至 <b>4.20–4.65 s</b>（<code>-21% ~ -34%</code>），冷预填达 <b>14,812 / 14,123 / 13,497 / 12,136 tok/s</b>（冷机预热前 <code>hyb0</code> 达 <b>15,100 / 12,278</b>），加固版 Dual-NV12 NUMA 镜像 HostKV 提供 <b>3.46M–7.64M 活跃 KV</b>，<code>C=1</code> 解码低至 <b>9.30 ms/步</b>，全程 <code>0</code> 抢占、<code>0</code> OOM、<code>0</code> Xid。
</p>

---

## `v0.6.0` 核心升级（混合 TP=4 MoE + 170HX 实测 `KSPLIT_NOBAR` + `HierNv12 AG_H1` + 变长 Indexer + LMCache 短路 + HostKV/峰值显存加固）

在 `v0.5.0` 的 `H2_INT6` 预填与零同步 HostKV 底座之上，`v0.6.0` 一次性完成**深度审计全部 P0/P1/P2 修复**、**`-200 MiB/GPU` 峰值显存修复**（根除 32 路 120K 同步热接入 OOM），并实机单变量 A/B 验证**七条优化赛道**（全部 **55/55** 个自研/定制 SM80 核经 `ptxas -v` 验证 **`0 B stack / 0 B spill`**，两项负向实验如实默认关闭并留档）：

- **混合 TP=4 冷热拆分 MoE（`VLLM_OPT_TP4_HYBRID_MOE=1`, [`kernels/mxfp4_bf16tc_sm80.cu`](kernels/mxfp4_bf16tc_sm80.cu), [`overlays/dsv4_mxfp4_decode.py`](overlays/dsv4_mxfp4_decode.py), [`verification/patch_tp4_hybrid_moe.py`](verification/patch_tp4_hybrid_moe.py)）**：
  - 新增第 13 个核 `sm80_align_hybrid_tp4_kernel`（`22` regs, `0 B spill`），将解码专家按路由频次一分为二：冷专家（`count < 16`）走 `dsv4_mxfp4_decode`（`dec2`），热专家（`count >= 16`）在辅助流并发执行 0-spill `BF16-TC BM=32`（`MIN_M=128, THRESH=16, BM=32, CONCURRENT=1`，仅增 `+20 MiB` 图池）。
  - GPU-0 微基准（`bench_bf16tc_occ.py --hybrid-bench`）**`6/6` 全胜**（`M=128` 快 `1.08–1.185×`，`cos >= 0.999994`）。线上单变量 A/B 将 `C=32` 步耗时再砍 **`-1.30 ~ -2.45 ms`**，短上下文相对 `v0.5.0` 实现 **`25/27` 全面提速**（`C=32` **`9/9` 全胜**）：`counting C=32` 冲至 **`4,433.1 tok/s（41.89 ms, +5.6%）`**（`T=0.0`）与 **`4,334.0 tok/s（42.72 ms, +5.3%）`**（`T=1.0, p=0.95`）。
- **170HX 实测 TP=4 Dense `KSPLIT_NOBAR` 与 `ksplit_nobarrier_split`（`VLLM_OPT_TP4_KSPLIT_NOBAR=1`, [`overlays/dsv41_dense_mxfp8.py`](overlays/dsv41_dense_mxfp8.py), [`verification/sweep_dense_ksplit.py`](verification/sweep_dense_ksplit.py)）**：
  - 在 122-SM CMP 170HX 实机扫描（`tp4-270w-1214-v060-dense-ksplit.json`），启用无锁 `ksplit_nobarrier_split` 加速 `(1280, 12288)` 达 **`3.67×–6.10×`**（`M=24: 101.48 → 16.62 µs`），并针对 `(2048, 5120)`、`(1280, 8192)`、`(576, 5120)` 与 `swiglu` 落地 `1.04×–1.38×` 最优表（全 `cos = 1.0`，`M=1..64` 穷举通过），推动 `counting C=8` 跳升 **`+4.5% ~ +6.5%`**（`2,613.7 / 2,618.6 tok/s`, `17.82 / 17.78 ms`）。
- **零显存开销 `HierNv12` `hier_ag_h1_4` Indexer AllGather（`VLLM_HIER_AG_H1=1`, [`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py), [`overlays/ampere_indexer.py`](overlays/ampere_indexer.py)）**：
  - 新增 3 个 0-spill `hier_ag_h1_4` 模板实例（`48` regs, `4 B` smem，独立 `4 × 128 KiB` 乒乓 IPC/宿主槽位），4 卡实测 Indexer top-k AllGather 提速 **`1.81×–1.92×`**（`96 KB: 70.59 → 36.77 µs`, `122.9 KB: 73.49 → 40.58 µs`，严格 `bd == 0`）。
- **变长分组 `paged_mqa_logits`、`C=1` TP=4 行分片与多请求紧凑 Reader（[`overlays/ampere_indexer.py`](overlays/ampere_indexer.py), [`overlays/mqa_logits.py`](overlays/mqa_logits.py)）**：
  - `VLLM_DSV41_INDEXER_VARLEN_GROUP=1`、`VLLM_DSV41_INDEXER_C1_SHARD=1`、`VLLM_DSV41_INDEXER_READER_COMPACT_MULTIREQ=1`：120K `rows=48` 实测提速 **`2.48×`**（`1.172 → 0.473 ms`），`6/6` GPU 位级一致（`max_abs = 0.0`）。
- **LMCache 本地命中短接 + `end_session` 旁路（`VLLM_LMCACHE_SKIP_LOCAL_COVERED_LOOKUP=1`, [`overlays/lmcache_mp_connector.py`](overlays/lmcache_mp_connector.py)）**：
  - 当本地 GPU + HostKV 已完整覆盖前缀块时，同时跳过同步 ZMQ `lookup` 与 `end_session` RPC（线上 **`0` 条 `Session not found` 告警**），将 120K 热复用 TTFT 直砍 **`-14.4% ~ -33.8%`**（`C=1: 0.56 s`、`C=8: 1.48–1.59 s`、`C=32: 4.20–4.65 s`）。
- **HostKV 岛内 NV12 发布屏障 + P0/P1 加固 + `-200 MiB/GPU` 峰值显存修复（[`kernels/hostkv_sm80_kernels.cu`](kernels/hostkv_sm80_kernels.cu), [`overlays/host_kv_offload.py`](overlays/host_kv_offload.py), [`overlays/model.py`](overlays/model.py)）**：
  - 新增第 10 个 HostKV 核 `nv12_island_barrier_kernel`（`14` regs, `0 B spill`, **`17.56 µs/次`**, `VLLM_DSV41_HOST_KV_NV12_PUBLISH_BARRIER=1`），`256K`（`333K` tok）冷预填提速 **`+2.3% ~ +3.5%`**（`12,135.9` 热态 / **`12,277.8 tok/s`** 冷态）。
  - 加固零同步 `gather_dev` 越界与溢出对称 `-1` 映射、`exit_barrier` 释放序、`entry_barrier` 粘性错误快速中止、非捕获定期 `RuntimeError` fail-closed（`33/33` 4 卡 + `59/59` CPU 全过）；在 `overlays/model.py` 中将 `mhc_post_tilelang` 已死张量提前至 `layer.engram(...)` 前释放（峰值净省 **`~200 MiB/GPU`**），满 32 路 120K 同步接入零 OOM 且完整保住 `3.46M–7.64M` 活跃 KV。
- **如实留档关闭项**：`VLLM_HIER_V9_FLAT_INT6=0`（`M <= 6` 受双屏障延迟主导，4 卡 A/B 为 `0.930×`）、`VLLM_DSV41_COST_MS_FUSED=tp4`（保留上游 `tp4_fused`；`tp4_nv12` 使 `prose C=32` 过度投机回退 `-4.5%`，而显式设 `0` 会覆盖 `OPT_PROFILE=auto` 回退 `-11.6%`），以及 **`VLLM_DSV41_HOST_KV_NVLINK_DECODE=0`**（`v0.6.1` 热修：实机复现上游 `hisparse_resolve_residency` 多 warp LRU 原子跨卡非确定性——`T=192` 下 `diffs_swap_c=19/20, diffs_swap_h=19/20`；解码保持本卡 `hisparse_gather_compact` 直读 NUMA 本地双镜像，零跨卡 `gpu_slab` 错写与死锁且 0-miss 仅 `~9 µs`，预填完整保留 `local_idx==0` 单主控确定性 Dual-NV12 路径）。

### 完整继承 `v0.5.0` + `v0.4.0` + `v0.3.0` 全零溢出底座

双路 Xeon 服务器搭载 4 张解锁 NVLink 的 CMP 170HX 80GB 会构成**两个 NV12 P2P 孤岛**（NUMA 0：`GPU 0↔1`；NUMA 1：`GPU 2↔3`），跨路 QPI/UPI 不支持 GPU P2P（`can_device_access_peer=0`）。`v0.6.0` 完整继承并叠加强化：

- **`v0.5.0` 预填与零同步底座**：`HierNv12 H2_INT6` 6-bit 紧致预填 AllReduce（跨路 DMA `-23.5%`，较 `H2_INT8` 快 `1.16–1.18×`，`bd == 0`, `cos = 0.999757`）、HostKV 1-warp 零 miss 解码早退 + 设备端零同步预填 `sm80_prefill_gather_nv12_split_dev`、混合占用率 `BM=64 w2`（`4 CTAs/SM`, `0 B spill`）及 `VLLM_OPT_DENSE_HDLAB_SEL=0` / `VLLM_DSV41_SPARSE_MLA_HEAD32=0`。
- **`v0.4.0` 长上下文容量与生产 `top_p` 底座**：Dual-NV12 NUMA 本地双镜像 HostKV 卸载（每岛 `5.28 GiB`, `mbind=True`, **`3,459,085–7,643,462` 活跃 KV** = 1M 的 `3.30×–7.29×`）、5 核 IEEE-754 认证精确 TP 本地异步 `top_p/top_k` 采样（`VLLM_OPT_TP_LOCAL_TOP_P_ASYNC=1`）、`HierNv12 v9` 紧致 `INT6` 解码通信（跨岛流量再降 `25%`）、加固版动态 YOCO skip-tail（`6/6` 单测）、原地 Engram（`-160 MiB/GPU`）及 `LMCACHE_L2_MAX_GB=120` LRU 封顶。
- **`v0.3.0` 全零溢出核心**：原创 12 核 BF16-TC MoE、Track A `HierNv12-RS/AG-INT8`、Track D-v2 单项 BF16 `mHC`、Track E `T > 0` 概率采样 + 分块 AG、共享 `INT8-g128` Marlin `lm_head`、分段预填图及零显存 HDLAB `_ext` cuBLAS/cuBLASLt 句柄复用。

<p align="center">
  <img src="assets/dsv41/architecture.svg" alt="Dual-NV12 TP=4 v0.6.0 架构图" width="100%"/>
</p>

---

## 实测性能（`v0.6.0` — `DeepSeek-V4.1-Flash-1214`）

<p align="center">
  <img src="assets/dsv41/bench-zh.svg" alt="DeepSeek-V4.1-Flash-1214 Dual-NV12 TP=4 基准对比" width="100%"/>
</p>

> [!NOTE]
> **测试平台与口径**：双路 Intel Xeon E5-2687W v4（48 线程，499 GiB 内存）+ **4× NVIDIA CMP 170HX 80GB**（`122/128/128/124` SM，`79.30 GiB` 可用显存，`4× PCIe Gen3 x16`，Dual-NV12 `48/48 @ 25 GB/s`，**`270 W` 功限**，默认 V/F，`0 µs` 降频）。官方未改权重 **`DeepSeek-V4.1-Flash-1214`**，`1M` 上下文，`DSpark k=5`，`HostKV=1`（`3.46M–7.64M` 活跃 KV），`ar_dtype=int6`，`H2_INT6=1`，`HYBRID_MOE=1`，`TP4_KSPLIT_NOBAR=1`，`AG_H1=1`，`LMCACHE_SKIP_LOCAL=1`，`COST_MS_FUSED=tp4`，全程 `running=0->0` 零干扰实测。以下 `v0.6.0` 数据逐字来自 [`benchmarks/results/tp4-270w-1214-v060-prefill-exact.json`](benchmarks/results/tp4-270w-1214-v060-prefill-exact.json)、[`benchmarks/results/tp4-270w-1214-v060-hyb0-prefill-exact.json`](benchmarks/results/tp4-270w-1214-v060-hyb0-prefill-exact.json)、[`benchmarks/results/tp4-270w-1214-v060-track-e-steady.jsonl`](benchmarks/results/tp4-270w-1214-v060-track-e-steady.jsonl) 与 [`benchmarks/results/tp4-270w-1214-v060-longctx-120k.jsonl`](benchmarks/results/tp4-270w-1214-v060-longctx-120k.jsonl)。

### 1. 冷预填（`cached_tokens=0`, `running=0->0`, `HostKV=1`）

| 场景 | Prompt Tokens | `v0.5.0` 基线 | `v0.6.0` 解码前冷态（`hyb0`*） | **`v0.6.0` 终态（`hyb1`, 解码后热态）** | 相对 `v0.5.0`（冷态 / 热态） |
|---|---:|---:|---:|---:|---:|
| **32K 冷预填**（`c=1`） | 44,419 | 14,925.9 tok/s | **15,100.3 tok/s**（`2.942 s`） | **14,811.8 tok/s**（`2.999 s`） | **+1.2%** / -0.8% |
| **64K 冷预填**（`c=1`） | 86,279 | 14,260.6 tok/s | **14,415.3 tok/s**（`5.985 s`） | **14,122.5 tok/s**（`6.109 s`） | **+1.1%** / -1.0% |
| **128K 冷预填**（`c=1`） | 172,521 | 13,396.3 tok/s | **13,625.7 tok/s**（`12.661 s`） | **13,496.5 tok/s**（`12.783 s`） | **+1.7%** / **+0.8%** |
| **256K 冷预填**（`c=1`） | 332,540 | 11,858.2 tok/s | **12,277.8 tok/s**（`27.085 s`） | **12,135.9 tok/s**（`27.401 s`） | **+3.5%** / **+2.3%** |
| **32 × 119K 并发预热**（`wave=4`） | 3,817,433 | 14,069.2 tok/s | 14,026.7 tok/s（`269.6 s`） | **13,928.0 tok/s**（`274.1 s`） | -0.3% / -1.0%（`0` 抢占） |

*注：`VLLM_OPT_TP4_HYBRID_MOE` 仅作用于解码（`M <= 192`），`hyb0` 与 `hyb1` 的预填代码路径完全一致；约 1.5% 差值源于开机直测冷态（`hyb0`）与紧接 27 点解码烤机后热态（`hyb1`）的 270W 温控频率差。*

### 2. 短上下文解码（`v0.6.0`, 相对 `v0.5.0` `25/27` 胜出, `C=32` `9/9` 全胜, `max_tokens=500`）

| 负载 | 并发 `C` | **`T=0.0, top_p=1.00`**（tok/s / step） | **`T=1.0, top_p=0.95`**（tok/s / step） | `est_acc`（`T=1.0, p=0.95`） | `C=32` / 关键变化（vs `v0.5.0`） |
|---|---:|---:|---:|---:|---:|
| **`counting`** | 1 | `600.0`（`9.79 ms`） | **`600.1`（`9.79 ms`）** | 5.88 | `T=1,p=1`: `607.1（9.68 ms）` |
| **`counting`** | 8 | **`2,613.7`（`17.82 ms`）** | **`2,618.6`（`17.78 ms`）** | 5.88 | **`+4.5%` / `+6.5%`（`-1.16 ms`）** |
| **`counting`** | **32** | **`4,433.1`（`41.89 ms`）** | **`4,334.0`（`42.72 ms`）** | 5.82 | **`+5.6%`（`-2.34 ms`）/ `+5.3%`（`-2.05 ms`）** |
| **`code`** | 1 | **`463.5`（`9.89 ms`）** | **`395.7`（`10.10 ms`）** | 4.00 | `T=0` 与 `T=1,p=1`（`9.92 ms`）均 **< 10 ms** |
| **`code`** | 8 | **`1,693.1`（`21.74 ms`）** | **`1,405.8`（`22.88 ms`）** | 4.02 | **`+2.9%` / `+2.0%`（`-0.86 ms`）** |
| **`code`** | **32** | **`2,989.9`（`45.88 ms`）** | **`2,512.3`（`53.03 ms`）** | 4.19 | **`+1.5%`（`-2.23 ms`）/ `+4.4%`（`-2.45 ms`）** |
| **`prose`** | 1 | **`274.1`（`9.30 ms`）** | **`275.7`（`9.54 ms`）** | 2.63 | **`+4.6%`（`-0.34 ms`）/ `+4.5%`** |
| **`prose`** | 8 | **`1,004.7`（`21.20 ms`）** | **`924.3`（`19.85 ms`）** | 2.29 | **`+1.6%`（`-0.98 ms`）@ `p=0.95`** |
| **`prose`** | **32** | **`1,935.9`（`39.77 ms`）** | **`1,839.8`（`39.68 ms`）** | 2.29 | **`+1.9%`（`-1.30 ms`）**；`T=1,p=1`: `1,833.7（37.57 ms）` |

*（开启 `HostKV=1` 下，`v0.6.0` 将 `C=1` 在 `counting`（`9.68–9.79 ms`）、`prose`（`9.30–9.73 ms`）及 `code`（`T=0` `9.89 ms` / `T=1,p=1` `9.92 ms`）全线压入 **10.0 ms/步**以内，`code p=0.95` 亦逼近 `10.10 ms`；`C=32` `counting` 冲上 **4,433.1 / 4,334.0 tok/s**，`code` 达 **2,989.9 / 2,512.3 tok/s**。）*

### 3. 120K 满槽纯并发解码与热 TTFT（`32 × 119K = 3.82M` 独立前缀，`99.5–99.6%` 命中，`0` 抢占）

| 负载 | 并发 `C` | 采样参数 | **聚合吞吐（tok/s）** | 单路速度（tok/s） | 步耗时 Mean / Med（ms） | **热 TTFT（s）** | `est_acc` |
|---|---:|---|---:|---:|---:|---:|---:|
| **`counting`** | 1 | `T=1.0, p=0.95` | **524.0**（`+2.2%`） | 524.0 | `11.22 / 11.17` | **0.56**（`-14.4%`） | 5.88 |
| **`code`** | 1 | `T=1.0, p=0.95` | **273.5** | 273.5 | `10.94 / 10.91` | **0.56**（`-13.8%`） | 2.99 |
| **`prose`** | 1 | `T=1.0, p=0.95` | **223.4** | 223.4 | `10.76 / 10.83` | **0.60**（`-7.7%`） | 2.40 |
| **`counting`** | 8 | `T=1.0, p=0.95` | **2,156.9**（`+2.9%`） | 269.6 | `21.57 / 21.45` | **1.54**（`-25.0%`） | 5.88 |
| **`code`** | 8 | `T=1.0, p=0.95` | **1,067.1**（`+1.6%`） | 133.4 | `24.57 / 24.10` | **1.59**（`-20.9%`） | 3.27 |
| **`prose`** | 8 | `T=1.0, p=0.95` | **809.6**（`+0.6%`） | 101.2 | `23.83 / 23.51` | **1.48**（`-20.9%`） | 2.41 |
| **`counting`** | **32** | `T=0.0, p=1.00` | **3,576.6**（`+2.7%`） | 111.8 | `51.96 / 51.88` | `7.13*` | 5.88 |
| **`counting`** | **32** | **`T=1.0, p=0.95`** | **3,541.4**（`+2.0%`） | **110.7** | **`52.43 / 52.32`** | **4.50**（`-25.0%`） | 5.88 |
| **`code`** | **32** | `T=0.0, p=1.00` | **2,056.2** | 64.3 | `48.92 / 40.78` | **4.20**（`-33.8%`） | 3.16 |
| **`code`** | **32** | **`T=1.0, p=0.95`** | **1,914.1** | **59.8** | **`51.40 / 42.12`** | **4.34**（`-25.6%`） | 3.07 |
| **`prose`** | **32** | `T=0.0, p=1.00` | **1,594.4** | 49.8 | `52.24 / 60.27` | **4.59**（`-25.6%`） | 2.59 |
| **`prose`** | **32** | **`T=1.0, p=0.95`** | **1,606.4**（`+1.0%`） | **50.2** | **`44.91 / 41.59`** | **4.65**（`-20.9%`） | 2.26 |

*\*首轮 `C=32` 含 1–3 条 LMCache 驱逐前缀回捞；随后全部 5 轮稳态 `C=32` 热 TTFT 稳定在 **`4.20–4.65 s`**（较 `v0.5.0` 的 `5.83–6.34 s` 缩短 **`-20.9% ~ -33.8%`**）。*

### 4. 质量、精度与稳定性门禁
- **全核零溢出**：全部 **55/55** 个编译自研/定制 SM80 CUDA 核（**51 个启用**：Track A 6 + B-v2/Track #7 13 + Track C 6 [`flat/int8/int6`] + H2_INT6 2 + Track #3 `ag_h1` 3 + Track E prob 6 + Track E `top_p` 5 + HostKV 10；另含 **4 个环境变量关闭**：C `fp4` 2 + Track #5a `flat_int6` 2）均经 `ptxas -v` 验证 **`0 bytes stack frame / 0 bytes spill`**。
- **自动化验证套件**：`verify_host_kv_overlay.py` **`59/59`**、`verify_hostkv_sm80.py` **`13/13` CPU + `33/33` 4 卡**、`verify_v060_ttft_indexer.py` **`146/146` CPU + `6/6` GPU（`max_abs=0.0`）**、`verify_hier_v9_ext.py` **CPU + 4 卡（`ag_h1 1.81–1.92×`, `bd == 0`）**、`verify_h2_int6.py` **CPU + 4 卡（`bd == 0`, `cos = 0.999757`）**、`bench_bf16tc_occ.py` **`73/73` CPU + GPU（`6/6` 混合 MoE 全胜, `cos >= 0.999994`）**、`sweep_dense_ksplit.py` + `patch_dense_tp4_ksplit.py` **`16/16 + 28/28` CPU + GPU-0 `M=1..64`**、`patch_tp4_hybrid_moe.py` **`58/58`**、`verify_track_e_topp.py` **`32/32`**、`verify_track_e_prob_sample.py` **`119/119` CPU + `165/165` 4 卡**、`test_yoco_skip_tail.py` **`6/6`**、`stress_32way_longctx.py` **`4/4`** 全绿。
- **线上生产门禁（`benchmarks/verify_1214_gates.py`）**：**`8/8` 全过**（`T=1.0` 思考+数学、并行 3-Tool Calling 与多轮合成、严格 JSON、原生视觉 `carrots.jpeg` + ViT 卸载、147K 冷预填 Needle **`13,804–14,182 tok/s`**、147K 热复用 **`0.64–0.66 s / 99.6%`**、Seeded `T=1.0` 确定性一致）。
- **硬件健康**：启动后空闲显存 **`1,119–1,171 MiB/GPU`**（短上下文解码后 `473–523 MiB/GPU`，`333K + 32×120K` 重压后未映射 NVML 剩余 `33–83 MiB/GPU`，`0` OOM），**`0` 条 LMCache `Session not found` 告警**，**`0` Xid / `0` 抢占**，**`48/48` NVLink 保持 Active（`replay=0, recovery=0` 增量）**。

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

# 4. 一键启动 LMCache（64 GiB L1 + 120 GiB L2 LRU）+ vLLM TP4 v0.6.0 全栈
bash ops/start-tp4.sh

# 5. 等待约 10 分钟完成权重加载与 CUDA Graph 捕获后运行 8/8 线上质量门禁
VLLM_BASE_URL=http://127.0.0.1:8000 VLLM_API_KEY=<your-key> \
  python3 benchmarks/verify_1214_gates.py

# 可选：本地零 GPU 运行全部 CPU 自检
python3 verification/verify_host_kv_overlay.py --cpu-selftest
python3 verification/verify_hostkv_sm80.py --cpu-selftest
python3 verification/verify_h2_int6.py --cpu-selftest
python3 verification/verify_hier_v9_ext.py --cpu-selftest
python3 verification/verify_v060_ttft_indexer.py --cpu-selftest
python3 verification/bench_bf16tc_occ.py --cpu-selftest
python3 verification/sweep_dense_ksplit.py --cpu-selftest
python3 verification/verify_track_e_topp.py --cpu-selftest
python3 verification/verify_track_e_prob_sample.py --cpu-selftest
python3 benchmarks/stress_32way_longctx.py --selftest
```

---

## 仓库目录结构

```text
dsv41-tp4-nvlink-170hx/
├── README.md                              # 英文主说明与 v0.6.0 基准表
├── README.zh-CN.md                        # 简体中文说明与全量基准
├── CHANGELOG.md                           # 版本记录（v0.1.0 – v0.6.0）
├── LICENSE                                # Apache License 2.0
├── NOTICE                                 # 上游归属声明（canoziia、pora1245/hdlab、vLLM、LMCache）
├── assets/dsv41/                          # Hero 横幅、拓扑图与中英文基准 SVG
├── kernels/
│   ├── build.sh                           # 一键 4 库 SM80 源码构建 + 严格 0-spill ptxas 门禁
│   ├── hostkv_sm80_kernels.cu             # Dual-NV12 HostKV gather/dedup/零miss早退/gather_dev/岛内屏障（10 个 0-spill 核）
│   ├── tp_local_topp_sm80.cu              # 认证 TP 本地异步 top_p/top_k（5 个 0-spill 核）
│   ├── mxfp4_bf16tc_sm80.cu               # 混合占用率 BF16-TC MoE + sm80_align_hybrid_tp4（13 个 0-spill 核）
│   └── hdlab_sm80/                        # 最小化 Apache-2.0 SM80 子集（pora1245/hdlab-vllm-sm80 + _ext ABI）
├── overlays/
│   ├── SHA256SUMS                         # 全部 24 个只读 Python overlay 校验和
│   ├── dsv4_mxfp4_decode.py               # Track #7 混合 TP=4 MoE（dec2 冷专家 + BF16-TC BM=32 热专家）
│   ├── dsv41_dense_mxfp8.py               # Track #2 170HX 实测 TP=4 KSPLIT_NOBAR 与 ksplit_nobarrier_split 调度表
│   ├── host_kv_offload.py                 # NUMA 双镜像 + NV12 拆分 + 零同步 gather_dev + 岛内发布屏障 + P0/P1 加固
│   ├── host_shm_all_reduce.py             # HierNv12 v8.1 + v9（int8/int6/fp4）+ H2_INT6 + Track #3 ag_h1 + RS/AG-INT8
│   ├── ampere_indexer.py / mqa_logits.py  # 变长分组 paged_mqa_logits + C=1 TP=4 行分片 + 多请求紧凑 Reader + ag_h1
│   ├── lmcache_mp_connector.py / lmcache_mq.py # LMCache 本地覆盖 lookup & end_session 短路 + L2 封顶
│   ├── model.py                           # engram 前提前释放已死 mhc_post_tilelang 张量（峰值省 200 MiB/GPU）+ 共享 INT8 头
│   ├── model_runner.py / model_state.py   # 认证 TP 本地异步 top_p/top_k + prob_sample + 动态 YOCO skip-tail
│   ├── engram.py / dsv41_measured_policy.py / dflash_speculator.py / row_shard.py / cudagraph_utils.py
│   └── cuda_communicator.py / ampere_mhc.py / mhc.py / marlin_moe.py / marlin_utils_fp8.py / attention.py / dspark.py / dspark_fp8_head.py
├── ops/
│   ├── env.example                        # 脱敏的 v0.6.0 生产环境变量模板
│   ├── start-tp4.sh                       # 一键启动脚本（24 overlays + 4 编译库 + 120 GiB L2 上限）
│   └── cap-refresh.sh                     # 270W 功限持久化脚本
├── verification/                          # HostKV、top_p、YOCO、H2_INT6/ag_h1、混合 MoE、Dense 扫描、Indexer 及 Track A/C/D/E 校验套件
├── benchmarks/
│   ├── verify_1214_gates.py               # 8/8 线上质量门禁（147K Needle、视觉、并发 Tool、确定性）
│   ├── bench_longctx_decode.py            # 32×120K 独立前缀纯并发解码 + 热 TTFT 基准
│   ├── stress_32way_longctx.py            # 32 路长上下文零排队/Passkey/零抢占压测工具
│   ├── bench_track_e_steady.py            # 27 点 (t0, t1] 短上下文稳态 A/B 基准
│   └── results/                           # summary.json 及提交的 v0.3.0 / v0.4.0 / v0.5.0 / v0.6.0 原始 JSON/JSONL
└── docs/
    ├── OPTIMIZATION.md                    # 英文全量工程账本、双屋顶模型与负向实验
    └── OPTIMIZATION.zh-CN.md              # 显存账本、物理天花板归因、负向实验与硬件排坑详解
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
