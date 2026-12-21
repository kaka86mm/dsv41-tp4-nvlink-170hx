<p align="center">
  <img src="assets/dsv41/hero-banner.svg" alt="dsv41-tp4-nvlink-170hx v0.7.1 — DeepSeek-V4.1-Flash-1214 双 NV12 TP=4 on 4x CMP 170HX 80GB" width="100%"/>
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
  面向四张 <b>NVIDIA CMP 170HX 80GB</b>（<b>270 W</b> 功限）的生产级 <b>Dual-NV12 TP=4</b> 部署栈、<b>64/64 全零溢出 SM80 算子栈（50 个启用 + 14 个环境变量关闭；另含 10 个独立验证核 = 74/74）</b>与 24 个只读 Overlay 套件，运行官方未魔改 <b>DeepSeek-V4.1-Flash-1214</b>（<code>MXFP4/FP8 · 1M 上下文 · DSpark k=5 · 原生视觉</code>）。<br/>
  基于 <a href="https://github.com/canoziia/vllm-sm80">canoziia/vllm-sm80</a> 零镜像重建 —— 解锁全部 40 层骨干延迟融合混合 TP=4 MoE，<b>15/15 项 <code>C=32</code> 全线刷新历史新高</b>：短上下文 <code>C=32</code> 达 <b>4,658 / 3,087 / 2,215 tok/s</b>（<code>T=0</code>）及 <b>4,607 / 2,638 / 2,033 tok/s</b>（<code>T=1.0, p=0.95</code>，<b>步耗时首破 40 ms</b>：`39.19 ms` counting / `36.80 ms` prose）；满 <b>32 × 120K</b>（<code>3.81M</code> 独立前缀、<code>99.7–99.8%</code> 命中）并发解码飙至 <b>3,747 / 2,179 / 1,729 tok/s</b>（<b>120K `C=32` 破 50 ms</b>：`49.54 ms` @ `p=0.95`，120K `C=1` 低至 `10.47 ms`）；冷预填冷机峰值 <b>14,980 / 14,540 / 13,802 / 12,432 tok/s</b>（<code>32K–256K</code>）；Dual-NV12 HostKV 提供 <b>3.46M–7.64M 活跃 KV</b>，重压后余 <b>465–537 MiB/GPU</b>，全程 <code>0</code> 抢占、<code>0</code> OOM、<code>0</code> Xid。
</p>

---

## `v0.7.1` 核心升级（40 层骨干延迟融合混合 TP=4 MoE 全面解锁 + 深度审查全量加固）

在双审计员对 `v0.7.0` 完成全量深度审查后，`v0.7.1` 彻底修复了全部 **5 项 P0、7 项 P1 及 P2** 隐患 —— **同时**在部署排查中定位并修复了潜伏自 `v0.6.0–v0.7.0` 的骨干层门控缺陷，在线上短/长上下文 `C=32` 全线释放 **`+4.1% ~ +13.4%`（`-1.4 ~ -6.3 ms/步`）** 的历史级加速：

- **40 层骨干延迟融合（`mul_topk_weights_in_gemm2=False`）混合 TP=4 MoE 全面解锁（[`overlays/dsv4_mxfp4_decode.py`](overlays/dsv4_mxfp4_decode.py), [`verification/patch_tp4_hybrid_moe.py`](verification/patch_tp4_hybrid_moe.py)）**：
  - `DeferringMarlinExperts.apply()` 在 `M <= 192` 的全部 **40 层骨干 `E=384` MoE** 中以 `mul_topk_weights_in_gemm2=False` 调用 `fused_marlin_moe`，以便 `AllReduceMHC.finalize`（`HierNv12 v9`）融合路由加权 + `moe_sum` + `shared_add` + `INT6` 打包。此前 `OPT_TP4_HYBRID_MOE` 要求 `mul_topk_weights_in_gemm2=True`，导致 `v0.6.0–v0.7.0` 的混合 MoE 从未在 40 层延迟骨干上触发。
  - `ops2.gemm` W2（`empty(0)` 权重）与 `opt_mxfp4_bf16tc_w2`（`mul_topk_weights=0, nullptr`）均原生支持未加权 route-major 输出。`v0.7.1` 放开 `mul_topk_weights_in_gemm2=False`，打通 `M=80..192` 全段 40 层 `will_use_hybrid()` 跳过冗余对齐，并补齐 `_h_fallback_align` fail-closed 守卫（确保拒绝混合时必回退原生 `dec2`，绝不跌入慢速 Marlin）。
  - **线上实测（`15/15` 项 `C=32` 全创历史新高）**：
    - 短上下文 `C=32`：`counting` **`4,657.6`**（`T=0`, **`+8.76%`**）/ **`4,606.5（39.19 ms）`**（`p=0.95`, **`+7.99% / -4.34 ms`，首破 40 ms！**）；`code` **`3,086.5（42.62 ms, -6.33 ms）`**（`T=0`）/ **`2,637.7（47.16 ms, +4.15% / -6.13 ms）`**（`p=0.95`）；`prose` **`2,215.1（35.35 ms / med 32.46 ms, +13.36%）`**（`T=0`）/ **`2,033.3（36.80 ms, +12.36% / -3.23 ms）`**（`p=0.95`）。
    - 120K `C=32`：`counting` **`3,746.3 / 3,747.4（50.14 / 49.54 ms）`**（**`+5.93% / +6.83%`**，120K 破 50 ms！）；`code` **`2,179.1 / 2,042.8`**（**`+6.87% / +4.68%`**）；`prose` **`1,728.5 / 1,713.5（med 39.93 ms）`**（**`+4.12% / +6.30%`**）。
- **深度审查 P0 / P1 / P2 安全与正确性全量加固**：
  - **CUDA 悬垂指针（UAF）与默认开关对齐（[`overlays/mqa_logits.py`](overlays/mqa_logits.py), [`overlays/ampere_indexer.py`](overlays/ampere_indexer.py), [`verification/patch_indexer_v070.py`](verification/patch_indexer_v070.py)）**：3 个 `mqa_logits` 封装统一将 `row_starts_c`/`row_ends_c`/`lens_c` 绑定到局部变量消除 `.contiguous().data_ptr()` 临时对象 UAF；将 `VLLM_DSV41_INDEXER_FUSED_BLKMAX` 代码默认改为 `"0"` 并幂等清理孤立的 `V060 END` 标记；修复 `block_max_out` CuTe 对齐 `16 → 4` 及 `block_size > 0` 守卫。GPU-0 扩展验证覆盖混合请求 `group=6`（`same_req=0` + `req=-1`, `max_abs=0.0`）与极端 UE8M0 `[0,1,127,128,253,254]` 全位级精确（`152/152` CPU 通过；120K 解码 `1.25×`、256K 解码 `1.29×`、256K 预填 `1.08×`）。
  - **MoE 内核与 Patcher 加固（[`kernels/mxfp4_bf16tc_sm80.cu`](kernels/mxfp4_bf16tc_sm80.cu), [`overlays/marlin_moe.py`](overlays/marlin_moe.py), [`verification/patch_track_b_v2.py`](verification/patch_track_b_v2.py), [`verification/bench_bf16tc_occ.py`](verification/bench_bf16tc_occ.py)）**：`REDUCE_MODE=1/2` 新增 `cudaMemsetAsync` 前置 `uintptr_t` 字节区间重叠检测（GPU-0 实测 `rc1=-1`, `Mid` 未损, `rc2=-1`）+ Python `_ob_overlaps`；修复 `MID_MIN_M <= 0` 环境变量解析、`_custom_ops.moe_sum` 3 参路径、CUDA Graph 捕获期禁毒化与 `with torch.cuda.device(dev):`；清理 `sm80_align_hybrid_tp4_kernel` 4 KiB 冗余 smem（`8208 → 4112 B`）；真冷 L2 `--mid-m-bench`（含原生对齐耗时）确认 `M=80..112` 稳定 **`1.05×–1.09×`**（`243/243` bench + `157/157` patcher CPU 全绿）。
  - **Track 1 合并写加固复测（`VLLM_HIER_V9_INT6_FD=0`, [`verification/patch_hier_v9_fd.py`](verification/patch_hier_v9_fd.py), [`verification/verify_hier_v9_fd.py`](verification/verify_hier_v9_fd.py)）**：用 `__shared__ uint4 s_tx_pk[10][13]` 暂存 208B 超块合并为 13-lane `st_cg_16` + `spin_eq` 退避（`0 B spill`），4 卡 `M=192` 延迟骤降 **1.90×**（`221.32 → 116.78 µs`），但仅在 `M=160/192` 领先半双工 `1.004× / 1.013×`（`-1.51 µs`）且 `M=48..128` 仍为 `0.944×–0.976×`，故线上继续如实关闭。
  - **验证套件开箱即跑 + 异步冷 L2 扫描**：`verify_hier_v9_ext.py` 与 `verify_v060_ttft_indexer.py`（`116/116`）现可直接针对 `overlays/` 全绿运行；`verify_dense_wide_m192.py`（`4,981` 项 CPU 检查）修正异步 L2 冲刷顺序并增加 `--min-speedup 1.03` 表导出门禁。

### 完整继承 `v0.7.0` + `v0.6.x` + `v0.5.0` + `v0.4.0` + `v0.3.0` 全零溢出底座

双路 Xeon 服务器搭载 4 张解锁 NVLink 的 CMP 170HX 80GB 会构成**两个 NV12 P2P 孤岛**（NUMA 0：`GPU 0↔1`；NUMA 1：`GPU 2↔3`），跨路 QPI/UPI 不支持 GPU P2P（`can_device_access_peer=0`）。`v0.7.1` 完整继承并叠加强化：

- **`v0.7.0` 算子底座**：位级精确向量化 `BF16x2` Indexer `MqaLogits`（`VLLM_DSV41_MQA_FAST_DECODE=1`, `max_abs = 0.0`, 120K/256K 解码 `1.20–1.29×`、预填 `1.07–1.08×`）+ 中等批量 `M=80..127` 混合 TP=4 MoE（`VLLM_OPT_TP4_HYBRID_MID_MIN_M=80`）；4 项负向赛道（`HierNv12 v9 FD`、`FUSED_BLKMAX`、`S=1` 稠密宽核、`w2_reduce`）均经 0-spill 实测并默认关闭。
- **`v0.6.0 / v0.6.1` 混合 MoE、Dense 实测表、LMCache 短路与 HostKV 加固**：混合 TP=4 MoE（`sm80_align_hybrid_tp4`）、170HX 实测 `KSPLIT_NOBAR` 与 `ksplit_nobarrier_split`（`3.67×–6.10×`）、零显存 `hier_ag_h1_4`（`1.81×–1.92×`）、变长分组 `paged_mqa_logits`（`2.48×`）、LMCache 本地覆盖 `lookup`/`end_session` 短路（热 TTFT `-14% ~ -34%`）、`17.6 µs` `nv12_island_barrier`、`model.py` Engram 前提前释放（峰值省 `200 MiB/GPU`）、显式 `VLLM_DSV41_COST_MS_FUSED=tp4`，以及 `v0.6.1` 热修 `VLLM_DSV41_HOST_KV_NVLINK_DECODE=0`（本卡直读 NUMA 镜像，彻底消除上游 `hisparse_resolve_residency` 跨卡 LRU 非确定性死锁）。
- **`v0.5.0` 预填与零同步底座**：`HierNv12 H2_INT6` 6-bit 紧致预填 AllReduce（跨路 DMA `-23.5%`, `1.16–1.18×` vs `H2_INT8`, `bd == 0`）、HostKV 1-warp 零 miss 早退 + 设备端零同步预填 `sm80_prefill_gather_nv12_split_dev`、混合占用率 `BM=64 w2`（`4 CTAs/SM`, `0 B spill`）及 `VLLM_OPT_DENSE_HDLAB_SEL=0` / `VLLM_DSV41_SPARSE_MLA_HEAD32=0`。
- **`v0.4.0` 与 `v0.3.0` 核心**：Dual-NV12 NUMA 本地双镜像 HostKV 卸载（每岛 `5.28 GiB`, **`3,459,085–7,643,462` 活跃 KV**）、5 核 IEEE-754 认证精确 TP 本地异步 `top_p/top_k` + Track E `T > 0` 概率采样与分块 AG、`HierNv12 v9` 紧致 `INT6` 解码通信、动态 YOCO skip-tail、原地 Engram（`-160 MiB/GPU`）、共享 `INT8-g128` Marlin `lm_head`、分段预填图及零显存 HDLAB `_ext` 句柄复用。

<p align="center">
  <img src="assets/dsv41/architecture.svg" alt="Dual-NV12 TP=4 v0.7.1 架构图" width="100%"/>
</p>

---

## 实测性能（`v0.7.1` — `DeepSeek-V4.1-Flash-1214`）

<p align="center">
  <img src="assets/dsv41/bench-zh.svg" alt="DeepSeek-V4.1-Flash-1214 Dual-NV12 TP=4 v0.7.1 基准对比" width="100%"/>
</p>

> [!NOTE]
> **测试平台与口径**：双路 Intel Xeon E5-2687W v4（48 线程，499 GiB 内存）+ **4× NVIDIA CMP 170HX 80GB**（`122/128/128/124` SM，`79.30 GiB` 可用显存，`4× PCIe Gen3 x16`，Dual-NV12 `48/48 @ 25 GB/s`，**`270 W` 功限**，默认 V/F，`0 µs` 降频）。官方未改权重 **`DeepSeek-V4.1-Flash-1214`**，`1M` 上下文，`DSpark k=5`，`HostKV=1`（`3.46M–7.64M` 活跃 KV，`HOST_KV_NVLINK_DECODE=0` 本卡安全解码），`MQA_FAST_DECODE=1`，40 层延迟融合 `HYBRID_MOE=1`（`MIN_M=128`, `MID_MIN_M=80`），`ar_dtype=int6`，`H2_INT6=1`，`TP4_KSPLIT_NOBAR=1`，`AG_H1=1`，`LMCACHE_SKIP_LOCAL=1`，`COST_MS_FUSED=tp4`，全程 `running=0->0, ext_fin=0` 零干扰实测。以下 `v0.7.1` 数据逐字来自 [`benchmarks/results/tp4-270w-1214-v071-track-e-steady.jsonl`](benchmarks/results/tp4-270w-1214-v071-track-e-steady.jsonl)、[`benchmarks/results/tp4-270w-1214-v071-longctx-120k.jsonl`](benchmarks/results/tp4-270w-1214-v071-longctx-120k.jsonl) 与 [`benchmarks/results/tp4-270w-1214-v071-prefill-exact.json`](benchmarks/results/tp4-270w-1214-v071-prefill-exact.json)。

### 1. 短上下文解码（`v0.7.1`, `NVLINK_DECODE=0`, `max_tokens=256`, `r0=0, r1=0, ext_fin=0`）—— `9/9` 项 `C=32` 全线历史新高

| 负载 | 并发 `C` | **`T=0.0, top_p=1.00`**（tok/s / step） | **`T=1.0, top_p=0.95`**（tok/s / step） | `est_acc`（`T=1.0, p=0.95`） | 关键变化（vs `v0.7.0` `max_tok=500`）* |
|---|---:|---:|---:|---:|---:|
| **`counting`** | 1 | `605.3`（`9.60 ms`） | `589.6`（`9.86 ms`） | 5.82 | 步耗时持平（`+0.01 ms`）；`T=1,p=1`: `596.7（9.74 ms）` |
| **`counting`** | 8 | **`2,624.9`（`17.36 ms`）** | `2,484.6`（`18.33 ms`） | 5.82 | **`+2.96%`（`-0.91 ms`）** @ `T=0`；`T=1,p=1`: `2,543.8（17.93 ms）` |
| **`counting`** | **32** | **`4,657.6`（`40.59 / med 38.22 ms`）** | **`4,606.5`（`39.19 / med 39.26 ms`）** | 5.72 | **`+8.76%`（`T=0`）/ `+7.99%`（`-4.34 ms`，首破 40 ms！）@ `p=0.95`**；`T=1,p=1`: **`4,637.3（+7.13%）`** |
| **`code`** | 1 | `427.6`（`9.98 ms`） | **`418.0`（`10.21 ms`）** | 4.27 | **`+3.75%`** @ `p=0.95`；`T=1,p=1`: `376.1（10.16 ms）` |
| **`code`** | 8 | `1,566.6`（**`20.81 ms`**） | `1,281.3`（`22.96 ms`） | 3.70 | 步耗时全线变快（`T=0` **`-0.43 ms`**、`T=1,p=1` **`-0.58 ms`** `1,268.5 / 23.01 ms`）* |
| **`code`** | **32** | **`3,086.5`（`42.62 ms`）** | **`2,637.7`（`47.16 ms`）** | 3.90 | **`+3.15%`（`-6.33 ms`）** @ `T=0`、**`+4.15%`（`-6.13 ms`）** @ `p=0.95`；`T=1,p=1`: **`2,524.5（-4.08 ms）`** |
| **`prose`** | 1 | `264.1`（`10.31 / med 9.61 ms`） | **`272.6`（`9.77 ms`）** | 2.67 | **`+9.30%`** @ `p=0.95`；`T=1,p=1`: **`255.7（+1.67%, 9.62 ms）`** |
| **`prose`** | 8 | **`1,043.4`（`20.23 ms`）** | **`984.8`（`20.12 ms`）** | 2.49 | **`+3.32%`** @ `T=0`、**`+7.65%`（`-1.37 ms`）** @ `p=0.95`；`T=1,p=1`: **`986.9（+8.83% / -1.75 ms）`** |
| **`prose`** | **32** | **`2,215.1`（`35.35 / med 32.46 ms`）** | **`2,033.3`（`36.80 / med 35.19 ms`）** | 2.34 | **`+13.36%`** @ `T=0`、**`+12.36%`（`-3.23 ms`）** @ `p=0.95`；`T=1,p=1`: **`1,938.8（+7.61% / -2.14 ms）`** |

*\*注：`v0.7.1` 短上下文测了 `max_tokens=256`（`v0.7.0` 为 `max_tokens=500`），因此 `code` `C=1/C=8` 前段低接受率占比略高（`est_acc 3.66–4.11` vs `4.01–4.52`）；实际上 `C=8` 三种采样步耗时均更快（`-0.08 ~ -0.58 ms`），`C=32` 在吞吐和步耗时上达成 **`9/9` 全胜**。*

### 2. 120K 满槽纯并发解码（`32 × 119.2K = 3.81M` 独立前缀，`99.7–99.8%` 命中，`max_tokens=500`，`run0=0.0`，`0` 抢占）—— `6/6` 项 `C=32` 全创历史新高

| 负载 | 并发 `C` | 采样参数 | **聚合吞吐（tok/s）** | 单路速度（tok/s） | 步耗时 Mean / Med（ms） | **热 TTFT（s）** | `est_acc` | **相对 `v0.7.0` / `v0.6.0`** |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`counting`** | 1 | `T=1.0, p=0.95` | 520.3 | 520.3 | `11.29 / 11.00` | `0.85` | 5.88 | `-2.25%` / `-0.71%` |
| **`code`** | 1 | `T=1.0, p=0.95` | 296.5 | 296.5 | **`10.47 / 10.44`** | `0.71` | 3.11 | `-7.52%`（**`-0.21 ms`**）/ **`+8.41%`** |
| **`prose`** | 1 | `T=1.0, p=0.95` | 248.2 | 248.2 | `10.83 / 10.89` | `0.78` | 2.69 | `-6.34%`（`-0.08 ms`）/ **`+11.10%`** |
| **`counting`** | 8 | `T=1.0, p=0.95` | **2,175.0** | **271.9** | **`21.40 / 21.37`** | `1.75` | 5.88 | **`+1.73%`（`-0.37 ms`）** / **`+0.84%`** |
| **`code`** | 8 | `T=1.0, p=0.95` | 1,034.2 | 129.3 | `24.12 / 22.57` | `1.82` | 3.13 | `-3.02%`（**`-0.66 ms`**）/ `-3.08%` |
| **`prose`** | 8 | `T=1.0, p=0.95` | 822.1 | 102.8 | `23.77 / 23.33` | `1.75` | 2.45 | `-2.87%`（`-0.25 ms`）/ **`+1.54%`** |
| **`counting`** | **32** | **`T=0.0, p=1.00`** | **3,746.3** | **117.1** | **`50.14 / 48.93`** | `5.56` | 5.95 | **`+5.93%`（`-2.39 ms`）** / **`+4.74%`** |
| **`counting`** | **32** | **`T=1.0, p=0.95`** | **3,747.4** | **117.1** | **`49.54 / 49.54`** | `5.50` | 5.90 | **`+6.83%`（`-3.42 ms`，破 50 ms！）** / **`+5.82%`** |
| **`code`** | **32** | **`T=0.0, p=1.00`** | **2,179.1** | **68.1** | **`46.11 / 39.13`** | `5.37` | 3.16 | **`+6.87%`（`-5.86 ms`）** / **`+5.98%`** |
| **`code`** | **32** | **`T=1.0, p=0.95`** | **2,042.8** | **63.8** | `50.23 / 57.03` | `5.32` | 3.22 | **`+4.68%`（`-0.64 ms`）** / **`+6.72%`** |
| **`prose`** | **32** | **`T=0.0, p=1.00`** | **1,728.5** | **54.0** | `51.13 / 56.34` | `5.84` | 2.77 | **`+4.12%`** / **`+8.41%`** |
| **`prose`** | **32** | **`T=1.0, p=0.95`** | **1,713.5** | **53.5** | **`43.15 / 39.93`** | `5.50` | 2.33 | **`+6.30%`** / **`+6.67%`** |

### 3. 冷预填（`cached_tokens=0`, `running=0->0`, `HostKV=1`）

预填算子路径（`M >= 193`）与 `v0.7.0` 完全一致（仅 `mqa_logits.py` 补齐 P0-3 `.contiguous()` 局部变量防悬垂指针）。冷机峰值保持 **`14,980.2 / 14,540.0 / 13,802.1 / 12,432.3 tok/s`**（`32K–256K`），下表同时如实列出 `v0.7.1` 解码后热态零干扰实测（`tp4-270w-1214-v071-prefill-exact.json`）：

| 场景 | Prompt Tokens | `v0.5.0` | `v0.6.0`（`hyb1` 热态） | **`v0.7.0` 冷机峰值** | **`v0.7.1` 解码后热态** | **冷机峰值 vs `v0.6.0 hyb1`** |
|---|---:|---:|---:|---:|---:|---:|
| **32K 冷预填**（`c=1`） | 44,424 | 14,925.9 | 14,811.8 | **14,980.2（`2.965 s`）** | `14,092.0`（`3.152 s`） | **+1.14%** |
| **64K 冷预填**（`c=1`） | 86,280 | 14,260.6 | 14,122.5 | **14,540.0（`5.934 s`）** | `13,726.5`（`6.286 s`） | **+2.96%** |
| **128K 冷预填**（`c=1`） | 172,521 | 13,396.3 | 13,496.5 | **13,802.1（`12.499 s`）** | `13,273.1`（`12.998 s`） | **+2.26%** |
| **256K 冷预填**（`c=1`） | 332,539 | 11,858.2 | 12,135.9 | **12,432.3（`26.748 s`）** | `12,131.7`（`27.411 s`） | **+2.44%**（较 `v0.5.0` `+4.84%`） |
| **32 × 120K 并发预热**（`wave=4`） | 3,842,528 | 14,069.2 | 13,928.0 | **14,023.1（`274.0 s`）** | *（同预填算子栈）* | **+0.68%**（`0` 抢占） |

### 4. 质量、精度与稳定性门禁
- **全核零溢出**：全部 **64/64** 个编译自研/定制 SM80 算子栈核（**50 个启用** + **14 个环境变量关闭**：HostKV `hisparse_gather_nv12_split` 1 + C `fp4` 2 + Track #5a `flat_int6` 2 + Track 4A `w2_reduce` 9；HostKV = `10 __global__ / 11 ptxas` 实例）外加 **10** 个独立负向验证核（合并写 Track 1 `v9 FD` 2 + Track 3 `dense wide` 8）= **`74/74` 全部经 `ptxas -v` 验证 `0 bytes stack frame / 0 bytes spill`**。
- **自动化验证套件**：全部 **15 项宿主机独立 CPU 自检**开箱即跑全绿（`verify_indexer_v070.py` **`152/152`**、`bench_bf16tc_occ.py` **`243/243`**、`patch_tp4_hybrid_moe.py` **`157/157`**、`verify_dense_wide_m192.py` **`4,981`**、`verify_hier_v9_fd.py` **`78 static + 10 patcher + 12 tile`**、`verify_hier_v9_ext.py` **`65 static + 10 patcher + 36 ag_h1 + 4 flat_int6`**、`verify_v060_ttft_indexer.py` **`116/116`**、`verify_host_kv_overlay.py` **`59/59`**、`verify_hostkv_sm80.py` **`13/13`**、`verify_h2_int6.py`、`sweep_dense_ksplit.py` **`16/16`**、`patch_dense_tp4_ksplit.py` **`28/28`**、`verify_track_e_topp.py` **`32/32`**、`verify_track_e_prob_sample.py` **`119/119`**、`stress_32way_longctx.py` **`4/4`**）+ `test_yoco_skip_tail.py` **`6/6`** *（需容器内 `vllm` 运行时）* + GPU-0 延迟混合 MoE、重叠守卫、冷 L2 Mid-M、混合请求/极端 UE8M0 Indexer 及 4 卡合并写 FD 全过。
- **线上生产门禁（`benchmarks/verify_1214_gates.py`）**：**`8/8` 全过**（`T=1.0` 思考+数学、并行 3-Tool Calling 与多轮合成、严格 JSON、原生视觉 `carrots.jpeg` + ViT 卸载、147K 冷预填 Needle、147K 热复用 **`1.00 s / 99.6%`**、Seeded `T=1.0` `exact_match=True`）。
- **硬件健康**：启动后空闲显存 **`1,085–1,157 MiB/GPU`**（`Graph capturing`: `1.34–1.36 GiB`，因捕获 40 层延迟混合图增 `+40 MiB`），`333K + 2×(32×120K)` 重压后仍余 **`465–537 MiB/GPU`**（较 `v0.7.0` **多 `+92 MiB/GPU`**），**`0` OOM / `0` `expandable_segments` 告警 / `0` 粘性 NV12 标志 / `0` 条 LMCache `Session not found` 告警 / `0` Xid / `0` 抢占**，**`48/48` NVLink Active**（1.3 小时多轮重启与压测窗口内 link-0 累计 `+2` 次硬件 recovery、0 掉链），`270.00 W` 功限不变。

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

# 4. 一键启动 LMCache（64 GiB L1 + 120 GiB L2 LRU）+ vLLM TP4 v0.7.1 全栈
bash ops/start-tp4.sh

# 5. 等待约 10 分钟完成权重加载与 CUDA Graph 捕获后运行 8/8 线上质量门禁
VLLM_BASE_URL=http://127.0.0.1:8000 VLLM_API_KEY=<your-key> \
  python3 benchmarks/verify_1214_gates.py

# 可选：本地零 GPU 运行全部 15 项宿主机 CPU 自检
python3 verification/verify_indexer_v070.py --cpu-selftest
python3 verification/verify_hier_v9_fd.py --cpu-selftest
python3 verification/verify_dense_wide_m192.py --cpu-selftest
python3 verification/bench_bf16tc_occ.py --cpu-selftest
python3 verification/patch_tp4_hybrid_moe.py --cpu-selftest
python3 verification/verify_host_kv_overlay.py --cpu-selftest
python3 verification/verify_hostkv_sm80.py --cpu-selftest
python3 verification/verify_h2_int6.py --cpu-selftest
python3 verification/verify_hier_v9_ext.py --cpu-selftest
python3 verification/verify_v060_ttft_indexer.py --cpu-selftest
python3 verification/sweep_dense_ksplit.py --cpu-selftest
python3 verification/patch_dense_tp4_ksplit.py --cpu-selftest
python3 verification/verify_track_e_topp.py --cpu-selftest
python3 verification/verify_track_e_prob_sample.py --cpu-selftest
python3 benchmarks/stress_32way_longctx.py --selftest
```

---

## 仓库目录结构

```text
dsv41-tp4-nvlink-170hx/
├── README.md                              # 英文主说明与 v0.7.1 基准表
├── README.zh-CN.md                        # 简体中文说明与全量基准
├── CHANGELOG.md                           # 版本记录（v0.1.0 – v0.7.1）
├── LICENSE                                # Apache License 2.0
├── NOTICE                                 # 上游归属声明（canoziia、pora1245/hdlab、vLLM、LMCache）
├── assets/dsv41/                          # Hero 横幅、拓扑图与中英文基准 SVG（v0.7.1）
├── kernels/
│   ├── build.sh                           # 一键 4 库 SM80 源码构建 + 严格 0-spill ptxas 门禁
│   ├── hostkv_sm80_kernels.cu             # Dual-NV12 HostKV gather/dedup/零miss早退/gather_dev/岛内屏障（10 __global__ / 11 ptxas）
│   ├── tp_local_topp_sm80.cu              # 认证 TP 本地异步 top_p/top_k（5 个 0-spill 核）
│   ├── mxfp4_bf16tc_sm80.cu               # 混合占用率 BF16-TC MoE + sm80_align_hybrid_tp4 + 带重叠守卫 w2 reduce（22 个 0-spill 核）
│   └── hdlab_sm80/                        # 最小化 Apache-2.0 SM80 子集（pora1245/hdlab-vllm-sm80 + _ext ABI）
├── overlays/
│   ├── SHA256SUMS                         # 全部 24 个只读 Python overlay 校验和
│   ├── dsv4_mxfp4_decode.py               # 40 层延迟融合 + Mid-M 混合 TP=4 MoE（M=80..192, skip-align + fail-closed dec2）
│   ├── dsv41_dense_mxfp8.py               # Track #2 170HX 实测 TP=4 KSPLIT_NOBAR 与 ksplit_nobarrier_split 调度表
│   ├── host_kv_offload.py                 # NUMA 双镜像 + NV12 预填拆分 + 本卡安全解码 + 零同步 gather_dev + 岛内屏障
│   ├── host_shm_all_reduce.py             # HierNv12 v8.1 + v9（int8/int6/fp4）+ H2_INT6 + Track #3 ag_h1 + RS/AG-INT8
│   ├── ampere_indexer.py / mqa_logits.py  # 位级精确 BF16x2 解码 + 防 UAF 连续局部变量 + 变长分组 + C=1 行分片 + ag_h1
│   ├── lmcache_mp_connector.py / lmcache_mq.py # LMCache 本地覆盖 lookup & end_session 短路 + L2 封顶
│   ├── model.py                           # engram 前提前释放已死 mhc_post_tilelang 张量（峰值省 200 MiB/GPU）+ 共享 INT8 头
│   ├── model_runner.py / model_state.py   # 认证 TP 本地异步 top_p/top_k + prob_sample + 动态 YOCO skip-tail
│   ├── engram.py / dsv41_measured_policy.py / dflash_speculator.py / row_shard.py / cudagraph_utils.py
│   └── cuda_communicator.py / ampere_mhc.py / mhc.py / marlin_moe.py / marlin_utils_fp8.py / attention.py / dspark.py / dspark_fp8_head.py
├── ops/
│   ├── env.example                        # 脱敏的 v0.7.1 生产环境变量模板
│   ├── start-tp4.sh                       # 一键启动脚本（24 overlays + 4 编译库 + 120 GiB L2 上限）
│   └── cap-refresh.sh                     # 270W 功限持久化脚本
├── verification/                          # v0.7.1 加固 Indexer/HybridMoE/HierFD/DenseWide + HostKV/top_p/YOCO/H2_INT6/Track A-E 校验套件
├── benchmarks/
│   ├── verify_1214_gates.py               # 8/8 线上质量门禁（147K Needle、视觉、并发 Tool、确定性）
│   ├── bench_longctx_decode.py            # 32×120K 独立前缀纯并发解码 + 热 TTFT 基准
│   ├── stress_32way_longctx.py            # 32 路长上下文零排队/Passkey/零抢占压测工具
│   ├── bench_track_e_steady.py            # 27 点 (t0, t1] 短上下文稳态 A/B 基准
│   └── results/                           # summary.json 及提交的 v0.3.0 – v0.7.1 原始 JSON/JSONL
└── docs/
    ├── OPTIMIZATION.md                    # 英文全量工程账本、双屋顶模型与负向实验（v0.1–v0.7.1）
    └── OPTIMIZATION.zh-CN.md              # 显存账本、物理天花板归因、负向实验与硬件排坑详解（v0.1–v0.7.1）
```

---

## 工程取舍与 270 W 物理天花板

完整显存账本、负向实验与排坑记录见 [`docs/OPTIMIZATION.zh-CN.md`](docs/OPTIMIZATION.zh-CN.md)（[English](docs/OPTIMIZATION.md)）：

- **为何 `v0.7.1` 解锁延迟融合骨干混合 MoE（`mul_topk_weights_in_gemm2=False`）直接带来 `C=32` `+4.1% ~ +13.4%` 飞跃**：在 `v0.6.0–v0.7.0` 中，`DeferringMarlinExperts.apply()` 在 `M <= 192` 的全部 40 层骨干 `E=384` MoE 上传入 `mul_topk_weights_in_gemm2=False` 以便 `HierNv12 v9` 融合路由加权与 `moe_sum`，无意间绕过了原混合 MoE 门控。打通未加权 W2 与 `will_use_hybrid()` 跳过冗余对齐后，CUDA Graph 内全 40 层正式启用冷热拆分混合 MoE，一举把短上下文 `C=32` 压破 40 ms（`39.19 ms` @ `p=0.95`）、120K `C=32` 压破 50 ms（`49.54 ms` @ `p=0.95`）。
- **为何必须显式设置 `VLLM_DSV41_COST_MS_FUSED=tp4`（既不能是 `tp4_nv12` 也不能是 `0`）**：设 `0` 会覆盖 `VLLM_DSV41_OPT_PROFILE=auto` 退回单卡 `COST_MS_BASE`（`prose C=32` 回退 `-11.6%`），而更平缓的 `tp4_nv12` 会使 `prose C=32` 过度投机（`-4.5%`）；显式指定 `tp4` 可将 `prose C=32` 锁定在统一 `k=2` 满图（`v0.7.1` 降至 `35.35–36.97 ms`）。
- **270 W 物理天花板**：Broadwell-EP PCIe Gen3 + 4× CMP 170HX 在 `4096` 预填块下已顶满 `270 W` TDP（冷机 32K–64K `14.5–15.0K tok/s`、256K `12.4K tok/s`），`C=32` 解码在 384 专家 MXFP4 HBM2e 带宽 + 80 次跨岛 `INT6` AllReduce 屋顶内推进至短上下文 **`4,658 tok/s`（`p=0.95` `39.19 ms`）**与 120K **`3,747 tok/s`（`49.54 ms`）**。

---

## 致谢

本项目直接构建于 [`canoziia/vllm-sm80`](https://github.com/canoziia/vllm-sm80)、[`pora1245/hdlab-vllm-sm80`](https://github.com/pora1245/hdlab-vllm-sm80)（Apache-2.0 SM80 算子库）、[`vLLM`](https://github.com/vllm-project/vllm)、[`LMCache`](https://github.com/LMCache/LMCache) 以及姊妹仓库 [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx) 之上。
