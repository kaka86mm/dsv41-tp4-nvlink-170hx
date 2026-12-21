<p align="center">
  <img src="assets/dsv41/hero-banner.svg" alt="dsv41-tp4-nvlink-170hx v0.8.0 — DeepSeek-V4.1-Flash-1214 双 NV12 TP=4 on 4x CMP 170HX 80GB" width="100%"/>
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
  面向四张 <b>NVIDIA CMP 170HX 80GB</b>（<b>270 W</b> 功限）的生产级 <b>Dual-NV12 TP=4</b> 部署栈、<b>68/68 全零溢出 SM80 算子栈（50 个启用 + 18 个环境变量关闭；另含 10 个独立验证核 = 78/78）</b>与 24 个只读 Overlay 套件，运行官方未魔改 <b>DeepSeek-V4.1-Flash-1214</b>（<code>MXFP4/FP8 · 1M 上下文 · DSpark k=5 · 原生视觉</code>）。<br/>
  基于 <a href="https://github.com/canoziia/vllm-sm80">canoziia/vllm-sm80</a> 零镜像重建 —— <b>短上下文 <code>C=32</code> 历史性突破 5,000 tok/s</b>（counting <b>5,092.5 / 5,039.4 / 4,941.1 tok/s</b>，步耗时 <code>36.60–37.38 ms</code>；code <b>3,387.9 / 2,905.8 / 2,802.2 tok/s</b>；prose 低至 <b>34.17 ms</b>）；<b>冷预填突破 15,000 tok/s</b>（<code>32K–256K</code> 实测 <b>15,090 / 14,444 / 13,866 / 12,354 tok/s</b>）；满 <b>32 × 120K</b>（<code>3.84M</code> 独立前缀、<code>99.74–99.93%</code> 命中）并发解码<b>首破 47 ms</b>，counting 达 <b>3,960.5 / 3,923.5 tok/s</b>（峰值 <b>4,020.4 tok/s</b>）、code <b>2,245.7 / 2,089.5 tok/s</b>（中位步耗时 <code>39.24 ms</code>）、prose <b>1,749.5 / 1,683.6 tok/s</b>（<code>42.12 ms</code>）；Dual-NV12 HostKV 提供 <b>3.46M–7.64M 活跃 KV</b>，启动空闲显存 <code>1,057–1,129 MiB/GPU</code>，全程 <code>0</code> 抢占、<code>0</code> OOM、<code>0</code> Xid。
</p>

---

## `v0.8.0` 核心升级（破 5K 解码、破 15K 冷预填、无损 5× Engram、`defer_coeff` 重叠与 0-Spill 合并 `INT6`）

`v0.8.0` 落地了源自 `v0.7.1` 后全栈源码与算子预算深度审计的 **4 项正交、位级精确 / 0-Spill 架构升级**，短上下文 `C=32` 一举突破 **`5,000 tok/s`（`counting`/`code` 较 `v0.7.1`\* `+6.2% ~ +15.1%`，全 9 项 `C=32` 较同口径 `v0.7.0` `+9.3% ~ +17.7%`）**，冷预填突破 **`15,000 tok/s`（较 `v0.7.1` 热态 `+1.8% ~ +7.1%`，较 `v0.7.0` 冷机 `+0.74% / -0.66% / +0.46% / -0.63%`）**，120K `C=32` 压破 **`47 ms/步`（`3,960.5 tok/s`）**：

- **Track 1 — `defer_coeff` 反重叠缺陷修复（`VLLM_OPT_DEFER_COEFF_FIX=1`, [`overlays/dsv4_mxfp4_decode.py`](overlays/dsv4_mxfp4_decode.py), [`verification/patch_tp4_hybrid_moe.py`](verification/patch_tp4_hybrid_moe.py)）**：
  - 此前 `fire_pending_mhc_coeff()` 仅在 `fused_gate_topk_align()`（`M <= 48`）内触发，导致全部 40 层骨干（`M = 49..192`）与 3 层 DSpark（`M = 9..192`）的 `CoefficientsMmaBf16`（`mhc_stream`）完全在 MoE 后串行。
  - 在 `try_run()` 顶部幂等触发 `fire_pending_mhc_coeff(hidden_states.device)`（CUDA Graph 安全）后，GPU-0 实测恢复 **`1.97×` 并发重叠**（`7.207 vs 14.163 ms`, `order_fired_before_moe=True`, `coeff_runs=1`）。
- **Track 2 — Dual-NV12 Engram 无损 5× 降带宽 + 2D `embed` AG（`VLLM_DSV41_ENGRAM_HIER_SHARDED=1`, `MIN_M=48`, `V_BCAST_MODE=hier_bf16`, `V_EXACT_BF16=1`, [`overlays/model.py`](overlays/model.py), [`overlays/engram.py`](overlays/engram.py), [`verification/patch_v080_engram_nv12.py`](verification/patch_v080_engram_nv12.py), [`verification/verify_v080_engram_nv12.py`](verification/verify_v080_engram_nv12.py)）**：
  - 在不依赖全互联 Lamport P2P 的前提下为 Dual-NV12 TP=4 解锁上游无损 `_post_wkv_sharded`：将 3D `[M, 6, 256]` `embed` 展平为 2D `[M, 1536]` 走 `HierNv12` AG（**`1.26×–1.37×`**, `M=4096: 3,617.3 → 2,638.6 µs`），仅对 `[M, 8]` FP32 `stats` 做精确 FP32 AR，仅对占 `wkv` `1/5` 的 `V`（`[M, 5120]` BF16）走精确 BF16 `HierNv12`（`use_int8=False`, **`max_abs = 0.0`, `bd = 0`**, CUDA Graph `10×` 重放 `max_abs = 0.0`）。
  - 将 `wkv` 通信字节数直降 **5×**（预填 `400 → 80 MiB/块`，`C=32` 解码 `18.75 → 3.75 MiB/步`），4 卡实测 `wkv` 提速 **`3.21×–5.06×`**（`M=48: 224.7 → 70.1 µs`, `M=96: 405.9 → 110.2 µs`, `M=192: 746.2 → 181.3 µs` [2 层省 `-1.13 ms/步`]，**`M=4096: 14,419.3 → 2,851.9 µs` [2 层省 `-23.13 ms/块`]**），全段击败 `nccl_bcast`（`1.54×–3.32×`），并彻底消除 **`200 MiB/GPU`** 全量 `wkv` AG 缓冲（叠加 `160 MiB/GPU` 原地 `_post_wkv_sharded`）。
- **Track 3 — 0-Spill 合并 `13×uint4` `HierNv12 v9` INT6 通信（`VLLM_HIER_V9_INT6_COALESCED=1`, `T2=0`, [`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py), [`verification/patch_v080_hier_v9_coalesced.py`](verification/patch_v080_hier_v9_coalesced.py), [`verification/verify_v080_hier_v9_coalesced.py`](verification/verify_v080_hier_v9_coalesced.py)）**：
  - 将每步 `80×` 生产解码通信中的碎片 `st_cg_4`/`st_cg_8` PCIe TX 与 `uint2`+`__half` RX 重构为 SMEM 暂存 `s_q6_pk[20][13]` 13-lane 合并 `st_cg_16` TX 与 L1 缓存 `uint4` RX（`hier_v9_h1_int6_coal_post_collapse<0/1>` [2 启用] + `t2` [2 环境变量关闭]；**4/4 新增入口核均经 `ptxas -v` 验证 `0 B stack / 0 B spill`**，`96` regs）。
  - 4 卡验证与旧核逐位一致（`max_diff = 0.0`, `bd = 0`, `M=7..192` + `|v|=1e8` 有限值 + `40×` 错位 + `40×` CUDA Graph 重放）。三方 A/B 实测 **`int6_coal` 在全部 `M=16..192` 均击败旧核**（`1.015×–1.065×`, `M=160: 102.74 → 96.49 µs`, `M=192: 117.20 → 111.71 µs`），而 `int6_t2` 略慢于 `coal`（`101.71 / 116.73 µs`）→ 启用 `COALESCED=1`，保持 `T2=0`。
- **Track 4 — 冷 L2 混合 MoE `THRESH=6` + `COLD_W13_CFG=c11`、预填 `M0=2560` + `SPLIT_MOE=0` 与 `+3` 混合宽度桶（[`verification/patch_v080_prefill_m0.py`](verification/patch_v080_prefill_m0.py), [`verification/verify_v080_overlap_moe.py`](verification/verify_v080_overlap_moe.py)）**：
  - GPU-0 冷 L2 扫描（`BM=32, mul_tw=False`）锁定全局最优点 **`THRESH=5..6` + `COLD_W13_CFG=c11`**（`E=384, M=192: 0.863 ms` @ `th=6 c11` vs `v0.7.1 th=16 c13` `0.959 ms`，**`-96 µs/层`**；`E=128` `c11` `6/6` 全胜）。
  - 线上候选 A vs B A/B 确认 **`VLLM_DSV41_PREFILL_AR_SPLIT_MOE=0` + `VLLM_DSV41_PREFILL_AR_M0=2560`** + 3 个新增混合桶（`112, 144, 176`，仅增 `+40 MiB` 图池，启动空闲仍余 `1,057–1,129 MiB/GPU`），在全部 4 档冷预填及短/长解码胜出，将 `120K code C=32 p=0.95` 中位步耗时压降 **`57.03 → 39.24 ms`（`-17.79 ms`）**。

### 完整继承 `v0.7.x` + `v0.6.x` + `v0.5.0` + `v0.4.0` + `v0.3.0` 全零溢出底座

双路 Xeon 服务器搭载 4 张解锁 NVLink 的 CMP 170HX 80GB 会构成**两个 NV12 P2P 孤岛**（NUMA 0：`GPU 0↔1`；NUMA 1：`GPU 2↔3`），跨路 QPI/UPI 不支持 GPU P2P（`can_device_access_peer=0`）。`v0.8.0` 完整继承并叠加强化：

- **`v0.7.0 / v0.7.1` 40 层延迟混合 MoE 与 `BF16x2` Indexer**：40 层延迟融合（`mul_topk_weights_in_gemm2=False`）+ Mid-M（`M=80..127`）混合 TP=4 MoE 与 `will_use_hybrid()` 跳过冗余对齐 / `_h_fallback_align` fail-closed；位级精确向量化 `BF16x2` Indexer `MqaLogits`（`VLLM_DSV41_MQA_FAST_DECODE=1`, `max_abs = 0.0`, 120K/256K 解码 `1.20–1.29×`、预填 `1.07–1.08×`）；全套深度审查 P0/P1/P2 安全加固。
- **`v0.6.0 / v0.6.1` Dense 实测表、LMCache 短路与安全 HostKV**：170HX 实测 `KSPLIT_NOBAR` 与 `ksplit_nobarrier_split`（`3.67×–6.10×`）、零显存 `hier_ag_h1_4`（`1.81×–1.92×`）、变长分组 `paged_mqa_logits`（`2.48×`）、LMCache 本地覆盖 `lookup`/`end_session` 短路（热 TTFT `-14% ~ -34%`）、`17.6 µs` `nv12_island_barrier`、`model.py` Engram 前提前释放（峰值省 `200 MiB/GPU`）、显式 `VLLM_DSV41_COST_MS_FUSED=tp4` 以及 `VLLM_DSV41_HOST_KV_NVLINK_DECODE=0` 本卡 NUMA 安全解码。
- **`v0.5.0 / v0.4.0 / v0.3.0` 核心**：`HierNv12 H2_INT6` 6-bit 紧致预填 AR（`1.16–1.18×` vs `H2_INT8`, `bd == 0`）、Dual-NV12 NUMA 本地双镜像 HostKV（每岛 `5.28 GiB`, **`3,459,085–7,643,462` 活跃 KV** + 零 miss 早退 + 零同步 `gather_dev`）、混合占用 `BM=64` BF16-TC MoE（`w2` 达 `4 CTAs/SM`）、5 核 IEEE-754 认证精确 TP 本地异步 `top_p/top_k` + Track E `T > 0` 概率采样与分块 AG、动态 YOCO skip-tail、共享 `INT8-g128` Marlin `lm_head`、分段预填图及零显存 HDLAB `_ext` 句柄复用。

<p align="center">
  <img src="assets/dsv41/architecture.svg" alt="Dual-NV12 TP=4 v0.8.0 架构图" width="100%"/>
</p>

---

## 实测性能（`v0.8.0` — `DeepSeek-V4.1-Flash-1214`）

<p align="center">
  <img src="assets/dsv41/bench-zh.svg" alt="DeepSeek-V4.1-Flash-1214 Dual-NV12 TP=4 v0.8.0 基准对比" width="100%"/>
</p>

> [!NOTE]
> **测试平台与口径**：双路 Intel Xeon E5-2687W v4（48 线程，499 GiB 内存）+ **4× NVIDIA CMP 170HX 80GB**（`122/128/128/124` SM，`79.30 GiB` 可用显存，`4× PCIe Gen3 x16`，Dual-NV12 `48/48 @ 25 GB/s`，**`270 W` 功限**，默认 V/F，`0 µs` 降频）。官方未改权重 **`DeepSeek-V4.1-Flash-1214`**，`1M` 上下文，`DSpark k=5`，`HostKV=1`（`3.46M–7.64M` 活跃 KV，`HOST_KV_NVLINK_DECODE=0`），`DEFER_COEFF_FIX=1`，`ENGRAM_HIER_SHARDED=1`（`hier_bf16`, `V_EXACT_BF16=1`），`HIER_V9_INT6_COALESCED=1`（`T2=0`），`HYBRID_MOE=1`（`THRESH=6, MID_THRESH=6, E128_THRESH=6, COLD_W13_CFG=c11`），`PREFILL_AR_SPLIT_MOE=0` + `PREFILL_AR_M0=2560`，14 混合宽度桶，全程 `running=0->0, ext_fin=0` 零干扰实测（`max_tokens=500`）。以下 `v0.8.0` 数据逐字来自 [`benchmarks/results/tp4-270w-1214-v080-track-e-steady.jsonl`](benchmarks/results/tp4-270w-1214-v080-track-e-steady.jsonl)、[`benchmarks/results/tp4-270w-1214-v080-longctx-120k.jsonl`](benchmarks/results/tp4-270w-1214-v080-longctx-120k.jsonl) 与 [`benchmarks/results/tp4-270w-1214-v080-prefill-exact.json`](benchmarks/results/tp4-270w-1214-v080-prefill-exact.json)。

### 1. 短上下文解码（`v0.8.0`, `NVLINK_DECODE=0`, `max_tokens=500`, `r0=0, r1=0, ext_fin=0`）—— `C=32` 突破 5,000 tok/s！

| 负载 | 并发 `C` | **`T=0.0, top_p=1.00`**（tok/s / step） | **`T=1.0, top_p=1.00`**（tok/s / step） | **`T=1.0, top_p=0.95`**（tok/s / step） | `est_acc`（`p=0.95`） | 关键变化（vs `v0.7.1`* / `v0.7.0`） |
|---|---:|---:|---:|---:|---:|---|
| **`counting`** | 1 | **`615.1`（`9.55 ms`）** | **`605.1`（`9.71 ms`）** | **`598.5`（`10.18 / med 9.83 ms`）** | 6.10 | 较 `v0.7.1` **`+1.4%–1.6%`**；`9.55 ms` 单步纪录 |
| **`counting`** | 8 | `2,534.0`（`18.60 / med 18.22 ms`） | **`2,672.9`（`17.43 ms`）** | **`2,588.8`（`19.15 / med 17.92 ms`）** | 6.25 | 较 `v0.7.1` `T=1,p=1` **`+5.08%`** / `p=0.95` **`+4.19%`** |
| **`counting`** | **32** | **`5,039.4`（`36.60 ms`）** | **`5,092.5`（`36.60 ms`）** | **`4,941.1`（`37.38 ms`）** | 5.83 | **突破 5,000 tok/s！**较 `v0.7.1` **`+7.26%–9.82%`**，较 `v0.7.0` **`+15.83%–17.68%`（`-6.15 ~ -6.42 ms`）** |
| **`code`** | 1 | **`463.8`（`9.98 ms`）** | **`420.7`（`10.43 / med 10.13 ms`）** | **`456.3`（`11.43 / med 10.21 ms`）** | 5.21 | 较 `v0.7.1` **`+8.47%–11.86%`**；`p=0.95` 较 `v0.7.0` **`+13.25%`** |
| **`code`** | 8 | **`1,707.0`（`21.24 ms`）** | **`1,468.3`（`22.97 ms`）** | **`1,454.4`（`22.97 ms`）** | 4.18 | 较 `v0.7.1` **`+8.96%–15.75%`**；`T=1` 较 `v0.7.0` **`+4.34%–7.52%`** |
| **`code`** | **32** | **`3,387.9`（`42.33 ms`）** | **`2,905.8`（`46.77 ms`）** | **`2,802.2`（`47.79 ms`）** | 4.15 | 较 `v0.7.1` **`+6.24%–15.10%`**；较 `v0.7.0` **`+10.65%–17.72%`（`-5.50 ~ -6.70 ms`）** |
| **`prose`** | 1 | **`271.7`（`9.29 ms`）** | **`275.8`（`9.49 ms`）** | `266.3`（`9.98 / med 9.60 ms`） | 2.66 | `T=0` 压至 **`9.29 ms`**（较 `v0.7.1` `-1.02 ms`）；`T=1,p=1` 较 `v0.7.0` **`+9.66%`** |
| **`prose`** | 8 | `999.2`（`20.22 / med 19.84 ms`） | `931.3`（`21.41 ms`） | `929.3`（`21.53 ms`） | 2.49 | `T=1` 较同口径 `v0.7.0` **`+1.59%–2.70%`**\* |
| **`prose`** | **32** | **`2,135.9`（`34.17 ms`）** | **`1,973.8`（`35.70 ms`）** | **`1,994.6`（`36.83 / med 36.25 ms`）** | 2.30 | 步耗时 **`34.17 ms`（`-1.18 ms`）/ `35.70 ms`（`-1.27 ms`）**胜 `v0.7.1`；较 `v0.7.0` **`+9.30%–10.22%`（`-2.59 ~ -3.41 ms`）** |

*\*注：`v0.7.1` 短上下文测了 `max_tokens=256`，而 `v0.6.0`、`v0.7.0` 与 `v0.8.0` 均为同口径 `max_tokens=500`。`prose C=32` 步耗时已刷新至 `34.17 / 35.70 ms`（胜 `v0.7.1`），且 `C=32` 全部 **`9/9`** 点位大幅领先同口径 `v0.7.0` **`+9.30% ~ +17.72%`（`-2.59 ~ -6.70 ms/步`）**。*

### 2. 120K 满槽纯并发解码（`32 × 119.9K = 3.84M` 独立前缀，`99.74–99.93%` 命中，`max_tokens=500`，`run0=0.0`，`0` 抢占）—— `C=32` 破 47 ms！

| 负载 | 并发 `C` | 采样参数 | **聚合吞吐（tok/s）** | 单路速度（tok/s） | 步耗时 Mean / Med（ms） | **热 TTFT（s）** | `est_acc` | **相对 `v0.7.1`** | **相对 `v0.7.0`** |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`counting`** | 1 | `T=1.0, p=0.95` | **529.1** | 529.1 | `11.10 / 10.97` | `0.70` | 5.88 | **`+1.69%`（`-0.19 ms`）** | `-0.60%` |
| **`code`** | 1 | `T=1.0, p=0.95` | **320.1** | 320.1 | `10.62 / 10.64` | `0.71` | 3.40 | **`+7.96%`** | `-0.16%`（`-0.06 ms`） |
| **`prose`** | 1 | `T=1.0, p=0.95` | **255.2** | 255.2 | `11.33 / 10.70` | `0.73` | 2.89 | **`+2.82%`** | `-3.70%` |
| **`counting`** | 8 | `T=1.0, p=0.95` | **2,189.7** | **273.7** | **`21.21 / 21.29`** | `1.73` | 5.88 | **`+0.68%`（`-0.19 ms`）** | **`+2.41%`（`-0.56 ms`）** |
| **`code`** | 8 | `T=1.0, p=0.95` | **1,086.1** | **135.8** | **`24.06 / 23.35`** | `1.73` | 3.26 | **`+5.02%`（`-0.06 ms`）** | **`+1.85%`（`-0.72 ms`）** |
| **`prose`** | 8 | `T=1.0, p=0.95` | **842.5** | 105.3 | `24.51 / 24.55` | `1.91` | 2.57 | **`+2.48%`** | `-0.46%` |
| **`counting`** | **32** | **`T=0.0, p=1.00`** | **3,960.5** | **123.8** | **`46.86 / 46.74`** | `5.68` | 5.89 | **`+5.72%`（`-3.28 ms`）** | **`+11.99%`（`-5.67 ms`）** |
| **`counting`** | **32** | **`T=1.0, p=0.95`** | **3,923.5** | **122.6** | **`47.23 / 47.13`** | `5.66` | 5.88 | **`+4.70%`（`-2.31 ms`）** | **`+11.85%`（`-5.73 ms`）** |
| **`code`** | **32** | **`T=0.0, p=1.00`** | **2,245.7** | **70.2** | `46.16 / 39.98` | `6.02` | 3.26 | **`+3.06%`** | **`+10.13%`（`-5.81 ms`）** |
| **`code`** | **32** | **`T=1.0, p=0.95`** | **2,089.5** | **65.3** | **`45.53 / 39.24`** | `5.91` | 2.98 | **`+2.29%`（`-4.70 ms`）** | **`+7.08%`（`-5.34 ms`）** |
| **`prose`** | **32** | **`T=0.0, p=1.00`** | **1,749.5** | **54.7** | **`50.03 / 54.62`** | `5.99` | 2.74 | **`+1.21%`（`-1.10 ms`）** | **`+5.39%`** |
| **`prose`** | **32** | **`T=1.0, p=0.95`** | **1,683.6** | **52.6** | **`42.12 / 39.36`** | `5.66` | 2.23 | `-1.74%`（**`-1.03 ms`**） | **`+4.45%`（`-0.93 ms`）** |

*注：在 `32 × 119,870 = 3,835,834` 独立前缀预热完成后的首轮测试中，`120K counting C=32 T=0` 更录得 **`4,020.4 tok/s`** 峰值（`125.6 tok/s/req`, `47.86 ms / med 46.51 ms`, `acc=6.15`）。*

### 3. 精确冷预填（`cached_tokens=0`, `running=0->0`, `ext_fin=0`, `HostKV=1`）—— 突破 15,000 tok/s！

| 场景 | Prompt Tokens | `v0.6.0` | `v0.7.0`（冷机） | `v0.7.1`（热态）* | **`v0.8.0`** | **TTFT (s)** | **相对 `v0.7.1`*** | **相对 `v0.7.0` / `v0.6.0`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **32K 冷预填**（`c=1`） | 44,417 | 14,811.8（`2.999 s`） | 14,980.2（`2.965 s`） | 14,092.0（`3.152 s`） | **15,090.35** | **`2.943 s`** | **`+7.08%`（`-0.209 s`）** | **`+0.74%`** / **`+1.88%`** |
| **64K 冷预填**（`c=1`） | 86,283 | 14,122.5（`6.109 s`） | 14,540.0（`5.934 s`） | 13,726.5（`6.286 s`） | **14,444.10** | **`5.974 s`** | **`+5.23%`（`-0.312 s`）** | `-0.66%` / **`+2.28%`** |
| **128K 冷预填**（`c=1`） | 172,520 | 13,496.5（`12.783 s`） | 13,802.1（`12.499 s`） | 13,273.1（`12.998 s`） | **13,866.13** | **`12.442 s`** | **`+4.47%`（`-0.556 s`）** | **`+0.46%`** / **`+2.74%`** |
| **256K 冷预填**（`c=1`） | 332,540 | 12,135.9（`27.401 s`） | 12,432.3（`26.748 s`） | 12,131.7（`27.411 s`） | **12,353.52** | **`26.919 s`** | **`+1.83%`（`-0.492 s`）** | `-0.63%` / **`+1.79%`** |

*\*注：`v0.7.1` 冷预填为解码后热态实测；`v0.7.0` 为重启后冷机峰值。`v0.8.0` 在 `32K`（`15,090.35`, `+0.74%` vs `v0.7.0`）与 `128K`（`13,866.13`, `+0.46%` vs `v0.7.0`）创历史新高，`64K / 256K` 与 `v0.7.0` 冷机峰值差在 `-0.66% / -0.63%` 内。*

### 4. 质量、精度与稳定性门禁
- **全核零溢出**：全部 **68/68** 个编译自研/定制 SM80 算子栈核（**50 个启用** + **18 个环境变量关闭**：HostKV `hisparse_gather_nv12_split` 1 + C `fp4` 2 + Track #5a `flat_int6` 2 + Track 4A `w2_reduce` 9 + 旧版 `v9_h1_int6` 2 + `v9_h1_int6_t2` 2；HostKV = `10 __global__ / 11 ptxas` 实例；`v0.8.0` 新增 4 个入口核 `hier_v9_h1_int6_coal_post_collapse<0/1>` [2 启用] + `hier_v9_h1_int6_t2_post_collapse<0/1>` [2 关闭]）外加 **10** 个独立负向验证核（合并写 Track 1 `v9 FD` 2 + Track 3 `dense wide` 8）= **`78/78` 全部经 `ptxas -v` 验证 `0 bytes stack frame / 0 bytes spill`**。
- **自动化验证套件**：全部 **18 项宿主机独立 CPU 自检套件**（外加 3 项独立 `v0.8.0` patcher 自检 = 21 项）开箱即跑全绿（`verify_v080_overlap_moe.py` **`286/286`**、`verify_v080_engram_nv12.py` **`142/142`**、`verify_v080_hier_v9_coalesced.py` **`111 static + 11 patcher + 10 tile + 44 wire_sim`**、`patch_tp4_hybrid_moe.py` **`170/170`**、`verify_indexer_v070.py` **`152/152`**、`bench_bf16tc_occ.py` **`243/243`**、`verify_dense_wide_m192.py` **`4,981`**、`verify_hier_v9_fd.py`、`verify_hier_v9_ext.py`、`verify_v060_ttft_indexer.py` **`116/116`**、`verify_host_kv_overlay.py` **`59/59`**、`verify_hostkv_sm80.py` **`13/13`**、`verify_h2_int6.py`、`sweep_dense_ksplit.py` **`16/16`**、`patch_dense_tp4_ksplit.py` **`28/28`**、`verify_track_e_topp.py` **`32/32`**、`verify_track_e_prob_sample.py` **`119/119`**、`stress_32way_longctx.py` **`4/4`**）+ `test_yoco_skip_tail.py` **`6/6`** *（需容器内 `vllm` 运行时）* + 全部 3 项 `v0.8.0` 4 卡 / GPU-0 套件全过。
- **线上生产门禁（`benchmarks/verify_1214_gates.py`）**：**`8/8` 一次全过**（`T=1.0` 思考+数学、并行 3-Tool Calling 与多轮合成、严格 JSON、原生视觉 `carrots.jpeg` + ViT 卸载、147K 冷预填 Needle **`10.93 s / 13,452 tok/s`**、147K 热复用 **`0.85 s / 99.6%`**、Seeded `T=1.0` `exact_match=True len=248`）。
- **硬件健康**：启动后空闲显存 **`1,057–1,129 MiB/GPU`**（`Graph capturing`: `1.38–1.40 GiB`，新增 3 个混合宽度桶 `112/144/176`，同时 Dual-NV12 分片 Engram 省去 `200 MiB/GPU` 全量 `wkv` AG 缓冲 + `160 MiB/GPU` 原地 `_post_wkv_sharded`），3.84M 重压后仍余 **`359–429 MiB/GPU`**，**`0` OOM / `0` `expandable_segments` 报错 / `0` 粘性 NV12 标志 / `0` Xid / `0` 抢占**，**`48/48` NVLink Active @ 25 GB/s**，`270.00 W` 功限不变。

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

# 4. 一键启动 LMCache（64 GiB L1 + 120 GiB L2 LRU）+ vLLM TP4 v0.8.0 全栈
bash ops/start-tp4.sh

# 5. 等待约 10 分钟完成权重加载与 CUDA Graph 捕获后运行 8/8 线上质量门禁
VLLM_BASE_URL=http://127.0.0.1:8000 VLLM_API_KEY=<your-key> \
  python3 benchmarks/verify_1214_gates.py

# 可选：本地零 GPU 运行全部 18 项宿主机 CPU 自检
python3 verification/verify_v080_overlap_moe.py --cpu-selftest
python3 verification/verify_v080_engram_nv12.py --cpu-selftest
python3 verification/verify_v080_hier_v9_coalesced.py --cpu-selftest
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
├── README.md                              # 英文主说明与 v0.8.0 基准表
├── README.zh-CN.md                        # 简体中文说明与全量基准
├── CHANGELOG.md                           # 版本记录（v0.1.0 – v0.8.0）
├── LICENSE                                # Apache License 2.0
├── NOTICE                                 # 上游归属声明（canoziia、pora1245/hdlab、vLLM、LMCache）
├── assets/dsv41/                          # Hero 横幅、拓扑图与中英文基准 SVG（v0.8.0）
├── kernels/
│   ├── build.sh                           # 一键 4 库 SM80 源码构建 + 严格 0-spill ptxas 门禁
│   ├── hostkv_sm80_kernels.cu             # Dual-NV12 HostKV gather/dedup/零miss早退/gather_dev/岛内屏障（10 __global__ / 11 ptxas）
│   ├── tp_local_topp_sm80.cu              # 认证 TP 本地异步 top_p/top_k（5 个 0-spill 核）
│   ├── mxfp4_bf16tc_sm80.cu               # 混合占用率 BF16-TC MoE + sm80_align_hybrid_tp4 + 带重叠守卫 w2 reduce（22 个 0-spill 核）
│   └── hdlab_sm80/                        # 最小化 Apache-2.0 SM80 子集（pora1245/hdlab-vllm-sm80 + _ext ABI）
├── overlays/
│   ├── SHA256SUMS                         # 全部 24 个只读 Python overlay 校验和
│   ├── dsv4_mxfp4_decode.py               # defer_coeff MoE 重叠修复 + 40 层延迟混合 MoE（THRESH=6, COLD_W13_CFG=c11, skip-align）
│   ├── engram.py / model.py               # Dual-NV12 5x 分片 Engram（精确 BF16 hier_bf16 + 2D embed AG）+ PREFILL_AR_M0=2560 + 提前释放
│   ├── host_shm_all_reduce.py             # HierNv12 v8.1 + v9 合并 13xuint4 INT6（0 B spill）+ H2_INT6 + ag_h1 + RS/AG-INT8
│   ├── dsv41_dense_mxfp8.py               # 170HX 实测 TP=4 KSPLIT_NOBAR 与 ksplit_nobarrier_split 调度表
│   ├── host_kv_offload.py                 # NUMA 双镜像 + NV12 预填拆分 + 本卡安全解码 + 零同步 gather_dev + 岛内屏障
│   ├── ampere_indexer.py / mqa_logits.py  # 位级精确 BF16x2 解码 + 防 UAF 连续局部变量 + 变长分组 + C=1 行分片 + ag_h1
│   ├── lmcache_mp_connector.py / lmcache_mq.py # LMCache 本地覆盖 lookup & end_session 短路 + L2 封顶
│   ├── model_runner.py / model_state.py   # 认证 TP 本地异步 top_p/top_k + prob_sample + 动态 YOCO skip-tail
│   ├── dsv41_measured_policy.py / dflash_speculator.py / row_shard.py / cudagraph_utils.py
│   └── cuda_communicator.py / ampere_mhc.py / mhc.py / marlin_moe.py / marlin_utils_fp8.py / attention.py / dspark.py / dspark_fp8_head.py
├── ops/
│   ├── env.example                        # 脱敏的 v0.8.0 生产环境变量模板
│   ├── start-tp4.sh                       # 一键启动脚本（24 overlays + 4 编译库 + 120 GiB L2 上限）
│   └── cap-refresh.sh                     # 270W 功限持久化脚本
├── verification/                          # v0.8.0 overlap/MoE、Engram NV12、合并 INT6 + v0.3–v0.7.1 全量校验套件
├── benchmarks/
│   ├── verify_1214_gates.py               # 8/8 线上质量门禁（147K Needle、视觉、并发 Tool、确定性）
│   ├── bench_longctx_decode.py            # 32×120K 独立前缀纯并发解码 + 热 TTFT 基准
│   ├── stress_32way_longctx.py            # 32 路长上下文零排队/Passkey/零抢占压测工具
│   ├── bench_track_e_steady.py            # 27 点 (t0, t1] 短上下文稳态 A/B 基准
│   └── results/                           # summary.json 及提交的 v0.3.0 – v0.8.0 原始 JSON/JSONL
└── docs/
    ├── OPTIMIZATION.md                    # 英文全量工程账本、双屋顶模型与负向实验（v0.1–v0.8.0）
    └── OPTIMIZATION.zh-CN.md              # 显存账本、物理天花板归因、负向实验与硬件排坑详解（v0.1–v0.8.0）
```

---

## 工程取舍与 270 W 物理天花板

完整显存账本、负向实验与排坑记录见 [`docs/OPTIMIZATION.zh-CN.md`](docs/OPTIMIZATION.zh-CN.md)（[English](docs/OPTIMIZATION.md)）：

- **为何 `v0.8.0` 一举突破短 `C=32` `5,000 tok/s` 与冷预填 `15,000 tok/s`**：四项正交瓶颈同时击穿 ——（1）`try_run()` 顶部触发 `fire_pending_mhc_coeff()` 解除 43 层 `CoefficientsMmaBf16` 串行（`1.97×` 并发重叠）；（2）Dual-NV12 分片 Engram 用位级精确 `hier_bf16` 将 `wkv` 流量降 5×（预填 `-23.13 ms/块`、解码 `-1.13 ms/步`、省 `200 MiB/GPU` 峰值缓冲）；（3）0-spill 合并 `13×uint4` `st_cg_16` TX + L1 缓存 `uint4` RX 压缩每步 `80×` 解码 AR（`-5.5 ~ -6.3 µs/次`）；（4）冷 L2 扫出的 `THRESH=6 + COLD_W13_CFG=c11`（`-96 µs/层`）+ `PREFILL_AR_SPLIT_MOE=0, M0=2560` + 3 个新增混合宽度桶（`112/144/176`）同步拉满计算与图命中率。
- **为何必须显式设置 `VLLM_DSV41_COST_MS_FUSED=tp4`（既不能是 `tp4_nv12` 也不能是 `0`）**：设 `0` 会覆盖 `VLLM_DSV41_OPT_PROFILE=auto` 退回单卡 `COST_MS_BASE`（`prose C=32` 回退 `-11.6%`），而更平缓的 `tp4_nv12` 会使 `prose C=32` 过度投机（`-4.5%`）；显式指定 `tp4` 可将 `prose C=32` 锁定在统一 `k=2` 满图（`v0.8.0` 降至 `34.17–36.83 ms`）。
- **270 W 物理天花板**：Broadwell-EP PCIe Gen3 + 4× CMP 170HX 在 `4096` 预填块下已顶满 `270 W` TDP（32K–64K `14.4–15.1K tok/s`、128K `13.9K`、256K `12.4K`），`C=32` 解码在 384 专家 MXFP4 HBM2e 带宽 + 80 次跨岛合并 `INT6` AllReduce 屋顶内推进至短上下文 **`5,093 tok/s`（`36.60 ms`）**与 120K **`3,961 tok/s`（`46.86 ms`）**。

---

## 致谢

本项目直接构建于 [`canoziia/vllm-sm80`](https://github.com/canoziia/vllm-sm80)、[`pora1245/hdlab-vllm-sm80`](https://github.com/pora1245/hdlab-vllm-sm80)（Apache-2.0 SM80 算子库）、[`vLLM`](https://github.com/vllm-project/vllm)、[`LMCache`](https://github.com/LMCache/LMCache) 以及姊妹仓库 [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx) 之上。
