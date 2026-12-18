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
  面向四张 <b>NVIDIA CMP 170HX 80GB</b>（<b>270 W</b> 功限）的生产级 <b>Dual-NV12 TP=4</b> 部署栈、<b>46/46 全零溢出 SM80 CUDA 算子</b>与 20 个只读 Overlay 套件，运行官方未魔改 <b>DeepSeek-V4.1-Flash-1214</b>（<code>MXFP4/FP8 · 1M 上下文 · DSpark k=5 · 原生视觉</code>）。<br/>
  基于 <a href="https://github.com/canoziia/vllm-sm80">canoziia/vllm-sm80</a> 零镜像重建 —— 实测 <b>14,926 / 14,261 / 13,396 / 11,858 tok/s</b> 冷预填（<code>32K–256K</code>）与 <b>14,069 tok/s</b> 并发预热 <b>32 × 118K</b>（<code>3.76M</code> 独立上下文）、Dual-NV12 NUMA 镜像 HostKV 卸载提供 <b>3.46M–7.64M 活跃 KV</b>、<code>HostKV=1</code> 下 <code>C=1</code> 解码跌破 <b>10 ms/步</b>（<code>counting</code> <b>607.4 / 591.2 tok/s</b>）、短上下文 <code>C=32</code> 达 <b>4,198 / 2,946 / 1,935 tok/s</b>，满 <b>32 × 120K</b> 并发解码（<code>T=1.0, p=0.95</code>）达 <b>3,471 / 1,982 / 1,591 tok/s</b>，全程 <code>0</code> 抢占、<code>0</code> OOM、<code>0</code> Xid。
</p>

---

## `v0.5.0` 核心升级（`H2_INT6` 预填通信 + HostKV 零 miss 早退/零同步预填 + 混合占用 BF16-TC + Dense `ksplit_nobar`）

在 `v0.4.0` 双 NV12 HostKV 与认证异步 `top_p/top_k` 底座之上，`v0.5.0` 落地四项经实机严格 A/B 验证的算子与调度优化（全线严格 **0 B stack / 0 B spill**）：

- **`HierNv12 H2_INT6` 6-bit 紧致预填 AllReduce（`VLLM_HIER_AR_H2_INT6=1`, [`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py), [`verification/patch_h2_int6.py`](verification/patch_h2_int6.py)）**：
  - 新增 `hier_nv12_rs_int6`（`37` regs）与 `hier_nv12_add_ag_int6`（`40` regs, `0 B spill`），将 256 元素 BF16 superblock 从 `272 B`（INT8）压缩至 **`208 B`**（`192 B` 4-lane shuffle 6-bit 打包 + `16 B` FP16 scale，**跨路 PCIe/QPI DMA 流量直降 `-23.5%`**，`0 B` 额外显存/SHM，4 卡严格 **`bd == 0`** 位一致，`cos = 0.999758`）。实机 4 卡微基准比 `H2_INT8` **快 `1.161×–1.174×`**（比 `H2_BF16` 快 `1.92×`），推动全长度冷预填全面刷新纪录（`32K` **`14,926`**、`256K` **`11,858`**、`32×118K` 预热 **`14,069 tok/s`**，`+1.2% ~ +3.6%`）。
- **HostKV 零 miss 解码早退 + 设备端零同步预填 `gather_dev`（[`kernels/hostkv_sm80_kernels.cu`](kernels/hostkv_sm80_kernels.cu), [`overlays/host_kv_offload.py`](overlays/host_kv_offload.py)）**：
  - `hisparse_gather_nv12_split_kernel`（`48` regs, `0 B spill`）新增跨 rank 对称 1-warp 零 miss 早退，当 `swap_c` 全零时跳过每步 8 次跨卡 NV12 system barrier 且不推进 `seq`（100% CUDA Graph 回放安全），`C=1` 步耗时直降 **`-0.30 ~ -0.43 ms`**（开启 `HostKV=1` 仍稳定 **<10 ms/步**）。
  - 新增第 9 个 HostKV 核 `sm80_prefill_gather_nv12_split_dev`（`24` regs, `0 B spill`, `VLLM_DSV41_HOST_KV_ZERO_SYNC_PREFILL=1`），设备端直读去重计数：所有热复用尾部块（`T <= 341`）实现 **0 次 CPU-GPU 同步**，`T=4096` 大块消除 dedup→gather 空泡且溢出严格 fail-closed（147K 热复用降至 **`0.68 s`**，`29/29` 4 卡 + `57/57` CPU 自检全绿）。
- **混合占用率 `BM=64` BF16-TC MoE（[`kernels/mxfp4_bf16tc_sm80.cu`](kernels/mxfp4_bf16tc_sm80.cu), [`verification/bench_bf16tc_occ.py`](verification/bench_bf16tc_occ.py)）**：
  - 将 `BM=64 w2`（`FUSE_SWIGLU=false`，8-tile 短 K 循环）压至 **`127–128` regs（`4 CTAs/SM`，`150.5 KiB <= 164 KiB` SMEM，`0 B spill`）**，同时为 80-tile `w13` 保留寄存器 `a_ptrs` 与 `3 CTAs/SM`（`136` regs, `48 KiB` L1）；在生产 `SPLIT_MOE=1` 对应的 **`M=2048` 切片上提速 `+3.1%`**（`M=512` `+5.8%`，`42/42` GPU 精度 `cos >= 0.999986`、`max_diff = 0.0`）。
- **实测 A/B 定型：`VLLM_OPT_DENSE_HDLAB_SEL=0` 与 `HEAD32=0`**：
  - 实测证明上游 `ksplit_nobar`（`VLLM_OPT_DENSE_HDLAB_SEL=0`）在 `o_proj (2048×5120)` 与 `shared_down (576×5120)` 上反超旧 HDLAB 核 **`+8.0%–10.7%`**（`M=48..192` 约省 `0.75 ms/步`，并释放 **`34 MiB/GPU`** 显存）；单变量线上 A/B 证实 `VLLM_DSV41_SPARSE_MLA_HEAD32=0` 在冷预填与 `C=32` 解码上全面胜出。

### 完整继承 `v0.4.0` + `v0.3.0` 全零溢出底座

双路 Xeon 服务器搭载 4 张解锁 NVLink 的 CMP 170HX 80GB 会构成**两个 NV12 P2P 孤岛**（NUMA 0：`GPU 0↔1`；NUMA 1：`GPU 2↔3`），跨路 QPI/UPI 不支持 GPU P2P（`can_device_access_peer=0`）。在 `v0.3.0` 全零溢出 SM80 算子与集合通信底座之上，`v0.4.0` 彻底攻克了**满 32 路长上下文容量瓶颈**与**生产态 `top_p < 1` 采样税**：

- **Dual-NV12 Host-RAM 稀疏 KV 卸载（`3.46M–7.64M` 活跃 KV，[`kernels/hostkv_sm80_kernels.cu`](kernels/hostkv_sm80_kernels.cu), [`overlays/host_kv_offload.py`](overlays/host_kv_offload.py)）**：
  - **8 个 0-spill SM80 核**（`0 B stack / 0 B spill`）：CUDA IPC 句柄管理、支持全 CUDA Graph 的岛内 1/2 拆分解码 gather（`sm80_hisparse_gather_nv12_split`）、预填 1/2 拆分 gather（`sm80_prefill_gather_nv12_split`）、$O(N)$ 零排序 GPU 去重（`sm80_prefill_dedup_remap`）与 NV12 拆分去重（`sm80_prefill_dedup_nv12_split`）。
  - **双岛 NUMA 本地镜像**（每岛 `5.28 GiB`，`mbind=True` 绑定至 NUMA 0 / NUMA 1），彻底消除跨 QPI 读宿主 KV；加固 `nv12_split` dedup 回退路径，失败时严格回退本卡 `hisparse_gather_compact`，杜绝跨岛 `atomicCAS` 独立置换表混叠（`55/55` CPU overlay 自检 + `12/12` ABI 自检全过）。
  - 活跃 KV 从 `1.06M–1.32M` 跃升至 **`3,459,085–7,643,462` tokens（1M 上下文的 `3.30×–7.29×`）**，冷预填反超上游 HostKV **`+12.0% ~ +19.4%`**（32K–256K 实测 `14,525 / 14,096 / 13,167 / 11,502 tok/s`，32×119K = `3.81M` 独立前缀并发预热 `13,575 tok/s`、`0` 抢占）。
- **认证精确 TP 本地 `top_p` / `top_k` 异步采样（[`kernels/tp_local_topp_sm80.cu`](kernels/tp_local_topp_sm80.cu), [`overlays/model_runner.py`](overlays/model_runner.py)）**：
  - **5 个 0-spill IEEE-754 SM80 核**（禁用 `--use_fast_math`，1-ULP `nextafterf` 证书安全边界）：单卡将 `[M, 32320]` 分片压缩为 `528 B/行` 的本地 top-64 + log-sum-exp + fail-closed `cut_val` 证书，再执行全局归并 + Philox 采样 / DSpark 验证与残差重采样（`VLLM_OPT_TP_LOCAL_TOP_P=1`, `VLLM_OPT_TP_LOCAL_TOP_P_ASYNC=1`）。
  - 彻底抹平 `T=1.0, top_p=0.95` 生产采样税：`C=32` 下 `counting` 达 **`4,211.9 tok/s（43.89 ms）`**（较 `v0.3.0` `top_p=0.95` 提速 **`+10.4%`**，直接追平/小幅快于 `T=0.0` `4,167.4 / 44.42 ms`），`prose` 达 **`1,802.4 tok/s（40.78 ms）`**（较 `v0.3.0` `top_p=0.95` 提速 **`+6.7%`**）。本地 `32/32` 自检全过。
- **`HierNv12 v9` 紧致 `INT6` 融合解码通信（`VLLM_HIER_V9_AR_DTYPE=int6`, [`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py)）**：
  - 在 0-spill `hier_v9_h1_int6_post_collapse<false/true>` CTA 内完成 6-bit 打包与解包（`96` regs, `0 B spill`，相对 INT8 跨岛流量再降 `25%`），规避 4-bit MoE 激活量化精度风险，8/8 质量门全绿且 `C=32` 短/长上下文性能全面持平或反超 `fp4_moe`。
- **动态 YOCO Skip-Tail、原地 Engram 与 DSpark 混合裁剪（[`overlays/model_state.py`](overlays/model_state.py), [`overlays/engram.py`](overlays/engram.py), [`overlays/dflash_speculator.py`](overlays/dflash_speculator.py)）**：
  - `VLLM_DSV41_YOCO_DYNAMIC_SKIP=1` 动态跳过长预填前段冗余的解码层 SWA 重放（`min_remaining=448`, `window=128`，带优先级与多模态保护），并修复了 partial-trim（`kept_lens < window`）与 `PIECEWISE + graph_uses_replay_batch` 提前清零缺陷（实机 `model_state.py` 6/6 单测全过）。
  - `VLLM_DSV41_ENGRAM_INPLACE=1` 对 `M >= 256` 非捕获路径执行 `_post_wkv` 原地写回，峰值预填显存净省 **`160.0 MiB/GPU`**；配合 `VLLM_KV_CACHE_MEMORY=1600000000` 与 `LMCACHE_L2_MAX_GB=120` LRU 封顶，开机空闲显存 **`1,141–1,189 MiB/GPU`**，3.81M 高压后仍有 **`319–365 MiB/GPU`** 安全余量。
- **完整保留 `v0.3.0` 全零溢出底座**：原创 12 核 SM80 BF16-TC MoE（`kernels/mxfp4_bf16tc_sm80.cu`, `MIN_M=193`）、Track A `HierNv12-RS/AG-INT8`、Track D-v2 单项 BF16 `mHC`、Track E `T > 0` 概率采样 + 分块 AG、共享 `INT8-g128` Marlin `lm_head`、分段预填/重放图及零显存 HDLAB `_ext` cuBLAS/cuBLASLt 句柄复用。

<p align="center">
  <img src="assets/dsv41/architecture.svg" alt="Dual-NV12 TP=4 v0.4.0 架构图" width="100%"/>
</p>

---

## 实测性能（`v0.5.0` — `DeepSeek-V4.1-Flash-1214`）

<p align="center">
  <img src="assets/dsv41/bench-zh.svg" alt="DeepSeek-V4.1-Flash-1214 Dual-NV12 TP=4 基准对比" width="100%"/>
</p>

> [!NOTE]
> **测试平台与口径**：双路 Intel Xeon E5-2687W v4（48 线程，499 GiB 内存）+ **4× NVIDIA CMP 170HX 80GB**（`122/128/128/124` SM，`79.30 GiB` 可用显存，`4× PCIe Gen3 x16`，Dual-NV12 `48/48 @ 25 GB/s`，**`270 W` 功限**，默认 V/F，`0 µs` 降频）。官方未改权重 **`DeepSeek-V4.1-Flash-1214`**，`1M` 上下文，`DSpark k=5`，`HostKV=1`（`3.46M–7.64M` 活跃 KV），`ar_dtype=int6`，`H2_INT6=1`，`ZERO_SYNC_PREFILL=1`，`DENSE_HDLAB_SEL=0`，全程 `running=0->0` 零干扰实测。以下 `v0.5.0` 数据逐字来自 [`benchmarks/results/tp4-270w-1214-v050-prefill-exact.json`](benchmarks/results/tp4-270w-1214-v050-prefill-exact.json)、[`benchmarks/results/tp4-270w-1214-v050-track-e-steady.jsonl`](benchmarks/results/tp4-270w-1214-v050-track-e-steady.jsonl) 与 [`benchmarks/results/tp4-270w-1214-v050-longctx-120k.jsonl`](benchmarks/results/tp4-270w-1214-v050-longctx-120k.jsonl)。

### 1. 冷预填（`cached_tokens=0`, `running=0->0`, `HostKV=1`）

| 场景 | Prompt Tokens | TTFT (s) | `v0.4.0` 基线 | **`v0.5.0`（`H2_INT6` + 零同步 + 混合 MoE）** | 相对 `v0.4.0` |
|---|---:|---:|---:|---:|---:|
| **32K 冷预填**（`c=1`） | 44,494 | 2.981 | 14,525.1 tok/s | **14,925.9 tok/s** | **+2.8%**（相对上游 HostKV `+22.7%`） |
| **64K 冷预填**（`c=1`） | 86,411 | 6.059 | 14,096.0 tok/s | **14,260.6 tok/s** | **+1.2%**（相对上游 HostKV `+19.1%`） |
| **128K 冷预填**（`c=1`） | 172,712 | 12.893 | 13,167.4 tok/s | **13,396.3 tok/s** | **+1.7%**（相对上游 HostKV `+18.3%`） |
| **256K 冷预填**（`c=1`） | 332,901 | 28.073 | 11,502.4 tok/s | **11,858.2 tok/s** | **+3.1%**（相对上游 HostKV `+15.5%`） |
| **32 × 118K 并发预热**（`wave=4`） | 3,764,269 | 267.6 | 13,575.0 tok/s | **14,069.2 tok/s** | **+3.6%**（`0` 抢占） |

### 2. 短上下文解码（`v0.5.0`, `T=0.0` vs 生产态 `T=1.0, top_p=0.95`, `max_tokens=500`）

| 负载 | 并发 `C` | **`T=0.0, top_p=1.00`**（tok/s / step） | **`T=1.0, top_p=0.95`**（tok/s / step） | `est_acc`（`T=1.0, p=0.95`） |
|---|---:|---:|---:|---:|
| **`counting`** | 1 | **`607.4`（`9.68 ms`）** | **`591.2`（`9.94 ms`）** | 5.88 |
| **`counting`** | 8 | `2,500.2`（`18.63 ms`） | `2,459.0`（`18.94 ms`） | 5.88 |
| **`counting`** | **32** | **`4,197.6`（`44.23 ms`）** | **`4,117.6`（`44.77 ms`）** | 5.82 |
| **`code`** | 1 | **`458.0`（`10.11 ms`）** | **`392.2`（`10.11 ms`）** | 3.97 |
| **`code`** | 8 | **`1,645.3`（`21.77 ms`）** | **`1,378.2`（`23.74 ms`）** | 4.06 |
| **`code`** | **32** | **`2,946.1`（`48.11 ms`）** | **`2,406.6`（`55.48 ms`）** | 4.13 |
| **`prose`** | 1 | **`262.0`（`9.64 ms`）** | **`263.9`（`9.76 ms`）** | 2.58 |
| **`prose`** | 8 | **`1,003.6`（`20.18 ms`）** | **`909.9`（`20.83 ms`）** | 2.37 |
| **`prose`** | **32** | **`1,935.2`（`39.03 ms`）** | **`1,805.3`（`40.98 ms`）** | 2.31 |

*（HostKV 零 miss 早退 + `DENSE_HDLAB_SEL=0` 让 `C=1` 在开启 `HostKV=1` 下全线跌破 **10.0 ms/步**；`C=8` `prose` 突破 **1,003.6 tok/s**，`code` 达 **1,645.3 / 1,378.2 tok/s**。）*

### 3. 120K 满槽纯并发解码（`32 × 118K = 3.76M` 独立前缀，`99.2–99.4%` 命中，`0` 抢占）

| 负载 | 并发 `C` | 采样参数 | **聚合吞吐（tok/s）** | 单路速度（tok/s） | 步耗时 Mean / Med（ms） | `est_acc` |
|---|---:|---|---:|---:|---:|---:|
| **`counting`** | 1 | `T=1.0, p=0.95` | **512.8** | 512.8 | `11.46 / 11.47` | 5.88 |
| **`code`** | 1 | `T=1.0, p=0.95` | **316.2** | 316.2 | `11.21 / 11.30` | 3.55 |
| **`prose`** | 1 | `T=1.0, p=0.95` | **225.0** | 225.0 | `11.00 / 11.06` | 2.48 |
| **`counting`** | 8 | `T=1.0, p=0.95` | **2,095.9** | 262.0 | `22.13 / 22.10` | 5.88 |
| **`code`** | 8 | `T=1.0, p=0.95` | **1,050.4** | 131.3 | `24.71 / 23.70` | 3.26 |
| **`prose`** | 8 | `T=1.0, p=0.95` | **804.4** | 100.5 | `23.38 / 23.52` | 2.36 |
| **`counting`** | **32** | `T=0.0, p=1.00` | **3,483.3** | 108.9 | `53.11 / 52.79` | 5.88 |
| **`counting`** | **32** | **`T=1.0, p=0.95`** | **3,470.9** | **108.5** | **`53.49 / 53.39`** | 5.88 |
| **`code`** | **32** | `T=0.0, p=1.00` | **2,080.7** | 65.0 | `50.08 / 45.14` | 3.28 |
| **`code`** | **32** | **`T=1.0, p=0.95`** | **1,982.2** | **61.9** | **`49.73 / 43.16`** | 3.10 |
| **`prose`** | **32** | `T=0.0, p=1.00` | **1,613.2** | 50.4 | `52.57 / 59.65` | 2.67 |
| **`prose`** | **32** | **`T=1.0, p=0.95`** | **1,590.9** | **49.7** | **`45.87 / 42.12`** | 2.30 |

### 4. 质量、精度与稳定性门禁
- **全核零溢出**：全部 **46/46** 个上线 SM80 CUDA 核（Track A 6 + Track B-v2 混合 12 + Track C 6 [`int8/int6/fp4`] + H2_INT6 2 + Track E prob 6 + Track E top_p 5 + HostKV 9）均经 `ptxas -v` 验证 **`0 bytes stack frame / 0 bytes spill`**。
- **自动化验证套件**：`verify_host_kv_overlay.py` **`57/57`**、`verify_hostkv_sm80.py` **`13/13` CPU + `29/29` 4 卡**、`verify_h2_int6.py` **CPU（16,128 组 shuffle）+ 4 卡（`bd == 0`, `cos = 0.999758`）**、`bench_bf16tc_occ.py` **CPU + `42/42` GPU（`cos >= 0.999986`, `max_diff = 0.0`）**、`verify_track_e_topp.py` **`32/32`**、`verify_track_e_prob_sample.py` **`119/119` CPU + `165/165` 4 卡**、`test_yoco_skip_tail.py` **`6/6`**、`stress_32way_longctx.py` **`4/4`** 全绿。
- **线上生产门禁（`benchmarks/verify_1214_gates.py`）**：**`8/8` 全过**（`T=1.0` 思考+数学、并行 3-Tool Calling 与多轮合成、严格 JSON、原生视觉 `carrots.jpeg` + ViT 卸载、147K 冷预填 Needle **`14,159 tok/s`**、147K 热复用 **`0.68 s / 99.6%`**、Seeded `T=1.0` 确定性一致）。
- **硬件健康**：启动后空闲显存 **`1,131–1,181 MiB/GPU`**，**`0` OOM / `0` Xid / `0` 抢占**，**`48/48` NVLink 保持 Active**。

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

# 1. 校验 20 个只读 Python overlay 的 SHA256
(cd overlays && sha256sum -c SHA256SUMS)

# 2. 从源码编译全部 4 个 0-spill SM80 动态库（默认调用 $VLLM_IMAGE 容器编译并做严格 ptxas 门禁）
bash kernels/build.sh

# 3. 配置模型路径与 API Key
cp ops/env.example .env
$EDITOR .env

# 4. 一键启动 LMCache（64 GiB L1 + 120 GiB L2 LRU）+ vLLM TP4 v0.5.0 全栈
bash ops/start-tp4.sh

# 5. 等待约 10 分钟完成权重加载与 CUDA Graph 捕获后运行 8/8 线上质量门禁
VLLM_BASE_URL=http://127.0.0.1:8000 VLLM_API_KEY=<your-key> \
  python3 benchmarks/verify_1214_gates.py

# 可选：本地零 GPU 运行全部 CPU 自检
python3 verification/verify_host_kv_overlay.py --cpu-selftest
python3 verification/verify_hostkv_sm80.py --cpu-selftest
python3 verification/verify_h2_int6.py --cpu-selftest
python3 verification/bench_bf16tc_occ.py --cpu-selftest
python3 verification/verify_track_e_topp.py --cpu-selftest
python3 verification/verify_track_e_prob_sample.py --cpu-selftest
python3 benchmarks/stress_32way_longctx.py --selftest
```

---

## 仓库目录结构

```text
dsv41-tp4-nvlink-170hx/
├── README.md                              # 英文主说明与 v0.5.0 基准表
├── README.zh-CN.md                        # 简体中文说明与全量基准
├── CHANGELOG.md                           # 版本记录（v0.1.0 – v0.5.0）
├── LICENSE                                # Apache License 2.0
├── NOTICE                                 # 上游归属声明（canoziia、pora1245/hdlab、vLLM、LMCache）
├── assets/dsv41/                          # Hero 横幅、拓扑图与中英文基准 SVG
├── kernels/
│   ├── build.sh                           # 一键 4 库 SM80 源码构建 + 严格 0-spill ptxas 门禁
│   ├── hostkv_sm80_kernels.cu             # Dual-NV12 HostKV gather/dedup/零miss早退/gather_dev（9 个 0-spill 核）
│   ├── tp_local_topp_sm80.cu              # 认证 TP 本地异步 top_p/top_k（5 个 0-spill 核）
│   ├── mxfp4_bf16tc_sm80.cu               # 混合占用率 Track B-v2 0-spill BF16-TC MoE（12 核）
│   └── hdlab_sm80/                        # 最小化 Apache-2.0 SM80 子集（pora1245/hdlab-vllm-sm80 + _ext ABI）
├── overlays/
│   ├── SHA256SUMS                         # 全部 20 个只读 Python overlay 校验和
│   ├── host_kv_offload.py                 # NUMA 双镜像 + NV12 拆分 + 零同步预填 gather_dev
│   ├── host_shm_all_reduce.py             # HierNv12 v8.1 + v9（int8/int6/fp4）+ H2_INT6 + RS/AG-INT8
│   ├── model_runner.py                    # 认证 TP 本地异步 top_p/top_k + prob_sample + greedy
│   ├── model_state.py                     # 动态 YOCO skip-tail（已修复 partial-trim 与 PIECEWISE 竞态）
│   ├── engram.py                          # 原地 _post_wkv（-160 MiB/GPU）+ NUMA 亲和绑定
│   ├── dflash_speculator.py / ampere_indexer.py / row_shard.py / cudagraph_utils.py / lmcache_mq.py
│   └── cuda_communicator.py / model.py / ampere_mhc.py / mhc.py / marlin_moe.py / marlin_utils_fp8.py / dsv41_dense_mxfp8.py / attention.py / dspark.py / dspark_fp8_head.py
├── ops/
│   ├── env.example                        # 脱敏的 v0.5.0 生产环境变量模板
│   ├── start-tp4.sh                       # 一键启动脚本（20 overlays + 4 编译库 + 120 GiB L2 上限）
│   └── cap-refresh.sh                     # 270W 功限持久化脚本
├── verification/                          # HostKV、top_p、YOCO skip-tail、v9 quant 及 Track A/C/D/E 校验套件
├── benchmarks/
│   ├── verify_1214_gates.py               # 8/8 线上质量门禁（147K Needle、视觉、并发 Tool、确定性）
│   ├── bench_longctx_decode.py            # 32×120K 独立前缀纯并发解码基准
│   ├── stress_32way_longctx.py            # 32 路长上下文零排队/Passkey/零抢占压测工具
│   ├── bench_track_e_steady.py            # 27 点 (t0, t1] 短上下文稳态 A/B 基准
│   └── results/                           # summary.json 及提交的 v0.3.0 / v0.4.0 / v0.5.0 原始 JSON/JSONL
└── docs/
    ├── OPTIMIZATION.md                    # 英文全量工程账本、双屋顶模型与负向实验
    └── OPTIMIZATION.zh-CN.md              # 显存账本、物理天花板归因、负向实验与硬件排坑详解
```

---

## 工程取舍与 270 W 物理天花板

完整显存账本、负向实验与排坑记录见 [`docs/OPTIMIZATION.zh-CN.md`](docs/OPTIMIZATION.zh-CN.md)（[English](docs/OPTIMIZATION.md)）：

- **为何 `v0.4.0` 逆转了 `v0.3.0` 被淘汰的 `HostKV Offload`**：上游单副本宿主池导致跨路 GPU 走 QPI 远程读内存，引起 `-22% ~ -24%` 冷预填回退。引入**双岛 NUMA 本地镜像（`mbind=True`）+ NV12 1/2 拆分 gather + $O(N)$ GPU 去重**后，HostKV 不仅反超上游 **`+12.0% ~ +19.4%`**（32K 达 `14,525 tok/s`），更将活跃 KV 容量扩大 3 倍至 **`3.46M–7.64M` tokens**。
- **为何选用 `VLLM_HIER_V9_AR_DTYPE=int6` 而非 `fp4_moe`**：4-bit E2M1 量化 MoE 输出在 `C=32` 下仅节省 `<0.5 ms/步`，但长上下文 passkey 存在退化风险（`32×155K` 曾落至 `31/32`）。6-bit 紧致 `INT6` 保持 8/8 质量门全绿且短/长上下文实测吞吐持平或反超 `fp4_moe`。
- **270 W 物理天花板**：Broadwell-EP PCIe Gen3 + 4× CMP 170HX 在 `4096` 预填块下已顶满 `270 W` TDP（`13.2–14.5K tok/s`），`C=32` 解码受限于 384 专家 MXFP4 HBM2e 带宽 + 80 次跨岛 INT6/INT8 AllReduce（`~41–55 ms/步`）。

---

## 致谢

本项目直接构建于 [`canoziia/vllm-sm80`](https://github.com/canoziia/vllm-sm80)、[`pora1245/hdlab-vllm-sm80`](https://github.com/pora1245/hdlab-vllm-sm80)（Apache-2.0 SM80 算子库）、[`vLLM`](https://github.com/vllm-project/vllm)、[`LMCache`](https://github.com/LMCache/LMCache) 以及姊妹仓库 [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx) 之上。
