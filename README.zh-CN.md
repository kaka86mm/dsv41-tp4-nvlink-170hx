<p align="center">
  <img src="assets/dsv41/hero-banner.svg" alt="dsv41-tp4-nvlink-170hx v0.9.0 — DeepSeek-V4.1-Flash-1214 双 NV12 TP=4 on 4x CMP 170HX 80GB" width="100%"/>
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
  面向四张 <b>NVIDIA CMP 170HX 80GB</b>（<b>270 W</b> 功限）的生产级 <b>Dual-NV12 TP=4</b> 部署栈、<b>77/77 全零局部溢出 SM80 定制算子栈（55 个启用 + 22 个环境变量关闭；73/77 STACK:0,LOCAL:0 + 4/77 coal_v2 STACK:16,LOCAL:0；另含 10 个独立验证核 = 87/87）</b>与 24 个只读 Overlay 套件，运行官方未魔改 <b>DeepSeek-V4.1-Flash-1214</b>（<code>MXFP4/FP8 · 1M 上下文 · DSpark k=5 · 原生视觉</code>）。<br/>
  基于 <a href="https://github.com/canoziia/vllm-sm80">canoziia/vllm-sm80</a> 零镜像重建 —— <b>冷预填四档全线破纪录达 15.80K</b>（<code>32K–256K</code> 实测 <b>15,800 / 15,206 / 14,613 / 13,272 tok/s</b>，较 <code>v0.8.1</code> 再涨 <b>+1.53%–+3.00%</b>）；<b>生产短上下文 <code>C=32</code>（<code>T=1.0, p=0.95</code>）历史性破 5,150 且进 36 ms</b>（<b>5,151.8 tok/s @ 35.86 ms/步</b>，<b>+2.96% / -1.07 ms</b>；三档 counting 全破 5,030）；<b>120K <code>C=1</code> 热 TTFT 压至 0.503–0.526 s</b>（<b>-4.2% ~ -15.7%</b>）、<b><code>C=8</code> 热 TTFT 压至 1.524–1.637 s</b>（<b>-3.6% ~ -11.1%</b>），并刷新 <b>120K <code>C=32</code> prose 新高</b>（<b>1,818.0 / 1,749.4 tok/s</b>，<b>-0.72 / -1.60 ms</b>；<code>code</code> 中位步耗时 <b>38.02–38.63 ms</b>）；Dual-NV12 HostKV 提供 <b>3.20M–7.07M 活跃 KV</b>，启动空闲显存 <code>1,155–1,207 MiB/GPU</code>（333K+32×120K 重压静置余 <b><code>447–499 MiB/GPU</code></b>，较 <code>v0.8.1</code> <b>+134 MiB</b>），全程 <code>0</code> 抢占、<code>0</code> OOM、<code>0</code> Xid。
</p>

---

## `v0.9.0` 核心升级（六赛道全栈跃升 —— `15.80K` 冷预填、`5,152 tok/s` 36 ms 内生产 `C=32` 与 500 ms 级 120K `C=1` 热 TTFT）

`v0.9.0` 在保持 `270.00 W` 功限不变的前提下系统性验证了 6 条正交优化赛道（`W1–W6`），将全部 **7 项实测胜出特性** 推入线上生产，对每一条负向/显存受限赛道如实保持默认关闭，并将重压后空闲显存余量提升 **`+134 MiB/GPU`**：

### 七项实测胜出特性（4× CMP 170HX @ `270 W` 零干扰实测验证）
- **W5（2d）— 分组变长预填 Indexer `MqaLogits` + 预取前空分片跳过（`VLLM_DSV41_INDEXER_PREFILL_GROUP=8`, [`overlays/ampere_indexer.py`](overlays/ampere_indexer.py), [`overlays/mqa_logits.py`](overlays/mqa_logits.py), [`verification/verify_indexer_v090.py`](verification/verify_indexer_v090.py)）**：
  - 单 CTA 最多打包 `8` 行变长预填查询（`heads=32`，60K/120K/256K 单请求及 16 请求混合 `rows=1027` + `block_max` 全位级精确 `max_abs = 0.0`），并借助多子块 `_v090_k_gathered` 追踪跳过空 TP 分片上的冗余 `cp_gather`（`261/261` CPU 全过）。
  - GPU-0 冷 L2 A/B：`L=60K` 提速 **`1.478×`**（`7.705 → 5.212 ms`）、`L=120K` 提速 **`1.239×`**（`13.822 → 11.158 ms`），推动**四档冷预填全部创历史新高**（`+1.53% ~ +3.00%`，256K 省 `0.752 s`）。
- **W4 — 单向 `1→3` Engram `V` 宿主广播（`VLLM_DSV41_ENGRAM_V_1TO3_BCAST=1` 仅作用于 `> 2 MiB`, [`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py), [`overlays/engram.py`](overlays/engram.py), [`verification/verify_v090_h2_engram_bcast.py`](verification/verify_v090_h2_engram_bcast.py)）**：
  - 新增 `hier_nv12_bcast_stage1`（`REG:40, STACK:0, LOCAL:0`）与 `hier_nv12_bcast_stage3`（`REG:54, STACK:0, LOCAL:0`），在预填 `M >= 205`（`> hier_h1_max = 2 MiB`）用真正单向 `1→3` Dual-NV12 广播取代 `zero_ + host_all_reduce(bf16)`（4 源 rank 全 `max_abs = 0.0, bd = 0`，4 卡 `M=256..4096` 提速 **`1.13×–1.202×`**，`M=4096: 2,857.03 → 2,532.04 µs`），而解码 `M <= 192` 仍走单核 `H1`。
- **W3 — 寄存器驻留 `HierNv12 v9` INT6 `coal_v2`（QPI-Push + 64-CTA，[`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py), [`verification/verify_v090_hier_v9_coal_v2.py`](verification/verify_v090_hier_v9_coal_v2.py)）**：
  - `VLLM_HIER_V9_INT6_COAL_V2=1, QPI_PUSH=1, MAX_BLOCKS=64, MIN_ROWS=80`：64B 对齐 `192B+16B` 线格式、解耦 RX 与 `v9_ag` 后重叠自有行尾声、`kPushToPeer=true` QPI 推写、独立 `[2][64]` 标志组（`IPC_HEADER_BYTES = 192 KiB`, `seq_h12 = 64`）与边界安全 `advance_seq_v9`（`REG:96, STACK:16, SHARED:4256, LOCAL:0` —— 零局部内存溢出）。
  - 4 卡 Tier-1/Tier-2/40× 错位/40× 交替 CUDA Graph 重放全 `max_diff = 0, bd = 0`：`post(Attn)` 在 `M=96..192` 全胜 `coal_v081(32)`（**`1.011×–1.129×`**，`M=96: 76.74 → 67.99 µs`、`M=128: 89.25 → 84.16 µs`、`M=192: 123.32 → 118.59 µs`），`finalize(MoE)` 在 `M=96..160` 领先 `1.016×–1.036×`，`M <= 64` 保持 `coal_v081(32)`。
- **W2a — 冷 L2 170HX（128-SM）TP=4 Dense `splitk_wide` 调度表（`VLLM_OPT_TP4_SPLITK_WIDE=1`, [`overlays/dsv41_dense_mxfp8.py`](overlays/dsv41_dense_mxfp8.py), [`verification/patch_dense_splitk_wide.py`](verification/patch_dense_splitk_wide.py)）**：
  - 嵌入 **`27` 组冷 L2 实测验证项**（`M=72..192`, `1.015×–1.433×`, `min_cos = 1.0`，最高 `M=112 (1280,8192): 1.433×`），采用严格向上取档查表（未命中立即 `return None`，杜绝 `M=96` 跌入 `112/128` 档）。
- **W2b — 冷 L2 混合 MoE `COLD_W2_CFG=c11`（`VLLM_OPT_TP4_HYBRID_COLD_W2_CFG=c11`, [`overlays/dsv4_mxfp4_decode.py`](overlays/dsv4_mxfp4_decode.py), [`verification/sweep_v090_moe_270w.py`](verification/sweep_v090_moe_270w.py)）**：
  - GPU-0 冷 L2 `BM=32`（`concurrent=1`）扫描将 `(THRESH=6, c11, c11)` 排为**全局第 1**（`5,149.7` vs `v0.8.1` `c11/c2` `5,293.1 µs`：`count` `4/4` 全胜，`code M=128/160` 每层省 `-82.9 / -66.6 µs`，`cos >= 0.999992`）。
- **W1a + W1b — LMCache 块分配上报旁路 + 0-Spill 极小字节扁平 AG（`VLLM_LMCACHE_SKIP_BLOCK_ALLOC_REPORT=1`, `VLLM_HIER_AG_TINY_BYTES=1`, [`overlays/lmcache_mp_connector.py`](overlays/lmcache_mp_connector.py), [`verification/verify_v090_ttft_tinyag.py`](verification/verify_v090_ttft_tinyag.py)）**：
  - `flat_ag_4_bytes`（`REG:40, STACK:0, LOCAL:0`）将 `1..4096 B` AllGather 提速 **`7.46×–8.71×`**（`8 B: 202.04 → 26.16 µs`、`24 B: 165.15 → 18.96 µs`、`256 B: 163.45 → 20.11 µs`）；跳过 EventBus 块分配增量上报将 120K `C=1` 热 TTFT 压至 **`0.503–0.526 s`（`-4.2% ~ -15.7%`）**、`C=8` 热 TTFT 压至 **`1.524–1.637 s`（`-3.6% ~ -11.1%`）**。

### 完整继承 `v0.8.x` + `v0.7.x` + `v0.6.x` + `v0.5.0` + `v0.4.0` + `v0.3.0` 全栈底座

双路 Xeon 服务器搭载 4 张解锁 NVLink 的 CMP 170HX 80GB 会构成**两个 NV12 P2P 孤岛**（NUMA 0：`GPU 0↔1`；NUMA 1：`GPU 2↔3`），跨路 QPI/UPI 不支持 GPU P2P（`can_device_access_peer=0`）。`v0.9.0` 完整继承并叠加强化：

- **`v0.8.0 / v0.8.1` 底座**：`defer_coeff` 反重叠修复（43 层 `CoefficientsMmaBf16` 与 MoE `1.97×` 并发重叠）、全批量 `M >= 1` Dual-NV12 5× 无损分片 Engram（省 `200 MiB/GPU` 全量 `wkv` 缓冲 + 2D `embed` AG）、自适应 `PREFILL_AR_SPLIT_MOE=auto` + `PREFILL_AR_M0=2560`、LMCache 跨块尾差短路（`MAX_GAP_TOKENS=960`）、`out=` 写入契约加固、双写 `_scales_ok()` 缓存与 14 混合宽度桶（`16..192`）。
- **`v0.7.0 / v0.7.1` 40 层延迟混合 MoE 与 `BF16x2` Indexer**：40 层延迟融合（`mul_topk_weights_in_gemm2=False`）+ Mid-M（`M=80..127`）混合 TP=4 MoE 与 `will_use_hybrid()` 跳过冗余对齐 / `_h_fallback_align` fail-closed；位级精确向量化 `BF16x2` Indexer `MqaLogits`（`VLLM_DSV41_MQA_FAST_DECODE=1`, `max_abs = 0.0`）。
- **`v0.6.0 / v0.6.1` Dense 实测表、LMCache 短路与安全 HostKV**：170HX 实测 `KSPLIT_NOBAR` 与 `ksplit_nobarrier_split`（`3.67×–6.10×`）、零显存 `hier_ag_h1_4`（`1.81×–1.92×`）、变长分组 `paged_mqa_logits`（`2.48×`）、LMCache 本地覆盖 `lookup`/`end_session` 短路、`17.6 µs` `nv12_island_barrier`、`model.py` Engram 前提前释放（峰值省 `200 MiB/GPU`）、显式 `VLLM_DSV41_COST_MS_FUSED=tp4` 以及 `VLLM_DSV41_HOST_KV_NVLINK_DECODE=0` 本卡 NUMA 安全解码。
- **`v0.5.0 / v0.4.0 / v0.3.0` 核心**：`HierNv12 H2_INT6` 6-bit 紧致预填 AR（`1.16–1.18×` vs `H2_INT8`, `bd == 0`）、Dual-NV12 NUMA 本地双镜像 HostKV（每岛 `5.28 GiB`, `1.50 GB` GPU 预算提供 **`3,200,655–7,072,416` 活跃 KV** + 零 miss 早退 + 零同步 `gather_dev`）、混合占用 `BM=64` BF16-TC MoE、5 核 IEEE-754 认证精确 TP 本地异步 `top_p/top_k` + Track E `T > 0` 概率采样与分块 AG、动态 YOCO skip-tail、共享 `INT8-g128` Marlin `lm_head`、分段预填图及零显存 HDLAB `_ext` 句柄复用。

<p align="center">
  <img src="assets/dsv41/architecture.svg" alt="Dual-NV12 TP=4 v0.9.0 架构图" width="100%"/>
</p>

---

## 实测性能（`v0.9.0` — `DeepSeek-V4.1-Flash-1214`）

<p align="center">
  <img src="assets/dsv41/bench-zh.svg" alt="DeepSeek-V4.1-Flash-1214 Dual-NV12 TP=4 v0.9.0 基准对比" width="100%"/>
</p>

> [!NOTE]
> **测试平台与口径**：双路 Intel Xeon E5-2687W v4（48 线程，499 GiB 内存）+ **4× NVIDIA CMP 170HX 80GB**（`122/128/128/124` SM，`79.30 GiB` 可用显存，`4× PCIe Gen3 x16`，Dual-NV12 `48/48 @ 25 GB/s`，**`270 W` 功限**，默认 V/F，`0 µs` 降频）。官方未改权重 **`DeepSeek-V4.1-Flash-1214`**，`1M` 上下文，`DSpark k=5`，`HostKV=1`（`VLLM_KV_CACHE_MEMORY=1500000000` → `3.20M–7.07M` 活跃 KV，`HOST_KV_NVLINK_DECODE=0`），`DEFER_COEFF_FIX=1`，`ENGRAM_HIER_SHARDED=1`（`SHARDED_MIN_M=1`, `hier_bf16`, `V_EXACT_BF16=1`, `V_1TO3_BCAST=1`），`HIER_V9_INT6_COAL_V2=1`（`QPI_PUSH=1, MAX_BLOCKS=64, MIN_ROWS=80`），`HIER_AG_TINY_BYTES=1`，`HYBRID_MOE=1`（`THRESH=6, COLD_W13_CFG=c11, COLD_W2_CFG=c11`），`OPT_TP4_SPLITK_WIDE=1`，`INDEXER_PREFILL_GROUP=8`，`PREFILL_AR_SPLIT_MOE=auto` + `M0=2560`，`LMCACHE_SKIP_LOCAL_MAX_GAP_TOKENS=960` + `SKIP_BLOCK_ALLOC_REPORT=1`，全程 `running=0->0, ext_fin=0` 零干扰实测（`max_tokens=500`）。以下 `v0.9.0` 数据逐字来自 [`benchmarks/results/tp4-270w-1214-v090-track-e-steady.jsonl`](benchmarks/results/tp4-270w-1214-v090-track-e-steady.jsonl)、[`benchmarks/results/tp4-270w-1214-v090-longctx-120k.jsonl`](benchmarks/results/tp4-270w-1214-v090-longctx-120k.jsonl) 与 [`benchmarks/results/tp4-270w-1214-v090-prefill-exact.json`](benchmarks/results/tp4-270w-1214-v090-prefill-exact.json)。

### 1. 短上下文解码（`v0.9.0`, `NVLINK_DECODE=0`, `max_tokens=500`, `r0=0, r1=0, ext_fin=0`）—— 生产 `p=0.95` `C=32` 破 5,150 tok/s 且进 36 ms！

| 负载 | 并发 `C` | **`T=0.0, top_p=1.00`**（tok/s / step） | **`T=1.0, top_p=1.00`**（tok/s / step） | **`T=1.0, top_p=0.95`**（tok/s / step） | `est_acc`（`p=0.95`）\* | 关键变化（vs `v0.8.1` / `v0.8.0`） |
|---|---:|---:|---:|---:|---:|---|
| **`counting`** | 1 | `614.0`（`9.57 ms`） | **`604.4`（`9.73 ms`）** | **`597.6`（`9.83 ms`）** | 5.88 | 三档全稳 9.9 ms 内，`0` 突发合并 |
| **`counting`** | 8 | **`2,703.3`（`17.25 ms`）** | `2,558.8`（`18.22 ms`） | **`2,602.0`（`17.91 ms`）** | 5.88 | `p=0.95` 较 `v0.8.1` **`+1.93%`（`-0.34 ms`）** |
| **`counting`** | **32** | `5,030.1`（`36.64 ms`） | `5,031.7`（`36.74 ms`） | **`5,151.8`（`35.86 ms`）** | 5.81 | **生产 `p=0.95` 破 5,150 & 进 36 ms！**较 `v0.8.1` **`+2.96%`（`-1.07 ms`）**，较 `v0.8.0` **`+4.26%`** |
| **`code`** | 1 | `465.8`（`9.94 ms`） | **`425.7`（`10.12 ms`）** | **`440.2`（`10.14 ms`）** | 4.46 | `p=0.95` **`+14.61%`**，三档步耗时全降 `-0.02 ~ -0.03 ms` |
| **`code`** | 8 | `1,682.3`（`21.51 ms`） | **`1,460.3`（`22.73 ms`）** | **`1,447.3`（`23.07 ms`）** | 4.17 | `p=0.95` **`+5.39%`（`-0.53 ms`）**，`T=1,p=1` **`-0.71 ms`** |
| **`code`** | **32** | `3,355.3`（`42.49 ms`） | `2,807.7`（`47.24 ms`） | `2,815.2`（`47.28 ms`） | 4.13 | `p=0.95` 均值 **`-0.16 ms`** / 中位数 **`-0.53 ms`** vs `v0.8.1` |
| **`prose`** | 1 | **`277.6`（`9.47 ms`）** | `248.1`（`9.41 ms`） | `262.5`（`9.57 ms`） | 2.51 | 三档步耗时全降 `-0.02 ~ -0.28 ms`（`9.41–9.57 ms`） |
| **`prose`** | 8 | `1,032.0`（`20.19 ms`） | **`962.8`（`20.48 ms`）** | `945.9`（`21.22 ms`） | 2.50 | `T=1,p=1` **`+5.91%`（`-0.49 ms`）**，`p=0.95` **`-0.41 ms`** |
| **`prose`** | **32** | `2,164.6`（**`35.31 / med 34.94 ms`**） | `1,957.4`（**`36.21 / med 35.82 ms`**） | `1,951.4`（`37.08 / med 36.20 ms`） | 2.27 | `T=0` **`-0.44 ms`**，`T=1,p=1` **`-0.24 ms`**（`17/27` 步耗时胜出） |

*\*关于 `est_acc` 与 SSE 突发聚合说明：DSpark `k=5` 单步理论上限为 `k+1 = 6.0` tokens；`bench_track_e_steady.py` 与 `bench_longctx_decode.py` 会在 2.5 ms 客户端聚簇发生合并时打印 `[WARN: acc>6.0; SSE 2.5ms burst-merge]`；本次 **`39/39`** 点位全部零告警。*

### 2. 120K 满槽纯并发解码（`32 × 119.9K = 3.84M` 独立前缀，`99.74–99.93%` 命中，`max_tokens=500`，`run0=0.0`，`0` 抢占）—— 500 ms 级 `C=1` 热 TTFT 与 `prose C=32` 新高！

| 负载 | 并发 `C` | 采样参数 | **聚合吞吐（tok/s）** | 单路速度（tok/s） | 步耗时 Mean / Med（ms） | **热 TTFT（s）** | **TTFT 相对 `v0.8.1`** | `est_acc` | **相对 `v0.8.1`** | **相对 `v0.8.0`** |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`counting`** | 1 | `T=1.0, p=0.95` | `535.6` | `535.6` | `10.98 / 10.98` | **`0.503`** | **`-0.048 s (-8.7%)`** | 5.88 | `-0.63%` | **`+1.23%`** |
| **`code`** | 1 | `T=1.0, p=0.95` | `323.3` | `323.3` | **`10.74 / 10.72`** | **`0.503`** | **`-0.022 s (-4.2%)`** | 3.47 | `-10.52%`（`-0.25 ms`） | **`+1.00%`** |
| **`prose`** | 1 | `T=1.0, p=0.95` | **`250.1`** | **`250.1`** | `10.69 / 10.72` | **`0.526`** | **`-0.098 s (-15.7%)`** | 2.67 | **`+4.30%`** | `-2.00%`（`-0.64 ms`） |
| **`counting`** | 8 | `T=1.0, p=0.95` | `2,180.6` | `272.6` | `21.34 / 21.33` | **`1.524`** | **`-0.191 s (-11.1%)`** | 5.88 | `-0.12%` | `-0.42%` |
| **`code`** | 8 | `T=1.0, p=0.95` | `1,055.1` | `131.9` | `23.82 / 23.13` | **`1.627`** | **`-0.061 s (-3.6%)`** | 3.14 | `-0.39%` | `-2.85%` |
| **`prose`** | 8 | `T=1.0, p=0.95` | `838.8` | `104.8` | `23.79 / 23.45` | **`1.637`** | **`-0.150 s (-8.4%)`** | 2.49 | `-0.39%` | `-0.44%` |
| **`counting`** | **32** | **`T=0.0, p=1.00`** | **`4,036.9`** | **`126.2`** | `46.01 / 45.88` | `7.269`† | `+2.522 s`† | 5.88 | `-0.93%` | **`+1.93%`** |
| **`counting`** | **32** | **`T=1.0, p=0.95`** | `3,987.6` | `124.6` | `46.55 / 46.52` | **`4.539`** | **`-0.077 s (-1.7%)`** | 5.88 | `-1.25%` | **`+1.63%`** |
| **`code`** | **32** | **`T=0.0, p=1.00`** | `2,276.1` | `71.1` | **`44.53 / 38.02`** | **`4.823`** | **`-0.189 s (-3.8%)`** | 3.18 | `-1.35%`（**`-0.47/-0.66 ms`**） | **`+1.35%`** |
| **`code`** | **32** | **`T=1.0, p=0.95`** | `2,096.7` | `65.5` | **`45.70 / 38.63`** | **`4.801`** | `-0.010 s (-0.2%)` | 3.00 | `-0.98%`（**`-0.88/-1.64 ms`**） | **`+0.34%`** |
| **`prose`** | **32** | **`T=0.0, p=1.00`** | **`1,818.0`** | **`56.8`** | **`43.27 / 38.55`** | **`4.975`** | `-0.031 s (-0.6%)` | 2.47 | **`+0.96%`（`-0.72/-0.70 ms`）** | **`+3.92%`** |
| **`prose`** | **32** | **`T=1.0, p=0.95`** | **`1,749.4`** | **`54.7`** | **`40.45 / 39.37`** | `4.919` | `+0.399 s` | 2.21 | **`+3.17%`（`-1.60/-0.13 ms`）** | **`+3.91%`** |

*†`counting C=32 T=0.0` 是 `C=8` 后首个 `C=32` 批次，含一次性冷 KV 表热身毛刺（`7.269 s`）；后续全部 `C=32` 批次均稳定在 `4.539–4.975 s`。*

### 3. 精确冷预填（`cached_tokens=0`, `running=0->0`, `ext_fin=0`, `HostKV=1`）—— 4/4 全线创历史新高（峰值 `15.80K`）！

| 场景 | Prompt Tokens | `v0.7.0`（冷机） | `v0.8.0` | `v0.8.1` | **`v0.9.0`** | **TTFT (s)** | **相对 `v0.8.1`** | **相对 `v0.8.0` / `v0.7.0`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **32K 冷预填**（`c=1`） | 44,421 | 14,980.2（`2.965 s`） | 15,090.35（`2.943 s`） | 15,562.29（`2.854 s`） | **15,800.13** | **`2.811 s`** | **`+1.53%`（`-0.043 s`）** | **`+4.70%`** / **`+5.47%`** |
| **64K 冷预填**（`c=1`） | 86,278 | 14,540.0（`5.934 s`） | 14,444.10（`5.974 s`） | 14,941.20（`5.775 s`） | **15,205.98** | **`5.674 s`** | **`+1.77%`（`-0.101 s`）** | **`+5.27%`** / **`+4.58%`** |
| **128K 冷预填**（`c=1`） | 172,519 | 13,802.1（`12.499 s`） | 13,866.13（`12.442 s`） | 14,377.82（`11.999 s`） | **14,612.71** | **`11.806 s`** | **`+1.63%`（`-0.193 s`）** | **`+5.38%`** / **`+5.87%`** |
| **256K 冷预填**（`c=1`） | 332,538 | 12,432.3（`26.748 s`） | 12,353.52（`26.919 s`） | 12,884.92（`25.808 s`） | **13,271.73** | **`25.056 s`** | **`+3.00%`（`-0.752 s`）** | **`+7.43%`** / **`+6.75%`** |

### 4. 质量、精度与稳定性门禁
- **SM80 核资源审计（`cuobjdump -res-usage`）**：全部 **`77/77`** 个编译定制 SM80 算子栈核（**55 个启用** + **22 个环境变量关闭**；**`73/77` `STACK:0, LOCAL:0`** + `4/77` `v0.9.0` `coal_v2` `STACK:16, LOCAL:0` → **`77/77` 全零局部内存溢出**；线上 `hostshm_hier_nv12_379c33215f.so` `60/60` `LOCAL:0`）外加 **`10`** 个独立负向验证核 = **`87/87` 零局部溢出**。
- **自动化验证套件**：全部 **`35/35` 宿主机独立 CPU 自检套件**（`verification/` 34 项 + `benchmarks/stress_32way_longctx.py --selftest`，另含容器内 `test_yoco_skip_tail.py` 共 36 项）开箱即跑全绿，并完成全部 `v0.9.0` GPU-0 与 4 卡实机验证套件。
- **线上生产门禁（`benchmarks/verify_1214_gates.py`）**：**`8/8` 全过**（`T=1.0` 思考+数学 `0.28 s`、并行 3-Tool Calling `0.43 s` 与多轮合成 `0.33 s`、严格 JSON `0.21 s`、原生视觉 `carrots.jpeg` `0.44 s`、147K 冷预填 Needle **`10.08 s / 14,585 tok/s`** [启动初测 **`9.98 s / 14,738 tok/s`**]、147K 热复用 **`0.71 s / 99.6%`** [初测 `0.68 s`]、Seeded `T=1.0` `exact_match=True len=234` + `5/5` 确定性压测 `ALL_EQUAL: True`）。
- **硬件健康**：启动空闲显存 **`1,155–1,207 MiB/GPU`**（`Graph capturing`: `1.38–1.40 GiB`, `41 s`），`333K + 32×120K` 重压静置后余 **`447–499 MiB/GPU`**（较 `v0.8.1` **`+134 MiB/GPU`**），**`0` OOM / `0` 抢占 / `0` vLLM `ERROR/Traceback` / `0` LMCache `Session not found` / `0` 粘性 NV12 / `0` Xid**，**`48/48` NVLink Active（全程 `+0` 恢复错误；压测期仅 Link-6 偶发 ECC replay `+1/+71`、CRC `+0/+5`）**，`270.00 W` 功限不变。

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

# 4. 一键启动 LMCache（64 GiB L1 + 120 GiB L2 LRU）+ vLLM TP4 v0.9.0 全栈
bash ops/start-tp4.sh

# 5. 等待约 10 分钟完成权重加载与 CUDA Graph 捕获后运行 8/8 线上质量门禁
VLLM_BASE_URL=http://127.0.0.1:8000 VLLM_API_KEY=<your-key> \
  python3 benchmarks/verify_1214_gates.py

# 可选：本地零 GPU 运行全部 35 项宿主机独立 CPU 自检
python3 - <<'PY'
import glob, re, subprocess, sys
scripts = [p for p in sorted(glob.glob("verification/*.py"))
           if re.search(r"add_argument\([^)]*--cpu-selftest", open(p).read(), re.S)]
for s in scripts:
    subprocess.run([sys.executable, "-B", s, "--cpu-selftest"], check=True)
subprocess.run([sys.executable, "-B", "benchmarks/stress_32way_longctx.py", "--selftest"], check=True)
print(f"ALL {len(scripts) + 1}/{len(scripts) + 1} STANDALONE HOST CPU SELFTESTS PASSED")
PY
```

---

## 仓库目录结构

```text
dsv41-tp4-nvlink-170hx/
├── README.md                              # 英文主说明与 v0.9.0 基准表
├── README.zh-CN.md                        # 简体中文说明与全量基准
├── CHANGELOG.md                           # 版本记录（v0.1.0 – v0.9.0）
├── LICENSE                                # Apache License 2.0
├── NOTICE                                 # 上游归属声明（canoziia、pora1245/hdlab、vLLM、LMCache）
├── assets/dsv41/                          # Hero 横幅、拓扑图与中英文基准 SVG（v0.9.0，CoreText 0 重叠）
├── kernels/
│   ├── build.sh                           # 一键 4 库 SM80 源码构建 + 严格 0-spill ptxas 门禁
│   ├── hostkv_sm80_kernels.cu             # Dual-NV12 HostKV gather/dedup/零miss早退/gather_dev/岛内屏障（10 __global__ / 9 C exports）
│   ├── tp_local_topp_sm80.cu              # 认证 TP 本地异步 top_p/top_k（5 个 0-spill 核）
│   ├── mxfp4_bf16tc_sm80.cu               # 混合占用率 BF16-TC MoE + sm80_align_hybrid_tp4 + 带重叠守卫 w2 reduce（22 个 0-spill 核）
│   └── hdlab_sm80/                        # 最小化 Apache-2.0 SM80 子集（pora1245/hdlab-vllm-sm80 + _ext ABI）
├── overlays/
│   ├── SHA256SUMS                         # 全部 24 个只读 Python overlay 校验和
│   ├── dsv4_mxfp4_decode.py               # defer_coeff 重叠 + 双写缓存 _scales_ok + 40 层延迟混合 MoE（THRESH=6, c11/c11）
│   ├── engram.py / model.py               # Dual-NV12 5x 分片 Engram（M>=1 + >2 MiB 单向 1->3 广播）+ SPLIT_MOE=auto + M0=2560
│   ├── host_shm_all_reduce.py             # HierNv12 v8.1 + v9 coal_v2（QPI push, 64 CTAs, 0 B local spill）+ flat_ag_4_bytes + bcast + H2_INT6 + ag_h1
│   ├── dsv41_dense_mxfp8.py               # 170HX 实测 TP=4 KSPLIT_NOBAR（M<=64）+ 27 项冷 L2 splitk_wide（M=72..192, 严格 return None）
│   ├── ampere_indexer.py / mqa_logits.py  # BF16x2 解码 + 分组变长预填（group=8）+ _v090_k_gathered + 变长分组 + C=1 行分片 + ag_h1
│   ├── lmcache_mp_connector.py / lmcache_mq.py # LMCache 本地覆盖 + MAX_GAP=960 + SKIP_BLOCK_ALLOC_REPORT=1 + L2 封顶
│   ├── marlin_utils_fp8.py / attention.py # 零显存 cublasLt _ext + 全路径 out= 写入契约守卫
│   ├── host_kv_offload.py                 # NUMA 双镜像 + NV12 预填拆分 + 本卡安全解码 + 零同步 gather_dev + 岛内屏障
│   ├── model_runner.py / model_state.py   # 认证 TP 本地异步 top_p/top_k + prob_sample + 动态 YOCO skip-tail
│   ├── dsv41_measured_policy.py / dflash_speculator.py / row_shard.py / cudagraph_utils.py
│   └── cuda_communicator.py / ampere_mhc.py / mhc.py / marlin_moe.py / dspark.py / dspark_fp8_head.py
├── ops/
│   ├── env.example                        # 脱敏的 v0.9.0 生产环境变量模板
│   ├── start-tp4.sh                       # 一键启动脚本（24 overlays + 4 编译库 + lmcache 就绪失败退出）
│   └── cap-refresh.sh                     # 270W 功限持久化脚本
├── verification/                          # v0.3–v0.9.0 全量补丁、扫描与校验套件（34 项宿主机 CPU 自检）
├── benchmarks/
│   ├── verify_1214_gates.py               # 8/8 线上质量门禁（147K Needle、视觉、并发 Tool、确定性）
│   ├── bench_longctx_decode.py            # 32×120K 独立前缀纯并发解码 + 热 TTFT 基准（含 SSE 聚簇告警）
│   ├── stress_32way_longctx.py            # 32 路长上下文零排队/Passkey/零抢占压测工具
│   ├── bench_track_e_steady.py            # 27 点 (t0, t1] 短上下文稳态 A/B 基准（含 SSE 聚簇告警）
│   └── results/                           # summary.json 及提交的 v0.3.0 – v0.9.0 原始 JSON/JSONL
└── docs/
    ├── OPTIMIZATION.md                    # 英文全量工程账本、双屋顶模型与负向实验（v0.1–v0.9.0）
    └── OPTIMIZATION.zh-CN.md              # 显存账本、物理天花板归因、负向实验与硬件排坑详解（v0.1–v0.9.0）
```

---

## 工程取舍与 270 W 物理天花板

完整显存账本、负向实验与排坑记录见 [`docs/OPTIMIZATION.zh-CN.md`](docs/OPTIMIZATION.zh-CN.md)（[English](docs/OPTIMIZATION.md)）：

- **为何 `v0.9.0` 同步刷新 4/4 冷预填纪录、推破 `5,150 tok/s`（36 ms 内）生产 `C=32` 并净增 `+134 MiB/GPU` 显存余量**：分组变长预填 Indexer（`PREFILL_GROUP=8`, GPU-0 `1.24–1.48×`）叠加单向 `1→3` Engram `V` 宿主广播（`> 2 MiB`, `1.13–1.20×`）将四档冷预填推至 **`15,800 / 15,206 / 14,613 / 13,272 tok/s`**；`coal_v2` QPI-push 64-CTA INT6 解码通信（`M >= 80`）、27 项冷 L2 `splitk_wide` 调度表（严格 `return None`）与 `BM=32` 混合 MoE `COLD_W2_CFG=c11` 将生产 `counting C=32 p=0.95` 推至 **`5,151.8 tok/s`（`35.86 ms`）**、120K `prose C=32` 刷新至 **`1,818.0 / 1,749.4 tok/s`**；`flat_ag_4_bytes`（`7.46–8.71×`）+ `SKIP_BLOCK_ALLOC_REPORT=1` 将 120K `C=1/C=8` 热 TTFT 压至 **`0.503–0.526 s` / `1.524–1.637 s`**；同时保持负向/占显存赛道（`W6`, `2c`）关闭并将 `VLLM_KV_CACHE_MEMORY` 设为 `1500000000`（`3.20M–7.07M` 活跃 KV），使重压静置后空闲显存增至 **`447–499 MiB/GPU`**。
- **为何必须显式设置 `VLLM_DSV41_COST_MS_FUSED=tp4`（既不能是 `tp4_nv12` 也不能是 `0`）**：设 `0` 会覆盖 `VLLM_DSV41_OPT_PROFILE=auto` 退回单卡 `COST_MS_BASE`（`prose C=32` 回退 `-11.6%`），而更平缓的 `tp4_nv12` 会使 `prose C=32` 过度投机（`-4.5%`）；显式指定 `tp4` 可将 `prose C=32` 锁定在统一 `k=2` 满图（`v0.9.0` 稳在 `35.31–37.08 ms`）。
- **270 W 物理天花板**：Broadwell-EP PCIe Gen3 + 4× CMP 170HX 在 `4096` 预填块下已顶满 `270 W` TDP（32K–64K `15.2–15.8K tok/s`、128K `14.6K`、256K `13.3K`），`C=32` 解码在 384 专家 MXFP4 HBM2e 带宽 + 80 次跨岛合并 `INT6` AllReduce 屋顶内推进至短上下文生产 `p=0.95` **`5,152 tok/s`（`35.86 ms`）**与 120K **`4,037 / 3,988 tok/s`（`46.01–46.55 ms`）**。

---

## 致谢

本项目直接构建于 [`canoziia/vllm-sm80`](https://github.com/canoziia/vllm-sm80)、[`pora1245/hdlab-vllm-sm80`](https://github.com/pora1245/hdlab-vllm-sm80)（Apache-2.0 SM80 算子库）、[`vLLM`](https://github.com/vllm-project/vllm)、[`LMCache`](https://github.com/LMCache/LMCache) 以及姊妹仓库 [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx) 之上。
