<p align="center">
  <img src="assets/dsv41/hero-banner.svg" alt="dsv41-tp4-nvlink-170hx v0.8.1 — DeepSeek-V4.1-Flash-1214 双 NV12 TP=4 on 4x CMP 170HX 80GB" width="100%"/>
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
  基于 <a href="https://github.com/canoziia/vllm-sm80">canoziia/vllm-sm80</a> 零镜像重建 —— <b>冷预填全线刷新至 15.56K</b>（<code>32K–256K</code> 实测 <b>15,562 / 14,941 / 14,378 / 12,885 tok/s</b>，较 <code>v0.8.0</code> 再涨 <b>+3.1%–+4.3%</b>）；<b>短上下文 <code>C=32</code> 三档 counting 全线破 5K</b>（含生产采样 <code>p=0.95</code> 首破 5K 达 <b>5,003.7 tok/s</b>，<code>T=0/T=1</code> 达 <b>5,069.0 / 5,066.8 tok/s</b> @ <code>36.47–36.93 ms</code>；code <b>3,399.1 / 2,829.4</b>；prose <b>2,178.7</b>）；满 <b>32 × 120K</b>（<code>3.84M</code> 独立前缀、<code>99.74–99.93%</code> 命中）并发解码<b>历史性突破 4,000 tok/s</b>（counting <b>4,074.8 / 4,038.0 tok/s</b> @ <code>45.74–46.00 ms</code>、code <b>2,307.3 / 2,117.5</b>、prose <b>1,800.8 / 1,695.6</b>），同时将 120K <code>C=32</code> 热 TTFT 压降 <b>-16.4% ~ -20.2%</b>（<code>4.52–5.01 s</code>）、<code>C=1</code> 热 TTFT 降 <b>-14.5% ~ -26.1%</b>（<code>0.525–0.624 s</code>）；Dual-NV12 HostKV 提供 <b>3.46M–7.64M 活跃 KV</b>，启动空闲显存 <code>1,059–1,111 MiB/GPU</code>，全程 <code>0</code> 抢占、<code>0</code> OOM、<code>0</code> Xid。
</p>

---

## `v0.8.1` 核心升级（深度审查全量加固 + `15.5K` 冷预填、生产 `p=0.95` 破 5K 与 `120K` 破 4K）

`v0.8.1` 彻底闭环了 `v0.8.0` 三视角源码/内核/图表审计发现的 **全部 6 项 P1 及关键 P2 隐患**，并落地 **3 项零显存开销、低风险实测提速**，在冷预填（**`+3.13% ~ +4.30%`**）、短上下文 `C=32` 生产 `p=0.95`（**`5,003.7 tok/s`**）、`C=1/C=8` 解码以及 **`6/6`** 全部 120K `C=32` 档位（**`4,074.8 / 4,038.0 tok/s`**，热 TTFT **`-16.4% ~ -20.2%`**）全面创历史新高：

### 三项实测性能收益（4× CMP 170HX @ `270 W` 零干扰实测验证）
- **Engram 分片全批量解锁（`VLLM_DSV41_ENGRAM_SHARDED_MIN_M=1`, [`overlays/engram.py`](overlays/engram.py), [`verification/verify_v080_engram_nv12.py`](verification/verify_v080_engram_nv12.py)）**：
  - 4 卡跨 `M ∈ {1, 4, 6, 8, 16, 24, 32, 40, 48, 96, 192, 4096}` 交叉点扫描证实：位级无损 BF16 `sharded[hier_exact]`（`max_abs = 0.0`, `bd = 0`）在**每一个 `M`** 均以 **`2.97×–5.18×`** 击败 `FULL_AG`（`M=1: 119.81 → 26.99 µs [4.44×]`，`M=6 [C=1 k=5]: 155.44 → 35.25 µs [4.41×]`，`M=32: 209.39 → 55.60 µs [3.77×]`，`M=4096: 14,463.64 → 2,790.40 µs [5.18×]`）。
  - 将 `SHARDED_MIN_M` 从 `48 → 1` 下探后，`C=1..8` 每步省 `-186 ~ -308 µs`（`counting C=8 T=0: +6.63% / -1.36 ms`；`prose C=8 T=0: +5.36%`；`120K C=1` 三类负载全部压入 `11 ms` 内达 `10.58–10.99 ms`）。
- **自适应 `VLLM_DSV41_PREFILL_AR_SPLIT_MOE=auto`（[`overlays/model.py`](overlays/model.py), [`verification/patch_v080_prefill_m0.py`](verification/patch_v080_prefill_m0.py)）**：
  - 在生效自定义 `PREFILL_AR_M0=2560` 的大块（`M >= 2816`）保持 MoE 不拆分（`False`），在 `m0` 回退原生 `((M // 3) // 64) * 64` 的中块/尾块（`1024 <= M < 2816`）自动恢复拆分重叠（`True`）。
  - 叠加 `ENGRAM_SHARDED_MIN_M=1` 将**全部 4 档冷预填较 `v0.8.0` 再推高 `+3.13% ~ +4.30%`**：`32K` **`15,562 tok/s`**、`64K` **`14,941 tok/s`**、`128K` **`14,378 tok/s`（破 12 秒）**、`256K` **`12,885 tok/s`（破 26 秒，省 `1.11 s`）**。
- **可选 LMCache 跨块尾差短路（`VLLM_LMCACHE_SKIP_LOCAL_MAX_GAP_TOKENS=960`, [`overlays/lmcache_mp_connector.py`](overlays/lmcache_mp_connector.py), [`verification/patch_lmcache_shortcircuit.py`](verification/patch_lmcache_shortcircuit.py)）**：
  - 代码默认 `0`（关闭，上界钳制为 `chunk_sz - 1`），生产模板配置 `960`。当本地 GPU+HostKV 命中 `num_computed_tokens >= chunk_sz` 且距 `max_possible_ret` 仅剩 `<= max_gap` 个跨块尾差 token 时，直接跳过冗余整提示 ZMQ/NVMe `lookup` 与 `end_session`，同时只将已完整块 `(num_computed_tokens // chunk_sz) * chunk_sz` 记为已存，保证跨界新块在预填后异步回存不丢缓存。
  - 实测将 **120K `C=32` 热 TTFT 缩短 `-0.93 ~ -1.14 s`（`-16.4% ~ -20.2%`，压至 `4.52–5.01 s`）**，**`C=1` 热 TTFT 缩短 `-14.5% ~ -26.1%`（`0.525–0.624 s`）**，且 **`0` 条 `Session not found` 告警**。

### `v0.8.0` 深度审查全量加固（全部 6 项 P1 + 关键 P2）
- **P1-1（`overlays/host_shm_all_reduce.py`, `verification/patch_v080_hier_v9_coalesced.py`）**：移除 `hier_v9_h1_int6_t2_post_collapse` 中 `t2_gen = gen | 0x80000000u` bit-31 隔离、改用共享单调 `gen`（杜绝 `2^31` 回绕与 `h1_int8_fd` 混叠）；在 `hier_v9_launch` 补齐 `kQMode == 4 || 5` 显式 `kRowQ = V9_Q6_COAL_ROW_BYTES` 分支与 `else` 守卫；`_gpu_main()` 默认对齐 `VLLM_HIER_V9_FLAT_INT6=0`。复测 `ptxas -v` **4/4 `0 B stack / 0 B spill`**，4 卡 `40×` 错位与 `40×` CUDA Graph 重放全 `bd = 0`。
- **P1-2（`overlays/marlin_utils_fp8.py`, `overlays/attention.py`, [`verification/patch_v081_out_safety.py`](verification/patch_v081_out_safety.py), [`verification/verify_v081_hardening.py`](verification/verify_v081_hardening.py)）**：在 `hdlab_bf16_mm_lt_nt`（`not use_out` 非 16B 对齐且 `_m_pad == m`）、`apply_mxfp8_marlin_linear`（`marlin_gemm` 回退）与 `DeepseekV4Attention._wo_b_proj`（`res.data_ptr() != out.data_ptr()`）全面加固 `out=` 写入契约。
- **P1-3 + P2-2 + P2-4（`overlays/dsv4_mxfp4_decode.py`, `verification/patch_tp4_hybrid_moe.py`）**：eager `_scales_ok()` 单次宿主同步同时填充 `(ptr, 254)` 与 `ptr`（`<= 128`）双缓存项，捕获期未命中则 `warning_once` 告警（线上 `0` 次触发），修正误导性的 `"keeps the Marlin path"` 文案，并修复 `--output`/`--dst` 无变更时的跳过写文件 bug。
- **P1-5 + P2-3（`overlays/engram.py`, `verification/patch_v080_engram_nv12.py`, `verification/verify_v080_engram_nv12.py`）**：捕获期 `nccl_bcast` 回退在 `_ampere_ar` 与 `hostshm_comm` 双分支统一强制精确 BF16（`use_int8=False`），补齐 `_FakeCudaTensor` 包装 `kv_shard`、`tp_rank=3` 捕获单测与 `--bench-ms` CLI 扫描参数。
- **P1-4 / P1-6 / P2-5 / P2-7（SVG、基准脚本与运维）**：重绘 `bench-en.svg` / `bench-zh.svg`（`Δy >= 16 px` + 真实数据比例柱宽，全部 4 张 SVG 经 CoreText `kCTLineBoundsUseGlyphPathBounds` 验证 **0 字形重叠、0 越界**）；在 `bench_track_e_steady.py` 与 `bench_longctx_decode.py` 增加 `[WARN: acc>6.0; SSE 2.5ms burst-merge]` 告警；在 `ops/start-tp4.sh` 增加 `lmcache-server` 就绪超时失败退出；修正 `kernels/build.sh` HostKV 横幅（`10 __global__ defs / 9 C exports`）。

### 完整继承 `v0.8.0` + `v0.7.x` + `v0.6.x` + `v0.5.0` + `v0.4.0` + `v0.3.0` 全零溢出底座

双路 Xeon 服务器搭载 4 张解锁 NVLink 的 CMP 170HX 80GB 会构成**两个 NV12 P2P 孤岛**（NUMA 0：`GPU 0↔1`；NUMA 1：`GPU 2↔3`），跨路 QPI/UPI 不支持 GPU P2P（`can_device_access_peer=0`）。`v0.8.1` 完整继承并叠加强化：

- **`v0.8.0` 四大正交赛道**：`defer_coeff` 反重叠修复（43 层 `CoefficientsMmaBf16` 与 MoE `1.97×` 并发重叠）、Dual-NV12 5× 无损分片 Engram（省 `200 MiB/GPU` 全量 `wkv` 缓冲 + 2D `embed` AG）、0-spill 合并 `13×uint4` `HierNv12 v9` INT6 解码通信（`1.015×–1.065×`, `bd = 0`）与冷 L2 实测 Hybrid MoE `THRESH=6 + COLD_W13_CFG=c11`（`-96 µs/层`）+ `PREFILL_AR_M0=2560` + 14 混合宽度桶（`+112, 144, 176`）。
- **`v0.7.0 / v0.7.1` 40 层延迟混合 MoE 与 `BF16x2` Indexer**：40 层延迟融合（`mul_topk_weights_in_gemm2=False`）+ Mid-M（`M=80..127`）混合 TP=4 MoE 与 `will_use_hybrid()` 跳过冗余对齐 / `_h_fallback_align` fail-closed；位级精确向量化 `BF16x2` Indexer `MqaLogits`（`VLLM_DSV41_MQA_FAST_DECODE=1`, `max_abs = 0.0`, 120K/256K 解码 `1.20–1.29×`、预填 `1.07–1.08×`）。
- **`v0.6.0 / v0.6.1` Dense 实测表、LMCache 短路与安全 HostKV**：170HX 实测 `KSPLIT_NOBAR` 与 `ksplit_nobarrier_split`（`3.67×–6.10×`）、零显存 `hier_ag_h1_4`（`1.81×–1.92×`）、变长分组 `paged_mqa_logits`（`2.48×`）、LMCache 本地覆盖 `lookup`/`end_session` 短路、`17.6 µs` `nv12_island_barrier`、`model.py` Engram 前提前释放（峰值省 `200 MiB/GPU`）、显式 `VLLM_DSV41_COST_MS_FUSED=tp4` 以及 `VLLM_DSV41_HOST_KV_NVLINK_DECODE=0` 本卡 NUMA 安全解码。
- **`v0.5.0 / v0.4.0 / v0.3.0` 核心**：`HierNv12 H2_INT6` 6-bit 紧致预填 AR（`1.16–1.18×` vs `H2_INT8`, `bd == 0`）、Dual-NV12 NUMA 本地双镜像 HostKV（每岛 `5.28 GiB`, **`3,459,085–7,643,462` 活跃 KV** + 零 miss 早退 + 零同步 `gather_dev`）、混合占用 `BM=64` BF16-TC MoE（`w2` 达 `4 CTAs/SM`）、5 核 IEEE-754 认证精确 TP 本地异步 `top_p/top_k` + Track E `T > 0` 概率采样与分块 AG、动态 YOCO skip-tail、共享 `INT8-g128` Marlin `lm_head`、分段预填图及零显存 HDLAB `_ext` 句柄复用。

<p align="center">
  <img src="assets/dsv41/architecture.svg" alt="Dual-NV12 TP=4 v0.8.1 架构图" width="100%"/>
</p>

---

## 实测性能（`v0.8.1` — `DeepSeek-V4.1-Flash-1214`）

<p align="center">
  <img src="assets/dsv41/bench-zh.svg" alt="DeepSeek-V4.1-Flash-1214 Dual-NV12 TP=4 v0.8.1 基准对比" width="100%"/>
</p>

> [!NOTE]
> **测试平台与口径**：双路 Intel Xeon E5-2687W v4（48 线程，499 GiB 内存）+ **4× NVIDIA CMP 170HX 80GB**（`122/128/128/124` SM，`79.30 GiB` 可用显存，`4× PCIe Gen3 x16`，Dual-NV12 `48/48 @ 25 GB/s`，**`270 W` 功限**，默认 V/F，`0 µs` 降频）。官方未改权重 **`DeepSeek-V4.1-Flash-1214`**，`1M` 上下文，`DSpark k=5`，`HostKV=1`（`3.46M–7.64M` 活跃 KV，`HOST_KV_NVLINK_DECODE=0`），`DEFER_COEFF_FIX=1`，`ENGRAM_HIER_SHARDED=1`（`SHARDED_MIN_M=1`, `hier_bf16`, `V_EXACT_BF16=1`），`HIER_V9_INT6_COALESCED=1`（`T2=0`），`HYBRID_MOE=1`（`THRESH=6, MID_THRESH=6, E128_THRESH=6, COLD_W13_CFG=c11`），`PREFILL_AR_SPLIT_MOE=auto` + `PREFILL_AR_M0=2560`，`LMCACHE_SKIP_LOCAL_MAX_GAP_TOKENS=960`，14 混合宽度桶，全程 `running=0->0, ext_fin=0` 零干扰实测（`max_tokens=500`）。以下 `v0.8.1` 数据逐字来自 [`benchmarks/results/tp4-270w-1214-v081-track-e-steady.jsonl`](benchmarks/results/tp4-270w-1214-v081-track-e-steady.jsonl)、[`benchmarks/results/tp4-270w-1214-v081-longctx-120k.jsonl`](benchmarks/results/tp4-270w-1214-v081-longctx-120k.jsonl) 与 [`benchmarks/results/tp4-270w-1214-v081-prefill-exact.json`](benchmarks/results/tp4-270w-1214-v081-prefill-exact.json)。

### 1. 短上下文解码（`v0.8.1`, `NVLINK_DECODE=0`, `max_tokens=500`, `r0=0, r1=0, ext_fin=0`）—— `C=32` counting 三档全破 5,000 tok/s！

| 负载 | 并发 `C` | **`T=0.0, top_p=1.00`**（tok/s / step） | **`T=1.0, top_p=1.00`**（tok/s / step） | **`T=1.0, top_p=0.95`**（tok/s / step） | `est_acc`（`p=0.95`）\* | 关键变化（vs `v0.8.0` / `v0.7.0`） |
|---|---:|---:|---:|---:|---:|---|
| **`counting`** | 1 | **`614.3`（`9.57 ms`）** | **`604.3`（`9.72 ms`）** | **`597.3`（`9.84 ms`）** | 5.88 | `p=0.95` 平均步耗时 **`-0.34 ms`**，`0` 突发合并 |
| **`counting`** | 8 | **`2,701.9`（`17.24 ms`）** | **`2,674.9`（`17.41 ms`）** | **`2,552.8`（`18.25 ms`）** | 5.88 | `SHARDED_MIN_M=1` 推动 `T=0` **`+6.63%`（`-1.36 ms`）** |
| **`counting`** | **32** | **`5,069.0`（`36.47 ms`）** | **`5,066.8`（`36.80 ms`）** | **`5,003.7`（`36.93 ms`）** | 5.82 | **生产 `p=0.95` 首破 5,000！**较 `v0.8.0` **`+1.27%`**，较 `v0.7.0` **`+17.1%–18.4%`** |
| **`code`** | 1 | **`468.5`（`9.97 ms`）** | `414.4`（`10.14 ms`） | `384.1`（`10.17 ms`） | 3.91 | `T=0` **`+1.01%`**，`p=0.95` 平均步耗时 **`-1.26 ms`** |
| **`code`** | 8 | **`1,751.1`（`20.80 ms`）** | `1,446.0`（`23.44 ms`） | `1,373.3`（`23.60 ms`） | 4.07 | `SHARDED_MIN_M=1` 推动 `T=0` **`+2.58%`（`-0.44 ms`）** |
| **`code`** | **32** | **`3,399.1`（`41.28 ms`）** | `2,895.5`（`46.69 ms`） | **`2,829.4`（`47.44 ms`）** | 4.19 | `T=0` **`-1.05 ms`**，`p=0.95` **`+0.97%`**（较 `v0.7.0` `+11.7%–17.3%`） |
| **`prose`** | 1 | **`277.2`（`9.49 ms`）** | **`286.6`（`9.69 ms`）** | **`274.0`（`9.70 ms`）** | 2.66 | 三档全涨 **`+2.0%–3.9%`**（`SHARDED_MIN_M=1`） |
| **`prose`** | 8 | **`1,052.8`（`20.19 ms`）** | `909.1`（`20.97 ms`） | **`956.0`（`21.63 ms`）** | 2.59 | `T=0` **`+5.36%`**，`p=0.95` **`+2.87%`** vs `v0.8.0` |
| **`prose`** | **32** | **`2,178.7`（`35.75 / med 34.90 ms`）** | **`1,994.7`（`36.45 / med 35.41 ms`）** | `1,972.8`（`36.67 / med 36.00 ms`） | 2.25 | `T=0` **`+2.00%`**，`T=1,p=1` **`+1.06%`**（较 `v0.7.0` `+9.0%–11.5%`） |

*\*关于 `est_acc` 与 SSE 突发聚合说明：DSpark `k=5` 单步理论上限为 `k+1 = 6.0` tokens；客户端 SSE 聚簇（`BURST_GAP_S = 2.5 ms`）在短时 API/TCP 抖动后可能将相邻两步合并，使 `est_acc > 6.0`（不影响聚合吞吐与中位步耗时）。`v0.8.1` 已在 `bench_track_e_steady.py` 与 `bench_longctx_decode.py` 中增加 `[WARN: acc>6.0; SSE 2.5ms burst-merge]` 告警；本次 **`39/39`** 点位全部零告警。*

### 2. 120K 满槽纯并发解码（`32 × 119.9K = 3.84M` 独立前缀，`99.74–99.93%` 命中，`max_tokens=500`，`run0=0.0`，`0` 抢占）—— `C=32` 破 4K、热 TTFT 降 16–20%！

| 负载 | 并发 `C` | 采样参数 | **聚合吞吐（tok/s）** | 单路速度（tok/s） | 步耗时 Mean / Med（ms） | **热 TTFT（s）** | **TTFT 相对 `v0.8.0`** | `est_acc` | **相对 `v0.8.0`** | **相对 `v0.7.0`** |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`counting`** | 1 | `T=1.0, p=0.95` | **539.0** | 539.0 | **`10.91 / 10.91`** | **`0.551`** | **`-0.151 s (-21.5%)`** | 5.88 | **`+1.87%`** | **`+1.26%`** |
| **`code`** | 1 | `T=1.0, p=0.95` | **361.3** | 361.3 | `10.99 / 11.06` | **`0.525`** | **`-0.185 s (-26.1%)`** | 3.97 | **`+12.87%`** | **`+12.69%`** |
| **`prose`** | 1 | `T=1.0, p=0.95` | 239.8 | 239.8 | **`10.58 / 10.64`** | **`0.624`** | **`-0.106 s (-14.5%)`** | 2.54 | `-6.03%`（`-0.75 ms`） | `-9.51%` |
| **`counting`** | 8 | `T=1.0, p=0.95` | **2,183.3** | **272.9** | `21.28 / 21.30` | **`1.715`** | `-0.017 s (-1.0%)` | 5.88 | `-0.29%` | **`+2.11%`** |
| **`code`** | 8 | `T=1.0, p=0.95` | 1,059.2 | 132.4 | **`23.12 / 22.62`** | **`1.688`** | `-0.045 s (-2.6%)` | 3.07 | `-2.48%`（`-0.94 ms`） | `-0.68%` |
| **`prose`** | 8 | `T=1.0, p=0.95` | 842.1 | 105.3 | **`23.68 / 23.50`** | **`1.787`** | **`-0.119 s (-6.2%)`** | 2.49 | `-0.05%`（`-0.83 ms`） | `-0.51%` |
| **`counting`** | **32** | **`T=0.0, p=1.00`** | **4,074.8** | **127.3** | **`45.74 / 45.64`** | **`4.747`** | **`-0.932 s (-16.4%)`** | 5.90 | **`+2.89%`（`-1.12 ms`）** | **`+15.22%`** |
| **`counting`** | **32** | **`T=1.0, p=0.95`** | **4,038.0** | **126.2** | **`46.00 / 45.94`** | **`4.616`** | **`-1.040 s (-18.4%)`** | 5.88 | **`+2.92%`（`-1.23 ms`）** | **`+15.12%`** |
| **`code`** | **32** | **`T=0.0, p=1.00`** | **2,307.3** | **72.1** | **`45.00 / 38.68`** | **`5.012`** | **`-1.005 s (-16.7%)`** | 3.27 | **`+2.74%`（`-1.16 ms`）** | **`+13.15%`** |
| **`code`** | **32** | **`T=1.0, p=0.95`** | **2,117.5** | **66.2** | `46.58 / 40.27` | **`4.811`** | **`-1.097 s (-18.6%)`** | 3.09 | **`+1.34%`** | **`+8.51%`** |
| **`prose`** | **32** | **`T=0.0, p=1.00`** | **1,800.8** | **56.3** | **`43.99 / 39.25`** | **`5.006`** | **`-0.985 s (-16.4%)`** | 2.48 | **`+2.93%`（`-6.04 ms`）** | **`+8.48%`** |
| **`prose`** | **32** | **`T=1.0, p=0.95`** | **1,695.6** | **53.0** | **`42.05 / 39.50`** | **`4.520`** | **`-1.144 s (-20.2%)`** | 2.23 | **`+0.71%`** | **`+5.19%`** |

### 3. 精确冷预填（`cached_tokens=0`, `running=0->0`, `ext_fin=0`, `HostKV=1`）—— 四档全线创历史新高（峰值 `15.56K`）！

| 场景 | Prompt Tokens | `v0.6.0` | `v0.7.0`（冷机） | `v0.8.0` | **`v0.8.1`** | **TTFT (s)** | **相对 `v0.8.0`** | **相对 `v0.7.0` / `v0.6.0`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **32K 冷预填**（`c=1`） | 44,420 | 14,811.8（`2.999 s`） | 14,980.2（`2.965 s`） | 15,090.35（`2.943 s`） | **15,562.29** | **`2.854 s`** | **`+3.13%`（`-0.089 s`）** | **`+3.89%`** / **`+5.07%`** |
| **64K 冷预填**（`c=1`） | 86,279 | 14,122.5（`6.109 s`） | 14,540.0（`5.934 s`） | 14,444.10（`5.974 s`） | **14,941.20** | **`5.775 s`** | **`+3.44%`（`-0.199 s`）** | **`+2.76%`** / **`+5.80%`** |
| **128K 冷预填**（`c=1`） | 172,521 | 13,496.5（`12.783 s`） | 13,802.1（`12.499 s`） | 13,866.13（`12.442 s`） | **14,377.82** | **`11.999 s`** | **`+3.69%`（`-0.443 s`）** | **`+4.17%`** / **`+6.53%`** |
| **256K 冷预填**（`c=1`） | 332,538 | 12,135.9（`27.401 s`） | 12,432.3（`26.748 s`） | 12,353.52（`26.919 s`） | **12,884.92** | **`25.808 s`** | **`+4.30%`（`-1.110 s`）** | **`+3.64%`** / **`+6.17%`** |

### 4. 质量、精度与稳定性门禁
- **全核零溢出**：全部 **68/68** 个编译自研/定制 SM80 算子栈核（**50 个启用** + **18 个环境变量关闭**：HostKV `hisparse_gather_nv12_split` 1 + C `fp4` 2 + Track #5a `flat_int6` 2 + Track 4A `w2_reduce` 9 + 旧版 `v9_h1_int6` 2 + `v9_h1_int6_t2` 2；HostKV = `10 __global__ / 11 ptxas` 实例）外加 **10** 个独立负向验证核（合并写 Track 1 `v9 FD` 2 + Track 3 `dense wide` 8）= **`78/78` 全部经 `ptxas -v` 验证 `0 bytes stack frame / 0 bytes spill`**（已对 `v0.8.1` plain-`gen` `t2` / `coal` 复验）。
- **自动化验证套件**：全部 **24 项宿主机独立 CPU 自检套件**（`verification/` 23 项 + `benchmarks/stress_32way_longctx.py --selftest`，另含容器内 `test_yoco_skip_tail.py` 共 25 项）开箱即跑全绿（`verify_v081_hardening.py` **`161/161`**、`patch_v081_out_safety.py` **`32/32`**、`verify_v080_overlap_moe.py` **`314/314`**、`patch_tp4_hybrid_moe.py` **`200/200`**、`verify_v080_engram_nv12.py` **`144/144`**、`patch_v080_engram_nv12.py` **`25/25`**、`verify_v080_hier_v9_coalesced.py` **`122 static + 12 patcher + 10 tile + 44 wire_sim`**、`patch_v080_hier_v9_coalesced.py` **`15 groups`**、`patch_v080_prefill_m0.py` **`109/109`**、`verify_indexer_v070.py` **`152/152`**、`bench_bf16tc_occ.py` **`243/243`**、`verify_dense_wide_m192.py` **`4,981`**、`verify_hier_v9_fd.py`、`verify_hier_v9_ext.py`、`verify_v060_ttft_indexer.py` **`116/116`**、`verify_host_kv_overlay.py` **`59/59`**、`verify_hostkv_sm80.py` **`13/13`**、`verify_h2_int6.py`、`patch_policy_270w.py`、`sweep_dense_ksplit.py` **`16/16`**、`patch_dense_tp4_ksplit.py` **`28/28`**、`verify_track_e_topp.py` **`32/32`**、`verify_track_e_prob_sample.py` **`119/119`**、`stress_32way_longctx.py` **`4/4`**）+ `v0.8.1` 4 卡 Engram（`M=1..4096`）与 HierNv12 合并/plain-`gen` `t2` 套件全过。
- **线上生产门禁（`benchmarks/verify_1214_gates.py`）**：**`8/8` 全过**（`T=1.0` 思考+数学、并行 3-Tool Calling 与多轮合成、严格 JSON、原生视觉 `carrots.jpeg` + ViT 卸载、147K 冷预填 Needle **`10.13 s / 14,514 tok/s`**、147K 热复用 **`0.66 s / 99.6%`**、Seeded `T=1.0` `exact_match=True`, `A==B==C: True`）。
- **硬件健康**：启动后空闲显存 **`1,059–1,111 MiB/GPU`**（`Graph capturing`: `1.40 GiB`, `46 s`），3.84M 重压静置后余 **`313–365 MiB/GPU`**（`47–51 °C`, `58.7–65.1 W` 空闲），**`0` OOM / `0` `_scales_ok` 捕获未命中 / `0` vLLM `ERROR/Traceback` / `0` LMCache `Session not found` / `0` 粘性 NV12 / `0` Xid / `0` 抢占**，**`48/48` NVLink Active（全程 `+0` 恢复/错误增量）**，`270.00 W` 功限不变。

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

# 4. 一键启动 LMCache（64 GiB L1 + 120 GiB L2 LRU）+ vLLM TP4 v0.8.1 全栈
bash ops/start-tp4.sh

# 5. 等待约 10 分钟完成权重加载与 CUDA Graph 捕获后运行 8/8 线上质量门禁
VLLM_BASE_URL=http://127.0.0.1:8000 VLLM_API_KEY=<your-key> \
  python3 benchmarks/verify_1214_gates.py

# 可选：本地零 GPU 运行全部 24 项宿主机独立 CPU 自检
for s in \
  verification/verify_v081_hardening.py \
  verification/patch_v081_out_safety.py \
  verification/verify_v080_overlap_moe.py \
  verification/patch_tp4_hybrid_moe.py \
  verification/verify_v080_engram_nv12.py \
  verification/patch_v080_engram_nv12.py \
  verification/verify_v080_hier_v9_coalesced.py \
  verification/patch_v080_hier_v9_coalesced.py \
  verification/patch_v080_prefill_m0.py \
  verification/verify_indexer_v070.py \
  verification/verify_hier_v9_fd.py \
  verification/verify_dense_wide_m192.py \
  verification/bench_bf16tc_occ.py \
  verification/verify_host_kv_overlay.py \
  verification/verify_hostkv_sm80.py \
  verification/verify_h2_int6.py \
  verification/verify_hier_v9_ext.py \
  verification/verify_v060_ttft_indexer.py \
  verification/patch_policy_270w.py \
  verification/sweep_dense_ksplit.py \
  verification/patch_dense_tp4_ksplit.py \
  verification/verify_track_e_topp.py \
  verification/verify_track_e_prob_sample.py; do
  python3 "$s" --cpu-selftest
done
python3 benchmarks/stress_32way_longctx.py --selftest
```

---

## 仓库目录结构

```text
dsv41-tp4-nvlink-170hx/
├── README.md                              # 英文主说明与 v0.8.1 基准表
├── README.zh-CN.md                        # 简体中文说明与全量基准
├── CHANGELOG.md                           # 版本记录（v0.1.0 – v0.8.1）
├── LICENSE                                # Apache License 2.0
├── NOTICE                                 # 上游归属声明（canoziia、pora1245/hdlab、vLLM、LMCache）
├── assets/dsv41/                          # Hero 横幅、拓扑图与中英文基准 SVG（v0.8.1，CoreText 0 重叠）
├── kernels/
│   ├── build.sh                           # 一键 4 库 SM80 源码构建 + 严格 0-spill ptxas 门禁
│   ├── hostkv_sm80_kernels.cu             # Dual-NV12 HostKV gather/dedup/零miss早退/gather_dev/岛内屏障（10 __global__ / 9 C exports）
│   ├── tp_local_topp_sm80.cu              # 认证 TP 本地异步 top_p/top_k（5 个 0-spill 核）
│   ├── mxfp4_bf16tc_sm80.cu               # 混合占用率 BF16-TC MoE + sm80_align_hybrid_tp4 + 带重叠守卫 w2 reduce（22 个 0-spill 核）
│   └── hdlab_sm80/                        # 最小化 Apache-2.0 SM80 子集（pora1245/hdlab-vllm-sm80 + _ext ABI）
├── overlays/
│   ├── SHA256SUMS                         # 全部 24 个只读 Python overlay 校验和
│   ├── dsv4_mxfp4_decode.py               # defer_coeff 重叠 + 双写缓存 _scales_ok + 40 层延迟混合 MoE（THRESH=6, c11）
│   ├── engram.py / model.py               # Dual-NV12 5x 分片 Engram（M>=1, 精确 BF16 + 捕获守卫）+ SPLIT_MOE=auto + M0=2560
│   ├── host_shm_all_reduce.py             # HierNv12 v8.1 + v9 合并 13xuint4 INT6 + plain-gen T2 + kRowQ + H2_INT6 + ag_h1
│   ├── marlin_utils_fp8.py / attention.py # 零显存 cublasLt _ext + 全路径 out= 写入契约守卫
│   ├── lmcache_mp_connector.py / lmcache_mq.py # LMCache 本地覆盖 + 跨块尾差 MAX_GAP 短路 + L2 封顶
│   ├── dsv41_dense_mxfp8.py               # 170HX 实测 TP=4 KSPLIT_NOBAR 与 ksplit_nobarrier_split 调度表
│   ├── host_kv_offload.py                 # NUMA 双镜像 + NV12 预填拆分 + 本卡安全解码 + 零同步 gather_dev + 岛内屏障
│   ├── ampere_indexer.py / mqa_logits.py  # 位级精确 BF16x2 解码 + 防 UAF 连续局部变量 + 变长分组 + C=1 行分片 + ag_h1
│   ├── model_runner.py / model_state.py   # 认证 TP 本地异步 top_p/top_k + prob_sample + 动态 YOCO skip-tail
│   ├── dsv41_measured_policy.py / dflash_speculator.py / row_shard.py / cudagraph_utils.py
│   └── cuda_communicator.py / ampere_mhc.py / mhc.py / marlin_moe.py / dspark.py / dspark_fp8_head.py
├── ops/
│   ├── env.example                        # 脱敏的 v0.8.1 生产环境变量模板
│   ├── start-tp4.sh                       # 一键启动脚本（24 overlays + 4 编译库 + lmcache 就绪失败退出）
│   └── cap-refresh.sh                     # 270W 功限持久化脚本
├── verification/                          # v0.8.1 out=/加固 + v0.8.0 + v0.3–v0.7.1 全量校验套件（23 项宿主机 CPU 自检）
├── benchmarks/
│   ├── verify_1214_gates.py               # 8/8 线上质量门禁（147K Needle、视觉、并发 Tool、确定性）
│   ├── bench_longctx_decode.py            # 32×120K 独立前缀纯并发解码 + 热 TTFT 基准（含 SSE 聚簇告警）
│   ├── stress_32way_longctx.py            # 32 路长上下文零排队/Passkey/零抢占压测工具
│   ├── bench_track_e_steady.py            # 27 点 (t0, t1] 短上下文稳态 A/B 基准（含 SSE 聚簇告警）
│   └── results/                           # summary.json 及提交的 v0.3.0 – v0.8.1 原始 JSON/JSONL
└── docs/
    ├── OPTIMIZATION.md                    # 英文全量工程账本、双屋顶模型与负向实验（v0.1–v0.8.1）
    └── OPTIMIZATION.zh-CN.md              # 显存账本、物理天花板归因、负向实验与硬件排坑详解（v0.1–v0.8.1）
```

---

## 工程取舍与 270 W 物理天花板

完整显存账本、负向实验与排坑记录见 [`docs/OPTIMIZATION.zh-CN.md`](docs/OPTIMIZATION.zh-CN.md)（[English](docs/OPTIMIZATION.md)）：

- **为何 `v0.8.1` 同时突破 `15.5K` 冷预填、生产 `p=0.95` 短 `C=32` `5K` 与 `120K C=32` `4K`**：（1）将无损 Dual-NV12 分片 Engram 下探至 `M >= 1`（`2.97×–5.18×` 全区间提速），同时加快 `C=1..8` 解码与中等块预填；（2）自适应 `PREFILL_AR_SPLIT_MOE=auto` 在大块保持 `M0=2560` 不拆分，在中块/尾块自动恢复拆分重叠，四档冷预填普涨 `+3.13% ~ +4.30%`；（3）`VLLM_LMCACHE_SKIP_LOCAL_MAX_GAP_TOKENS=960` 消除 120K 跨 1024 块边界的冗余 ZMQ/NVMe 查询，直接将 120K `C=32` 热 TTFT 压降 `-16.4% ~ -20.2%` 且 `0` 告警。
- **为何必须显式设置 `VLLM_DSV41_COST_MS_FUSED=tp4`（既不能是 `tp4_nv12` 也不能是 `0`）**：设 `0` 会覆盖 `VLLM_DSV41_OPT_PROFILE=auto` 退回单卡 `COST_MS_BASE`（`prose C=32` 回退 `-11.6%`），而更平缓的 `tp4_nv12` 会使 `prose C=32` 过度投机（`-4.5%`）；显式指定 `tp4` 可将 `prose C=32` 锁定在统一 `k=2` 满图（`v0.8.1` 稳在 `35.75–36.67 ms`）。
- **270 W 物理天花板**：Broadwell-EP PCIe Gen3 + 4× CMP 170HX 在 `4096` 预填块下已顶满 `270 W` TDP（32K–64K `14.9–15.6K tok/s`、128K `14.4K`、256K `12.9K`），`C=32` 解码在 384 专家 MXFP4 HBM2e 带宽 + 80 次跨岛合并 `INT6` AllReduce 屋顶内推进至短上下文 **`5,069 / 5,004 tok/s`（`36.47–36.93 ms`）**与 120K **`4,075 / 4,038 tok/s`（`45.74–46.00 ms`）**。

---

## 致谢

本项目直接构建于 [`canoziia/vllm-sm80`](https://github.com/canoziia/vllm-sm80)、[`pora1245/hdlab-vllm-sm80`](https://github.com/pora1245/hdlab-vllm-sm80)（Apache-2.0 SM80 算子库）、[`vLLM`](https://github.com/vllm-project/vllm)、[`LMCache`](https://github.com/LMCache/LMCache) 以及姊妹仓库 [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx) 之上。
