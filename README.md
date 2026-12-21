<p align="center">
  <img src="assets/dsv41/hero-banner.svg" alt="dsv41-tp4-nvlink-170hx v0.8.1 — DeepSeek-V4.1-Flash-1214 Dual-NV12 TP=4 on 4x CMP 170HX 80GB" width="100%"/>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md"><strong>简体中文</strong></a>
</p>

<p align="center">
  <a href="https://github.com/kaka86mm/dsv41-tp4-nvlink-170hx/releases"><img alt="Release" src="https://img.shields.io/github/v/release/kaka86mm/dsv41-tp4-nvlink-170hx?style=flat-square&amp;label=release&amp;labelColor=0f172a&amp;color=10b981"/></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-38bdf8?style=flat-square&amp;labelColor=0f172a"/></a>
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-4x%20CMP%20170HX%2080GB%20Dual--NV12-f59e0b?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Model" src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash--1214%20(MXFP4%2FFP8)-a78bfa?style=flat-square&amp;labelColor=0f172a"/>
</p>

<p align="center">
  Production <b>Dual-NV12 TP=4</b> deployment stack, <b>68/68 zero-spill SM80 stack kernels (50 active + 18 env-gated off; +10 standalone verified = 78/78)</b>, and 24 read-only overlays for official unmodified <b>DeepSeek-V4.1-Flash-1214</b> (<code>MXFP4/FP8 · 1M context · DSpark k=5 · native vision</code>) on four <b>NVIDIA CMP 170HX 80GB</b> GPUs at <b>270 W</b>.<br/>
  Built on top of <a href="https://github.com/canoziia/vllm-sm80">canoziia/vllm-sm80</a> with zero image rebuilds — smashing <b>15.5K cold prefill</b> (<b>15,562 / 14,941 / 14,378 / 12,885 tok/s</b> @ <code>32K–256K</code>, <b>+3.1%–+4.3%</b> over <code>v0.8.0</code>), pushing <b>all three short <code>C=32</code> counting modes over 5,000 tok/s</b> (<b>5,069.0 / 5,066.8 / 5,003.7 tok/s</b> @ <code>36.47–36.93 ms</code>; <code>code</code> <b>3,399.1 / 2,829.4</b>; <code>prose</code> <b>2,178.7</b>), and breaking <b>4,000 tok/s at full 32 × 120K</b> (<code>3.84M</code> unique KV, <code>99.74–99.93%</code> hit: <b>4,074.8 / 4,038.0 tok/s</b> counting @ <code>45.74–46.00 ms</code>, <b>2,307.3 / 2,117.5</b> code, <b>1,800.8 / 1,695.6</b> prose) while cutting 120K <code>C=32</code> warm TTFT <b>-16.4% to -20.2%</b> (<code>4.52–5.01 s</code>) and <code>C=1</code> TTFT <b>-14.5% to -26.1%</b> (<code>0.525–0.624 s</code>), with <b>3.46M–7.64M active KV</b>, <code>1,059–1,111 MiB/GPU</code> post-boot free VRAM, <code>0</code> preemptions, <code>0</code> OOM, and <code>0</code> Xid.
</p>

---

## What's New in `v0.8.1` (Deep-Audit Hardening + `15.5K` Prefill, Prod `p=0.95` Break-5K & `120K` Break-4K)

`v0.8.1` closes **every P1 & key P2 finding** from the post-`v0.8.0` 3-angle code/kernel/SVG audit and ships **three low-risk, zero-VRAM performance wins** that set all-time highs across cold prefill (**`+3.13% to +4.30%`**), short `C=32` production `p=0.95` (**`5,003.7 tok/s`**), `C=1/C=8` decode, and **`6/6`** 120K `C=32` points (**`4,074.8 / 4,038.0 tok/s`**, warm TTFT **`-16.4% to -20.2%`**):

### Performance Wins (All Verified Live on 4× CMP 170HX @ `270 W`)
- **Engram Sharded `M=1..4096` Full-Range Unlock (`VLLM_DSV41_ENGRAM_SHARDED_MIN_M=1`, [`overlays/engram.py`](overlays/engram.py), [`verification/verify_v080_engram_nv12.py`](verification/verify_v080_engram_nv12.py))**:
  - 4-GPU crossover sweep across `M ∈ {1, 4, 6, 8, 16, 24, 32, 40, 48, 96, 192, 4096}` proved bit-exact lossless BF16 `sharded[hier_exact]` (`max_abs = 0.0`, `bd = 0`) beats `FULL_AG` by **`2.97×–5.18×` at every single `M`** (`M=1: 119.81 → 26.99 µs [4.44×]`, `M=6 [C=1 k=5]: 155.44 → 35.25 µs [4.41×]`, `M=32: 209.39 → 55.60 µs [3.77×]`, `M=4096: 14,463.64 → 2,790.40 µs [5.18×]`).
  - Lowering `SHARDED_MIN_M` from `48 → 1` unlocks `-186 to -308 µs/step` on `C=1..8` (`counting C=8 T=0: +6.63% / -1.36 ms`; `prose C=8 T=0: +5.36%`; `120K C=1`: all 3 workloads sub-11 ms at `10.58–10.99 ms`).
- **Adaptive `VLLM_DSV41_PREFILL_AR_SPLIT_MOE=auto` ([`overlays/model.py`](overlays/model.py), [`verification/patch_v080_prefill_m0.py`](verification/patch_v080_prefill_m0.py))**:
  - Keeps MoE unsplit (`False`) on large `PREFILL_AR_M0=2560` chunks (`M >= 2816`) and re-enables split-MoE overlap (`True`) on medium warm-prefill / tail chunks (`1024 <= M < 2816`) where `m0` falls back to stock `((M // 3) // 64) * 64`.
  - Lifts **all 4 cold prefill lengths by `+3.13% to +4.30%`** over `v0.8.0`: `32K` **`15,562 tok/s`**, `64K` **`14,941 tok/s`**, `128K` **`14,378 tok/s` (sub-12 s)**, `256K` **`12,885 tok/s` (sub-26 s, `-1.11 s`)**.
- **Opt-In LMCache Straddling-Tail Short-Circuit (`VLLM_LMCACHE_SKIP_LOCAL_MAX_GAP_TOKENS=960`, [`overlays/lmcache_mp_connector.py`](overlays/lmcache_mp_connector.py), [`verification/patch_lmcache_shortcircuit.py`](verification/patch_lmcache_shortcircuit.py))**:
  - Clamped to `[0, chunk_sz - 1]` (default `0` in code, `960` in `ops/env.example`). When local GPU+HostKV covers `num_computed_tokens >= chunk_sz` and only a straddling tail gap `<= max_gap` remains before `max_possible_ret`, skips the redundant full-prompt ZMQ/NVMe lookup & `end_session` while still reporting only complete chunks `(num_computed_tokens // chunk_sz) * chunk_sz` as stored so the straddling chunk stores asynchronously.
  - Slashes **120K `C=32` warm TTFT by `-0.93 s to -1.14 s` (`-16.4% to -20.2%`, `4.52–5.01 s`)** and **`C=1` warm TTFT by `-14.5% to -26.1%` (`0.525–0.624 s`)** with **`0` `Session not found` warnings**.

### Post-`v0.8.0` Audit Hardening (All 6 P1 + Key P2 Fixes)
- **P1-1 (`overlays/host_shm_all_reduce.py`, `verification/patch_v080_hier_v9_coalesced.py`)**: Replaced `t2_gen = gen | 0x80000000u` with plain monotonic `gen` in `hier_v9_h1_int6_t2_post_collapse` (eliminating `2^31` sequence-wrap aliasing with `h1_int8_fd`), added explicit `kRowQ` (`V9_Q6_COAL_ROW_BYTES`) branch for `kQMode == 4 || 5` in `hier_v9_launch`, and set `VLLM_HIER_V9_FLAT_INT6=0` in `_gpu_main()`. Re-verified `ptxas -v` (**4/4 `0 B stack / 0 B spill`**) and 4-GPU `40×` stagger + `40×` CUDA Graph replay (`bd = 0`).
- **P1-2 (`overlays/marlin_utils_fp8.py`, `overlays/attention.py`, [`verification/patch_v081_out_safety.py`](verification/patch_v081_out_safety.py), [`verification/verify_v081_hardening.py`](verification/verify_v081_hardening.py))**: Guaranteed `out=` is always written when `out is not None` across `hdlab_bf16_mm_lt_nt` (unaligned `not use_out` when `_m_pad == m`), `apply_mxfp8_marlin_linear` (`marlin_gemm` fallback), and `DeepseekV4Attention._wo_b_proj` (`res.data_ptr() != out.data_ptr()`).
- **P1-3 + P2-2 + P2-4 (`overlays/dsv4_mxfp4_decode.py`, `verification/patch_tp4_hybrid_moe.py`)**: Eager `_scales_ok()` now dual-populates both `(ptr, 254)` and `ptr` (`<= 128`) from a single host sync, logs `logger.warning_once` on any uncached capture-time miss (`0` live occurrences), fixes misleading `"keeps the Marlin path"` wording, and fixes `--output`/`--dst` no-op skip bugs.
- **P1-5 + P2-3 (`overlays/engram.py`, `verification/patch_v080_engram_nv12.py`, `verification/verify_v080_engram_nv12.py`)**: Forced exact BF16 (`use_int8=False`) on `nccl_bcast` capture fallback in both `_ampere_ar` and `hostshm_comm` branches, added `_FakeCudaTensor` `kv_shard` + `tp_rank=3` capture tests and `--bench-ms` CLI sweep support.
- **P1-4 / P1-6 / P2-5 / P2-7 (SVGs, Benchmarks, Ops)**: Rebuilt `bench-en.svg` and `bench-zh.svg` with `Δy >= 16 px` and data-driven bar widths (**0 glyph-ink overlaps** verified via CoreText `kCTLineBoundsUseGlyphPathBounds` across all 4 SVGs); added `[WARN: acc>6.0; SSE 2.5ms burst-merge]` to `benchmarks/bench_track_e_steady.py` and `benchmarks/bench_longctx_decode.py`; added post-loop `lmcache-server` failure exit in `ops/start-tp4.sh`; aligned `kernels/build.sh` HostKV banner (`10 __global__ defs / 9 C exports`).

### Retained `v0.8.0` + `v0.7.x` + `v0.6.x` + `v0.5.0` + `v0.4.0` + `v0.3.0` Foundation

Dual-socket Xeon servers with 4× NVLink-unlocked CMP 170HX 80GB cards form **two NV12 P2P islands** (`GPU 0↔1` on NUMA 0 and `GPU 2↔3` on NUMA 1) separated by a **non-P2P QPI/UPI cross-socket link** (`can_device_access_peer=0` across sockets). `v0.8.1` builds seamlessly on top of:

- **`v0.8.0` Four Orthogonal Tracks**: `defer_coeff` anti-overlap fix (`1.97×` concurrent `CoefficientsMmaBf16` + MoE overlap across 43 layers), Dual-NV12 5× lossless sharded Engram (`-200 MiB/GPU` full-`wkv` AG buffer eliminated + `2D` embed AG), zero-spill coalesced `13×uint4` `HierNv12 v9` INT6 decode collectives (`1.015×–1.065×`, `bd = 0`), and Cold-L2-swept Hybrid MoE `THRESH=6 + COLD_W13_CFG=c11` (`-96 µs/layer`) + `PREFILL_AR_M0=2560` + 14 mixed-spec buckets (`+112, 144, 176`).
- **`v0.7.0 / v0.7.1` Deferred-Finalize Hybrid MoE & `BF16x2` Indexer**: 40-layer deferred-finalize (`mul_topk_weights_in_gemm2=False`) + Mid-M (`M=80..127`) Hybrid TP=4 MoE with `will_use_hybrid()` skip-align & fail-closed `_h_fallback_align`; bit-exact vectorized `BF16x2` Indexer `MqaLogits` (`VLLM_DSV41_MQA_FAST_DECODE=1`, `max_abs = 0.0`, `1.20–1.29×` decode & `1.07–1.08×` prefill).
- **`v0.6.0 / v0.6.1` Dense Sweep, LMCache SC & Safe HostKV**: 170HX-swept TP=4 Dense `KSPLIT_NOBAR` & `ksplit_nobarrier_split` (`3.67×–6.10×`), zero-VRAM `hier_ag_h1_4` (`1.81×–1.92×`), varlen grouped `paged_mqa_logits` (`2.48×`), LMCache local-covered lookup & `end_session` short-circuit, `17.6 µs` `nv12_island_barrier`, `-200 MiB/GPU` `model.py` early-free, explicit `VLLM_DSV41_COST_MS_FUSED=tp4`, and `VLLM_DSV41_HOST_KV_NVLINK_DECODE=0` safe local NUMA decode.
- **`v0.5.0 / v0.4.0 / v0.3.0` Core**: `HierNv12 H2_INT6` 6-bit packed prefill AR (`1.16–1.18×` vs `H2_INT8`, `bd == 0`), Dual-NV12 NUMA-mirrored HostKV (`5.28 GiB/island`, **`3,459,085–7,643,462` active KV** + zero-miss early-exit + zero-sync `gather_dev`), hybrid-occupancy `BM=64` BF16-TC MoE (`4 CTAs/SM` on `w2`), 5-kernel certified IEEE-754 TP-local `top_p/top_k` async sampling + Track E `T > 0` prob-sample & chunked AG, dynamic YOCO skip-tail, shared `INT8-g128` Marlin `lm_head`, piecewise prefill graphs, and zero-VRAM HDLAB `_ext` cuBLAS/cuBLASLt handle reuse.

<p align="center">
  <img src="assets/dsv41/architecture.svg" alt="Dual-NV12 TP=4 v0.8.1 Architecture" width="100%"/>
</p>

---

## Measured Performance (`v0.8.1` — `DeepSeek-V4.1-Flash-1214`)

<p align="center">
  <img src="assets/dsv41/bench-en.svg" alt="DeepSeek-V4.1-Flash-1214 Dual-NV12 TP=4 v0.8.1 Benchmark Comparison" width="100%"/>
</p>

> [!NOTE]
> **Testbed & Methodology**: Dual-socket Intel Xeon E5-2687W v4 (48 threads, 499 GiB RAM) + **4× NVIDIA CMP 170HX 80GB** (`122/128/128/124` unlocked SMs, `79.30 GiB` usable HBM, `4× PCIe Gen3 x16`, Dual-NV12 `48/48 @ 25 GB/s`, **`270 W` power cap**, stock V/F, `0 µs` thermal throttling). Official unmodified **`DeepSeek-V4.1-Flash-1214`**, `1M` context, `DSpark k=5`, `HostKV=1` (`3.46M–7.64M` active KV, `HOST_KV_NVLINK_DECODE=0`), `DEFER_COEFF_FIX=1`, `ENGRAM_HIER_SHARDED=1` (`SHARDED_MIN_M=1`, `hier_bf16`, `V_EXACT_BF16=1`), `HIER_V9_INT6_COALESCED=1` (`T2=0`), `HYBRID_MOE=1` (`THRESH=6, MID_THRESH=6, E128_THRESH=6, COLD_W13_CFG=c11`), `PREFILL_AR_SPLIT_MOE=auto` + `PREFILL_AR_M0=2560`, `LMCACHE_SKIP_LOCAL_MAX_GAP_TOKENS=960`, 14 mixed-spec buckets, `running=0->0, ext_fin=0` zero-interference runs (`max_tokens=500`). All `v0.8.1` numbers below are verbatim from [`benchmarks/results/tp4-270w-1214-v081-track-e-steady.jsonl`](benchmarks/results/tp4-270w-1214-v081-track-e-steady.jsonl), [`benchmarks/results/tp4-270w-1214-v081-longctx-120k.jsonl`](benchmarks/results/tp4-270w-1214-v081-longctx-120k.jsonl), and [`benchmarks/results/tp4-270w-1214-v081-prefill-exact.json`](benchmarks/results/tp4-270w-1214-v081-prefill-exact.json).

### 1. Short-Context Decode (`v0.8.1`, `NVLINK_DECODE=0`, `max_tokens=500`, `r0=0, r1=0, ext_fin=0`) — All 3 `C=32` Counting Modes > 5,000 tok/s!

| Workload | `C` | **`T=0.0, top_p=1.00`** (tok/s / step) | **`T=1.0, top_p=1.00`** (tok/s / step) | **`T=1.0, top_p=0.95`** (tok/s / step) | `est_acc` (`p=0.95`)\* | Key Highlights (`Δ` vs `v0.8.0` / `v0.7.0`) |
|---|---:|---:|---:|---:|---:|---|
| **`counting`** | 1 | **`614.3` (`9.57 ms`)** | **`604.3` (`9.72 ms`)** | **`597.3` (`9.84 ms`)** | 5.88 | **`-0.34 ms`** mean @ `p=0.95` vs `v0.8.0`; `0` burst merges |
| **`counting`** | 8 | **`2,701.9` (`17.24 ms`)** | **`2,674.9` (`17.41 ms`)** | **`2,552.8` (`18.25 ms`)** | 5.88 | **`+6.63%` (`-1.36 ms`)** @ `T=0` via `SHARDED_MIN_M=1` |
| **`counting`** | **32** | **`5,069.0` (`36.47 ms`)** | **`5,066.8` (`36.80 ms`)** | **`5,003.7` (`36.93 ms`)** | 5.82 | **Prod `p=0.95` breaks 5,000!** **`+1.27%`** vs `v0.8.0`, **`+17.1%–18.4%`** vs `v0.7.0` |
| **`code`** | 1 | **`468.5` (`9.97 ms`)** | `414.4` (`10.14 ms`) | `384.1` (`10.17 ms`) | 3.91 | **`+1.01%`** @ `T=0`, **`-1.26 ms`** mean step @ `p=0.95` vs `v0.8.0` |
| **`code`** | 8 | **`1,751.1` (`20.80 ms`)** | `1,446.0` (`23.44 ms`) | `1,373.3` (`23.60 ms`) | 4.07 | **`+2.58%` (`-0.44 ms`)** @ `T=0` via `SHARDED_MIN_M=1` |
| **`code`** | **32** | **`3,399.1` (`41.28 ms`)** | `2,895.5` (`46.69 ms`) | **`2,829.4` (`47.44 ms`)** | 4.19 | **`-1.05 ms`** @ `T=0`, **`+0.97%`** @ `p=0.95` vs `v0.8.0` (`+11.7%–17.3%` vs `v0.7.0`) |
| **`prose`** | 1 | **`277.2` (`9.49 ms`)** | **`286.6` (`9.69 ms`)** | **`274.0` (`9.70 ms`)** | 2.66 | **`+2.0%–3.9%`** across all 3 modes vs `v0.8.0` (`SHARDED_MIN_M=1`) |
| **`prose`** | 8 | **`1,052.8` (`20.19 ms`)** | `909.1` (`20.97 ms`) | **`956.0` (`21.63 ms`)** | 2.59 | **`+5.36%`** @ `T=0`, **`+2.87%`** @ `p=0.95` vs `v0.8.0` |
| **`prose`** | **32** | **`2,178.7` (`35.75 / med 34.90 ms`)** | **`1,994.7` (`36.45 / med 35.41 ms`)** | `1,972.8` (`36.67 / med 36.00 ms`) | 2.25 | **`+2.00%`** @ `T=0`, **`+1.06%`** @ `T=1,p=1` vs `v0.8.0` (`+9.0%–11.5%` vs `v0.7.0`) |

*\*Note on `est_acc` & SSE burst clustering: With DSpark `k=5`, a single engine step emits at most `k+1 = 6.0` tokens. Client-side SSE clustering (`BURST_GAP_S = 2.5 ms`) can occasionally merge two consecutive steps after brief API/TCP pauses, pushing `est_acc > 6.0` without affecting aggregate tok/s or `med_step_ms`. Both `bench_track_e_steady.py` and `bench_longctx_decode.py` now emit `[WARN: acc>6.0; SSE 2.5ms burst-merge]` if that occurs; **`0/39`** `v0.8.1` decode points triggered this warning.*

### 2. 120K Pure Concurrent Decode (`32 × 119.9K = 3.84M` Unique Prefixes, `99.74–99.93%` Hit, `max_tokens=500`, `run0=0.0`, `0` Preemptions) — Break-4K `C=32` & `-16–20%` Warm TTFT!

| Workload | `C` | Sampling | **Aggregate (tok/s)** | Per-Req (tok/s) | Step Mean / Med (ms) | **Warm TTFT (s)** | **TTFT Δ vs `v0.8.0`** | `est_acc` | **Δ vs `v0.8.0`** | **Δ vs `v0.7.0`** |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`counting`** | 1 | `T=1.0, p=0.95` | **539.0** | 539.0 | **`10.91 / 10.91`** | **`0.551`** | **`-0.151 s (-21.5%)`** | 5.88 | **`+1.87%`** | **`+1.26%`** |
| **`code`** | 1 | `T=1.0, p=0.95` | **361.3** | 361.3 | `10.99 / 11.06` | **`0.525`** | **`-0.185 s (-26.1%)`** | 3.97 | **`+12.87%`** | **`+12.69%`** |
| **`prose`** | 1 | `T=1.0, p=0.95` | 239.8 | 239.8 | **`10.58 / 10.64`** | **`0.624`** | **`-0.106 s (-14.5%)`** | 2.54 | `-6.03%` (`-0.75 ms`) | `-9.51%` |
| **`counting`** | 8 | `T=1.0, p=0.95` | **2,183.3** | **272.9** | `21.28 / 21.30` | **`1.715`** | `-0.017 s (-1.0%)` | 5.88 | `-0.29%` | **`+2.11%`** |
| **`code`** | 8 | `T=1.0, p=0.95` | 1,059.2 | 132.4 | **`23.12 / 22.62`** | **`1.688`** | `-0.045 s (-2.6%)` | 3.07 | `-2.48%` (`-0.94 ms`) | `-0.68%` |
| **`prose`** | 8 | `T=1.0, p=0.95` | 842.1 | 105.3 | **`23.68 / 23.50`** | **`1.787`** | **`-0.119 s (-6.2%)`** | 2.49 | `-0.05%` (`-0.83 ms`) | `-0.51%` |
| **`counting`** | **32** | **`T=0.0, p=1.00`** | **4,074.8** | **127.3** | **`45.74 / 45.64`** | **`4.747`** | **`-0.932 s (-16.4%)`** | 5.90 | **`+2.89%` (`-1.12 ms`)** | **`+15.22%`** |
| **`counting`** | **32** | **`T=1.0, p=0.95`** | **4,038.0** | **126.2** | **`46.00 / 45.94`** | **`4.616`** | **`-1.040 s (-18.4%)`** | 5.88 | **`+2.92%` (`-1.23 ms`)** | **`+15.12%`** |
| **`code`** | **32** | **`T=0.0, p=1.00`** | **2,307.3** | **72.1** | **`45.00 / 38.68`** | **`5.012`** | **`-1.005 s (-16.7%)`** | 3.27 | **`+2.74%` (`-1.16 ms`)** | **`+13.15%`** |
| **`code`** | **32** | **`T=1.0, p=0.95`** | **2,117.5** | **66.2** | `46.58 / 40.27` | **`4.811`** | **`-1.097 s (-18.6%)`** | 3.09 | **`+1.34%`** | **`+8.51%`** |
| **`prose`** | **32** | **`T=0.0, p=1.00`** | **1,800.8** | **56.3** | **`43.99 / 39.25`** | **`5.006`** | **`-0.985 s (-16.4%)`** | 2.48 | **`+2.93%` (`-6.04 ms`)** | **`+8.48%`** |
| **`prose`** | **32** | **`T=1.0, p=0.95`** | **1,695.6** | **53.0** | **`42.05 / 39.50`** | **`4.520`** | **`-1.144 s (-20.2%)`** | 2.23 | **`+0.71%`** | **`+5.19%`** |

### 3. Exact Cold Prefill (`cached_tokens=0`, `running=0->0`, `ext_fin=0`, `HostKV=1`) — All 4 Lengths All-Time Highs (`15.56K` Peak)!

| Workload | Prompt Tokens | `v0.6.0` | `v0.7.0` (cool) | `v0.8.0` | **`v0.8.1`** | **TTFT (s)** | **Δ vs `v0.8.0`** | **Δ vs `v0.7.0` / `v0.6.0`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **32K Cold** (`c=1`) | 44,420 | 14,811.8 (`2.999 s`) | 14,980.2 (`2.965 s`) | 15,090.35 (`2.943 s`) | **15,562.29** | **`2.854 s`** | **`+3.13%` (`-0.089 s`)** | **`+3.89%`** / **`+5.07%`** |
| **64K Cold** (`c=1`) | 86,279 | 14,122.5 (`6.109 s`) | 14,540.0 (`5.934 s`) | 14,444.10 (`5.974 s`) | **14,941.20** | **`5.775 s`** | **`+3.44%` (`-0.199 s`)** | **`+2.76%`** / **`+5.80%`** |
| **128K Cold** (`c=1`) | 172,521 | 13,496.5 (`12.783 s`) | 13,802.1 (`12.499 s`) | 13,866.13 (`12.442 s`) | **14,377.82** | **`11.999 s`** | **`+3.69%` (`-0.443 s`)** | **`+4.17%`** / **`+6.53%`** |
| **256K Cold** (`c=1`) | 332,538 | 12,135.9 (`27.401 s`) | 12,432.3 (`26.748 s`) | 12,353.52 (`26.919 s`) | **12,884.92** | **`25.808 s`** | **`+4.30%` (`-1.110 s`)** | **`+3.64%`** / **`+6.17%`** |

### 4. Verification & Hardware Stability Gates
- **Zero-Spill Kernel Hygiene**: All **68/68** compiled custom SM80 stack kernels (**50 active** + **18 env-gated off**: HostKV `hisparse_gather_nv12_split` 1 + C `fp4` 2 + Track #5a `flat_int6` 2 + Track 4A `w2_reduce` 9 + legacy `v9_h1_int6` 2 + `v9_h1_int6_t2` 2; HostKV = `10 __global__ / 11 ptxas instantiations`) PLUS **10** standalone verified negative-track kernels (`coalesced Track 1 v9 FD` 2 + `Track 3 dense wide` 8) = **`78/78` verified `0 bytes stack frame / 0 bytes spill`** via `ptxas -v` (re-verified on `v0.8.1` plain-`gen` `t2` / `coal`).
- **Automated Verification Suites**: All **24 standalone host CPU selftests** (`23` in `verification/` + `benchmarks/stress_32way_longctx.py --selftest`, plus `test_yoco_skip_tail.py` inside container = 25 total) PASS out of the box (`verify_v081_hardening.py` **`161/161`**, `patch_v081_out_safety.py` **`32/32`**, `verify_v080_overlap_moe.py` **`314/314`**, `patch_tp4_hybrid_moe.py` **`200/200`**, `verify_v080_engram_nv12.py` **`144/144`**, `patch_v080_engram_nv12.py` **`25/25`**, `verify_v080_hier_v9_coalesced.py` **`122 static + 12 patcher + 10 tile + 44 wire_sim`**, `patch_v080_hier_v9_coalesced.py` **`15 groups`**, `patch_v080_prefill_m0.py` **`109/109`**, `verify_indexer_v070.py` **`152/152`**, `bench_bf16tc_occ.py` **`243/243`**, `verify_dense_wide_m192.py` **`4,981`**, `verify_hier_v9_fd.py`, `verify_hier_v9_ext.py`, `verify_v060_ttft_indexer.py` **`116/116`**, `verify_host_kv_overlay.py` **`59/59`**, `verify_hostkv_sm80.py` **`13/13`**, `verify_h2_int6.py`, `patch_policy_270w.py`, `sweep_dense_ksplit.py` **`16/16`**, `patch_dense_tp4_ksplit.py` **`28/28`**, `verify_track_e_topp.py` **`32/32`**, `verify_track_e_prob_sample.py` **`119/119`**, `stress_32way_longctx.py` **`4/4`**) + 4-GPU `v0.8.1` Engram (`M=1..4096`) & HierNv12 coalesced/plain-`gen` `t2` suites PASS.
- **Live Production Gates (`benchmarks/verify_1214_gates.py`)**: **`8/8` PASS** (Think+Math `T=1.0`, Parallel 3-Tool Calling & Multi-Turn Synthesis, Structured JSON, Native Vision `carrots.jpeg` w/ ViT offload, 147K Cold Needle **`10.13 s / 14,514 tok/s`**, 147K Warm Reuse **`0.66 s / 99.6%`**, Seeded `T=1.0` `exact_match=True`, `A==B==C: True`).
- **Hardware Health**: Post-boot idle free VRAM **`1,059–1,111 MiB/GPU`** (`Graph capturing`: `1.40 GiB`, `46 s`), settled post-3.84M-stress free VRAM **`313–365 MiB/GPU`** (`47–51 °C`, `58.7–65.1 W` idle), **`0` OOM**, **`0` `_scales_ok` capture misses**, **`0` vLLM `ERROR/Traceback`**, **`0` LMCache `Session not found`**, **`0` sticky NV12 flags**, **`0` Xid**, **`0` preemptions**, **`48/48` NVLink active (`+0` recovery/error diff)**, `270.00 W` PL unchanged.

---

## Quick Start

### Prerequisites
- 4× NVIDIA CMP 170HX 80GB (or SM80 80GB GPUs) in Dual-NV12 topology (see [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx) for the flashless NVLink unlock patch) with `>= 256 GiB` host RAM and `>= 128 GiB` `/dev/shm`.
- Docker + NVIDIA Container Toolkit and base images from `canoziia/vllm-sm80`:
  - `ghcr.io/canoziia/vllm-sm80:latest`
  - `ghcr.io/canoziia/vllm-sm80/lmcache-server:latest`
- Official unmodified `DeepSeek-V4.1-Flash-1214` weights (`MXFP4/FP8`).

### Build Kernels & Launch

```bash
git clone https://github.com/kaka86mm/dsv41-tp4-nvlink-170hx.git
cd dsv41-tp4-nvlink-170hx

# 1. Verify all 24 read-only Python overlay checksums
(cd overlays && sha256sum -c SHA256SUMS)

# 2. Build all four zero-spill SM80 shared libraries from source (enforces 0 B spill via ptxas -v)
bash kernels/build.sh

# 3. Configure paths & API key
cp ops/env.example .env
$EDITOR .env

# 4. Start LMCache (64 GiB L1 + 120 GiB L2 LRU) + vLLM TP4 with v0.8.1 full stack
bash ops/start-tp4.sh

# 5. Wait ~10 min for weight load + CUDA graph capture, then run 8/8 live quality gates
VLLM_BASE_URL=http://127.0.0.1:8000 VLLM_API_KEY=<your-key> \
  python3 benchmarks/verify_1214_gates.py

# Optional: run all 24 standalone host CPU selftests (zero GPU required)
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

## Repository Layout

```text
dsv41-tp4-nvlink-170hx/
├── README.md                              # English overview & v0.8.1 benchmark tables
├── README.zh-CN.md                        # 简体中文说明与全量基准
├── CHANGELOG.md                           # Release notes (v0.1.0 – v0.8.1)
├── LICENSE                                # Apache License 2.0
├── NOTICE                                 # Upstream attribution (canoziia, pora1245/hdlab, vLLM, LMCache)
├── assets/dsv41/                          # Hero banner, topology, and EN/ZH benchmark SVGs (v0.8.1, CoreText 0-overlap)
├── kernels/
│   ├── build.sh                           # One-command 4-library SM80 build + strict 0-spill ptxas gate
│   ├── hostkv_sm80_kernels.cu             # Dual-NV12 HostKV gather/dedup/zero-miss/gather_dev/island_barrier (10 __global__ / 9 C exports)
│   ├── tp_local_topp_sm80.cu              # Certified TP-local top_p/top_k async (5 zero-spill kernels)
│   ├── mxfp4_bf16tc_sm80.cu               # Hybrid-occupancy BF16-TC MoE + sm80_align_hybrid_tp4 + guarded w2 reduce (22 zero-spill kernels)
│   └── hdlab_sm80/                        # Minimal Apache-2.0 SM80 subset (pora1245/hdlab-vllm-sm80 + _ext ABI)
├── overlays/
│   ├── SHA256SUMS                         # Checksums for all 24 read-only Python overlays
│   ├── dsv4_mxfp4_decode.py               # defer_coeff overlap + dual-populated _scales_ok + 40L deferred Hybrid MoE (THRESH=6, c11)
│   ├── engram.py / model.py               # Dual-NV12 5x sharded Engram (M>=1, exact-BF16 hier_bf16 + capture guard) + SPLIT_MOE=auto + M0=2560
│   ├── host_shm_all_reduce.py             # HierNv12 v8.1 + v9 coalesced 13xuint4 INT6 + plain-gen T2 + kRowQ + H2_INT6 + ag_h1
│   ├── marlin_utils_fp8.py / attention.py # Zero-VRAM cublasLt _ext + full out= write-contract safety guards
│   ├── lmcache_mp_connector.py / lmcache_mq.py # LMCache local-covered + straddling-tail MAX_GAP short-circuit + L2 cap
│   ├── dsv41_dense_mxfp8.py               # 170HX-swept TP=4 KSPLIT_NOBAR & ksplit_nobarrier_split tables
│   ├── host_kv_offload.py                 # NUMA 2x mirrors + NV12 prefill split + local decode + zero-sync gather_dev + island barrier
│   ├── ampere_indexer.py / mqa_logits.py  # Bit-exact BF16x2 MXFP4 decode + UAF-safe contiguous locals + varlen group + C=1 shard + ag_h1
│   ├── model_runner.py / model_state.py   # Certified TP-local top_p/top_k async + prob_sample + dynamic YOCO skip-tail
│   ├── dsv41_measured_policy.py / dflash_speculator.py / row_shard.py / cudagraph_utils.py
│   └── cuda_communicator.py / ampere_mhc.py / mhc.py / marlin_moe.py / dspark.py / dspark_fp8_head.py
├── ops/
│   ├── env.example                        # Sanitized v0.8.1 production .env template
│   ├── start-tp4.sh                       # One-command launcher (24 overlays + 4 built .so + readiness failure check)
│   └── cap-refresh.sh                     # 270W power limit persistence helper
├── verification/                          # v0.8.1 out=/hardening + v0.8.0 + v0.3–v0.7.1 patcher & verification suites (23 host CPU suites)
├── benchmarks/
│   ├── verify_1214_gates.py               # 8/8 production quality & 147K needle/vision/tool/determinism gates
│   ├── bench_longctx_decode.py            # 32x120K pure concurrent long-context decode + warm TTFT benchmark (w/ SSE burst warning)
│   ├── stress_32way_longctx.py            # 32-way long-context zero-queue / passkey / preemption stress harness
│   ├── bench_track_e_steady.py            # 27-point (t0, t1] steady-state short-context A/B benchmark (w/ SSE burst warning)
│   └── results/                           # summary.json + committed v0.3.0 – v0.8.1 JSON/JSONLs
└── docs/
    ├── OPTIMIZATION.md                    # Full v0.1–v0.8.1 engineering ledger, rooflines, negative findings (EN)
    └── OPTIMIZATION.zh-CN.md              # 显存账本、物理天花板归因、负向实验与硬件排坑详解 (ZH)
```

---

## Honest Engineering Notes & Physical 270 W Ceilings

Full details, VRAM ledgers, and negative experiments are in [`docs/OPTIMIZATION.md`](docs/OPTIMIZATION.md) ([中文版](docs/OPTIMIZATION.zh-CN.md)):

- **Why `v0.8.1` Broke `15.5K` Prefill, Prod `p=0.95` `5K` Short `C=32`, and `4K` `120K` `C=32` Simultaneously**: Extending lossless Dual-NV12 sharded Engram to `M >= 1` (`2.97×–5.18×` across `M=1..4096`) cut `C=1..8` step latency and medium-chunk overhead; adaptive `PREFILL_AR_SPLIT_MOE=auto` kept unsplit `M0=2560` on full `4096` chunks while restoring split-MoE overlap on medium/tail chunks (`+3.13% to +4.30%` across all 4 cold prefill lengths); and `VLLM_LMCACHE_SKIP_LOCAL_MAX_GAP_TOKENS=960` eliminated redundant 120K ZMQ/NVMe lookups on `64–193`-token boundary straddlers (`-16.4% to -20.2%` 120K `C=32` warm TTFT, `0` warnings).
- **Why `VLLM_DSV41_COST_MS_FUSED=tp4` Must Stay Explicit (Neither `tp4_nv12` Nor `0`)**: Setting `VLLM_DSV41_COST_MS_FUSED=0` overrides `VLLM_DSV41_OPT_PROFILE=auto` down to single-GPU `COST_MS_BASE` (`-11.6%` on `prose C=32`), while flatter `tp4_nv12` over-drafts `prose C=32` (`-4.5%`). Explicit `tp4` keeps `prose C=32` locked to uniform `k=2` full graphs (`35.75–36.67 ms` in `v0.8.1`).
- **Physical `270 W` Ceilings**: At `4096`-token chunks on 4× Broadwell-EP PCIe Gen3 CMP 170HX, cold prefill saturates `270 W` TDP (`14.9–15.6K tok/s` @ `32K–64K`, `14.4K` @ `128K`, `12.9K` @ `256K`), while `C=32` decode reaches **`5,069 / 5,004 tok/s` (`36.47–36.93 ms`)** short and **`4,075 / 4,038 tok/s` (`45.74–46.00 ms`)** at 120K within the 384-expert MXFP4 HBM2e + 80× cross-island coalesced `INT6` AR roofline.

---

## Acknowledgments

Built on top of [`canoziia/vllm-sm80`](https://github.com/canoziia/vllm-sm80), [`pora1245/hdlab-vllm-sm80`](https://github.com/pora1245/hdlab-vllm-sm80) (Apache-2.0 SM80 kernel suite), [`vLLM`](https://github.com/vllm-project/vllm), [`LMCache`](https://github.com/LMCache/LMCache), and our sibling Dual-NV12 unlock work [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx).
