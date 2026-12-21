<p align="center">
  <img src="assets/dsv41/hero-banner.svg" alt="dsv41-tp4-nvlink-170hx v0.8.0 — DeepSeek-V4.1-Flash-1214 Dual-NV12 TP=4 on 4x CMP 170HX 80GB" width="100%"/>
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
  Built on top of <a href="https://github.com/canoziia/vllm-sm80">canoziia/vllm-sm80</a> with zero image rebuilds — breaking <b>5,000 tok/s on short <code>C=32</code></b> (<b>5,092.5 / 5,039.4 / 4,941.1 tok/s</b> @ <code>36.60–37.38 ms</code> counting; <b>3,387.9 / 2,905.8 / 2,802.2 tok/s</b> code; <b>34.17 ms</b> prose), breaking <b>15,000 tok/s on cold prefill</b> (<b>15,090 / 14,444 / 13,866 / 12,354 tok/s</b> @ <code>32K–256K</code>), pushing full <b>32 × 120K</b> (<code>3.84M</code> unique KV, <code>99.74–99.93%</code> hit) <b>sub-47 ms</b> up to <b>3,960.5 / 3,923.5 tok/s</b> counting (peaking <b>4,020.4 tok/s</b>), <b>2,245.7 / 2,089.5 tok/s</b> code (<code>med 39.24 ms</code>), and <b>1,749.5 / 1,683.6 tok/s</b> prose (<code>42.12 ms</code>), with <b>3.46M–7.64M active KV</b>, <code>1,057–1,129 MiB/GPU</code> post-boot free VRAM, <code>0</code> preemptions, <code>0</code> OOM, and <code>0</code> Xid.
</p>

---

## What's New in `v0.8.0` (Break-5K Decode, `15K` Prefill, 5× Lossless Engram, `defer_coeff` Overlap & Coalesced `INT6`)

`v0.8.0` ships **four orthogonal, bit-exact / zero-spill optimizations** uncovered by post-`v0.7.1` source & operator-budget audits, pushing short `C=32` past **`5,000 tok/s` (`+6.2% to +15.1%` on `counting`/`code` vs `v0.7.1`\*, `+9.3% to +17.7%` across all 9 `C=32` points vs matched `v0.7.0`)**, cold prefill past **`15,000 tok/s` (`+1.8% to +7.1%` vs `v0.7.1` warm; `+0.74% / -0.66% / +0.46% / -0.63%` vs `v0.7.0` cool)**, and 120K `C=32` under **`47 ms/step` (`3,960.5 tok/s`)**:

- **Track 1 — `defer_coeff` Anti-Overlap Fix (`VLLM_OPT_DEFER_COEFF_FIX=1`, [`overlays/dsv4_mxfp4_decode.py`](overlays/dsv4_mxfp4_decode.py), [`verification/patch_tp4_hybrid_moe.py`](verification/patch_tp4_hybrid_moe.py))**:
  - Previously, `fire_pending_mhc_coeff()` was only invoked inside `fused_gate_topk_align()` (`M <= 48`), leaving `CoefficientsMmaBf16` (`mhc_stream`) **100% serialized after MoE** on all 40 backbone layers (`M = 49..192`) and 3 DSpark layers (`M = 9..192`).
  - Firing `fire_pending_mhc_coeff(hidden_states.device)` at the top of `try_run()` (idempotent with `fgta`, CUDA-graph safe) restores full concurrent overlap — GPU-0 verified **`1.97×`** (`7.207 vs 14.163 ms`, `order_fired_before_moe=True`, `coeff_runs=1`).
- **Track 2 — Dual-NV12 Engram Lossless 5× BW Cut + 2D `embed` AG (`VLLM_DSV41_ENGRAM_HIER_SHARDED=1`, `MIN_M=48`, `V_BCAST_MODE=hier_bf16`, `V_EXACT_BF16=1`, [`overlays/model.py`](overlays/model.py), [`overlays/engram.py`](overlays/engram.py), [`verification/patch_v080_engram_nv12.py`](verification/patch_v080_engram_nv12.py), [`verification/verify_v080_engram_nv12.py`](verification/verify_v080_engram_nv12.py))**:
  - Unlocks upstream's lossless `_post_wkv_sharded` on Dual-NV12 TP=4 without requiring full-mesh Lamport P2P: flattens 3D `[M, 6, 256]` `embed` → 2D `[M, 1536]` to hit `HierNv12` AG (**`1.26×–1.37×`**, `M=4096: 3,617.3 → 2,638.6 µs`), reduces `[M, 8]` FP32 `stats` via exact FP32 AR, and distributes only `V` (`[M, 5120]` BF16, `1/5` of `wkv`) via exact-BF16 `HierNv12` (`use_int8=False`, **`max_abs = 0.0`, `bd = 0`**, CUDA Graph `10×` replay `max_abs = 0.0`).
  - Cuts `wkv` collective traffic **5×** (`400 → 80 MiB/chunk` prefill, `18.75 → 3.75 MiB/step` `C=32` decode), speeds up `wkv` **`3.21×–5.06×`** (`M=48: 224.7 → 70.1 µs`, `M=96: 405.9 → 110.2 µs`, `M=192: 746.2 → 181.3 µs` [`-1.13 ms/step` across 2L], **`M=4096: 14,419.3 → 2,851.9 µs` [`-23.13 ms/chunk` across 2L]**), strictly beats `nccl_bcast` (`1.54×–3.32×`), and eliminates the **`200 MiB/GPU`** full-`wkv` AG buffer (on top of `160 MiB/GPU` in-place `_post_wkv_sharded`).
- **Track 3 — Zero-Spill Coalesced `13×uint4` `HierNv12 v9` INT6 Collective (`VLLM_HIER_V9_INT6_COALESCED=1`, `T2=0`, [`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py), [`verification/patch_v080_hier_v9_coalesced.py`](verification/patch_v080_hier_v9_coalesced.py), [`verification/verify_v080_hier_v9_coalesced.py`](verification/verify_v080_hier_v9_coalesced.py))**:
  - Replaces fragmented `st_cg_4`/`st_cg_8` PCIe TX and `uint2`+`__half` RX in the `80×/step` decode collective with SMEM-staged `s_q6_pk[20][13]` coalesced 13-lane `st_cg_16` TX and L1-cached `uint4` RX (`hier_v9_h1_int6_coal_post_collapse<0/1>` [2 active] + `t2` [2 off]; **4/4 new entry kernels verified `0 B stack / 0 B spill`** via `ptxas -v`, `96` regs).
  - 4-GPU verified bit-exact vs legacy (`max_diff = 0.0`, `bd = 0`, `M=7..192` + `|v|=1e8` finite + `40×` stagger + `40×` CUDA Graph replay). 3-way A/B confirms **`int6_coal` wins every `M=16..192`** (`1.015×–1.065×`, `M=160: 102.74 → 96.49 µs`, `M=192: 117.20 → 111.71 µs`), while `int6_t2` trails `coal` (`101.71 / 116.73 µs`) → kept `COALESCED=1, T2=0`.
- **Track 4 — Cold-L2 Hybrid MoE `THRESH=6` + `COLD_W13_CFG=c11`, Prefill `M0=2560` + `SPLIT_MOE=0`, & `+3` Mixed-Spec Buckets ([`verification/patch_v080_prefill_m0.py`](verification/patch_v080_prefill_m0.py), [`verification/verify_v080_overlap_moe.py`](verification/verify_v080_overlap_moe.py))**:
  - Cold-L2 GPU-0 Hybrid MoE sweep (`BM=32, mul_tw=False`) finds a sharp global optimum at **`THRESH=5..6` + `COLD_W13_CFG=c11`** (`E=384, M=192: 0.863 ms` @ `th=6 c11` vs `0.959 ms` @ `v0.7.1 th=16 c13`, **`-96 µs/layer`**; `E=128` `c11` won `6/6` `M` points).
  - Live Candidate A vs B A/B promotes **`VLLM_DSV41_PREFILL_AR_SPLIT_MOE=0` + `VLLM_DSV41_PREFILL_AR_M0=2560`** + 3 extra mixed-spec buckets (`112, 144, 176`, `+40 MiB` graph pool absorbed cleanly with `1,057–1,129 MiB/GPU` post-boot idle VRAM), beating Candidate A on all 4 cold prefill lengths and slashing `120K code C=32 p=0.95` median step **`57.03 → 39.24 ms` (`-17.79 ms`)**.

### Retained `v0.7.x` + `v0.6.x` + `v0.5.0` + `v0.4.0` + `v0.3.0` Foundation

Dual-socket Xeon servers with 4× NVLink-unlocked CMP 170HX 80GB cards form **two NV12 P2P islands** (`GPU 0↔1` on NUMA 0 and `GPU 2↔3` on NUMA 1) separated by a **non-P2P QPI/UPI cross-socket link** (`can_device_access_peer=0` across sockets). `v0.8.0` builds seamlessly on top of:

- **`v0.7.0 / v0.7.1` Deferred-Finalize Hybrid MoE & `BF16x2` Indexer**: 40-layer deferred-finalize (`mul_topk_weights_in_gemm2=False`) + Mid-M (`M=80..127`) Hybrid TP=4 MoE with `will_use_hybrid()` skip-align & fail-closed `_h_fallback_align`; bit-exact vectorized `BF16x2` Indexer `MqaLogits` (`VLLM_DSV41_MQA_FAST_DECODE=1`, `max_abs = 0.0`, `1.20–1.29×` decode & `1.07–1.08×` prefill); full deep-review P0/P1/P2 safety hardening.
- **`v0.6.0 / v0.6.1` Dense Sweep, LMCache SC & Safe HostKV**: 170HX-swept TP=4 Dense `KSPLIT_NOBAR` & `ksplit_nobarrier_split` (`3.67×–6.10×`), zero-VRAM `hier_ag_h1_4` (`1.81×–1.92×`), varlen grouped `paged_mqa_logits` (`2.48×`), LMCache local-covered lookup & `end_session` short-circuit (`-14% to -34%` warm TTFT), `17.6 µs` `nv12_island_barrier`, `-200 MiB/GPU` `model.py` early-free, explicit `VLLM_DSV41_COST_MS_FUSED=tp4`, and `VLLM_DSV41_HOST_KV_NVLINK_DECODE=0` safe local NUMA decode.
- **`v0.5.0 / v0.4.0 / v0.3.0` Core**: `HierNv12 H2_INT6` 6-bit packed prefill AR (`1.16–1.18×` vs `H2_INT8`, `bd == 0`), Dual-NV12 NUMA-mirrored HostKV (`5.28 GiB/island`, **`3,459,085–7,643,462` active KV** + zero-miss early-exit + zero-sync `gather_dev`), hybrid-occupancy `BM=64` BF16-TC MoE (`4 CTAs/SM` on `w2`), 5-kernel certified IEEE-754 TP-local `top_p/top_k` async sampling + Track E `T > 0` prob-sample & chunked AG, dynamic YOCO skip-tail, shared `INT8-g128` Marlin `lm_head`, piecewise prefill graphs, and zero-VRAM HDLAB `_ext` cuBLAS/cuBLASLt handle reuse.

<p align="center">
  <img src="assets/dsv41/architecture.svg" alt="Dual-NV12 TP=4 v0.8.0 Architecture" width="100%"/>
</p>

---

## Measured Performance (`v0.8.0` — `DeepSeek-V4.1-Flash-1214`)

<p align="center">
  <img src="assets/dsv41/bench-en.svg" alt="DeepSeek-V4.1-Flash-1214 Dual-NV12 TP=4 v0.8.0 Benchmark Comparison" width="100%"/>
</p>

> [!NOTE]
> **Testbed & Methodology**: Dual-socket Intel Xeon E5-2687W v4 (48 threads, 499 GiB RAM) + **4× NVIDIA CMP 170HX 80GB** (`122/128/128/124` unlocked SMs, `79.30 GiB` usable HBM, `4× PCIe Gen3 x16`, Dual-NV12 `48/48 @ 25 GB/s`, **`270 W` power cap**, stock V/F, `0 µs` thermal throttling). Official unmodified **`DeepSeek-V4.1-Flash-1214`**, `1M` context, `DSpark k=5`, `HostKV=1` (`3.46M–7.64M` active KV, `HOST_KV_NVLINK_DECODE=0`), `DEFER_COEFF_FIX=1`, `ENGRAM_HIER_SHARDED=1` (`hier_bf16`, `V_EXACT_BF16=1`), `HIER_V9_INT6_COALESCED=1` (`T2=0`), `HYBRID_MOE=1` (`THRESH=6, MID_THRESH=6, E128_THRESH=6, COLD_W13_CFG=c11`), `PREFILL_AR_SPLIT_MOE=0` + `PREFILL_AR_M0=2560`, 14 mixed-spec buckets, `running=0->0, ext_fin=0` zero-interference runs (`max_tokens=500`). All `v0.8.0` numbers below are verbatim from [`benchmarks/results/tp4-270w-1214-v080-track-e-steady.jsonl`](benchmarks/results/tp4-270w-1214-v080-track-e-steady.jsonl), [`benchmarks/results/tp4-270w-1214-v080-longctx-120k.jsonl`](benchmarks/results/tp4-270w-1214-v080-longctx-120k.jsonl), and [`benchmarks/results/tp4-270w-1214-v080-prefill-exact.json`](benchmarks/results/tp4-270w-1214-v080-prefill-exact.json).

### 1. Short-Context Decode (`v0.8.0`, `NVLINK_DECODE=0`, `max_tokens=500`, `r0=0, r1=0, ext_fin=0`) — Break-5K on `C=32`!

| Workload | `C` | **`T=0.0, top_p=1.00`** (tok/s / step) | **`T=1.0, top_p=1.00`** (tok/s / step) | **`T=1.0, top_p=0.95`** (tok/s / step) | `est_acc` (`p=0.95`) | Key Highlights (`Δ` vs `v0.7.1`* / `v0.7.0`) |
|---|---:|---:|---:|---:|---:|---|
| **`counting`** | 1 | **`615.1` (`9.55 ms`)** | **`605.1` (`9.71 ms`)** | **`598.5` (`10.18 / med 9.83 ms`)** | 6.10 | **`+1.4%–1.6%`** vs `v0.7.1`; `9.55 ms` step record |
| **`counting`** | 8 | `2,534.0` (`18.60 / med 18.22 ms`) | **`2,672.9` (`17.43 ms`)** | **`2,588.8` (`19.15 / med 17.92 ms`)** | 6.25 | **`+5.08%`** @ `T=1,p=1` / **`+4.19%`** @ `p=0.95` vs `v0.7.1` |
| **`counting`** | **32** | **`5,039.4` (`36.60 ms`)** | **`5,092.5` (`36.60 ms`)** | **`4,941.1` (`37.38 ms`)** | 5.83 | **Breaks 5,000 tok/s!** **`+7.26%–9.82%`** vs `v0.7.1`, **`+15.83%–17.68%` (`-6.15 to -6.42 ms`)** vs `v0.7.0` |
| **`code`** | 1 | **`463.8` (`9.98 ms`)** | **`420.7` (`10.43 / med 10.13 ms`)** | **`456.3` (`11.43 / med 10.21 ms`)** | 5.21 | **`+8.47%–11.86%`** vs `v0.7.1`; **`+13.25%`** @ `p=0.95` vs `v0.7.0` |
| **`code`** | 8 | **`1,707.0` (`21.24 ms`)** | **`1,468.3` (`22.97 ms`)** | **`1,454.4` (`22.97 ms`)** | 4.18 | **`+8.96%–15.75%`** vs `v0.7.1`; **`+4.34%–7.52%`** (`T=1`) vs `v0.7.0` |
| **`code`** | **32** | **`3,387.9` (`42.33 ms`)** | **`2,905.8` (`46.77 ms`)** | **`2,802.2` (`47.79 ms`)** | 4.15 | **`+6.24%–15.10%`** vs `v0.7.1`; **`+10.65%–17.72%` (`-5.50 to -6.70 ms`)** vs `v0.7.0` |
| **`prose`** | 1 | **`271.7` (`9.29 ms`)** | **`275.8` (`9.49 ms`)** | `266.3` (`9.98 / med 9.60 ms`) | 2.66 | **`9.29 ms`** `T=0` step (`-1.02 ms` vs `v0.7.1`); **`+9.66%`** @ `T=1,p=1` vs `v0.7.0` |
| **`prose`** | 8 | `999.2` (`20.22 / med 19.84 ms`) | `931.3` (`21.41 ms`) | `929.3` (`21.53 ms`) | 2.49 | **`+1.59%–2.70%`** (`T=1`) vs matched `v0.7.0`* |
| **`prose`** | **32** | **`2,135.9` (`34.17 ms`)** | **`1,973.8` (`35.70 ms`)** | **`1,994.6` (`36.83 / med 36.25 ms`)** | 2.30 | **`34.17 ms` (`-1.18 ms`) / `35.70 ms` (`-1.27 ms`)** vs `v0.7.1`; **`+9.30%–10.22%` (`-2.59 to -3.41 ms`)** vs `v0.7.0` |

*\*Note: `v0.7.1` short decode ran `max_tokens=256`, whereas `v0.6.0`, `v0.7.0`, and `v0.8.0` ran matched `max_tokens=500`. On `prose C=32`, `v0.8.0` beat `v0.7.1` on step latency (`34.17 vs 35.35 ms`, `35.70 vs 36.97 ms`) and swept **`9/9`** `C=32` points vs matched `v0.7.0` by **`+9.30% to +17.72%` (`-2.59 to -6.70 ms/step`)**.*

### 2. 120K Pure Concurrent Decode (`32 × 119.9K = 3.84M` Unique Prefixes, `99.74–99.93%` Hit, `max_tokens=500`, `run0=0.0`, `0` Preemptions) — Sub-47 ms `C=32`!

| Workload | `C` | Sampling | **Aggregate (tok/s)** | Per-Req (tok/s) | Step Mean / Med (ms) | **Warm TTFT (s)** | `est_acc` | **Δ vs `v0.7.1`** | **Δ vs `v0.7.0`** |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`counting`** | 1 | `T=1.0, p=0.95` | **529.1** | 529.1 | `11.10 / 10.97` | `0.70` | 5.88 | **`+1.69%` (`-0.19 ms`)** | `-0.60%` |
| **`code`** | 1 | `T=1.0, p=0.95` | **320.1** | 320.1 | `10.62 / 10.64` | `0.71` | 3.40 | **`+7.96%`** | `-0.16%` (`-0.06 ms`) |
| **`prose`** | 1 | `T=1.0, p=0.95` | **255.2** | 255.2 | `11.33 / 10.70` | `0.73` | 2.89 | **`+2.82%`** | `-3.70%` |
| **`counting`** | 8 | `T=1.0, p=0.95` | **2,189.7** | **273.7** | **`21.21 / 21.29`** | `1.73` | 5.88 | **`+0.68%` (`-0.19 ms`)** | **`+2.41%` (`-0.56 ms`)** |
| **`code`** | 8 | `T=1.0, p=0.95` | **1,086.1** | **135.8** | **`24.06 / 23.35`** | `1.73` | 3.26 | **`+5.02%` (`-0.06 ms`)** | **`+1.85%` (`-0.72 ms`)** |
| **`prose`** | 8 | `T=1.0, p=0.95` | **842.5** | 105.3 | `24.51 / 24.55` | `1.91` | 2.57 | **`+2.48%`** | `-0.46%` |
| **`counting`** | **32** | **`T=0.0, p=1.00`** | **3,960.5** | **123.8** | **`46.86 / 46.74`** | `5.68` | 5.89 | **`+5.72%` (`-3.28 ms`)** | **`+11.99%` (`-5.67 ms`)** |
| **`counting`** | **32** | **`T=1.0, p=0.95`** | **3,923.5** | **122.6** | **`47.23 / 47.13`** | `5.66` | 5.88 | **`+4.70%` (`-2.31 ms`)** | **`+11.85%` (`-5.73 ms`)** |
| **`code`** | **32** | **`T=0.0, p=1.00`** | **2,245.7** | **70.2** | `46.16 / 39.98` | `6.02` | 3.26 | **`+3.06%`** | **`+10.13%` (`-5.81 ms`)** |
| **`code`** | **32** | **`T=1.0, p=0.95`** | **2,089.5** | **65.3** | **`45.53 / 39.24`** | `5.91` | 2.98 | **`+2.29%` (`-4.70 ms`)** | **`+7.08%` (`-5.34 ms`)** |
| **`prose`** | **32** | **`T=0.0, p=1.00`** | **1,749.5** | **54.7** | **`50.03 / 54.62`** | `5.99` | 2.74 | **`+1.21%` (`-1.10 ms`)** | **`+5.39%`** |
| **`prose`** | **32** | **`T=1.0, p=0.95`** | **1,683.6** | **52.6** | **`42.12 / 39.36`** | `5.66` | 2.23 | `-1.74%` (**`-1.03 ms`**) | **`+4.45%` (`-0.93 ms`)** |

*Note: On `120K counting C=32 T=0`, `v0.8.0` also peaked at **`4,020.4 tok/s`** (`125.6 tok/s/req`, `47.86 ms / med 46.51 ms`, `acc=6.15`) on the initial pass right after priming `32 × 119,870 = 3,835,834` unique tokens.*

### 3. Exact Cold Prefill (`cached_tokens=0`, `running=0->0`, `ext_fin=0`, `HostKV=1`) — Break-15K!

| Workload | Prompt Tokens | `v0.6.0` | `v0.7.0` (cool) | `v0.7.1` (warm)* | **`v0.8.0`** | **TTFT (s)** | **Δ vs `v0.7.1`*** | **Δ vs `v0.7.0` / `v0.6.0`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **32K Cold** (`c=1`) | 44,417 | 14,811.8 (`2.999 s`) | 14,980.2 (`2.965 s`) | 14,092.0 (`3.152 s`) | **15,090.35** | **`2.943 s`** | **`+7.08%` (`-0.209 s`)** | **`+0.74%`** / **`+1.88%`** |
| **64K Cold** (`c=1`) | 86,283 | 14,122.5 (`6.109 s`) | 14,540.0 (`5.934 s`) | 13,726.5 (`6.286 s`) | **14,444.10** | **`5.974 s`** | **`+5.23%` (`-0.312 s`)** | `-0.66%` / **`+2.28%`** |
| **128K Cold** (`c=1`) | 172,520 | 13,496.5 (`12.783 s`) | 13,802.1 (`12.499 s`) | 13,273.1 (`12.998 s`) | **13,866.13** | **`12.442 s`** | **`+4.47%` (`-0.556 s`)** | **`+0.46%`** / **`+2.74%`** |
| **256K Cold** (`c=1`) | 332,540 | 12,135.9 (`27.401 s`) | 12,432.3 (`26.748 s`) | 12,131.7 (`27.411 s`) | **12,353.52** | **`26.919 s`** | **`+1.83%` (`-0.492 s`)** | `-0.63%` / **`+1.79%`** |

*\*Note: `v0.7.1` cold prefill was measured warm post-decode; `v0.7.0` was a cool post-boot pass. `v0.8.0` sets new all-time highs at `32K` (`15,090.35`, `+0.74%` vs `v0.7.0`) and `128K` (`13,866.13`, `+0.46%` vs `v0.7.0`) while matching `v0.7.0` within `-0.66% / -0.63%` at `64K / 256K`.*

### 4. Verification & Hardware Stability Gates
- **Zero-Spill Kernel Hygiene**: All **68/68** compiled custom SM80 stack kernels (**50 active** + **18 env-gated off**: HostKV `hisparse_gather_nv12_split` 1 + C `fp4` 2 + Track #5a `flat_int6` 2 + Track 4A `w2_reduce` 9 + legacy `v9_h1_int6` 2 + `v9_h1_int6_t2` 2; HostKV = `10 __global__ / 11 ptxas instantiations`; `v0.8.0` added 4 entry kernels: `hier_v9_h1_int6_coal_post_collapse<0/1>` [2 active] + `hier_v9_h1_int6_t2_post_collapse<0/1>` [2 off]) PLUS **10** standalone verified negative-track kernels (`coalesced Track 1 v9 FD` 2 + `Track 3 dense wide` 8) = **`78/78` verified `0 bytes stack frame / 0 bytes spill`** via `ptxas -v`.
- **Automated Verification Suites**: All **18 standalone host CPU selftest suites** (plus 3 standalone `v0.8.0` patcher selftests = 21 total) PASS out of the box (`verify_v080_overlap_moe.py` **`286/286`**, `verify_v080_engram_nv12.py` **`142/142`**, `verify_v080_hier_v9_coalesced.py` **`111 static + 11 patcher + 10 tile + 44 wire_sim`**, `patch_tp4_hybrid_moe.py` **`170/170`**, `verify_indexer_v070.py` **`152/152`**, `bench_bf16tc_occ.py` **`243/243`**, `verify_dense_wide_m192.py` **`4,981`**, `verify_hier_v9_fd.py`, `verify_hier_v9_ext.py`, `verify_v060_ttft_indexer.py` **`116/116`**, `verify_host_kv_overlay.py` **`59/59`**, `verify_hostkv_sm80.py` **`13/13`**, `verify_h2_int6.py`, `sweep_dense_ksplit.py` **`16/16`**, `patch_dense_tp4_ksplit.py` **`28/28`**, `verify_track_e_topp.py` **`32/32`**, `verify_track_e_prob_sample.py` **`119/119`**, `stress_32way_longctx.py` **`4/4`**) + `test_yoco_skip_tail.py` **`6/6`** *(runs inside container `vllm` runtime)* + all 3 `v0.8.0` 4-GPU / GPU-0 suites PASS.
- **Live Production Gates (`benchmarks/verify_1214_gates.py`)**: **`8/8` PASS on first run** (Think+Math `T=1.0`, Parallel 3-Tool Calling & Multi-Turn Synthesis, Structured JSON, Native Vision `carrots.jpeg` w/ ViT offload, 147K Cold Needle **`10.93 s / 13,452 tok/s`**, 147K Warm Reuse **`0.85 s / 99.6%`**, Seeded `T=1.0` `exact_match=True len=248`).
- **Hardware Health**: Post-boot idle free VRAM **`1,057–1,129 MiB/GPU`** (`Graph capturing`: `1.38–1.40 GiB` with `+3` extra mixed-spec buckets `112/144/176`, while Dual-NV12 sharded Engram eliminates the `200 MiB/GPU` full-`wkv` AG buffer on top of `160 MiB/GPU` in-place `_post_wkv_sharded`), post-3.84M-stress free VRAM **`359–429 MiB/GPU`**, **`0` OOM**, **`0` `expandable_segments` errors**, **`0` sticky NV12 flags**, **`0` Xid**, **`0` preemptions**, **`48/48` NVLink active @ 25 GB/s**, `270.00 W` PL unchanged.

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

# 4. Start LMCache (64 GiB L1 + 120 GiB L2 LRU) + vLLM TP4 with v0.8.0 full stack
bash ops/start-tp4.sh

# 5. Wait ~10 min for weight load + CUDA graph capture, then run 8/8 live quality gates
VLLM_BASE_URL=http://127.0.0.1:8000 VLLM_API_KEY=<your-key> \
  python3 benchmarks/verify_1214_gates.py

# Optional: run all 18 standalone host CPU selftests (zero GPU required)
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

## Repository Layout

```text
dsv41-tp4-nvlink-170hx/
├── README.md                              # English overview & v0.8.0 benchmark tables
├── README.zh-CN.md                        # 简体中文说明与全量基准
├── CHANGELOG.md                           # Release notes (v0.1.0 – v0.8.0)
├── LICENSE                                # Apache License 2.0
├── NOTICE                                 # Upstream attribution (canoziia, pora1245/hdlab, vLLM, LMCache)
├── assets/dsv41/                          # Hero banner, topology, and EN/ZH benchmark SVGs (v0.8.0)
├── kernels/
│   ├── build.sh                           # One-command 4-library SM80 build + strict 0-spill ptxas gate
│   ├── hostkv_sm80_kernels.cu             # Dual-NV12 HostKV gather/dedup/zero-miss/gather_dev/island_barrier (10 __global__ / 11 ptxas)
│   ├── tp_local_topp_sm80.cu              # Certified TP-local top_p/top_k async (5 zero-spill kernels)
│   ├── mxfp4_bf16tc_sm80.cu               # Hybrid-occupancy BF16-TC MoE + sm80_align_hybrid_tp4 + guarded w2 reduce (22 zero-spill kernels)
│   └── hdlab_sm80/                        # Minimal Apache-2.0 SM80 subset (pora1245/hdlab-vllm-sm80 + _ext ABI)
├── overlays/
│   ├── SHA256SUMS                         # Checksums for all 24 read-only Python overlays
│   ├── dsv4_mxfp4_decode.py               # defer_coeff MoE overlap fix + 40L deferred Hybrid MoE (THRESH=6, COLD_W13_CFG=c11, skip-align)
│   ├── engram.py / model.py               # Dual-NV12 5x sharded Engram (exact-BF16 hier_bf16 + 2D embed AG) + PREFILL_AR_M0=2560 + early-free
│   ├── host_shm_all_reduce.py             # HierNv12 v8.1 + v9 coalesced 13xuint4 INT6 (0 B spill) + H2_INT6 + ag_h1 + RS/AG-INT8
│   ├── dsv41_dense_mxfp8.py               # 170HX-swept TP=4 KSPLIT_NOBAR & ksplit_nobarrier_split tables
│   ├── host_kv_offload.py                 # NUMA 2x mirrors + NV12 prefill split + local decode + zero-sync gather_dev + island barrier
│   ├── ampere_indexer.py / mqa_logits.py  # Bit-exact BF16x2 MXFP4 decode + UAF-safe contiguous locals + varlen group + C=1 shard + ag_h1
│   ├── lmcache_mp_connector.py / lmcache_mq.py # LMCache local-covered lookup & end_session short-circuit + L2 cap
│   ├── model_runner.py / model_state.py   # Certified TP-local top_p/top_k async + prob_sample + dynamic YOCO skip-tail
│   ├── dsv41_measured_policy.py / dflash_speculator.py / row_shard.py / cudagraph_utils.py
│   └── cuda_communicator.py / ampere_mhc.py / mhc.py / marlin_moe.py / marlin_utils_fp8.py / attention.py / dspark.py / dspark_fp8_head.py
├── ops/
│   ├── env.example                        # Sanitized v0.8.0 production .env template
│   ├── start-tp4.sh                       # One-command launcher (24 overlays + 4 built .so + 120 GiB L2 cap)
│   └── cap-refresh.sh                     # 270W power limit persistence helper
├── verification/                          # v0.8.0 overlap/MoE, Engram NV12, Coalesced INT6 + v0.3–v0.7.1 patcher & verification suites
├── benchmarks/
│   ├── verify_1214_gates.py               # 8/8 production quality & 147K needle/vision/tool/determinism gates
│   ├── bench_longctx_decode.py            # 32x120K pure concurrent long-context decode + warm TTFT benchmark
│   ├── stress_32way_longctx.py            # 32-way long-context zero-queue / passkey / preemption stress harness
│   ├── bench_track_e_steady.py            # 27-point (t0, t1] steady-state short-context A/B benchmark
│   └── results/                           # summary.json + committed v0.3.0 – v0.8.0 JSON/JSONLs
└── docs/
    ├── OPTIMIZATION.md                    # Full v0.1–v0.8.0 engineering ledger, rooflines, negative findings (EN)
    └── OPTIMIZATION.zh-CN.md              # 显存账本、物理天花板归因、负向实验与硬件排坑详解 (ZH)
```

---

## Honest Engineering Notes & Physical 270 W Ceilings

Full details, VRAM ledgers, and negative experiments are in [`docs/OPTIMIZATION.md`](docs/OPTIMIZATION.md) ([中文版](docs/OPTIMIZATION.zh-CN.md)):

- **Why `v0.8.0` Broke `5,000 tok/s` Short `C=32` & `15,000 tok/s` Cold Prefill**: Four orthogonal bottlenecks compounded cleanly: (1) fixing `fire_pending_mhc_coeff()` at the top of `try_run()` unserialized `CoefficientsMmaBf16` across all 43 layers (`1.97×` overlap); (2) Dual-NV12 sharded Engram cut `wkv` traffic `5×` with bit-exact `hier_bf16` (`-23.13 ms/chunk` prefill, `-1.13 ms/step` decode, `-200 MiB/GPU` peak buffer); (3) coalesced `13×uint4` `st_cg_16` TX / L1-cached `uint4` RX cut `80×/step` decode AR (`-5.5 to -6.3 µs/call`, `0 B spill`); and (4) Cold-L2-swept `THRESH=6 + COLD_W13_CFG=c11` (`-96 µs/layer`) + `PREFILL_AR_SPLIT_MOE=0, M0=2560` + 3 extra mixed-spec buckets (`112/144/176`) tightened both compute and graph utilization.
- **Why `VLLM_DSV41_COST_MS_FUSED=tp4` Must Stay Explicit (Neither `tp4_nv12` Nor `0`)**: Setting `VLLM_DSV41_COST_MS_FUSED=0` overrides `VLLM_DSV41_OPT_PROFILE=auto` down to single-GPU `COST_MS_BASE` (`-11.6%` on `prose C=32`), while flatter `tp4_nv12` over-drafts `prose C=32` (`-4.5%`). Explicit `tp4` keeps `prose C=32` locked to uniform `k=2` full graphs (`34.17–36.83 ms` in `v0.8.0`).
- **Physical `270 W` Ceilings**: At `4096`-token chunks on 4× Broadwell-EP PCIe Gen3 CMP 170HX, cold prefill saturates `270 W` TDP (`14.4–15.1K tok/s` @ `32K–64K`, `13.9K` @ `128K`, `12.4K` @ `256K`), while `C=32` decode reaches **`5,093 tok/s` (`36.60 ms`)** short and **`3,961 tok/s` (`46.86 ms`)** at 120K within the 384-expert MXFP4 HBM2e + 80× cross-island `INT6` AR roofline.

---

## Acknowledgments

Built on top of [`canoziia/vllm-sm80`](https://github.com/canoziia/vllm-sm80), [`pora1245/hdlab-vllm-sm80`](https://github.com/pora1245/hdlab-vllm-sm80) (Apache-2.0 SM80 kernel suite), [`vLLM`](https://github.com/vllm-project/vllm), [`LMCache`](https://github.com/LMCache/LMCache), and our sibling Dual-NV12 unlock work [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx).
