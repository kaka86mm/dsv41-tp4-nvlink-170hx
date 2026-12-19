<p align="center">
  <img src="assets/dsv41/hero-banner.svg" alt="dsv41-tp4-nvlink-170hx — DeepSeek-V4.1-Flash-1214 Dual-NV12 TP=4 on 4x CMP 170HX 80GB" width="100%"/>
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
  Production <b>Dual-NV12 TP=4</b> deployment stack, <b>55/55 zero-spill SM80 CUDA kernels (51 active)</b>, and 24 read-only overlays for official unmodified <b>DeepSeek-V4.1-Flash-1214</b> (<code>MXFP4/FP8 · 1M context · DSpark k=5 · native vision</code>) on four <b>NVIDIA CMP 170HX 80GB</b> GPUs at <b>270 W</b>.<br/>
  Built on top of <a href="https://github.com/canoziia/vllm-sm80">canoziia/vllm-sm80</a> with zero image rebuilds — delivering <b>4,433 / 2,990 / 1,936 tok/s</b> short <code>C=32</code> decode (<code>T=0</code>; <b>4,334 / 2,512 / 1,840</b> @ <code>T=1.0, p=0.95</code>), <b>3,577 / 3,541 tok/s</b> at full <b>32 × 120K</b> (<code>T=0 / T=1.0, p=0.95</code>) with <b>4.20–4.65 s</b> warm TTFT (<code>-21% to -34%</code>), <b>14,812 / 14,123 / 13,497 / 12,136 tok/s</b> warm cold prefill (<code>15,100 / 12,278</code> pre-decode cool) &amp; <b>3.46M–7.64M active KV</b> via hardened Dual-NV12 NUMA-mirrored HostKV offload, sub-10 ms <code>C=1</code> decode (down to <b>9.30 ms</b>), <code>0</code> preemptions, <code>0</code> OOM, and <code>0</code> Xid.
</p>

---

## What's New in `v0.6.0` (Hybrid TP=4 MoE + Dense `KSPLIT_NOBAR` + `HierNv12 AG_H1` + Varlen Indexer + LMCache Short-Circuit + HostKV/VRAM Hardening)

Building on `v0.5.0`'s `H2_INT6` prefill and zero-sync HostKV base, `v0.6.0` lands **all deep-review P0/P1/P2 fixes**, a **`-200 MiB/GPU` peak-VRAM fix** for simultaneous 120K warm admission, and **seven empirically A/B-tested optimization tracks** (all **55/55** compiled custom SM80 kernels verified **`0 B stack / 0 B spill`** via `ptxas -v`, with two honest negatives kept env-gated OFF):

- **Hybrid TP=4 Split-Hot/Cold MoE (`VLLM_OPT_TP4_HYBRID_MOE=1`, [`kernels/mxfp4_bf16tc_sm80.cu`](kernels/mxfp4_bf16tc_sm80.cu), [`overlays/dsv4_mxfp4_decode.py`](overlays/dsv4_mxfp4_decode.py), [`verification/patch_tp4_hybrid_moe.py`](verification/patch_tp4_hybrid_moe.py))**:
  - Adds the 13th kernel `sm80_align_hybrid_tp4_kernel` (`22` regs, `0 B spill`), routing cold decode experts (`count < 16`) to `dsv4_mxfp4_decode` (`dec2`) and hot experts (`count >= 16`) concurrently to zero-spill `BF16-TC BM=32` (`MIN_M=128, THRESH=16, BM=32, CONCURRENT=1`, only `+20 MiB` CUDA graph pool).
  - GPU-0 microbench (`bench_bf16tc_occ.py --hybrid-bench`): **`6/6` wins** (`1.08–1.185×` @ `M=128`, `cos >= 0.999994`). Live 1-variable A/B slashes `C=32` step time by **`-1.30 to -2.45 ms`**, driving `25/27` short-decode wins vs `v0.5.0` (`9/9` on `C=32`): `counting C=32` jumps to **`4,433.1 tok/s (41.89 ms, +5.6%)`** @ `T=0.0` and **`4,334.0 tok/s (42.72 ms, +5.3%)`** @ `T=1.0, p=0.95`.
- **170HX-Swept TP=4 Dense `KSPLIT_NOBAR` & `ksplit_nobarrier_split` (`VLLM_OPT_TP4_KSPLIT_NOBAR=1`, [`overlays/dsv41_dense_mxfp8.py`](overlays/dsv41_dense_mxfp8.py), [`verification/sweep_dense_ksplit.py`](verification/sweep_dense_ksplit.py))**:
  - Empirically swept per-shape lock-free dense tables on 122-SM CMP 170HX (`tp4-270w-1214-v060-dense-ksplit.json`): `ksplit_nobarrier_split` accelerates `(1280, 12288)` by **`3.67×–6.10×`** (`M=24: 101.48 → 16.62 µs`), plus `1.04×–1.38×` on `(2048, 5120)`, `(1280, 8192)`, `(576, 5120)`, and `swiglu` (all `cos = 1.0`, exhaustive `M=1..64` PASS), boosting `counting C=8` **`+4.5% to +6.5%`** (`2,613.7 / 2,618.6 tok/s`, `17.82 / 17.78 ms`).
- **Zero-VRAM `HierNv12` `hier_ag_h1_4` Indexer AllGather (`VLLM_HIER_AG_H1=1`, [`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py), [`overlays/ampere_indexer.py`](overlays/ampere_indexer.py))**:
  - Three zero-spill `hier_ag_h1_4` instantiations (`48` regs, `4 B` smem, dedicated `4 × 128 KiB` isolated ping-pong slots) accelerate indexer top-k AllGather **`1.81×–1.92×`** (`96 KB: 70.59 → 36.77 µs`, `122.9 KB: 73.49 → 40.58 µs`, exact `bd == 0`).
- **Varlen Grouped `paged_mqa_logits`, `C=1` TP=4 Indexer Row Sharding, & Multi-Request Compact Reader ([`overlays/ampere_indexer.py`](overlays/ampere_indexer.py), [`overlays/mqa_logits.py`](overlays/mqa_logits.py))**:
  - `VLLM_DSV41_INDEXER_VARLEN_GROUP=1`, `VLLM_DSV41_INDEXER_C1_SHARD=1`, `VLLM_DSV41_INDEXER_READER_COMPACT_MULTIREQ=1`: **`2.48×`** @ 120K `rows=48` (`1.172 → 0.473 ms`), `6/6` GPU bit-exact (`max_abs = 0.0`).
- **LMCache Local-Covered Lookup Short-Circuit + `end_session` Bypass (`VLLM_LMCACHE_SKIP_LOCAL_COVERED_LOOKUP=1`, [`overlays/lmcache_mp_connector.py`](overlays/lmcache_mp_connector.py))**:
  - Bypasses redundant synchronous LMCache ZMQ `lookup` and `end_session` RPCs whenever local GPU + HostKV already covers the prompt (`0` `Session not found` warnings), cutting 120K warm TTFT by **`-14.4% to -33.8%`** (`C=1: 0.56 s`, `C=8: 1.48–1.59 s`, `C=32: 4.20–4.65 s`).
- **HostKV Intra-Island NV12 Publish Barrier + P0/P1 Hardening + `-200 MiB/GPU` Peak-VRAM Fix ([`kernels/hostkv_sm80_kernels.cu`](kernels/hostkv_sm80_kernels.cu), [`overlays/host_kv_offload.py`](overlays/host_kv_offload.py), [`overlays/model.py`](overlays/model.py))**:
  - Adds the 10th HostKV kernel `nv12_island_barrier_kernel` (`14` regs, `0 B spill`, **`17.56 µs/call`**, `VLLM_DSV41_HOST_KV_NV12_PUBLISH_BARRIER=1`), lifting `256K` (`333K` tok) cold prefill **`+2.3% to +3.5%`** (`12,135.9` warm / **`12,277.8 tok/s`** cool).
  - Hardens zero-sync `gather_dev` (OOB bounds + symmetric `-1` overflow remap), `exit_barrier` release ordering, top-of-`entry_barrier` sticky-error fast-abort, periodic non-capturing `RuntimeError` fail-closed checks (`33/33` 4-GPU + `59/59` CPU PASS), and frees dead `mhc_post_tilelang` tensors right before `layer.engram(...)` in `overlays/model.py` (**`-200 MiB/GPU` peak** during simultaneous 120K warm-admission bursts → **`0` OOM** at `3.46M–7.64M` active KV).
- **Honest Negatives Kept OFF**: `VLLM_HIER_V9_FLAT_INT6=0` (`0.930×` at `M <= 6`, 2-barrier latency-bound), `VLLM_DSV41_COST_MS_FUSED=tp4` (retaining stock `tp4_fused`; `tp4_nv12` over-drafted `prose C=32` by `-4.5%` and explicit `0` overrode `OPT_PROFILE=auto` by `-11.6%`), and **`VLLM_DSV41_HOST_KV_NVLINK_DECODE=0`** (`v0.6.1` hotfix: upstream `hisparse_resolve_residency` uses multi-warp LRU atomics and is non-deterministic across GPUs — `diffs_swap_c=19/20, diffs_swap_h=19/20` at `T=192`; keeping decode on local NUMA-mirrored `hisparse_gather_compact` eliminates cross-rank `gpu_slab` drift & deadlock at `~9 µs` zero-miss latency while preserving single-owner deterministic Dual-NV12 prefill).

### Retained `v0.5.0` + `v0.4.0` + `v0.3.0` Foundation

Dual-socket Xeon servers with 4× NVLink-unlocked CMP 170HX 80GB cards form **two NV12 P2P islands** (`GPU 0↔1` on NUMA 0 and `GPU 2↔3` on NUMA 1) separated by a **non-P2P QPI/UPI cross-socket link** (`can_device_access_peer=0` across sockets). `v0.6.0` builds seamlessly on top of:

- **`v0.5.0` Prefill & Zero-Sync Foundation**: `HierNv12 H2_INT6` 6-bit packed prefill AllReduce (`-23.5%` cross-socket DMA, `1.16–1.18×` vs `H2_INT8`, `bd == 0`, `cos = 0.999757`), HostKV 1-warp zero-miss decode early-exit + device-driven zero-sync prefill `sm80_prefill_gather_nv12_split_dev`, hybrid-occupancy `BM=64 w2` (`4 CTAs/SM`, `0 B spill`), and `VLLM_OPT_DENSE_HDLAB_SEL=0` / `VLLM_DSV41_SPARSE_MLA_HEAD32=0`.
- **`v0.4.0` Long-Context Capacity & Production `top_p` Foundation**: Dual-NV12 NUMA-mirrored HostKV offload (`5.28 GiB/island`, `mbind=True`, **`3,459,085–7,643,462` active KV** = `3.30×–7.29×` @ 1M), 5-kernel certified exact IEEE-754 TP-local `top_p/top_k` async sampling (`VLLM_OPT_TP_LOCAL_TOP_P_ASYNC=1`), `HierNv12 v9` packed `INT6` decode AR (`-25%` cross-socket decode traffic), hardened dynamic YOCO skip-tail (`6/6` tests), in-place Engram (`-160 MiB/GPU`), and `LMCACHE_L2_MAX_GB=120` LRU cap.
- **`v0.3.0` Zero-Spill SM80 Core**: Original 12-kernel BF16-TC MoE, Track A `HierNv12-RS/AG-INT8`, Track D-v2 single-term BF16 `mHC`, Track E `T > 0` prob-sample + chunked AG, shared `INT8-g128` Marlin `lm_head`, piecewise prefill CUDA graphs, and zero-VRAM HDLAB `_ext` cuBLAS/cuBLASLt handle reuse.

<p align="center">
  <img src="assets/dsv41/architecture.svg" alt="Dual-NV12 TP=4 v0.6.0 Architecture" width="100%"/>
</p>

---

## Measured Performance (`v0.6.0` — `DeepSeek-V4.1-Flash-1214`)

<p align="center">
  <img src="assets/dsv41/bench-en.svg" alt="DeepSeek-V4.1-Flash-1214 Dual-NV12 TP=4 Benchmark Comparison" width="100%"/>
</p>

> [!NOTE]
> **Testbed & Methodology**: Dual-socket Intel Xeon E5-2687W v4 (48 threads, 499 GiB RAM) + **4× NVIDIA CMP 170HX 80GB** (`122/128/128/124` unlocked SMs, `79.30 GiB` usable HBM, `4× PCIe Gen3 x16`, Dual-NV12 `48/48 @ 25 GB/s`, **`270 W` power cap**, stock V/F, `0 µs` thermal throttling). Official unmodified **`DeepSeek-V4.1-Flash-1214`**, `1M` context, `DSpark k=5`, `HostKV=1` (`3.46M–7.64M` active KV), `ar_dtype=int6`, `H2_INT6=1`, `HYBRID_MOE=1`, `TP4_KSPLIT_NOBAR=1`, `AG_H1=1`, `LMCACHE_SKIP_LOCAL=1`, `COST_MS_FUSED=tp4`, `running=0->0` zero-interference runs. All `v0.6.0` numbers below are verbatim from [`benchmarks/results/tp4-270w-1214-v060-prefill-exact.json`](benchmarks/results/tp4-270w-1214-v060-prefill-exact.json), [`benchmarks/results/tp4-270w-1214-v060-hyb0-prefill-exact.json`](benchmarks/results/tp4-270w-1214-v060-hyb0-prefill-exact.json), [`benchmarks/results/tp4-270w-1214-v060-track-e-steady.jsonl`](benchmarks/results/tp4-270w-1214-v060-track-e-steady.jsonl), and [`benchmarks/results/tp4-270w-1214-v060-longctx-120k.jsonl`](benchmarks/results/tp4-270w-1214-v060-longctx-120k.jsonl).

### 1. Cold Prefill (`cached_tokens=0`, `running=0->0`, `HostKV=1`)

| Workload | Prompt Tokens | `v0.5.0` Baseline | `v0.6.0` Pre-Decode Cool (`hyb0`*) | **`v0.6.0` Final (`hyb1`, Post-Decode Warm)** | Delta vs `v0.5.0` (Cool / Warm) |
|---|---:|---:|---:|---:|---:|
| **32K Cold** (`c=1`) | 44,419 | 14,925.9 tok/s | **15,100.3 tok/s** (`2.942 s`) | **14,811.8 tok/s** (`2.999 s`) | **+1.2%** / -0.8% |
| **64K Cold** (`c=1`) | 86,279 | 14,260.6 tok/s | **14,415.3 tok/s** (`5.985 s`) | **14,122.5 tok/s** (`6.109 s`) | **+1.1%** / -1.0% |
| **128K Cold** (`c=1`) | 172,521 | 13,396.3 tok/s | **13,625.7 tok/s** (`12.661 s`) | **13,496.5 tok/s** (`12.783 s`) | **+1.7%** / **+0.8%** |
| **256K Cold** (`c=1`) | 332,540 | 11,858.2 tok/s | **12,277.8 tok/s** (`27.085 s`) | **12,135.9 tok/s** (`27.401 s`) | **+3.5%** / **+2.3%** |
| **32 × 119K Concurrent Prime** (`wave=4`) | 3,817,433 | 14,069.2 tok/s | 14,026.7 tok/s (`269.6 s`) | **13,928.0 tok/s** (`274.1 s`) | -0.3% / -1.0% (`0` preemptions) |

*\*`VLLM_OPT_TP4_HYBRID_MOE` is strictly decode-only (`M <= 192`) so `hyb0` and `hyb1` execute identical prefill kernels; the ~1.5% spread reflects thermal clock headroom right after boot (`hyb0`) vs directly after a 27-point decode sweep (`hyb1`).*

### 2. Short-Context Decode (`v0.6.0`, `25/27` Wins vs `v0.5.0`, `9/9` on `C=32`, `max_tokens=500`)

| Workload | `C` | **`T=0.0, top_p=1.00`** (tok/s / step) | **`T=1.0, top_p=0.95`** (tok/s / step) | `est_acc` (`T=1.0, p=0.95`) | `C=32` / Key Δ vs `v0.5.0` |
|---|---:|---:|---:|---:|---:|
| **`counting`** | 1 | `600.0` (`9.79 ms`) | **`600.1` (`9.79 ms`)** | 5.88 | `T=1,p=1`: `607.1 (9.68 ms)` |
| **`counting`** | 8 | **`2,613.7` (`17.82 ms`)** | **`2,618.6` (`17.78 ms`)** | 5.88 | **`+4.5%` / `+6.5%` (`-1.16 ms`)** |
| **`counting`** | **32** | **`4,433.1` (`41.89 ms`)** | **`4,334.0` (`42.72 ms`)** | 5.82 | **`+5.6%` (`-2.34 ms`) / `+5.3%` (`-2.05 ms`)** |
| **`code`** | 1 | **`463.5` (`9.89 ms`)** | **`395.7` (`10.10 ms`)** | 4.00 | `T=0` & `T=1,p=1` (`9.92 ms`) **< 10 ms** |
| **`code`** | 8 | **`1,693.1` (`21.74 ms`)** | **`1,405.8` (`22.88 ms`)** | 4.02 | **`+2.9%` / `+2.0%` (`-0.86 ms`)** |
| **`code`** | **32** | **`2,989.9` (`45.88 ms`)** | **`2,512.3` (`53.03 ms`)** | 4.19 | **`+1.5%` (`-2.23 ms`) / `+4.4%` (`-2.45 ms`)** |
| **`prose`** | 1 | **`274.1` (`9.30 ms`)** | **`275.7` (`9.54 ms`)** | 2.63 | **`+4.6%` (`-0.34 ms`) / `+4.5%`** |
| **`prose`** | 8 | **`1,004.7` (`21.20 ms`)** | **`924.3` (`19.85 ms`)** | 2.29 | **`+1.6%` (`-0.98 ms`) @ `p=0.95`** |
| **`prose`** | **32** | **`1,935.9` (`39.77 ms`)** | **`1,839.8` (`39.68 ms`)** | 2.29 | **`+1.9%` (`-1.30 ms`)**; `T=1,p=1`: `1,833.7 (37.57 ms)` |

*(With `HostKV=1` active, `v0.6.0` pushes `C=1` below **10.0 ms/step** on `counting` `9.68–9.79 ms`, `prose` `9.30–9.73 ms`, and `code` `9.89–9.92 ms` [`T=0` / `T=1,p=1`], while `C=32` hits **4,433.1 / 4,334.0 tok/s** on `counting` and **2,989.9 / 2,512.3 tok/s** on `code`.)*

### 3. 120K Pure Concurrent Decode & Warm TTFT (`32 × 119K = 3.82M` Unique Prefixes, `99.5–99.6%` Hit, `0` Preemptions)

| Workload | `C` | Sampling | **Aggregate (tok/s)** | Per-Req (tok/s) | Step Mean / Med (ms) | **Warm TTFT (s)** | `est_acc` |
|---|---:|---|---:|---:|---:|---:|---:|
| **`counting`** | 1 | `T=1.0, p=0.95` | **524.0** (`+2.2%`) | 524.0 | `11.22 / 11.17` | **0.56** (`-14.4%`) | 5.88 |
| **`code`** | 1 | `T=1.0, p=0.95` | **273.5** | 273.5 | `10.94 / 10.91` | **0.56** (`-13.8%`) | 2.99 |
| **`prose`** | 1 | `T=1.0, p=0.95` | **223.4** | 223.4 | `10.76 / 10.83` | **0.60** (`-7.7%`) | 2.40 |
| **`counting`** | 8 | `T=1.0, p=0.95` | **2,156.9** (`+2.9%`) | 269.6 | `21.57 / 21.45` | **1.54** (`-25.0%`) | 5.88 |
| **`code`** | 8 | `T=1.0, p=0.95` | **1,067.1** (`+1.6%`) | 133.4 | `24.57 / 24.10` | **1.59** (`-20.9%`) | 3.27 |
| **`prose`** | 8 | `T=1.0, p=0.95` | **809.6** (`+0.6%`) | 101.2 | `23.83 / 23.51` | **1.48** (`-20.9%`) | 2.41 |
| **`counting`** | **32** | `T=0.0, p=1.00` | **3,576.6** (`+2.7%`) | 111.8 | `51.96 / 51.88` | `7.13*` | 5.88 |
| **`counting`** | **32** | **`T=1.0, p=0.95`** | **3,541.4** (`+2.0%`) | **110.7** | **`52.43 / 52.32`** | **4.50** (`-25.0%`) | 5.88 |
| **`code`** | **32** | `T=0.0, p=1.00` | **2,056.2** | 64.3 | `48.92 / 40.78` | **4.20** (`-33.8%`) | 3.16 |
| **`code`** | **32** | **`T=1.0, p=0.95`** | **1,914.1** | **59.8** | **`51.40 / 42.12`** | **4.34** (`-25.6%`) | 3.07 |
| **`prose`** | **32** | `T=0.0, p=1.00` | **1,594.4** | 49.8 | `52.24 / 60.27` | **4.59** (`-25.6%`) | 2.59 |
| **`prose`** | **32** | **`T=1.0, p=0.95`** | **1,606.4** (`+1.0%`) | **50.2** | **`44.91 / 41.59`** | **4.65** (`-20.9%`) | 2.26 |

*\*First `C=32` wave after priming restores 1–3 LMCache-evicted prefixes; all 5 subsequent `C=32` waves sustain **`4.20–4.65 s`** warm TTFT (`-20.9% to -33.8%` vs `v0.5.0`'s `5.83–6.34 s`).*

### 4. Verification & Hardware Stability Gates
- **Zero-Spill Kernel Hygiene**: All **55/55** compiled custom SM80 CUDA kernels (**51 active**: `Track A` 6 + `B-v2/Track #7` 13 + `Track C` 6 [`flat/int8/int6`] + `H2_INT6` 2 + `Track #3 ag_h1` 3 + `Track E prob` 6 + `Track E top_p` 5 + `HostKV` 10; plus **4 env-gated off**: `C fp4` 2 + `Track #5a flat_int6` 2) verified **`0 bytes stack frame / 0 bytes spill`** via `ptxas -v`.
- **Automated Verification Suites**: `verify_host_kv_overlay.py` **`59/59`**, `verify_hostkv_sm80.py` **`13/13` CPU + `33/33` 4-GPU**, `verify_v060_ttft_indexer.py` **`146/146` CPU + `6/6` GPU (`max_abs=0.0`)**, `verify_hier_v9_ext.py` **CPU + 4-GPU (`ag_h1 1.81–1.92×`, `bd == 0`)**, `verify_h2_int6.py` **CPU + 4-GPU (`bd == 0`, `cos = 0.999757`)**, `bench_bf16tc_occ.py` **`73/73` CPU + GPU (`6/6` hybrid wins, `cos >= 0.999994`)**, `sweep_dense_ksplit.py` + `patch_dense_tp4_ksplit.py` **`16/16 + 28/28` CPU + GPU-0 `M=1..64`**, `patch_tp4_hybrid_moe.py` **`58/58`**, `verify_track_e_topp.py` **`32/32`**, `verify_track_e_prob_sample.py` **`119/119` CPU + `165/165` 4-GPU**, `test_yoco_skip_tail.py` **`6/6`**, `stress_32way_longctx.py` **`4/4`** — all PASS.
- **Live Production Gates (`benchmarks/verify_1214_gates.py`)**: **`8/8` PASS** (Think+Math `T=1.0`, Parallel 3-Tool Calling & Multi-Turn Synthesis, Structured JSON, Native Vision `carrots.jpeg` w/ ViT offload, 147K Cold Needle **`13,804–14,182 tok/s`**, 147K Warm Reuse **`0.64–0.66 s / 99.6%`**, Seeded `T=1.0` Determinism).
- **Hardware Health**: Post-boot free VRAM **`1,119–1,171 MiB/GPU`** (`473–523 MiB/GPU` post-short-decode; `33–83 MiB/GPU` unmapped NVML post-`333K + 32×120K`, `0` OOM), **`0` LMCache `Session not found` warnings**, **`0` Xid**, **`0` preemptions**, **`48/48` NVLink active lanes (`replay=0, recovery=0` delta)**.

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

# 4. Start LMCache (64 GiB L1 + 120 GiB L2 LRU) + vLLM TP4 with v0.6.0 full stack
bash ops/start-tp4.sh

# 5. Wait ~10 min for weight load + CUDA graph capture, then run 8/8 live quality gates
VLLM_BASE_URL=http://127.0.0.1:8000 VLLM_API_KEY=<your-key> \
  python3 benchmarks/verify_1214_gates.py

# Optional: run local CPU selftests (zero GPU required)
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

## Repository Layout

```text
dsv41-tp4-nvlink-170hx/
├── README.md                              # English overview & v0.6.0 benchmark tables
├── README.zh-CN.md                        # 简体中文说明与全量基准
├── CHANGELOG.md                           # Release notes (v0.1.0 – v0.6.0)
├── LICENSE                                # Apache License 2.0
├── NOTICE                                 # Upstream attribution (canoziia, pora1245/hdlab, vLLM, LMCache)
├── assets/dsv41/                          # Hero banner, topology, and EN/ZH benchmark SVGs
├── kernels/
│   ├── build.sh                           # One-command 4-library SM80 build + strict 0-spill ptxas gate
│   ├── hostkv_sm80_kernels.cu             # Dual-NV12 HostKV gather/dedup/zero-miss/gather_dev/island_barrier (10 zero-spill kernels)
│   ├── tp_local_topp_sm80.cu              # Certified TP-local top_p/top_k async (5 zero-spill kernels)
│   ├── mxfp4_bf16tc_sm80.cu               # Hybrid-occupancy BF16-TC MoE + sm80_align_hybrid_tp4 (13 zero-spill kernels)
│   └── hdlab_sm80/                        # Minimal Apache-2.0 SM80 subset (pora1245/hdlab-vllm-sm80 + _ext ABI)
├── overlays/
│   ├── SHA256SUMS                         # Checksums for all 24 read-only Python overlays
│   ├── dsv4_mxfp4_decode.py               # Track #7 Hybrid TP=4 MoE (dec2 cold + BF16-TC BM=32 hot)
│   ├── dsv41_dense_mxfp8.py               # Track #2 170HX-swept TP=4 KSPLIT_NOBAR & ksplit_nobarrier_split tables
│   ├── host_kv_offload.py                 # NUMA 2x mirrors + NV12 split + zero-sync gather_dev + island publish barrier + P0/P1 hardening
│   ├── host_shm_all_reduce.py             # HierNv12 v8.1 + v9 (int8/int6/fp4) + H2_INT6 + Track #3 ag_h1 + RS/AG-INT8
│   ├── ampere_indexer.py / mqa_logits.py  # Varlen grouped paged_mqa_logits + C=1 TP=4 row shard + multi-req compact reader + ag_h1
│   ├── lmcache_mp_connector.py / lmcache_mq.py # LMCache local-covered lookup & end_session short-circuit + L2 cap
│   ├── model.py                           # Early free of dead mhc_post_tilelang tensors before engram (-200 MiB/GPU peak) + shared INT8 head
│   ├── model_runner.py / model_state.py   # Certified TP-local top_p/top_k async + prob_sample + dynamic YOCO skip-tail
│   ├── engram.py / dsv41_measured_policy.py / dflash_speculator.py / row_shard.py / cudagraph_utils.py
│   └── cuda_communicator.py / ampere_mhc.py / mhc.py / marlin_moe.py / marlin_utils_fp8.py / attention.py / dspark.py / dspark_fp8_head.py
├── ops/
│   ├── env.example                        # Sanitized v0.6.0 production .env template
│   ├── start-tp4.sh                       # One-command launcher (24 overlays + 4 built .so + 120 GiB L2 cap)
│   └── cap-refresh.sh                     # 270W power limit persistence helper
├── verification/                          # HostKV, top_p, YOCO skip-tail, HierNv12 H2_INT6/ag_h1, Hybrid MoE, Dense sweep, Indexer, Track A/C/D/E suites
├── benchmarks/
│   ├── verify_1214_gates.py               # 8/8 production quality & 147K needle/vision/tool/determinism gates
│   ├── bench_longctx_decode.py            # 32x120K pure concurrent long-context decode + warm TTFT benchmark
│   ├── stress_32way_longctx.py            # 32-way long-context zero-queue / passkey / preemption stress harness
│   ├── bench_track_e_steady.py            # 27-point (t0, t1] steady-state short-context A/B benchmark
│   └── results/                           # summary.json + committed v0.3.0 / v0.4.0 / v0.5.0 / v0.6.0 JSON/JSONLs
└── docs/
    ├── OPTIMIZATION.md                    # Full v0.1–v0.6 engineering ledger, rooflines, negative findings (EN)
    └── OPTIMIZATION.zh-CN.md              # 显存账本、物理天花板归因、负向实验与硬件排坑详解 (ZH)
```

---

## Honest Engineering Notes & Physical 270 W Ceilings

Full details, VRAM ledgers, and negative experiments are in [`docs/OPTIMIZATION.md`](docs/OPTIMIZATION.md) ([中文版](docs/OPTIMIZATION.zh-CN.md)):

- **Why `VLLM_OPT_TP4_HYBRID_MOE=1` Unlocked `+5.2%–5.6%` at `C=32` After `BM=32` Alone Failed in `v0.3.0`**: In `v0.3.0`, routing *all* 384 experts to `BF16-TC BM=32` at `M=192` wasted Tensor Core tiles on cold experts receiving 1–4 tokens. Splitting experts in `sm80_align_hybrid_tp4_kernel` so cold experts (`< 16` tokens) stay on `dec2` while hot experts (`>= 16` tokens) run concurrently on `BF16-TC BM=32` turns decode MoE into a clean **`-1.3 to -2.45 ms/step`** win at `C=32` for just `+20 MiB` graph pool.
- **Why `VLLM_DSV41_COST_MS_FUSED=tp4` Must Stay Explicit (Neither `tp4_nv12` Nor `0`)**: Setting `VLLM_DSV41_COST_MS_FUSED=0` overrides `VLLM_DSV41_OPT_PROFILE=auto` down to single-GPU `COST_MS_BASE` (`-11.6%` on `prose C=32`), while flatter `tp4_nv12` over-drafts `prose C=32` (`-4.5%`). Explicit `tp4` keeps `prose C=32` locked to uniform `k=2` full graphs (`37.57–39.77 ms`).
- **Physical `270 W` Ceilings**: At `4096`-token chunks on 4× Broadwell-EP PCIe Gen3 CMP 170HX, cold prefill saturates `270 W` TDP (`14.8–15.1K tok/s` @ 32K, `12.1–12.3K tok/s` @ 256K), while `C=32` decode reaches **`4,433 tok/s` (`41.89 ms`)** short and **`3,577 tok/s` (`51.96 ms`)** at 120K within the 384-expert MXFP4 HBM2e + 80× cross-island `INT6` AR roofline.

---

## Acknowledgments

Built on top of [`canoziia/vllm-sm80`](https://github.com/canoziia/vllm-sm80), [`pora1245/hdlab-vllm-sm80`](https://github.com/pora1245/hdlab-vllm-sm80) (Apache-2.0 SM80 kernel suite), [`vLLM`](https://github.com/vllm-project/vllm), [`LMCache`](https://github.com/LMCache/LMCache), and our sibling Dual-NV12 unlock work [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx).
