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
  Production <b>Dual-NV12 TP=4</b> deployment stack, <b>64/64 zero-spill SM80 stack kernels (51 active; +10 standalone verified)</b>, and 24 read-only overlays for official unmodified <b>DeepSeek-V4.1-Flash-1214</b> (<code>MXFP4/FP8 · 1M context · DSpark k=5 · native vision</code>) on four <b>NVIDIA CMP 170HX 80GB</b> GPUs at <b>270 W</b>.<br/>
  Built on top of <a href="https://github.com/canoziia/vllm-sm80">canoziia/vllm-sm80</a> with zero image rebuilds — delivering all-time-high cold prefill of <b>14,980 / 14,540 / 13,802 / 12,432 tok/s</b> (<code>32K–256K</code>) &amp; <b>14,023 tok/s</b> <code>32×120K</code> prime, <b>3,537 / 2,039 / 1,660 tok/s</b> (<code>T=0</code>; <b>3,508 / 1,951 / 1,612</b> @ <code>T=1.0, p=0.95</code>) at full <b>32 × 120K</b> (<code>3.84M</code> unique KV, <code>99.7–99.8%</code> hit, <code>10.68–11.04 ms</code> 120K <code>C=1</code>), short <code>C=32</code> up to <b>4,329 / 2,992 / 1,954 tok/s</b> (<code>36.76 ms</code> <code>prose C=32</code>; <b>9.59 ms</b> <code>C=1</code>), <b>3.46M–7.64M active KV</b> via hardened Dual-NV12 NUMA-mirrored HostKV offload, <code>373–445 MiB/GPU</code> post-stress free VRAM, <code>0</code> preemptions, <code>0</code> OOM, and <code>0</code> Xid.
</p>

---

## What's New in `v0.7.0` (Bit-Exact `BF16x2` Indexer `MqaLogits` + Mid-M Hybrid TP=4 MoE + Full `v0.6.1` Safe HostKV Verification)

Building on `v0.6.1`'s production-hardened Dual-NV12 stack, `v0.7.0` implemented, zero-spill compiled (`ptxas -v`), and empirically A/B-tested **four operator-level SM80 optimization tracks** — deploying **only the two strictly positive tracks** live while documenting and gating OFF four honest negatives with zero runtime overhead:

- **Track 2A — Bit-Exact Vectorized `BF16x2` Indexer `MqaLogits` (`VLLM_DSV41_MQA_FAST_DECODE=1`, [`overlays/mqa_logits.py`](overlays/mqa_logits.py), [`overlays/ampere_indexer.py`](overlays/ampere_indexer.py), [`verification/verify_indexer_v070.py`](verification/verify_indexer_v070.py))**:
  - Vectorizes MXFP4 key decoding (`e2m1x2_bf16`, `ue8m0_bf16x2`), batches `issue_u32`/`issue_s32` prefetches, and hoists single-page tile lookup for `block_size % 64 == 0`.
  - **100% GPU-0 bit-exact (`max_abs = 0.0`)** across `120K/256K` decode (`group=1/6`), ragged prefill, `candidate_mqa_logits`, and CUDA Graphs (`137/137` CPU selftest PASS).
  - GPU-0 ablation: **`-16.6%` (`1.20×`) @ 120K decode** (`0.682 → 0.569 ms/L`), **`-21.0%` (`1.27×`) @ 256K decode** (`1.411 → 1.114 ms/L`), and **`-6.7% to -7.2%` (`1.07–1.08×`) @ 120K/256K prefill** — pushing live cold prefill to all-time highs (**`14,540` @ 64K, `13,802` @ 128K, `12,432 tok/s` @ 256K**, **`+2.26% to +2.96%`** vs `v0.6.0 hyb1`) and 120K `C=1` decode to **3/3 all-time highs** (`532.3 / 320.6 / 265.0 tok/s`, `10.68–11.04 ms`).
- **Track 4B — Mid-M (`M=80..127`) Hybrid TP=4 Split-Hot/Cold MoE (`VLLM_OPT_TP4_HYBRID_MID_MIN_M=80`, `MID_BM=32`, `MID_THRESH=8`, `VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M=128`, [`overlays/dsv4_mxfp4_decode.py`](overlays/dsv4_mxfp4_decode.py))**:
  - Extends Hybrid TP=4 MoE (`dec2` cold + concurrent zero-spill `BF16-TC BM=32` hot) into `M=80..127` (`M=80`: `1.04×`, `M=96`: `1.02×`, `M=112`: **`1.17× / -2.08 ms/step`**; `M=48/64` remain native `c1`).
  - Cuts `prose C=32` (`M=96`) step latency to **`36.76 ms` (`-3.01 ms`, `1,954.1 tok/s`)** short and **`43.05–49.05 ms` (`1,611.9–1,660.1 tok/s`, `-1.86 to -3.19 ms`)** at 120K, while lifting 120K `code C=32 T=1.0 p=0.95` to **`1,951.4 tok/s (+1.95%, -0.53 ms)`**.
- **Four Honest Negatives Verified Zero-Spill & Kept OFF**:
  - **Track 1 (`VLLM_HIER_V9_INT6_FD=0`)**: 2 zero-spill SM80 full-duplex PCIe INT6 kernels (`96/95 regs`), 4-GPU Tier-1/Tier-2/Graph PASS (`bd=0`), but `0.55×–0.95×` vs register-resident half-duplex at `M=48..192` (halved warps + HBM scratch roundtrip > `<= 33 µs` PCIe overlap).
  - **Track 2B (`VLLM_DSV41_INDEXER_FUSED_BLKMAX=0`)**: bit-exact (`max_abs=0.0`), `+8%` on `120K` prefill, but `-4%` @ `120K` and `-17%` @ `256K` decode due to inner-loop occupancy loss in `mqa_logits`.
  - **Track 3 (`VLLM_OPT_DENSE_WIDE_M192=0`)**: 8 zero-spill `S=1` dense MXFP8 kernels (`1,152/1,152` GPU accuracy PASS, `worst cos=0.999998`), but **`0/108` wins** (`0.42×–0.98×`) vs stock `splitk_wide (S=2..10)` due to 122-SM wave starvation (`tp4-270w-1214-v070-dense-wide-sweep.json`).
  - **Track 4A (`VLLM_OPT_BF16TC_W2_FUSED_SUM=0`)**: 9 zero-spill fused `w2` reduction kernels (`22/22` in `libmxfp4_bf16tc.so`), `12/12` accuracy PASS, but `0.86×–0.95×` vs `STG.128` + `1.6 TB/s` `ops.moe_sum` on SM80 L2 atomics.

### Retained `v0.6.x` + `v0.5.0` + `v0.4.0` + `v0.3.0` Foundation

Dual-socket Xeon servers with 4× NVLink-unlocked CMP 170HX 80GB cards form **two NV12 P2P islands** (`GPU 0↔1` on NUMA 0 and `GPU 2↔3` on NUMA 1) separated by a **non-P2P QPI/UPI cross-socket link** (`can_device_access_peer=0` across sockets). `v0.7.0` builds seamlessly on top of:

- **`v0.6.0 / v0.6.1` Hybrid MoE, Dense Sweep, LMCache SC & HostKV Hardening**: Hybrid TP=4 MoE (`M >= 128`, `sm80_align_hybrid_tp4`), 170HX-swept TP=4 Dense `KSPLIT_NOBAR` & `ksplit_nobarrier_split` (`3.67×–6.10×` on `(1280, 12288)`), zero-VRAM `hier_ag_h1_4` (`1.81×–1.92×`), varlen grouped `paged_mqa_logits` (`2.48×`), LMCache local-covered lookup & `end_session` short-circuit (`-14% to -34%` warm TTFT), `17.6 µs` `nv12_island_barrier`, `-200 MiB/GPU` `model.py` Engram early-free, explicit `VLLM_DSV41_COST_MS_FUSED=tp4`, and `v0.6.1`'s `VLLM_DSV41_HOST_KV_NVLINK_DECODE=0` hotfix (eliminating upstream `hisparse_resolve_residency` cross-GPU LRU non-determinism via local NUMA-mirrored `hisparse_gather_compact`).

- **`v0.5.0` Prefill & Zero-Sync Foundation**: `HierNv12 H2_INT6` 6-bit packed prefill AllReduce (`-23.5%` cross-socket DMA, `1.16–1.18×` vs `H2_INT8`, `bd == 0`, `cos = 0.999757`), HostKV 1-warp zero-miss decode early-exit + device-driven zero-sync prefill `sm80_prefill_gather_nv12_split_dev`, hybrid-occupancy `BM=64 w2` (`4 CTAs/SM`, `0 B spill`), and `VLLM_OPT_DENSE_HDLAB_SEL=0` / `VLLM_DSV41_SPARSE_MLA_HEAD32=0`.
- **`v0.4.0` Long-Context Capacity & Production `top_p` Foundation**: Dual-NV12 NUMA-mirrored HostKV offload (`5.28 GiB/island`, `mbind=True`, **`3,459,085–7,643,462` active KV** = `3.30×–7.29×` @ 1M), 5-kernel certified exact IEEE-754 TP-local `top_p/top_k` async sampling (`VLLM_OPT_TP_LOCAL_TOP_P_ASYNC=1`), `HierNv12 v9` packed `INT6` decode AR (`-25%` cross-socket decode traffic), hardened dynamic YOCO skip-tail (`6/6` tests), in-place Engram (`-160 MiB/GPU`), and `LMCACHE_L2_MAX_GB=120` LRU cap.
- **`v0.3.0` Zero-Spill SM80 Core**: Original 12-kernel BF16-TC MoE, Track A `HierNv12-RS/AG-INT8`, Track D-v2 single-term BF16 `mHC`, Track E `T > 0` prob-sample + chunked AG, shared `INT8-g128` Marlin `lm_head`, piecewise prefill CUDA graphs, and zero-VRAM HDLAB `_ext` cuBLAS/cuBLASLt handle reuse.

<p align="center">
  <img src="assets/dsv41/architecture.svg" alt="Dual-NV12 TP=4 v0.6.0 Architecture" width="100%"/>
</p>

---

## Measured Performance (`v0.7.0` — `DeepSeek-V4.1-Flash-1214`)

<p align="center">
  <img src="assets/dsv41/bench-en.svg" alt="DeepSeek-V4.1-Flash-1214 Dual-NV12 TP=4 Benchmark Comparison" width="100%"/>
</p>

> [!NOTE]
> **Testbed & Methodology**: Dual-socket Intel Xeon E5-2687W v4 (48 threads, 499 GiB RAM) + **4× NVIDIA CMP 170HX 80GB** (`122/128/128/124` unlocked SMs, `79.30 GiB` usable HBM, `4× PCIe Gen3 x16`, Dual-NV12 `48/48 @ 25 GB/s`, **`270 W` power cap**, stock V/F, `0 µs` thermal throttling). Official unmodified **`DeepSeek-V4.1-Flash-1214`**, `1M` context, `DSpark k=5`, `HostKV=1` (`3.46M–7.64M` active KV, `HOST_KV_NVLINK_DECODE=0` safe local decode per `v0.6.1`), `MQA_FAST_DECODE=1`, `HYBRID_MID_MIN_M=80`, `ar_dtype=int6`, `H2_INT6=1`, `HYBRID_MOE=1`, `TP4_KSPLIT_NOBAR=1`, `AG_H1=1`, `LMCACHE_SKIP_LOCAL=1`, `COST_MS_FUSED=tp4`, `running=0->0` zero-interference runs. All `v0.7.0` numbers below are verbatim from [`benchmarks/results/tp4-270w-1214-v070-prefill-exact.json`](benchmarks/results/tp4-270w-1214-v070-prefill-exact.json), [`benchmarks/results/tp4-270w-1214-v070-track-e-steady.jsonl`](benchmarks/results/tp4-270w-1214-v070-track-e-steady.jsonl), and [`benchmarks/results/tp4-270w-1214-v070-longctx-120k.jsonl`](benchmarks/results/tp4-270w-1214-v070-longctx-120k.jsonl).

### 1. Cold Prefill (`cached_tokens=0`, `running=0->0`, `HostKV=1`) — All-Time Highs on `64K–256K`

| Workload | Prompt Tokens | `v0.5.0` | `v0.6.0` (`hyb0`, cool) | `v0.6.0` (`hyb1`, warm) | **`v0.7.0` Final** | **Δ vs `v0.6.0` (`hyb1` / `hyb0`)** |
|---|---:|---:|---:|---:|---:|---:|
| **32K Cold** (`c=1`) | 44,420 | 14,925.9 | 15,100.3 | 14,811.8 | **14,980.2 tok/s (`2.965 s`)** | **+1.14%** / -0.80% |
| **64K Cold** (`c=1`) | 86,280 | 14,260.6 | 14,415.3 | 14,122.5 | **14,540.0 tok/s (`5.934 s`)** | **+2.96%** / **+0.87%** |
| **128K Cold** (`c=1`) | 172,518 | 13,396.3 | 13,625.7 | 13,496.5 | **13,802.1 tok/s (`12.499 s`)** | **+2.26%** / **+1.29%** |
| **256K Cold** (`c=1`) | 332,540 | 11,858.2 | 12,277.8 | 12,135.9 | **12,432.3 tok/s (`26.748 s`)** | **+2.44%** / **+1.26%** (`+4.84%` vs `v0.5.0`) |
| **32 × 120K Prime** (`wave=4`) | 3,842,528 | 14,069.2 | 14,026.7 | 13,928.0 | **14,023.1 tok/s (`274.0 s`)** | **+0.68%** / -0.03% (`0` preempts) |

### 2. 120K Pure Concurrent Decode (`32 × 120.1K = 3.84M` Unique Prefixes, `99.7–99.8%` Hit, `run0=0.0`, `0` Preemptions)

| Workload | `C` | Sampling | **Aggregate (tok/s)** | Per-Req (tok/s) | Step Mean / Med (ms) | **Warm TTFT (s)** | `est_acc` | **Δ vs `v0.6.0`** |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`counting`** | 1 | `T=1.0, p=0.95` | **532.3** | 532.3 | **`11.04 / 11.00`** | `0.63` | 5.88 | **`+1.58%` (`-0.18 ms`)** |
| **`code`** | 1 | `T=1.0, p=0.95` | **320.6** | 320.6 | **`10.68 / 10.61`** | `0.61` | 3.42 | **`+17.22%` (`-0.26 ms`)** |
| **`prose`** | 1 | `T=1.0, p=0.95` | **265.0** | 265.0 | `10.91 / 10.91` | `0.61` | 2.89 | **`+18.62%`** |
| **`counting`** | 8 | `T=1.0, p=0.95` | 2,138.1 | 267.3 | `21.77 / 21.79` | `1.66` | 5.88 | `-0.87%` (`+0.20 ms`*) |
| **`code`** | 8 | `T=1.0, p=0.95` | 1,066.4 | 133.3 | `24.78 / 25.01` | `1.70` | 3.31 | `-0.07%` |
| **`prose`** | 8 | `T=1.0, p=0.95` | **846.4** | 105.8 | `24.02 / 23.74` | `1.69` | 2.54 | **`+4.55%`** |
| **`counting`** | **32** | `T=0.0, p=1.00` | 3,536.6 | 110.5 | `52.53 / 52.58` | **`4.97`** | 5.88 | `-1.12%` (`+0.57 ms`*, TTFT `-30.3%`) |
| **`counting`** | **32** | **`T=1.0, p=0.95`** | 3,507.7 | 109.6 | `52.96 / 52.89` | `5.04` | 5.88 | `-0.95%` (`+0.53 ms`*) |
| **`code`** | **32** | `T=0.0, p=1.00` | 2,039.1 | 63.7 | `51.97 / 61.40` | `4.98` | 3.33 | `-0.83%` |
| **`code`** | **32** | **`T=1.0, p=0.95`** | **1,951.4** | **61.0** | **`50.87 / 41.73`** | `4.93` | 3.11 | **`+1.95%` (`-0.53 ms`)** |
| **`prose`** | **32** | **`T=0.0, p=1.00`** | **1,660.1** | **51.9** | **`49.05 / 41.84`** | `4.82` | 2.55 | **`+4.12%` (`-3.19 ms` / med `-18.43 ms`)** |
| **`prose`** | **32** | **`T=1.0, p=0.95`** | **1,611.9** | **50.4** | **`43.05 / 41.28`** | `4.66` | 2.18 | **`+0.34%` (`-1.86 ms`)** |

*\*`v0.7.0` includes `v0.6.1`'s `HOST_KV_NVLINK_DECODE=0` safety fix (local `hisparse_gather_compact` adds ~`0.2–0.5 ms` on `M=192` `counting` while eliminating cross-GPU LRU deadlock); Track 2A + Track 4B still deliver `7/12` 120K tok/s wins vs `v0.6.0`, sweeping `C=1` 3/3 and setting new records on `prose C=32` and `code C=32 T=1.0 p=0.95`.*

### 3. Short-Context Decode (`v0.7.0`, Post-333K-Prefill Warm, `NVLINK_DECODE=0`, `max_tokens=500`)

| Workload | `C` | **`T=0.0, top_p=1.00`** (tok/s / step) | **`T=1.0, top_p=0.95`** (tok/s / step) | `est_acc` (`T=1.0, p=0.95`) | Key Highlights vs `v0.6.0` |
|---|---:|---:|---:|---:|---:|
| **`counting`** | 1 | **`612.7` (`9.59 ms`)** | `596.2` (`9.85 ms`) | 5.88 | **`+2.12%` (`-0.20 ms`)** @ `T=0`; `T=1,p=1`: `603.7 (9.74 ms)` |
| **`counting`** | 8 | `2,549.4` (`18.27 ms`) | `2,510.8` (`18.56 ms`) | 5.88 | `T=1,p=1`: `2,570.2 (18.12 ms)` |
| **`counting`** | **32** | `4,282.3` (`43.02 ms`) | `4,265.8` (`43.53 ms`) | 5.84 | `T=1,p=1`: `4,328.6 (42.84 ms)` (`+0.17 ms` warm / safe decode) |
| **`code`** | 1 | **`464.2` (`9.97 ms`)** | **`402.9` (`10.09 ms`)** | 4.07 | **`+1.82%`** @ `p=0.95`; `T=1,p=1`: `444.8 (10.13 ms)` |
| **`code`** | 8 | `1,691.7` (`21.24 ms`) | `1,393.9` (`23.04 ms`) | 4.03 | `T=0` step **`-0.50 ms`** |
| **`code`** | **32** | **`2,992.3` (`48.95 ms`)** | **`2,532.5` (`53.29 ms`)** | 4.23 | New highs: **`2,992.3`** (`T=0`) & **`2,532.5`** (`+0.80%` @ `p=0.95`) |
| **`prose`** | 1 | **`290.3` (`9.67 ms`)** | `249.4` (`9.59 ms`) | 2.39 | **`+5.91%`** @ `T=0`; `T=1,p=1`: `251.5 (9.42 ms)` |
| **`prose`** | 8 | **`1,009.9` (`19.92 ms`)** | `914.8` (`21.49 ms`) | 2.46 | **`-1.28 ms`** @ `T=0` |
| **`prose`** | **32** | **`1,954.1` (`36.76 ms`)** | `1,809.6` (`40.03 ms`) | 2.27 | **Track 4B `M=96`**: **`-3.01 ms`** (`39.77 → 36.76 ms`) @ `T=0` |

### 4. Verification & Hardware Stability Gates
- **Zero-Spill Kernel Hygiene**: All **64/64** compiled custom SM80 stack kernels (**51 active** + **13 env-gated off**: `C fp4` 2 + `Track #5a flat_int6` 2 + `v0.7.0 Track 4A w2_reduce` 9) PLUS **10** standalone negative-track kernels (`Track 1 v9 FD` 2 + `Track 3 dense wide` 8) = **`74/74` verified `0 bytes stack frame / 0 bytes spill`** via `ptxas -v`.
- **Automated Verification Suites**: `verify_indexer_v070.py` **`137/137` CPU + GPU-0 bit-exact (`max_abs=0.0`, `-16.6%/-21.0%` decode, `-7%` prefill)**, `bench_bf16tc_occ.py` **`184/184` CPU + GPU (`--w2-reduce-test` `12/12` + `--mid-m-bench` `M=80..112` wins)**, `patch_tp4_hybrid_moe.py` **`69/69`**, `verify_hier_v9_fd.py` **CPU + 4-GPU PASS (`bd=0`, `cos >= 0.99986`)**, `verify_dense_wide_m192.py` **`4,976` CPU + `1,152/1,152` GPU accuracy PASS**, `verify_host_kv_overlay.py` **`59/59`**, `verify_hostkv_sm80.py` **`13/13` CPU + `33/33` 4-GPU**, `verify_hier_v9_ext.py` **CPU + 4-GPU**, `verify_h2_int6.py` **CPU + 4-GPU**, `sweep_dense_ksplit.py` + `patch_dense_tp4_ksplit.py` **`16/16 + 28/28`**, `verify_track_e_topp.py` **`32/32`**, `verify_track_e_prob_sample.py` **`119/119` CPU + `165/165` 4-GPU**, `test_yoco_skip_tail.py` **`6/6`**, `stress_32way_longctx.py` **`4/4`** — all PASS.
- **Live Production Gates (`benchmarks/verify_1214_gates.py`)**: **`8/8` PASS** (Think+Math `T=1.0`, Parallel 3-Tool Calling & Multi-Turn Synthesis, Structured JSON, Native Vision `carrots.jpeg` w/ ViT offload, 147K Cold Needle **`14,205 tok/s`**, 147K Warm Reuse **`0.65 s / 99.6%`**, Seeded `T=1.0` `exact_match=True`).
- **Hardware Health**: Post-boot idle free VRAM **`1,117–1,189 MiB/GPU`**, post-`333K + 2×(32×120K)` stress free VRAM **`373–445 MiB/GPU`** (`0` OOM, `0` `expandable_segments` warnings, `0` sticky NV12 flags), **`0` LMCache `Session not found` warnings**, **`0` Xid**, **`0` preemptions**, **`48/48` NVLink active (`+0` recovery delta)**, `270.00 W` PL unchanged.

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

# 4. Start LMCache (64 GiB L1 + 120 GiB L2 LRU) + vLLM TP4 with v0.7.0 full stack
bash ops/start-tp4.sh

# 5. Wait ~10 min for weight load + CUDA graph capture, then run 8/8 live quality gates
VLLM_BASE_URL=http://127.0.0.1:8000 VLLM_API_KEY=<your-key> \
  python3 benchmarks/verify_1214_gates.py

# Optional: run local CPU selftests (zero GPU required)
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

## Repository Layout

```text
dsv41-tp4-nvlink-170hx/
├── README.md                              # English overview & v0.7.0 benchmark tables
├── README.zh-CN.md                        # 简体中文说明与全量基准
├── CHANGELOG.md                           # Release notes (v0.1.0 – v0.7.0)
├── LICENSE                                # Apache License 2.0
├── NOTICE                                 # Upstream attribution (canoziia, pora1245/hdlab, vLLM, LMCache)
├── assets/dsv41/                          # Hero banner, topology, and EN/ZH benchmark SVGs
├── kernels/
│   ├── build.sh                           # One-command 4-library SM80 build + strict 0-spill ptxas gate
│   ├── hostkv_sm80_kernels.cu             # Dual-NV12 HostKV gather/dedup/zero-miss/gather_dev/island_barrier (10 zero-spill kernels)
│   ├── tp_local_topp_sm80.cu              # Certified TP-local top_p/top_k async (5 zero-spill kernels)
│   ├── mxfp4_bf16tc_sm80.cu               # Hybrid-occupancy BF16-TC MoE + sm80_align_hybrid_tp4 + w2 reduce (22 zero-spill kernels)
│   └── hdlab_sm80/                        # Minimal Apache-2.0 SM80 subset (pora1245/hdlab-vllm-sm80 + _ext ABI)
├── overlays/
│   ├── SHA256SUMS                         # Checksums for all 24 read-only Python overlays
│   ├── dsv4_mxfp4_decode.py               # Track #7 + v0.7.0 Mid-M Hybrid TP=4 MoE (M=80..127 & M>=128)
│   ├── dsv41_dense_mxfp8.py               # Track #2 170HX-swept TP=4 KSPLIT_NOBAR & ksplit_nobarrier_split tables
│   ├── host_kv_offload.py                 # NUMA 2x mirrors + NV12 prefill split + local decode + zero-sync gather_dev + island barrier
│   ├── host_shm_all_reduce.py             # HierNv12 v8.1 + v9 (int8/int6/fp4) + H2_INT6 + Track #3 ag_h1 + RS/AG-INT8
│   ├── ampere_indexer.py / mqa_logits.py  # v0.7.0 bit-exact BF16x2 MXFP4 decode + hoisted tile + varlen group + C=1 shard + ag_h1
│   ├── lmcache_mp_connector.py / lmcache_mq.py # LMCache local-covered lookup & end_session short-circuit + L2 cap
│   ├── model.py                           # Early free of dead mhc_post_tilelang tensors before engram (-200 MiB/GPU peak) + shared INT8 head
│   ├── model_runner.py / model_state.py   # Certified TP-local top_p/top_k async + prob_sample + dynamic YOCO skip-tail
│   ├── engram.py / dsv41_measured_policy.py / dflash_speculator.py / row_shard.py / cudagraph_utils.py
│   └── cuda_communicator.py / ampere_mhc.py / mhc.py / marlin_moe.py / marlin_utils_fp8.py / attention.py / dspark.py / dspark_fp8_head.py
├── ops/
│   ├── env.example                        # Sanitized v0.7.0 production .env template
│   ├── start-tp4.sh                       # One-command launcher (24 overlays + 4 built .so + 120 GiB L2 cap)
│   └── cap-refresh.sh                     # 270W power limit persistence helper
├── verification/                          # v0.7.0 Indexer/Mid-M/HierFD/DenseWide + HostKV/top_p/YOCO/H2_INT6/Track A-E suites
├── benchmarks/
│   ├── verify_1214_gates.py               # 8/8 production quality & 147K needle/vision/tool/determinism gates
│   ├── bench_longctx_decode.py            # 32x120K pure concurrent long-context decode + warm TTFT benchmark
│   ├── stress_32way_longctx.py            # 32-way long-context zero-queue / passkey / preemption stress harness
│   ├── bench_track_e_steady.py            # 27-point (t0, t1] steady-state short-context A/B benchmark
│   └── results/                           # summary.json + committed v0.3.0 – v0.7.0 JSON/JSONLs
└── docs/
    ├── OPTIMIZATION.md                    # Full v0.1–v0.7 engineering ledger, rooflines, negative findings (EN)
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
