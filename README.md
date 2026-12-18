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
  Production <b>Dual-NV12 TP=4</b> deployment stack, <b>46/46 zero-spill SM80 CUDA kernels</b>, and 20 read-only overlays for official unmodified <b>DeepSeek-V4.1-Flash-1214</b> (<code>MXFP4/FP8 · 1M context · DSpark k=5 · native vision</code>) on four <b>NVIDIA CMP 170HX 80GB</b> GPUs at <b>270 W</b>.<br/>
  Built on top of <a href="https://github.com/canoziia/vllm-sm80">canoziia/vllm-sm80</a> with zero image rebuilds — delivering <b>14,926 / 14,261 / 13,396 / 11,858 tok/s</b> cold prefill (<code>32K–256K</code>) &amp; <b>14,069 tok/s</b> priming <b>32 × 118K</b> (<code>3.76M</code> unique tokens), <b>3.46M–7.64M active KV</b> via Dual-NV12 NUMA-mirrored HostKV offload, sub-10 ms <code>C=1</code> decode (<b>607.4 / 591.2 tok/s</b> counting @ <code>T=0 / T=1,p=0.95</code>), <b>4,198 / 2,946 / 1,935 tok/s</b> short <code>C=32</code> decode, and <b>3,471 / 1,982 / 1,591 tok/s</b> at full <b>32 × 120K</b> (<code>T=1.0, p=0.95</code>, <code>0</code> preemptions, <code>0</code> OOM, <code>0</code> Xid).
</p>

---

## What's New in `v0.5.0` (`H2_INT6` Prefill AR + Zero-Miss/Zero-Sync HostKV + Hybrid BF16-TC + Dense `ksplit_nobar`)

Building on `v0.4.0`'s Dual-NV12 HostKV and certified async `top_p/top_k` foundation, `v0.5.0` ships four A/B-verified kernel and dispatch wins across prefill, single-stream latency, and 32-way long-context concurrency (all strictly **0 B stack / 0 B spill**):

- **`HierNv12 H2_INT6` 6-Bit Packed Prefill AllReduce (`VLLM_HIER_AR_H2_INT6=1`, [`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py), [`verification/patch_h2_int6.py`](verification/patch_h2_int6.py))**:
  - Adds `hier_nv12_rs_int6` (`37` regs) and `hier_nv12_add_ag_int6` (`40` regs, `0 B spill`), packing 256-element BF16 superblocks into **`208 B`** (`192 B` 6-bit shuffle-packed + `16 B` FP16 scales, **`-23.5%` cross-socket PCIe/QPI DMA bytes vs `H2_INT8`**, `0 B` extra VRAM/SHM, exact 4-rank **`bd == 0`** parity, `cos = 0.999758`). Microbenchmarks **`1.161×–1.174×` faster than `H2_INT8`** (`1.92×` faster than `H2_BF16`), lifting cold prefill across every length (`32K` **`14,926`**, `256K` **`11,858`**, `32×118K` prime **`14,069 tok/s`**, `+1.2% to +3.6%`).
- **HostKV Zero-Miss Decode Early-Exit + Zero-Sync Prefill `gather_dev` ([`kernels/hostkv_sm80_kernels.cu`](kernels/hostkv_sm80_kernels.cu), [`overlays/host_kv_offload.py`](overlays/host_kv_offload.py))**:
  - Rank-symmetric 1-warp check in `hisparse_gather_nv12_split_kernel` (`48` regs, `0 B spill`) skips all 8 NV12 system barriers/step when `swap_c` is all zero (100% CUDA-Graph safe), recovering **`-0.30 to -0.43 ms/step`** at `C=1` (**sub-10 ms** `9.68–9.94 ms` with `HostKV=1`!).
  - New 9th HostKV kernel `sm80_prefill_gather_nv12_split_dev` (`24` regs, `0 B spill`, `VLLM_DSV41_HOST_KV_ZERO_SYNC_PREFILL=1`) reads dedup counters on-GPU: **0 CPU-GPU syncs** on all warm-reuse tail chunks (`T <= 341`) and zero dedup→gather bubble on `T=4096` chunks (147K warm reuse **`0.68 s`**, `29/29` 4-GPU + `57/57` CPU checks PASS).
- **Hybrid-Occupancy `BM=64` BF16-TC MoE ([`kernels/mxfp4_bf16tc_sm80.cu`](kernels/mxfp4_bf16tc_sm80.cu), [`verification/bench_bf16tc_occ.py`](verification/bench_bf16tc_occ.py))**:
  - Squeezes `BM=64 w2` (`FUSE_SWIGLU=false`) to **`127–128` regs (`4 CTAs/SM`, `150.5 KiB <= 164 KiB` SMEM, `0 B spill`)** while keeping in-register `a_ptrs` + `3 CTAs/SM` (`136` regs, `48 KiB` L1) for the 80-tile `w13` K-loop — **`+3.1%` faster at production `M=2048` split-MoE chunks** (`42/42` GPU accuracy `cos >= 0.999986`, `max_diff = 0.0`).
- **A/B-Verified Dense Dispatch (`VLLM_OPT_DENSE_HDLAB_SEL=0`) & `HEAD32=0` Finding**:
  - Proved upstream `ksplit_nobar` (`VLLM_OPT_DENSE_HDLAB_SEL=0`) beats HDLAB dense GEMM by **`+8.0%–10.7%`** on `o_proj (2048×5120)` and `shared_down (576×5120)` at `M=48..192` (~0.75 ms/step saved, **`+34 MiB/GPU`** freed), and confirmed `VLLM_DSV41_SPARSE_MLA_HEAD32=0` beats `HEAD32=1` across prefill and `C=32` decode.

### Retained `v0.4.0` + `v0.3.0` Foundation

Dual-socket Xeon servers with 4× NVLink-unlocked CMP 170HX 80GB cards form **two NV12 P2P islands** (`GPU 0↔1` on NUMA 0 and `GPU 2↔3` on NUMA 1) separated by a **non-P2P QPI/UPI cross-socket link** (`can_device_access_peer=0` across sockets). On top of `v0.3.0`'s zero-spill SM80 compute & collective stack, `v0.4.0` solves **true 32-way long-context capacity** and **production `top_p < 1` sampling latency**:

- **Dual-NV12 Host-RAM Sparse KV Offload (`3.46M–7.64M` Active KV, [`kernels/hostkv_sm80_kernels.cu`](kernels/hostkv_sm80_kernels.cu), [`overlays/host_kv_offload.py`](overlays/host_kv_offload.py))**:
  - **8 zero-spill SM80 kernels** (`0 B stack / 0 B spill`): CUDA IPC handle exchange, CUDA-Graph safe 1/2-split intra-island decode gather (`sm80_hisparse_gather_nv12_split`), 1/2-split prefill gather (`sm80_prefill_gather_nv12_split`), $O(N)$ zero-sort GPU dedup (`sm80_prefill_dedup_remap`), and NV12-split dedup (`sm80_prefill_dedup_nv12_split`).
  - **NUMA-local 2× island mirrors** (`5.28 GiB/island`, `mbind=True` on NUMA 0 & NUMA 1) eliminate cross-QPI host KV reads. Hardened `nv12_split` dedup fallback routes strictly to rank-local `hisparse_gather_compact` so independent island `atomicCAS` permutations are never mixed across islands (`55/55` CPU overlay selftests + `12/12` kernel ABI checks PASS).
  - Expands active KV from `1.06M–1.32M` to **`3,459,085–7,643,462` tokens (`3.30×–7.29×` @ 1M)** while boosting cold prefill **`+12.0% to +19.4%`** over stock HostKV (`14,525 / 14,096 / 13,167 / 11,502 tok/s` across 32K–256K; `13,575 tok/s` priming 32×119K = `3.81M` tokens with `0` preemptions).
- **Certified Exact TP-Local `top_p` / `top_k` Async Sampling ([`kernels/tp_local_topp_sm80.cu`](kernels/tp_local_topp_sm80.cu), [`overlays/model_runner.py`](overlays/model_runner.py))**:
  - **5 zero-spill IEEE-754 SM80 kernels** (no `--use_fast_math`, 1-ULP `nextafterf` certificate safety margin): reduces each rank's `[M, 32320]` shard to a `528 B/row` local top-64 + log-sum-exp + fail-closed `cut_val` certificate, then executes certified merge + Philox sampling / DSpark verify + residual resample (`VLLM_OPT_TP_LOCAL_TOP_P=1`, `VLLM_OPT_TP_LOCAL_TOP_P_ASYNC=1`).
  - Eliminates the `T=1.0, top_p=0.95` sampling tax: at `C=32`, `counting` hits **`4,211.9 tok/s (43.89 ms)`** (`+10.4%` vs `v0.3.0` `top_p=0.95`, matching/beating `T=0.0` `4,167.4 / 44.42 ms`) and `prose` hits **`1,802.4 tok/s (40.78 ms)`** (`+6.7%` vs `v0.3.0` `top_p=0.95`). Verified `32/32` CPU selftests PASS.
- **`HierNv12 v9` Packed `INT6` Fused Decode Collectives (`VLLM_HIER_V9_AR_DTYPE=int6`, [`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py))**:
  - Packs `H=5120` decode activations into 6-bit superblocks inside the zero-spill `hier_v9_h1_int6_post_collapse<false/true>` CTA (`96` regs, `0 B spill`, `-25%` cross-socket bytes vs INT8), delivering full accuracy (`8/8` live quality gates PASS) without 4-bit MoE quantization drift.
- **Dynamic YOCO Skip-Tail, In-Place Engram, & DSpark Mixed-Trim ([`overlays/model_state.py`](overlays/model_state.py), [`overlays/engram.py`](overlays/engram.py), [`overlays/dflash_speculator.py`](overlays/dflash_speculator.py))**:
  - `VLLM_DSV41_YOCO_DYNAMIC_SKIP=1` skips redundant early-chunk decoder SWA replay layers (`min_remaining=448`, `window=128`, multimodal/priority guarded), hardened against partial-trim (`kept_lens < window`) and `PIECEWISE + graph_uses_replay_batch` state clearing (`6/6` unit tests PASS on real `model_state.py`).
  - `VLLM_DSV41_ENGRAM_INPLACE=1` reclaims **`160.0 MiB/GPU`** peak prefill VRAM (`M >= 256`, outside graph capture); `VLLM_KV_CACHE_MEMORY=1600000000` + `LMCACHE_L2_MAX_GB=120` LRU cap keep post-boot free VRAM at `1,141–1,189 MiB/GPU` (`319–365 MiB/GPU` post-3.81M stress).
- **Retained Full `v0.3.0` Zero-Spill Foundation**: Original 12-kernel SM80 BF16-TC MoE (`kernels/mxfp4_bf16tc_sm80.cu`, `MIN_M=193`), Track A `HierNv12-RS/AG-INT8`, Track D-v2 single-term BF16 `mHC`, Track E `T > 0` prob-sample + chunked AG, shared `INT8-g128` Marlin `lm_head`, piecewise prefill + decoder-replay CUDA graphs, and zero-VRAM HDLAB `_ext` cuBLAS/cuBLASLt handle reuse.

<p align="center">
  <img src="assets/dsv41/architecture.svg" alt="Dual-NV12 TP=4 v0.4.0 Architecture" width="100%"/>
</p>

---

## Measured Performance (`v0.5.0` — `DeepSeek-V4.1-Flash-1214`)

<p align="center">
  <img src="assets/dsv41/bench-en.svg" alt="DeepSeek-V4.1-Flash-1214 Dual-NV12 TP=4 Benchmark Comparison" width="100%"/>
</p>

> [!NOTE]
> **Testbed & Methodology**: Dual-socket Intel Xeon E5-2687W v4 (48 threads, 499 GiB RAM) + **4× NVIDIA CMP 170HX 80GB** (`122/128/128/124` unlocked SMs, `79.30 GiB` usable HBM, `4× PCIe Gen3 x16`, Dual-NV12 `48/48 @ 25 GB/s`, **`270 W` power cap**, stock V/F, `0 µs` thermal throttling). Official unmodified **`DeepSeek-V4.1-Flash-1214`**, `1M` context, `DSpark k=5`, `HostKV=1` (`3.46M–7.64M` active KV), `ar_dtype=int6`, `H2_INT6=1`, `ZERO_SYNC_PREFILL=1`, `DENSE_HDLAB_SEL=0`, `running=0->0` zero-interference runs. All `v0.5.0` numbers below are verbatim from [`benchmarks/results/tp4-270w-1214-v050-prefill-exact.json`](benchmarks/results/tp4-270w-1214-v050-prefill-exact.json), [`benchmarks/results/tp4-270w-1214-v050-track-e-steady.jsonl`](benchmarks/results/tp4-270w-1214-v050-track-e-steady.jsonl), and [`benchmarks/results/tp4-270w-1214-v050-longctx-120k.jsonl`](benchmarks/results/tp4-270w-1214-v050-longctx-120k.jsonl).

### 1. Cold Prefill (`cached_tokens=0`, `running=0->0`, `HostKV=1`)

| Workload | Prompt Tokens | TTFT (s) | `v0.4.0` Baseline | **`v0.5.0` (`H2_INT6` + Zero-Sync + Hybrid MoE)** | Delta vs `v0.4.0` |
|---|---:|---:|---:|---:|---:|
| **32K Cold** (`c=1`) | 44,494 | 2.981 | 14,525.1 tok/s | **14,925.9 tok/s** | **+2.8%** (`+22.7%` vs stock HostKV) |
| **64K Cold** (`c=1`) | 86,411 | 6.059 | 14,096.0 tok/s | **14,260.6 tok/s** | **+1.2%** (`+19.1%` vs stock HostKV) |
| **128K Cold** (`c=1`) | 172,712 | 12.893 | 13,167.4 tok/s | **13,396.3 tok/s** | **+1.7%** (`+18.3%` vs stock HostKV) |
| **256K Cold** (`c=1`) | 332,901 | 28.073 | 11,502.4 tok/s | **11,858.2 tok/s** | **+3.1%** (`+15.5%` vs stock HostKV) |
| **32 × 118K Concurrent Prime** (`wave=4`) | 3,764,269 | 267.6 | 13,575.0 tok/s | **14,069.2 tok/s** | **+3.6%** (`0` preemptions) |

### 2. Short-Context Decode (`v0.5.0`, `T=0.0` vs Production `T=1.0, top_p=0.95`, `max_tokens=500`)

| Workload | `C` | **`T=0.0, top_p=1.00`** (tok/s / step) | **`T=1.0, top_p=0.95`** (tok/s / step) | `est_acc` (`T=1.0, p=0.95`) |
|---|---:|---:|---:|---:|
| **`counting`** | 1 | **`607.4` (`9.68 ms`)** | **`591.2` (`9.94 ms`)** | 5.88 |
| **`counting`** | 8 | `2,500.2` (`18.63 ms`) | `2,459.0` (`18.94 ms`) | 5.88 |
| **`counting`** | **32** | **`4,197.6` (`44.23 ms`)** | **`4,117.6` (`44.77 ms`)** | 5.82 |
| **`code`** | 1 | **`458.0` (`10.11 ms`)** | **`392.2` (`10.11 ms`)** | 3.97 |
| **`code`** | 8 | **`1,645.3` (`21.77 ms`)** | **`1,378.2` (`23.74 ms`)** | 4.06 |
| **`code`** | **32** | **`2,946.1` (`48.11 ms`)** | **`2,406.6` (`55.48 ms`)** | 4.13 |
| **`prose`** | 1 | **`262.0` (`9.64 ms`)** | **`263.9` (`9.76 ms`)** | 2.58 |
| **`prose`** | 8 | **`1,003.6` (`20.18 ms`)** | **`909.9` (`20.83 ms`)** | 2.37 |
| **`prose`** | **32** | **`1,935.2` (`39.03 ms`)** | **`1,805.3` (`40.98 ms`)** | 2.31 |

*(Zero-miss HostKV early-exit + `DENSE_HDLAB_SEL=0` bring `C=1` below **10.0 ms/step** across all `counting` and `prose` modes with `HostKV=1` active, while `C=8` `prose` breaks **1,003.6 tok/s** and `code` hits **1,645.3 / 1,378.2 tok/s**.)*

### 3. 120K Pure Concurrent Decode (`32 × 118K = 3.76M` Unique Active Prefixes, `99.2–99.4%` Hit, `0` Preemptions)

| Workload | `C` | Sampling | **Aggregate (tok/s)** | Per-Req (tok/s) | Step Mean / Med (ms) | `est_acc` |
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

### 4. Verification & Hardware Stability Gates
- **Zero-Spill Kernel Hygiene**: All **46/46** deployed SM80 CUDA kernels (`Track A` 6 + `Track B-v2 hybrid` 12 + `Track C` 6 [`int8/int6/fp4`] + `H2_INT6` 2 + `Track E prob` 6 + `Track E top_p` 5 + `HostKV` 9) verified **`0 bytes stack frame / 0 bytes spill`** via `ptxas -v`.
- **Automated Verification Suites**: `verify_host_kv_overlay.py` **`57/57`**, `verify_hostkv_sm80.py` **`13/13` CPU + `29/29` 4-GPU**, `verify_h2_int6.py` **CPU (16,128 shuffle cases) + 4-GPU (`bd == 0`, `cos = 0.999758`)**, `bench_bf16tc_occ.py` **CPU + `42/42` GPU (`cos >= 0.999986`, `max_diff = 0.0`)**, `verify_track_e_topp.py` **`32/32`**, `verify_track_e_prob_sample.py` **`119/119` CPU + `165/165` 4-GPU**, `test_yoco_skip_tail.py` **`6/6`**, `stress_32way_longctx.py` **`4/4`** — all PASS.
- **Live Production Gates (`benchmarks/verify_1214_gates.py`)**: **`8/8` PASS** (Think+Math `T=1.0`, Parallel 3-Tool Calling & Multi-Turn Synthesis, Structured JSON, Native Vision `carrots.jpeg` w/ ViT offload, 147K Cold Needle **`14,159 tok/s`**, 147K Warm Reuse **`0.68 s / 99.6%`**, Seeded `T=1.0` Determinism).
- **Hardware Health**: Post-boot free VRAM **`1,131–1,181 MiB/GPU`**, **`0` OOM**, **`0` Xid**, **`0` preemptions**, **`48/48` NVLink active lanes**.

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

# 1. Verify all 20 read-only Python overlay checksums
(cd overlays && sha256sum -c SHA256SUMS)

# 2. Build all four zero-spill SM80 shared libraries from source (enforces 0 B spill via ptxas -v)
bash kernels/build.sh

# 3. Configure paths & API key
cp ops/env.example .env
$EDITOR .env

# 4. Start LMCache (64 GiB L1 + 120 GiB L2 LRU) + vLLM TP4 with v0.5.0 full stack
bash ops/start-tp4.sh

# 5. Wait ~10 min for weight load + CUDA graph capture, then run 8/8 live quality gates
VLLM_BASE_URL=http://127.0.0.1:8000 VLLM_API_KEY=<your-key> \
  python3 benchmarks/verify_1214_gates.py

# Optional: run local CPU selftests (zero GPU required)
python3 verification/verify_host_kv_overlay.py --cpu-selftest
python3 verification/verify_hostkv_sm80.py --cpu-selftest
python3 verification/verify_h2_int6.py --cpu-selftest
python3 verification/bench_bf16tc_occ.py --cpu-selftest
python3 verification/verify_track_e_topp.py --cpu-selftest
python3 verification/verify_track_e_prob_sample.py --cpu-selftest
python3 benchmarks/stress_32way_longctx.py --selftest
```

---

## Repository Layout

```text
dsv41-tp4-nvlink-170hx/
├── README.md                              # English overview & v0.5.0 benchmark tables
├── README.zh-CN.md                        # 简体中文说明与全量基准
├── CHANGELOG.md                           # Release notes (v0.1.0 – v0.5.0)
├── LICENSE                                # Apache License 2.0
├── NOTICE                                 # Upstream attribution (canoziia, pora1245/hdlab, vLLM, LMCache)
├── assets/dsv41/                          # Hero banner, topology, and EN/ZH benchmark SVGs
├── kernels/
│   ├── build.sh                           # One-command 4-library SM80 build + strict 0-spill ptxas gate
│   ├── hostkv_sm80_kernels.cu             # Dual-NV12 HostKV gather/dedup/zero-miss/gather_dev (9 zero-spill kernels)
│   ├── tp_local_topp_sm80.cu              # Certified TP-local top_p/top_k async (5 zero-spill kernels)
│   ├── mxfp4_bf16tc_sm80.cu               # Hybrid-occupancy Track B-v2 0-spill BF16-TC MoE (12 kernels)
│   └── hdlab_sm80/                        # Minimal Apache-2.0 SM80 subset (pora1245/hdlab-vllm-sm80 + _ext ABI)
├── overlays/
│   ├── SHA256SUMS                         # Checksums for all 20 read-only Python overlays
│   ├── host_kv_offload.py                 # NUMA 2x mirrors + NV12 split + zero-sync prefill gather_dev
│   ├── host_shm_all_reduce.py             # HierNv12 v8.1 + v9 (int8/int6/fp4) + H2_INT6 + RS/AG-INT8
│   ├── model_runner.py                    # Certified TP-local top_p/top_k async + prob_sample + greedy
│   ├── model_state.py                     # Dynamic YOCO skip-tail (partial-trim & PIECEWISE hardened)
│   ├── engram.py                          # In-place _post_wkv (-160 MiB/GPU) + NUMA pinning
│   ├── dflash_speculator.py / ampere_indexer.py / row_shard.py / cudagraph_utils.py / lmcache_mq.py
│   └── cuda_communicator.py / model.py / ampere_mhc.py / mhc.py / marlin_moe.py / marlin_utils_fp8.py / dsv41_dense_mxfp8.py / attention.py / dspark.py / dspark_fp8_head.py
├── ops/
│   ├── env.example                        # Sanitized v0.5.0 production .env template
│   ├── start-tp4.sh                       # One-command launcher (20 overlays + 4 built .so + 120 GiB L2 cap)
│   └── cap-refresh.sh                     # 270W power limit persistence helper
├── verification/                          # HostKV, top_p, YOCO skip-tail, HierNv12 v9 quant, Track A/C/D/E suites
├── benchmarks/
│   ├── verify_1214_gates.py               # 8/8 production quality & 147K needle/vision/tool/determinism gates
│   ├── bench_longctx_decode.py            # 32x120K pure concurrent long-context decode benchmark
│   ├── stress_32way_longctx.py            # 32-way long-context zero-queue / passkey / preemption stress harness
│   ├── bench_track_e_steady.py            # 27-point (t0, t1] steady-state short-context A/B benchmark
│   └── results/                           # summary.json + committed v0.3.0 / v0.4.0 / v0.5.0 JSON/JSONLs
└── docs/
    ├── OPTIMIZATION.md                    # Full v0.1–v0.4 engineering ledger, rooflines, negative findings (EN)
    └── OPTIMIZATION.zh-CN.md              # 显存账本、物理天花板归因、负向实验与硬件排坑详解 (ZH)
```

---

## Honest Engineering Notes & Physical 270 W Ceilings

Full details, VRAM ledgers, and negative experiments are in [`docs/OPTIMIZATION.md`](docs/OPTIMIZATION.md) ([中文版](docs/OPTIMIZATION.zh-CN.md)):

- **Why `v0.4.0` Revived `HostKV Offload` (Previously Rejected in `v0.3.0`)**: Stock upstream `HostKV` used a single shared host buffer across both sockets, forcing NUMA-remote PCIe reads across QPI and causing `-22% to -24%` cold prefill regressions. Adding **per-island NUMA mirrors (`mbind=True`) + NV12 1/2-split gather + $O(N)$ GPU dedup** flipped HostKV into a **`+12.0% to +19.4%` prefill win** (`14,525 tok/s` @ 32K) while tripling active KV capacity to **`3.46M–7.64M` tokens**.
- **Why `VLLM_HIER_V9_AR_DTYPE=int6` Replaced `fp4_moe`**: 4-bit E2M1 quantization of MoE outputs saved `<0.5 ms/step` at `C=32` while risking long-context passkey degradation (`31/32` on `32×155K`). Packed `INT6` keeps 8/8 quality gates clean and matched/beat `fp4_moe` on `C=32` short & 120K benchmarks.
- **Physical `270 W` Ceilings**: At `4096`-token chunks on 4× Broadwell-EP PCIe Gen3 CMP 170HX, prefill saturates `270 W` TDP (`13.2–14.5K tok/s`), while `C=32` decode is bounded by 384-expert MXFP4 HBM2e bandwidth + 80× cross-island INT6/INT8 AllReduce (`~41–55 ms/step`).

---

## Acknowledgments

Built on top of [`canoziia/vllm-sm80`](https://github.com/canoziia/vllm-sm80), [`pora1245/hdlab-vllm-sm80`](https://github.com/pora1245/hdlab-vllm-sm80) (Apache-2.0 SM80 kernel suite), [`vLLM`](https://github.com/vllm-project/vllm), [`LMCache`](https://github.com/LMCache/LMCache), and our sibling Dual-NV12 unlock work [`kaka86mm/glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx).
