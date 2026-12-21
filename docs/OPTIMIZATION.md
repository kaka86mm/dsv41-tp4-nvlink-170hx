# Optimization Ledger, VRAM Budget, Physical Rooflines & Pitfalls (`v0.1.0 – v0.7.1`)

English · [简体中文](OPTIMIZATION.zh-CN.md)

This document records the exact engineering details, memory accounting, zero-spill SM80 kernel design, physical 270 W roofline limits, and **negative experiments** from tuning `DeepSeek-V4.1-Flash` (`canoziia/vllm-sm80`) on 4× CMP 170HX 80GB in Dual-NV12 TP=4 topology.

---

## 1. Exact VRAM Ledger (`79.30 GiB` Usable per GPU, `v0.3.0 – v0.7.1`)

On 80 GB CMP 170HX cards (`81,920 MiB` nominal), ECC/driver overhead leaves **`79.30 GiB` (`81,201 MiB`)** usable for CUDA processes. In `v0.2.0`, `MAX_NUM_BATCHED_TOKENS=4096` OOM'd. `v0.3.0` reclaimed **`~504 MiB/GPU`** via three structural changes, unlocking `4096`-token prefill chunks while preserving `>= 1.06M` GPU KV and `> 1.16 GiB/GPU` post-stress headroom; `v0.4.0 – v0.6.0` expanded active KV to **`3.46M–7.64M`** via Dual-NV12 HostKV while eliminating peak prefill OOMs via Engram in-place (`-160 MiB`) and `model.py` dead-tensor early-free (`-200 MiB`):

| Component | Per-GPU VRAM | Change / Notes |
|---|---:|---|
| Model weights (`DeepSeek-V4.1-Flash` TP4) | `72.35 GiB` | `VLLM_DSV41_OFFLOAD_VISION_EMBED=1` (`0.904 GiB` ViT offloaded) + **Shared `INT8-g128` Marlin `lm_head`** (`-155.3 MiB` vs BF16, **`-313.2 MiB`** vs BF16 + FP8 draft head) |
| GPU L0 KV pool (`v0.3.0`: `1.22 GB` → `v0.4.0+`: `1.60 GB`) | `1.14 → 1.49 GiB` | `v0.3.0`: `1.06M–1.32M` GPU KV → `v0.4.0+` with Dual-NV12 HostKV: **`3,459,085–7,643,462` active tokens** (`3.30×–7.29×` @ 1M) |
| CUDA Graphs (`FULL_AND_PIECEWISE` decode + prefill) | `~1.30 → 1.36 GiB` | Dense decode `1,2,3,4,6,8,12,16,24,32:2-5` + mixed-width `16..192` + 5 piecewise prefill graphs (`+20 MiB` in `v0.6.0` for `HYBRID_MOE=1`, `+40 MiB` in `v0.7.1` capturing 40-layer deferred-finalize hybrid graphs across `M=80..192`) |
| `HierNv12 v8.1 / v9 / H2_INT6 / AG_H1` workspace (`<= 40 MiB`) | `0.14 GiB` | `147.6 MiB/GPU` (`-108.8 MiB/GPU` vs unsplit sizing; `+0.5 MiB/GPU` in `v0.6.0` for `4 × 128 KiB` isolated `ag_h1` ping-pong slots; `H2_INT6` adds `0 B`) |
| Track D-v2 `_FN_BF16_CACHE` (`80 × 0.9375 MiB`) | `+0.07 GiB` | `+75.0 MiB/GPU` (partially offset by `VLLM_OPT_DENSE_HDLAB_SEL=0` saving `34 MiB/GPU`) |
| Zero-VRAM HDLAB `_ext` cuBLAS/cuBLASLt handles | **`0.00 GiB`** | Reuses PyTorch's `current_blas_handle()` + `0.94 MiB` shared scratch (**`-82 MiB/GPU`** vs standalone handles, `0` prefill OOM stalls) |
| Track E (`prob_sample` + `top_p` async + chunked AG) | **`0.00 GiB`** | `0 B` static VRAM; Path 2 `del gathered` caps transient chunks at `16 MiB` |
| LMCache L1 SHM GPU page tables (`64 GiB` L1) | `0.26 GiB` | Empirically `~4.2 MiB/GPU` per GiB of L1 RAM via `cudaHostRegister` |
| **Post-Warmup / Post-Stress Free VRAM (`v0.3.0`)** | **`1,375–1,427` → `1,167–1,219 MiB`** | **0 OOMs / 0 Xids / `48/48` NVLink 0 delta** |
| **`v0.4.0 / v0.5.0` (`1214` + `HostKV=1` + `KV=1.60 GB` + Engram In-Place)** | **`1,131–1,189` → `319–365 MiB`** | **`3.46M–7.64M` active KV**; Engram in-place reclaims `160 MiB/GPU` peak; `LMCACHE_L2_MAX_GB=120` LRU cap; **0 OOMs / 0 Xids / 0 preemptions** |
| **`v0.6.0` (`HYBRID_MOE=1` + `AG_H1` + `model.py` Early-Free)** | **`1,119–1,171` → `473–523 MiB` (short) / `33–83 MiB` unmapped NVML (333K+32×120K)** | **`+20 MiB`** Hybrid MoE graph pool + **`+0.5 MiB`** `ag_h1` slots; `model.py` early-free reclaims **`~200 MiB/GPU`** before `engram.wkv` during simultaneous LMCache-SC `M=4096` bursts; **0 OOMs / 0 `expandable_segments` warnings / 0 Xids** |
| **`v0.7.0` (`MQA_FAST_DECODE=1` + `HYBRID_MID_MIN_M=80` + `NVLINK_DECODE=0`)** | **`1,117–1,189` → `373–445 MiB` (post-`333K + 2×[32×120K]`)** | **`0 B`** static VRAM added by Track 2A/4B (negative Tracks 1 & 3 kept out of live overlays); skipping peer `gpu_slab` IPC mappings (`NVLINK_DECODE=0`) leaves **`373–445 MiB/GPU`** free even after double `32×120K` stress; **0 OOMs / 0 sticky NV12 / 0 Xids** |
| **`v0.7.1` (40L Deferred-Finalize Hybrid MoE Unlock + Deep-Review Hardening)** | **`1,085–1,157` → `465–537 MiB` (post-`333K + 2×[32×120K]`)** | `Graph capturing` rises `+40 MiB` (`1.34–1.36 GiB`) from capturing 40-layer deferred hybrid graphs across `M=80..192`; post-stress headroom increases **`+92 MiB/GPU`** (`465–537 MiB/GPU`); **0 OOMs / 0 sticky NV12 / 0 Xids** |

---

## 2. Full Engineering Stack (`v0.3.0 – v0.7.1`)

### 2.1 Piecewise Prefill Graphs & Shared `INT8-g128` `lm_head` (`opt123`)
1. **`FULL_AND_PIECEWISE` Prefill Graphs**: Switching from `FULL_DECODE_ONLY` to `prefill_cudagraph_capture_token_sizes=[16,32,64,128,192]` eliminated 43 layers of eager Python dispatch on Broadwell-EP, cutting short TTFT from **`170–188 ms → 52–83 ms` (`-51% to -72%`, `3.3×`)** and 16K warm prefill from `159 ms → 62 ms` (`2.6×`).
2. **Shared `INT8-g128` Marlin `lm_head`** (`overlays/dspark_fp8_head.py`, `dspark.py`, `model.py`): Quantizes `lm_head.weight` once into a single `uint8b128` Marlin W8A16 head (`160.3 MiB/rank`) shared by both target `lm_head` and DSpark fast draft paths (`cos = 0.999974`, `top1 = 99.61%`, **`KL = 0.0030`** — `7×` lower KL than FP8 draft head `0.0215`), freeing `313.2 MiB/GPU` and enabling `MAX_NUM_BATCHED_TOKENS=4096`.

### 2.2 Zero-VRAM HDLAB Prefill Port (`kernels/hdlab_sm80/`)
Ported the minimal Apache-2.0 SM80 subset (`sm80_common.cuh`, `argmax_sm80.cu`, `mhc_sm80.cu`, `mxfp8_sm80.cu`, `mxfp4_moe_sm80.cu`) from [`pora1245/hdlab-vllm-sm80`](https://github.com/pora1245/hdlab-vllm-sm80) (`dd09518`) and added `_ext` C ABI entry points (`sm80_bf16_gemm_lt_nt_ext`, `hdlab_mhc_mix_gemm_cublas_ext`) that borrow PyTorch's active cuBLAS/cuBLASLt handle instead of allocating separate handles (`-82 MiB/GPU`, eliminating `170` `expandable_segments` OOM allocator stalls during 54K–430K prefill). All modules are compiled **without `--use_fast_math`** at `0 bytes stack / 0 bytes spill`.

### 2.3 Track A — Prefill Alignment & `HierNv12-RS/AG-INT8`
- Tightened `overlays/marlin_utils_fp8.py` `cublasLt` dispatch to `m >= 768 and ((m & 255) == 0 or m in (1344, 2752))` so irregular tail chunks fall back to `torch.mm` with zero heuristic auto-tune jitter.
- Added 6 zero-spill `HierNv12-RS/AG-INT8` kernels (`overlays/host_shm_all_reduce.py`), fixing cross-block NVLink superblock-partition races for non-32-multiple sizes (`M=4, 12, 100, 1000` RS; `S=1, 3, 25, 250` AG), clamping FP16 scale `amax <= 65504 * 127` to prevent `0 * Inf = NaN`, and removing Stage-1 double sequence advances.

### 2.4 Track B-v2 — Original Zero-Spill SM80 BF16-TC Grouped MoE (`kernels/mxfp4_bf16tc_sm80.cu`)
- **Design**: Single FP32 accumulator (`acc[M_TILES][4][4]`, 64 regs vs dual-stripe 128 regs → 3 CTAs/SM at `BM=64`, 4 CTAs/SM at `BM=32/16`, `0 B spill` across all 12 kernels), single-multiply prescaled UE8M0 (`(e+126)<<7` exact for `e <= 128`, verified `prescaled=(1,1)` on live weights), zero reference-tail launch, adaptive `BM=32 (4-stage, M<=1536)` / `BM=64 (3-stage, M>1536)`, `MIN_M=256` (later lowered to `193` in `v0.4.0`).
- **Result**: `mid_cos = 0.9999945`, `out_cos = 0.9999866`; beats `hdlab BM=64` by **`1.14×–1.51×`** across `M=48..4096` (`M=1344`: `1.866` vs `2.344 ms` hdlab64 / `~2.95 ms` Marlin; `M=2752`: `2.794` vs `3.257 ms`; `M=4096`: `3.528` vs `4.110 ms`), driving **`+8.69%–+8.90%`** on concurrent prefill (`4K×16`, `1K×64`).

### 2.5 Track C — `HierNv12 v8.1` + `v9` Fused Decode Collectives
- **`v8.1` Race & VRAM Hardening**: Isolated `flat` / `flat_v7` / `flat_v8` data banks, unified `_hier_seq_h12` across all 5 H1+H2 paths via `advance_seq_all()`, and sized IPC/DMA buffers to `max(split, 100-split)% + 64 KiB` (`-108.8 MiB/GPU`).
- **`v9` Fused Post-Collapse (`VLLM_HIER_V9_MHC_FUSE=1`)**: Zero-spill kernels (`hier_v9_flat_post_collapse<false/true>` `M<=6`, `hier_v9_h1_int8_post_collapse<false/true>` `M=7..192`) fusing `moe_sum` + `shared_add` + `mhc_post_collapse` + RMSNorm into the collective CTA (`-1.39 ms/step` at `M=192` in CUDA Graph, `bd == 0`, `|v|=1e8` finite/zero-NaN).

### 2.6 Track D-v2 — Single-Term BF16 `mHC` Mixing (`overlays/ampere_mhc.py`)
- Replaces dual hi+lo FP32 MMA with single-term BF16 `CoefficientsMmaBf16` (`m16n8k16`), halving `fn` HBM weight reads (`157 → 78.6 MB/step`), MMA instructions (`2× → 1×`), and register footprint (`120 → 60` weight / `24 → 12` acc regs).
- Hardened `_FN_BF16_CACHE` keyed by `(device, data_ptr, shape, stride, dtype, _version)` with `weakref.finalize` eviction and post-conversion stream sync (`cos = 0.9999996–0.9999999`, `+0.138 ms @ M=6` to `+0.405 ms @ M=192` on an 80-tensor HBM pool, `0` capture misses).

### 2.7 Track E (Wave-2) — `T > 0` TP-Local Probabilistic Sampling & Chunked `HierNv12` AG
- **Path 1 (`VLLM_OPT_TP_LOCAL_PROB_SAMPLE=1`, `overlays/model_runner.py`)**: Wires 6 zero-spill IEEE-754 `argmax_sm80.cu` kernels (`sm80_tp_local_gumbel_argmax_pack`, `sm80_tp_ag_reduce_argmax`, `sm80_tp_prob_verify_pack/decide`, `sm80_tp_prob_resample_pack/insert`) to replace the `[192, 32320]` BF16 logits AllGather (`49.64 MB`) with two `16 B/row` flat packets (`3,584 B/rank` = `14.34 KB` TP4, **`-49.63 MB`** saved). Uses `Philox-4x32-10` (bit-exact deterministic per explicit seed, exact `softmax(logits/T)` distribution verified to `L1_TV < 0.025`, `cos >= 0.99955` across 4 ranks).
- **Hardened Pre-GEMM Guards**: All checks are rank-uniform and fail closed before the GEMM/collective on LoRA (`hasattr(lp/lm_head, "base_layer")`, `lora_config`), `yoco_prefill_only` (both `lm_model` and `lm_model.model`), outer-model `self.model.compute_logits_local`, finite positive `lp.scale`, non-`Sampler`/`RejectionSampler` subclasses (`GPUWatermarkSampler`), `watermark_config`, added vocab, short TP tail shards, `num_new_sampled_tokens_per_step != 1`, fail-closed `cu_num_logits_np` & `decode_query_len <= width`, `temp` (`T == 0` or `T >= 1e-5`), `top_p != 1.0`, `top_k != V`, `min_p > 0`, `may_mask_logits`, logprobs, grammar, and foreign-device `temp`/`seeds`.
- **Path 2 (`VLLM_HIER_AG_CHUNKED=1`, `overlays/cuda_communicator.py`)**: Bit-exact row-chunked `HierNv12` AllGather for 2D `dim == 1` (`-1`) 16B-aligned CUDA tensors (`hier_ag_max < nbytes <= 64 MiB`), halving transient peak VRAM via `del gathered` (`16 MiB`), speeding up `top_p < 1` / fallback logits AG by **`1.44×`** (`3,633.0 → 2,525.9 µs`).

### 2.8 `v0.4.0` Upgrades — `DeepSeek-V4.1-Flash-1214`, Dual-NV12 HostKV, Certified `top_p/top_k` Async, `INT6` v9 & Dynamic YOCO Skip-Tail
1. **Dual-NV12 Host-RAM Sparse KV Offload (`kernels/hostkv_sm80_kernels.cu`, `overlays/host_kv_offload.py`)**: Per-island NUMA-local 2× mirrors (`5.28 GiB/island`, `mbind=True` on NUMA 0 & NUMA 1) + 8 zero-spill SM80 kernels splitting PCIe reads 50/50 across NV12 partners (`0↔1`, `2↔3`), with rank-local fallback on NV12 dedup failure so independent island `atomicCAS` permutations never mix across islands.
2. **Certified Exact TP-Local `top_p` / `top_k` Async Sampling (`kernels/tp_local_topp_sm80.cu`, `overlays/model_runner.py`)**: 5 zero-spill IEEE-754 kernels (`528 B/row` top-64 + LSE + 1-ULP `nextafterf` `cut_val` certificate) eliminating the `T=1.0, top_p=0.95` sampling tax.
3. **`HierNv12 v9` Packed `INT6` Decode AllReduce (`VLLM_HIER_V9_AR_DTYPE=int6`)**: Cuts cross-socket decode AR payload by `25%` vs INT8 without 4-bit E2M1 activation quantization risk (`w2_fp4` dropped `32×155K` passkey to `31/32`).
4. **Dynamic YOCO Skip-Tail (`overlays/model_state.py`) & In-Place Engram (`overlays/engram.py`)**: Hardened partial-trim + `PIECEWISE` state ordering (`6/6` tests) and `-160.0 MiB/GPU` peak prefill VRAM reclaim.

### 2.9 `v0.5.0` Upgrades — `H2_INT6` Prefill AR, Zero-Miss/Zero-Sync HostKV & Hybrid-Occupancy `BM=64`
1. **`HierNv12 H2_INT6` (`VLLM_HIER_AR_H2_INT6=1`)**: `hier_nv12_rs_int6` (`37` regs) + `hier_nv12_add_ag_int6` (`40` regs, `0 B spill`) pack 256-element BF16 superblocks into `208 B` (`-23.5%` cross-socket PCIe/QPI DMA vs `H2_INT8`, `0 B` extra VRAM, `bd == 0`, `cos = 0.999757`), running **`1.16–1.18×` faster than `H2_INT8`** (`1.92×` vs `H2_BF16`).
2. **HostKV Zero-Miss Decode Early-Exit + Zero-Sync Prefill `gather_dev`**: Rank-symmetric 1-warp zero-miss check skips all 8 NV12 system barriers/step when `swap_c <= 0` (`-0.30 to -0.43 ms/step` at `C=1`, breaking sub-10 ms with `HostKV=1`); 9th HostKV kernel `sm80_prefill_gather_nv12_split_dev` (`24` regs, `0 B spill`) delivers **0 CPU-GPU syncs** on warm-reuse tail chunks (`T <= 341`).
3. **Hybrid-Occupancy `BM=64` BF16-TC MoE**: Squeezes `BM=64 w2` (`FUSE_SWIGLU=false`) to `127–128` regs (`4 CTAs/SM`, `150.5 KiB <= 164 KiB` SMEM, `0 B spill`) while keeping `3 CTAs/SM` (`136` regs, `48 KiB` L1) for the 80-tile `w13` K-loop (`+3.1%` at `M=2048` split-MoE chunks).

### 2.10 `v0.6.0` Upgrades — 7 Ranked Tracks, HostKV Hardening & `-200 MiB/GPU` Peak-VRAM Fix
1. **Track #7 — Hybrid TP=4 Split-Hot/Cold MoE (`VLLM_OPT_TP4_HYBRID_MOE=1`, `kernels/mxfp4_bf16tc_sm80.cu`, `overlays/dsv4_mxfp4_decode.py`)**:
   - Adds 13th kernel `sm80_align_hybrid_tp4_kernel` (`22` regs, `0 B spill`): splits decode experts at `THRESH=16` (`MIN_M=128`) so cold experts (`< 16` tokens) run on `dec2` while hot experts (`>= 16` tokens) run concurrently on zero-spill `BF16-TC BM=32` (`CONCURRENT=1`, `+20 MiB` CUDA graph pool).
   - GPU-0 `6/6` wins (`1.08–1.185×` @ `M=128`, `cos >= 0.999994`); live 1-variable A/B cuts `C=32` step time **`-1.30 to -2.45 ms`** (`counting C=32`: **`4,433.1 tok/s / 41.89 ms`**, **`+5.6%`** vs `v0.5.0`; `120K counting C=32`: **`3,576.6 tok/s / 51.96 ms`**).
2. **Track #2 — 170HX-Swept TP=4 Dense `KSPLIT_NOBAR` & `ksplit_nobarrier_split` (`VLLM_OPT_TP4_KSPLIT_NOBAR=1`, `overlays/dsv41_dense_mxfp8.py`)**:
   - Real GPU-0 sweep (`benchmarks/results/tp4-270w-1214-v060-dense-ksplit.json`) unlocks lock-free `ksplit_nobarrier_split` (`cfg ∈ {32, 42, 62, 82}`) for `(1280, 12288)` (**`3.67×–6.10×`**, `M=24: 101.48 → 16.62 µs`) plus tuned `1.04×–1.38×` entries on `(2048, 5120)`, `(1280, 8192)`, `(576, 5120)`, and `swiglu` (all `cos = 1.0`, exhaustive `M=1..64` PASS), driving **`+4.5% to +6.5%`** on `counting C=8`.
3. **Track #3 — Zero-VRAM `HierNv12` `hier_ag_h1_4` Indexer AllGather (`VLLM_HIER_AG_H1=1`, `overlays/host_shm_all_reduce.py`, `overlays/ampere_indexer.py`)**:
   - Three zero-spill `hier_ag_h1_4` instantiations (`48` regs, `4 B` smem) backed by isolated `4 × 128 KiB` ping-pong IPC/host slots (`+0.5 MiB/GPU`) accelerate indexer top-k AllGather **`1.81×–1.92×`** (`96 KB: 70.59 → 36.77 µs`, `122.9 KB: 73.49 → 40.58 µs`, `bd == 0`).
4. **Track #4a/b & #1b — Varlen Grouped `paged_mqa_logits` (`group=6`), `C=1` TP=4 Row Sharding, & Multi-Request Compact Reader (`overlays/ampere_indexer.py`, `overlays/mqa_logits.py`)**:
   - Deduplicates varlen shared-memory query decode and shards `C=1` indexer rows across TP=4 (**`2.48×`** @ 120K `rows=48`, `1.172 → 0.473 ms`, `6/6` GPU bit-exact `max_abs = 0.0`).
5. **Track #1a — LMCache Local-Covered Lookup + `end_session` Short-Circuit (`VLLM_LMCACHE_SKIP_LOCAL_COVERED_LOOKUP=1`, `overlays/lmcache_mp_connector.py`)**:
   - Skips both synchronous `lookup` and `end_session` ZMQ RPCs when local GPU + HostKV covers all prefix blocks (`0` `Session not found` warnings), cutting 120K warm TTFT **`-14.4% to -33.8%`** (`C=32: 5.83–6.34 → 4.20–4.65 s`).
6. **Track #1c & Hardening — Intra-Island NV12 Publish Barrier + P0/P1 Fixes + `model.py` `-200 MiB/GPU` Peak-VRAM Fix**:
   - 10th HostKV kernel `nv12_island_barrier_kernel` (`14` regs, `0 B spill`, **`17.56 µs/call`**) lifts `256K` (`333K` tok) cold prefill **`+2.3% to +3.5%`**.
   - P0/P1 hardening: `gather_dev` OOB skip + symmetric `-1` overflow remap (`33/33` 4-GPU PASS), `exit_barrier` release ordering, top-of-`entry_barrier` sticky-error fast-abort, periodic non-capturing `RuntimeError` fail-closed checks (`59/59` CPU PASS), and freeing dead `hidden_states, residual, post_mix, res_mix` right before `layer.engram(...)` in `overlays/model.py:3559–3571` (`-200 MiB/GPU` peak → `0` OOM under 32-way 120K burst admission).

### 2.11 `v0.7.0` Upgrades — Bit-Exact `BF16x2` Indexer `MqaLogits` & Mid-M Hybrid TP=4 MoE
1. **Track 2A — Vectorized `BF16x2` MXFP4 Indexer Decode + Hoisted Tile Lookup (`VLLM_DSV41_MQA_FAST_DECODE=1`, `overlays/mqa_logits.py`)**:
   - Replaces scalar `e2m1`/`ue8m0` key decode and per-key page table lookup with vectorized `BF16x2` conversion (`e2m1x2_bf16`, `ue8m0_bf16x2`), batched `issue_u32`/`issue_s32` prefetch, and hoisted single-page tile lookup (`block_size % 64 == 0`).
   - 100% bit-exact (`max_abs = 0.0`, `137/137` CPU PASS); GPU-0 2×2 ablation cuts 120K decode **`-16.6%` (`1.20×`)**, 256K decode **`-21.0%` (`1.27×`)**, and 120K/256K prefill **`-6.7% to -7.2%` (`1.07–1.08×`)**, lifting live cold prefill to **`14,540 / 13,802 / 12,432 tok/s`** (`64K/128K/256K`, all-time highs) and 120K `C=1` decode to **`532.3 / 320.6 / 265.0 tok/s`**.
2. **Track 4B — Mid-M (`M=80..127`) Hybrid TP=4 MoE (`VLLM_OPT_TP4_HYBRID_MID_MIN_M=80`, `MID_BM=32`, `MID_THRESH=8`, `overlays/dsv4_mxfp4_decode.py`)**:
   - Extends Hybrid TP=4 MoE into `M=80..127` (`v0.7.1` true Cold-L2 sweep with native align included: `M=80: 1.09×`, `M=96: 1.05×`, `M=112: 1.09×`; `M=48/64` remain native `c1`; `W13_C13_MIN_M=128`), cutting `prose C=32` (`M=96`) step latency by `-3.01 ms` short (`36.76 ms`) and `-1.86 to -3.19 ms` at 120K (`43.05–49.05 ms`) in `v0.7.0`.

### 2.12 `v0.7.1` Upgrades — 40-Layer Deferred-Finalize Backbone Hybrid MoE Unlock & Deep-Review Hardening
1. **40-Layer Deferred-Finalize Backbone Hybrid MoE Unlock (`overlays/dsv4_mxfp4_decode.py`, `verification/patch_tp4_hybrid_moe.py`)**:
   - `DeferringMarlinExperts.apply()` (`quantization.py:333`) calls `fused_marlin_moe(..., mul_topk_weights_in_gemm2=False)` across all 40 backbone `E=384` layers at `M <= 192` so `AllReduceMHC.finalize` (`HierNv12 v9`) fuses router scaling + `moe_sum` + `shared_add` + `INT6` pack. Removing `and mul_topk_weights_in_gemm2`, wiring unweighted W2 (`_h_tw_w2 = empty(0)` / `_h_mul_tw = 0`), enabling `will_use_hybrid()` skip-align, and adding a fail-closed `_h_fallback_align` guard to native `dec2` unlocks **`15/15` `C=32` all-time highs** (`+4.1% to +13.4%` short, `+4.1% to +6.9%` at 120K; short `counting C=32` hits **`4,657.6`** / **`4,606.5 (39.19 ms)`** @ `p=0.95`, 120K `counting C=32` hits **`3,747.4 (49.54 ms)`** @ `p=0.95`, `prose C=32` hits **`2,215.1 (35.35 ms)`**).
2. **All 5 P0 / 7 P1 / P2 Deep-Review Hardening Fixes**:
   - Eliminated CUDA UAF dangling `.contiguous().data_ptr()` temporaries in `overlays/mqa_logits.py` (P0-3), aligned `VLLM_DSV41_INDEXER_FUSED_BLKMAX` code default to `"0"` + stripped orphaned `V060 END` marker + fixed `block_max_out` CuTe alignment `16 → 4` in `overlays/ampere_indexer.py` (P0-4/P1-8).
   - Added pre-`cudaMemsetAsync` `uintptr_t` overlap guards in `mxfp4_bf16tc_sm80.cu` (`REDUCE_MODE=1/2`, GPU-0 verified `rc1=-1, rc2=-1`), removed 4 KiB unused smem from `sm80_align_hybrid_tp4_kernel` (`8208 → 4112 B`), fixed `MID_MIN_M <= 0` disable semantics, `_custom_ops.moe_sum` 3-arg call, and capture-time no-poison (P0-1/P0-2/P1-3).
   - Coalesced Track 1 (`patch_hier_v9_fd.py`) TX writes via `__shared__ uint4 s_tx_pk[10][13]` 13-lane `st_cg_16` + `spin_eq` backoff (`M=192: 221.32 → 116.78 µs`, **1.90×**), still kept OFF (`1.004×/1.013×` at `M=160/192`, `0.944×–0.976×` at `M=48..128`).
   - Fixed out-of-the-box CPU selftests (`15/15` host suites PASS), async Cold-L2 flushes + `--min-speedup 1.03` gate in `verify_dense_wide_m192.py`, and kernel accounting (`64/64` stack = `50` active + `14` env-gated off; `+ 10` standalone = `74/74` `0 B spill`).

---

## 3. Physical Dual-Roofline Ceilings (`4× CMP 170HX @ 270 W`)

DeepSeek-V4.1-Flash has **40 total layers** (`21` YOCO encoder layers `0..20` producing KV + `19` cross-layer-KV decoder layers `21..39`, `sliding_window=128`): long chunked prefill runs `21L`, full-depth decode runs `40L`.

1. **Prefill (`14.5–15.0K tok/s` @ `32K–64K`, `12.4K tok/s` @ `256K` cool at `270 W`)**: At `4096`-token chunks, all 4 GPUs saturate `270.00 W` TDP (`95–99%` SM utilization) across 21-layer hybrid-occupancy BF16-TC MoE, Dense MXFP8 + `cublasLt`, bit-exact `BF16x2` Indexer `MqaLogits`, Attention/DSpark, `42×` cross-socket `H2_INT6` AllReduce (`~1.40 ms/call`), and HostKV NV12-split gather + `17.6 µs` island publish barrier.
2. **Decode `C=32` (`4,607–4,658 tok/s` short, `3,746–3,747 tok/s` @ 120K)**: Dominated by 384-expert MXFP4 MoE HBM2e bandwidth (now split-accelerated across all 40 deferred backbone layers by `HYBRID_MOE=1` down to **`39.19–40.59 ms/step`** short / **`49.54–50.14 ms/step`** @ 120K) + `80×` cross-island PCIe Gen3 `INT6` AllReduce (`~8.5 ms/step` floor) + `mHC`/Dense/Indexer/Attn.
3. **Decode `C=1` (`9.60–10.21 ms/step` short / `10.47–11.29 ms` @ 120K with `HostKV=1`)**: Within ~3.3 ms of the `~6.3 ms` pure HBM weight-read floor (`~6.3 ms` weights + `~1.8 ms` 80× AR + `~1.5 ms` mHC/Dense/Attn/DSpark/HostKV).

---

## 4. Critical Pitfalls & Hardening Lessons

1. **Upstream `pcie_dma_ring.py:302` crash without cross-socket P2P**: Keep `VLLM_DSV41_PREFILL_DMA_RING=0` and `VLLM_DSV41_PREFILL_ROW_SHARD=0`.
2. **Stale root-owned `/dev/shm/lmcache_l1_pool_dsv41`**: `ops/start-tp4.sh` cleans `/dev/shm/lmcache_l1_pool_dsv41`, `psm_*`, `sem.mp-*` after stopping containers so `lmcache-server` never silently falls back to non-SHM RAM.
3. **Systemd power-cap timer silently reverting `270W → 230W`**: Keep `ops/cap-refresh.sh` synced to `270 W` and check `nvidia-smi --query-gpu=power.limit`.
4. **Engram NUMA placement**: `VLLM_DSV41_ENGRAM_NUMA_INTERLEAVE=0` + `VLLM_DSV41_ENGRAM_NUMA_BIND=1` pins each rank's `23.60 GiB` Engram table to its local NUMA node.
5. **Cross-block NVLink superblock races (`RS/AG-INT8`)**: Consumer block partitions `[sb_lo, sb_hi)` MUST be computed before NVLink pushes when `n_sb % nb != 0`.
6. **External cuBLAS handle reuse**: Never create separate `cublasCreate()`/`cublasLtCreate()` contexts inside custom `.so` plugins when running near the 80 GiB HBM envelope — pass PyTorch's `torch.cuda.current_blas_handle()` via `_ext` entry points.
7. **HostKV NV12 dedup island permutation safety**: `sm80_prefill_dedup_nv12_split` assigns unique slots via per-island `atomicCAS`, so Island 0 and Island 1 may produce different permutations (`P0 != P1`). Never fall back from NV12 dedup into a 4-rank cross-island `all_gather`; fail closed to rank-local `hisparse_gather_compact`.
8. **Dynamic YOCO skip-tail partial-trim & PIECEWISE ordering**: Always record `seq_lens - kept_lens` whenever `kept_lens < query_lens` leaves `< window` rows populated in decoder SWA KV, and never clear `_skipped_swa_end_np` in `prepare_attn()` when `PIECEWISE` will still enter `_prepare_replay_batch()`.
9. **LMCache L2 disk cap**: Parameterize `--l2-adapter` `max_capacity_gb` via `LMCACHE_L2_MAX_GB=120` so NVMe L2 LRU-evicts safely well before filling root disks.
10. **`VLLM_DSV41_COST_MS_FUSED=0` silently overrides `VLLM_DSV41_OPT_PROFILE=auto`**: Because `dsv41_measured_policy.py` treats an explicit `"0"` as disabling the `tp4_fused` profile, always set **`VLLM_DSV41_COST_MS_FUSED=tp4`** explicitly so `prose C=32` stays locked to uniform `k=2` full graphs (`37.57–39.77 ms`) instead of dropping `-11.6%` onto single-GPU `COST_MS_BASE`.
11. **Peak-VRAM burst under LMCache short-circuit (`overlays/model.py`)**: Bypassing synchronous LMCache lookup lets ~29 locally-cached 120K requests enter a single `M=4096` final-prefill step (`capture_aux=True`) simultaneously. Freeing dead `hidden_states, residual, post_mix, res_mix` right before `layer.engram(...)` reclaims **`~200 MiB/GPU`** before `engram.wkv`'s `200 MiB` AllGather allocation, preventing OOM without shrinking `VLLM_KV_CACHE_MEMORY`.
12. **LMCache `end_session` hygiene**: When short-circuiting `start_load_kv` / `lookup` for locally-covered requests, also bypass `end_session` so LMCache never emits `Session ... not found, skipping touch` warnings.
13. **`ksplit_nobarrier_split` valid config subset**: Only lock-free `cfg ∈ {32, 38, 42, 48, 62, 82}` are valid for `ksplit_nobarrier_split`; never sweep spin-table IDs into the split path.
14. **`hisparse_resolve_residency` cross-GPU non-determinism (`v0.6.1` hotfix)**: Upstream `torch.ops._C_cache_ops.hisparse_resolve_residency` uses multi-warp parallel LRU atomics and diverges across identical GPUs (`T=1`: `ddgi=28/40, dsc=2/40`; `T=192`: `dsc=19/20, dsh=19/20, dsd=19/20`). Always keep **`VLLM_DSV41_HOST_KV_NVLINK_DECODE=0`** so decode reads local NUMA-mirrored HostKV via `hisparse_gather_compact` (`~9 µs` on 0 misses, zero cross-rank `gpu_slab` writes), while prefill retains single-owner (`local_idx == 0`) deterministic `sm80_prefill_dedup_nv12_split` + `gather_dev` + `nv12_island_barrier`.
15. **Deferred-finalize `mul_topk_weights_in_gemm2=False` vs `will_use_hybrid()` skip-align (`v0.7.1`)**: `DeferringMarlinExperts.apply()` calls `fused_marlin_moe(..., mul_topk_weights_in_gemm2=False)` on all 40 backbone `E=384` layers at `M <= 192`. Any `will_use_hybrid()` predicate that omits `mul_topk_weights_in_gemm2` while the dispatch gate still requires `True` sets `sorted_token_ids=None` and dumps all 40 layers into slow `_fused_marlin_moe` (`+3.4 ms/step`). Keep both predicates identical, support `mul_topk_weights_in_gemm2=False` natively in Hybrid TP=4 MoE, and enforce a fail-closed `_h_fallback_align` guard to native `dec2`.

---

## 5. Negative Experiments (What Did NOT Work)

| Experiment | Outcome | Why |
|---|---|---|
| `Track B v1` (`mma.m16n8k32` E2M1×INT8 MoE) | **Rejected** | GA100 `I2F.F32.S32` rescale on XU pipe (`32–48 cyc/warp`) lost to BF16 `m16n8k16` direct FP32 accumulation (`32 cyc/warp`). Replaced by winning **Track B-v2** BF16-TC MoE. |
| Blanket Decode `BM=16/32` BF16-TC MoE (`v0.3.0`) | **Solved in `v0.6.0` via Hybrid Split** | Routing *all* 384 experts to `BM=32` lost on cold experts (`1–4` tokens). Splitting experts at `THRESH=16` in `v0.6.0` (`dec2` cold + `BF16-TC BM=32` hot) flipped this into a **`+5.2%–5.6%`** win at `C=32`. |
| Wave-2 Fused `router_align_sm80` (`bs=8`) | **Rejected** | `canoziia` `_fgta` wins `M=6/12` (`12.84/9.83` vs `16.68/16.70 µs`) and unfused wins `M=192` (`27.54` vs `33.12 µs`). |
| Wave-2 Grouped `wo_a` (`woa_sm80` & `2× cublasLt`) | **Rejected** | `r2.woa_marlin_ksplit` wins all decode `M=6..192` (`6.17–30.70` vs `8.71–45.51 µs`); on prefill, `torch.einsum` (`150.5–324.5 µs`) beats both `lt_total` and `lt_pretransposed`. |
| `VLLM_OPT_DENSE_HDLAB_SEL=1` | **Kept `0`** | Upstream `ksplit_nobar` (and `v0.6.0` `TP4_KSPLIT_NOBAR=1`) beats HDLAB by `+8.0%–10.7%` on wide decode shapes with `0 B` workspace (saves `34 MiB/GPU`). |
| `VLLM_DSV41_SPARSE_MLA_HEAD32=1` | **Kept `0`** | Controlled 1-variable live A/B (`v0.5.0`) proved `HEAD32=0` beats `HEAD32=1` across cold prefill (`+1.2%–8.0%`) and `C=32` decode (`-1.47 ms/step`). |
| `VLLM_HIER_V9_FLAT_INT6=1` (`v0.6.0` Track #5a) | **Kept `0`** | 4-GPU A/B measured `70.75 → 76.06 µs` (`0.930×`) at `M <= 6`: `M <= 6` is 2-barrier latency-bound, so 6-bit pack/unpack overhead exceeds the byte savings. |
| `VLLM_DSV41_COST_MS_FUSED=tp4_nv12` (`v0.6.0` Track #6) | **Kept `tp4`** | Flatter `k=2→3` ratio (`1.211→1.375`) over-drafted `prose C=32` (`-4.5%`). Explicit `tp4` (`1.248→1.517`) keeps `prose C=32` on uniform `k=2` graphs (`37.57–39.77 ms`). |
| Stock upstream `VLLM_DSV41_HOST_KV_OFFLOAD=1` (single-copy) | **Solved in `v0.4.0–v0.6.0`** | Stock single-copy host pool forced cross-QPI reads (`-22% to -24%` prefill regression). Replaced by NUMA 2× island mirrors + NV12 1/2-split gather + zero-sync `gather_dev` + `17.6 µs` island publish barrier (`3.46M–7.64M` active KV, `14.8–15.1K` @ 32K). |
| `VLLM_HIER_V9_AR_DTYPE=fp4_moe` (4-bit MoE AR) | **Replaced by `int6`** | Saved `<0.5 ms/step` at `C=32` vs `int6`, while 4-bit E2M1 activation quantization risked long-context passkey regressions (`31/32` on `32×155K`). `int6` matches/beats `fp4_moe` with `8/8` gates PASS. |
| `LMCACHE_L1_SIZE_GB=128` | **Rejected** | `cudaHostRegister` MMU page tables cost `~536 MiB/GPU`, triggering OOM alongside dense graphs. `64 GiB` is 100% OOM-free. |
| Per-card undervolt/OC (`+225/1590`, `+150/1560`) | **Rejected** | Hit `Xid 172/48` (GPC SRAM ECC) on one unlocked 128-SM card under real vLLM transients. Stock V/F + `270 W` is 100% Xid-free. |
| `ld.global.cg` on cross-QPI zero-copy host reads (HierNv12 AR) | **Rejected** | Bypassing L1 fragmented 128B PCIe bursts into 32B sectors (`+5–6 µs` slower at `M=144..192`). *(Note: for HostKV non-temporal gathers, `HOSTKV_HOST_LD_CG=1` won A/B and is kept ON.)* |
| `VLLM_HIER_V9_INT6_FD=1` (`v0.7.0 / v0.7.1` Track 1 full-duplex PCIe INT6) | **Kept `0`** | 2 zero-spill SM80 kernels (`96/95 regs`, 4-GPU `bd=0`). In `v0.7.1`, coalescing 4-lane strided TX into 13-lane SMEM-staged `st_cg_16` + `spin_eq` cut `M=192` latency **1.90×** (`221.32 → 116.78 µs`), but FD still edges half-duplex only by `1.004× / 1.013×` (`-1.51 µs`) at `M=160/192` while trailing `0.944×–0.976×` at `M=48..128`. |
| `VLLM_DSV41_INDEXER_FUSED_BLKMAX=1` (`v0.7.0` Track 2B) | **Kept `0`** | Bit-exact (`max_abs=0.0`), `+8%` on `120K` prefill, but `-4%` @ `120K` (`0.762 → 0.797 ms`) and `-17%` @ `256K` (`1.344 → 1.612 ms`) decode due to inner-loop `mqa_logits` occupancy drop. |
| `VLLM_OPT_DENSE_WIDE_M192=1` (`v0.7.0` Track 3 `S=1` dense MXFP8) | **Kept `0`** | 8 zero-spill kernels (`1,152/1,152` accuracy PASS, `worst cos=0.999998`), but **`0/108` wins (`0.42×–0.98×`)** vs stock `splitk_wide (S=2..10)` due to redundant M-tiling (`BM=32/64`), `STG.32` stores, and 122-SM wave starvation (`S=1` spawns only `27–84` CTAs). |
| `VLLM_OPT_BF16TC_W2_FUSED_SUM=bf16/fp32` (`v0.7.0` Track 4A) | **Kept `0`** | 9 zero-spill kernels (`22/22` in `libmxfp4_bf16tc.so`, `12/12` accuracy PASS), but full-layer (`w13 + w2 + moe_sum`) SM80 cross-CTA L2 atomics (`bf16` CAS `0.855–0.889×`, `fp32` RED `0.923–0.951×`) lose to `STG.128` + `1.6 TB/s` `ops.moe_sum`. |
