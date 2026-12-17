# Optimization Ledger, VRAM Budget, Physical Rooflines & Pitfalls (`v0.1.0 – v0.4.0`)

English · [简体中文](OPTIMIZATION.zh-CN.md)

This document records the exact engineering details, memory accounting, zero-spill SM80 kernel design, physical 270 W roofline limits, and **negative experiments** from tuning `DeepSeek-V4.1-Flash` (`canoziia/vllm-sm80`) on 4× CMP 170HX 80GB in Dual-NV12 TP=4 topology.

---

## 1. Exact VRAM Ledger (`79.30 GiB` Usable per GPU, `v0.3.0`)

On 80 GB CMP 170HX cards (`81,920 MiB` nominal), ECC/driver overhead leaves **`79.30 GiB` (`81,201 MiB`)** usable for CUDA processes. In `v0.2.0`, `MAX_NUM_BATCHED_TOKENS=4096` OOM'd. `v0.3.0` reclaimed **`~504 MiB/GPU`** via three structural changes, unlocking `4096`-token prefill chunks while preserving `>= 1.06M` GPU KV and `> 1.16 GiB/GPU` post-stress headroom:

| Component | Per-GPU VRAM | `v0.3.0` Change / Notes |
|---|---:|---|
| Model weights (`DeepSeek-V4.1-Flash-1017` TP4) | `72.35 GiB` | `VLLM_DSV41_OFFLOAD_VISION_EMBED=1` (`0.904 GiB` ViT offloaded) + **Shared `INT8-g128` Marlin `lm_head`** (`-155.3 MiB` vs BF16, **`-313.2 MiB`** vs BF16 + FP8 draft head) |
| GPU L0 KV pool (`VLLM_KV_CACHE_MEMORY=1220000000`) | `1.14 GiB` | **`1,061,528–1,324,302`** active tokens (`1.01×–1.26×` 1M context, 0 shrinkage) |
| CUDA Graphs (`FULL_AND_PIECEWISE` decode + prefill) | `~1.62 GiB` | Dense decode `1,2,3,4,6,8,12,16,24,32:2-5` + mixed-width `16..192` + 5 piecewise prefill graphs (`16,32,64,128,192`) |
| `HierNv12 v8.1 / v9` workspace (`<= 40 MiB`) | `0.14 GiB` | `147.6 MiB/GPU` (**`-108.8 MiB/GPU`** vs unsplit 40 MiB sizing; host SHM `114.4 MiB`, `-79.1 MiB`) |
| Track D-v2 `_FN_BF16_CACHE` (`80 × 0.9375 MiB`) | `+0.07 GiB` | `+75.0 MiB/GPU` (partially offset by keeping `VLLM_OPT_DENSE_HDLAB_SEL=0` saving `34 MiB/GPU`) |
| Zero-VRAM HDLAB `_ext` cuBLAS/cuBLASLt handles | **`0.00 GiB`** | Reuses PyTorch's `current_blas_handle()` + `0.94 MiB` shared scratch (**`-82 MiB/GPU`** vs standalone handles, `0` prefill OOM stalls) |
| Track E Path 1 & Path 2 (`prob_sample` + chunked AG) | **`0.00 GiB`** | `0 B` static VRAM; Path 2 `del gathered` caps transient chunks at `16 MiB` |
| LMCache L1 SHM GPU page tables (`64 GiB` L1) | `0.26 GiB` | Empirically `~4.2 MiB/GPU` per GiB of L1 RAM via `cudaHostRegister` |
| **Post-Warmup / Post-Stress Free VRAM (`v0.3.0`)** | **`1,375–1,427` → `1,167–1,219 MiB`** | **0 OOMs / 0 Xids / `48/48` NVLink 0 delta** |
| **`v0.4.0` Delta (`1214` + `HostKV=1` + `KV=1.60 GB` + Engram In-Place)** | **`1,141–1,189` → `319–365 MiB`** | **`3,459,085–7,643,462` active KV** (`3.30×–7.29×` @ 1M); Engram in-place reclaims `160 MiB/GPU` peak; `LMCACHE_L2_MAX_GB=120` LRU cap; **0 OOMs / 0 Xids / 0 preemptions** |

---

## 2. `v0.3.0` Engineering Stack (Tracks A–E + `opt123` + HDLAB Zero-VRAM)

### 2.1 Piecewise Prefill Graphs & Shared `INT8-g128` `lm_head` (`opt123`)
1. **`FULL_AND_PIECEWISE` Prefill Graphs**: Switching from `FULL_DECODE_ONLY` to `prefill_cudagraph_capture_token_sizes=[16,32,64,128,192]` eliminated 43 layers of eager Python dispatch on Broadwell-EP, cutting short TTFT from **`170–188 ms → 52–83 ms` (`-51% to -72%`, `3.3×`)** and 16K warm prefill from `159 ms → 62 ms` (`2.6×`).
2. **Shared `INT8-g128` Marlin `lm_head`** (`overlays/dspark_fp8_head.py`, `dspark.py`, `model.py`): Quantizes `lm_head.weight` once into a single `uint8b128` Marlin W8A16 head (`160.3 MiB/rank`) shared by both target `lm_head` and DSpark fast draft paths (`cos = 0.999974`, `top1 = 99.61%`, **`KL = 0.0030`** — `7×` lower KL than FP8 draft head `0.0215`), freeing `313.2 MiB/GPU` and enabling `MAX_NUM_BATCHED_TOKENS=4096`.

### 2.2 Zero-VRAM HDLAB Prefill Port (`kernels/hdlab_sm80/`)
Ported the minimal Apache-2.0 SM80 subset (`sm80_common.cuh`, `argmax_sm80.cu`, `mhc_sm80.cu`, `mxfp8_sm80.cu`, `mxfp4_moe_sm80.cu`) from [`pora1245/hdlab-vllm-sm80`](https://github.com/pora1245/hdlab-vllm-sm80) (`dd09518`) and added `_ext` C ABI entry points (`sm80_bf16_gemm_lt_nt_ext`, `hdlab_mhc_mix_gemm_cublas_ext`) that borrow PyTorch's active cuBLAS/cuBLASLt handle instead of allocating separate handles (`-82 MiB/GPU`, eliminating `170` `expandable_segments` OOM allocator stalls during 54K–430K prefill). All modules are compiled **without `--use_fast_math`** at `0 bytes stack / 0 bytes spill`.

### 2.3 Track A — Prefill Alignment & `HierNv12-RS/AG-INT8`
- Tightened `overlays/marlin_utils_fp8.py` `cublasLt` dispatch to `m >= 768 and ((m & 255) == 0 or m in (1344, 2752))` so irregular tail chunks fall back to `torch.mm` with zero heuristic auto-tune jitter.
- Added 6 zero-spill `HierNv12-RS/AG-INT8` kernels (`overlays/host_shm_all_reduce.py`), fixing cross-block NVLink superblock-partition races for non-32-multiple sizes (`M=4, 12, 100, 1000` RS; `S=1, 3, 25, 250` AG), clamping FP16 scale `amax <= 65504 * 127` to prevent `0 * Inf = NaN`, and removing Stage-1 double sequence advances.

### 2.4 Track B-v2 — Original Zero-Spill SM80 BF16-TC Grouped MoE (`kernels/mxfp4_bf16tc_sm80.cu`)
- **Design**: Single FP32 accumulator (`acc[M_TILES][4][4]`, 64 regs vs dual-stripe 128 regs → 3 CTAs/SM at `BM=64`, 4 CTAs/SM at `BM=32/16`, `0 B spill` across all 12 kernels), single-multiply prescaled UE8M0 (`(e+126)<<7` exact for `e <= 128`, verified `prescaled=(1,1)` on live weights), zero reference-tail launch, adaptive `BM=32 (4-stage, M<=1536)` / `BM=64 (3-stage, M>1536)`, `MIN_M=256`.
- **Result**: `mid_cos = 0.9999945`, `out_cos = 0.9999866`; beats `hdlab BM=64` by **`1.14×–1.51×`** across `M=48..4096` (`M=1344`: `1.866` vs `2.344 ms` hdlab64 / `~2.95 ms` Marlin; `M=2752`: `2.794` vs `3.257 ms`; `M=4096`: `3.528` vs `4.110 ms`), driving **`+8.69%–+8.90%`** on concurrent prefill (`4K×16`, `1K×64`).

### 2.5 Track C — `HierNv12 v8.1` + `v9` Fused Decode Collectives
- **`v8.1` Race & VRAM Hardening**: Isolated `flat` / `flat_v7` / `flat_v8` data banks, unified `_hier_seq_h12` across all 5 H1+H2 paths via `advance_seq_all()`, and sized IPC/DMA buffers to `max(split, 100-split)% + 64 KiB` (`-108.8 MiB/GPU`).
- **`v9` Fused Post-Collapse (`VLLM_HIER_V9_MHC_FUSE=1`)**: 4 zero-spill kernels (`hier_v9_flat_post_collapse<false/true>` `M<=6`, `hier_v9_h1_int8_post_collapse<false/true>` `M=7..192`) fusing `moe_sum` + `shared_add` + `mhc_post_collapse` + RMSNorm into the collective CTA (`-1.39 ms/step` at `M=192` in CUDA Graph, `bd == 0`, `|v|=1e8` finite/zero-NaN).

### 2.6 Track D-v2 — Single-Term BF16 `mHC` Mixing (`overlays/ampere_mhc.py`)
- Replaces dual hi+lo FP32 MMA with single-term BF16 `CoefficientsMmaBf16` (`m16n8k16`), halving `fn` HBM weight reads (`157 → 78.6 MB/step`), MMA instructions (`2× → 1×`), and register footprint (`120 → 60` weight / `24 → 12` acc regs).
- Hardened `_FN_BF16_CACHE` keyed by `(device, data_ptr, shape, stride, dtype, _version)` with `weakref.finalize` eviction and post-conversion stream sync (`cos = 0.9999996–0.9999999`, `+0.138 ms @ M=6` to `+0.405 ms @ M=192` on an 80-tensor HBM pool, `0` capture misses).

### 2.7 Track E (Wave-2) — `T > 0` TP-Local Probabilistic Sampling & Chunked `HierNv12` AG
- **Path 1 (`VLLM_OPT_TP_LOCAL_PROB_SAMPLE=1`, `overlays/model_runner.py`)**: Wires 6 zero-spill IEEE-754 `argmax_sm80.cu` kernels (`sm80_tp_local_gumbel_argmax_pack`, `sm80_tp_ag_reduce_argmax`, `sm80_tp_prob_verify_pack/decide`, `sm80_tp_prob_resample_pack/insert`) to replace the `[192, 32320]` BF16 logits AllGather (`49.64 MB`) with two `16 B/row` flat packets (`3,584 B/rank` = `14.34 KB` TP4, **`-49.63 MB`** saved). Uses `Philox-4x32-10` (bit-exact deterministic per explicit seed, exact `softmax(logits/T)` distribution verified to `L1_TV < 0.025`, `cos >= 0.99955` across 4 ranks).
- **Hardened Pre-GEMM Guards**: All checks are rank-uniform and fail closed before the GEMM/collective on LoRA (`hasattr(lp/lm_head, "base_layer")`, `lora_config`), `yoco_prefill_only` (both `lm_model` and `lm_model.model`), outer-model `self.model.compute_logits_local`, finite positive `lp.scale`, non-`Sampler`/`RejectionSampler` subclasses (`GPUWatermarkSampler`), `watermark_config`, added vocab, short TP tail shards, `num_new_sampled_tokens_per_step != 1`, fail-closed `cu_num_logits_np` & `decode_query_len <= width`, `temp` (`T == 0` or `T >= 1e-5`), `top_p != 1.0`, `top_k != V`, `min_p > 0`, `may_mask_logits` (penalties/bias/bad_words/thinking_budget/custom processors), logprobs, grammar, and foreign-device `temp`/`seeds`.
- **Path 2 (`VLLM_HIER_AG_CHUNKED=1`, `overlays/cuda_communicator.py`)**: Bit-exact row-chunked `HierNv12` AllGather for 2D `dim == 1` (`-1`) 16B-aligned CUDA tensors (`hier_ag_max < nbytes <= 64 MiB`), halving transient peak VRAM via `del gathered` (`16 MiB`), speeding up `top_p < 1` / fallback logits AG by **`1.44×`** (`3,633.0 → 2,525.9 µs`).

### 2.8 `v0.4.0` Upgrades — `DeepSeek-V4.1-Flash-1214`, Dual-NV12 HostKV, Certified `top_p/top_k` Async, `INT6` v9 & Dynamic YOCO Skip-Tail
1. **Dual-NV12 Host-RAM Sparse KV Offload (`kernels/hostkv_sm80_kernels.cu`, `overlays/host_kv_offload.py`)**:
   - Replaces stock single-copy HostKV with **per-island NUMA-local 2× mirrors** (`5.28 GiB/island`, `mbind=True` on NUMA 0 & NUMA 1) plus **8 zero-spill SM80 kernels** (`sm80_hisparse_gather_nv12_split`, `sm80_prefill_gather_nv12_split`, `sm80_prefill_dedup_remap`, `sm80_prefill_dedup_nv12_split`).
   - Within each NV12 island (`0↔1`, `2↔3`), partner GPUs split PCIe reads 50/50 and exchange halves over 25 GB/s/lane NV12 P2P using graph-safe monotonic generation barriers.
   - **Audit Hardening**: `sm80_prefill_dedup_nv12_split` builds island-local `atomicCAS` unique tables (Island 0 and Island 1 may order unique rows differently). When `sm80_prefill_gather_nv12_split` fails/skips after NV12 dedup, fallback routes strictly to rank-local `hisparse_gather_compact` — never cross-island 4-rank `all_gather`. Verified `55/55` CPU overlay tests + `12/12` ABI tests.
2. **Certified Exact TP-Local `top_p` / `top_k` Async Sampling (`kernels/tp_local_topp_sm80.cu`, `overlays/model_runner.py`)**:
   - **5 zero-spill IEEE-754 kernels** (no `--use_fast_math`, 1-ULP `nextafterf` certificate safety margin): each rank compresses its `[M, 32320]` shard to a `528 B/row` local top-64 + LSE + `cut_val` certificate, then merges across TP4 and proves the global nucleus cutoff lies strictly above `cut_val` before sampling / DSpark verify + residual resample (`VLLM_OPT_TP_LOCAL_TOP_P=1`, `VLLM_OPT_TP_LOCAL_TOP_P_ASYNC=1`).
   - Eliminates the `T=1.0, top_p=0.95` sampling overhead (`C=32` counting `4,211.9 tok/s / 43.89 ms` vs `T=0.0` `4,167.4 / 44.42 ms`; prose `1,802.4 / 40.78 ms` vs `1,899.3 / 40.82 ms`).
3. **`HierNv12 v9` Packed `INT6` Decode AllReduce (`VLLM_HIER_V9_AR_DTYPE=int6`)**:
   - Adds 6-bit packed `INT6` (`hier_v9_h1_int6_post_collapse<false/true>`, `96` regs, `0 B spill`, `84 B` smem) reducing cross-socket decode AR payload by `25%` vs INT8 without 4-bit E2M1 MoE activation quantization risk (`fp4_moe` saved `<0.5 ms` at `C=32` while `w2_fp4` dropped `32×155K` passkey to `31/32`).
4. **Dynamic YOCO Skip-Tail (`overlays/model_state.py`) & In-Place Engram (`overlays/engram.py`)**:
   - Skips redundant early-chunk decoder SWA replay layers (`min_remaining=448`, `window=128`, priority & multimodal guarded). Hardened so `prepare_attn()` never clears `_skipped_swa_end_np` ahead of `PIECEWISE + graph_uses_replay_batch` and `_prepare_replay_batch()` records exact `unpop_end = seq_lens` (`all_skip`) or `seq_lens - kept_lens` (partial trim with `kept_lens < window`), verified `6/6` in `verification/test_yoco_skip_tail.py`.
   - In-place Engram `_post_wkv` (`M >= 256`, outside capture) reclaims `160.0 MiB/GPU` peak prefill VRAM.

---

## 3. Physical Dual-Roofline Ceilings (`4× CMP 170HX @ 270 W`)

DeepSeek-V4.1-Flash has **40 total layers** (`21` YOCO encoder layers `0..20` producing KV + `19` cross-layer-KV decoder layers `21..39`, `sliding_window=128`): long chunked prefill runs `21L`, full-depth decode runs `40L`.

1. **Prefill (`~13.0–13.5K tok/s` ceiling at `270 W`)**: At `4096`-token chunks, all 4 GPUs saturate `270.00 W` TDP (`95–99%` SM utilization) across 21-layer BF16-TC MoE, Dense MXFP8 + `cublasLt`, Attention/DSpark, and `42×` cross-socket `H2_INT8` AllReduce (~`1.69 ms/call`).
2. **Decode `C=32` (`~4,050–4,200 tok/s` ceiling)**: Dominated by 384-expert MXFP4 MoE HBM2e bandwidth (`31–38 ms/step`) + `80×` cross-island PCIe Gen3 INT8 AllReduce (`~10 ms/step` floor) + `mHC`/Dense/Attn (`~5.5 ms`). With Track E eliminating the `+3.0–5.5 ms` `T=1.0` logits AG tax, remaining software headroom on this hardware/power envelope is `<1–2%`.
3. **Decode `C=1` (`8.7–9.5 ms/step`)**: Within ~2.5 ms of the `~6.3 ms` pure HBM weight-read floor (`~6.3 ms` weights + `~1.9 ms` 80× AR + `~0.8 ms` mHC/Attn/DSpark).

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

---

## 5. Negative Experiments (What Did NOT Work)

| Experiment | Outcome | Why |
|---|---|---|
| `Track B v1` (`mma.m16n8k32` E2M1×INT8 MoE) | **Rejected** | GA100 `I2F.F32.S32` rescale on XU pipe (`32–48 cyc/warp`) lost to BF16 `m16n8k16` direct FP32 accumulation (`32 cyc/warp`). Replaced by winning **Track B-v2** BF16-TC MoE. |
| Wave-2 Decode `BM=16/32` BF16-TC MoE | **Rejected** | `canoziia` `dsv4_mxfp4_decode` (`bs=8`) wins `M=48..192` by `+0.64–5.98 ms/40L` across zipf/uniform; `MIN_M=256` stays optimal. |
| Wave-2 Fused `router_align_sm80` (`bs=8`) | **Rejected** | `canoziia` `_fgta` wins `M=6/12` (`12.84/9.83` vs `16.68/16.70 µs`) and unfused wins `M=192` (`27.54` vs `33.12 µs`). |
| Wave-2 Grouped `wo_a` (`woa_sm80` & `2× cublasLt`) | **Rejected** | `r2.woa_marlin_ksplit` wins all decode `M=6..192` (`6.17–30.70` vs `8.71–45.51 µs`); on prefill, `torch.einsum` (`150.5–324.5 µs`) beats both `lt_total` (`209.3–567.7 µs`) and `lt_pretransposed` (`162.7–400.2 µs`). |
| `VLLM_OPT_DENSE_HDLAB_SEL=1` | **Kept `0`** | `OPT_PROFILE=auto` already enables lock-free `ksplit_nobar`, matching `hdlab` at `M <= 64` with `0 B` workspace (saves `34 MiB/GPU`). |
| Stock upstream `VLLM_DSV41_HOST_KV_OFFLOAD=1` (single-copy) | **Solved in `v0.4.0`** | Stock single-copy host pool forced cross-QPI reads (`-22% to -24%` prefill regression). Replaced in `v0.4.0` by NUMA 2× island mirrors + NV12 1/2-split gather + $O(N)$ GPU dedup (`+12% to +19%` prefill win, `3.46M–7.64M` active KV). |
| `VLLM_HIER_V9_AR_DTYPE=fp4_moe` (4-bit MoE AR) | **Replaced by `int6`** | Saved `<0.5 ms/step` at `C=32` vs `int6`, while 4-bit E2M1 activation quantization risked long-context passkey regressions (`31/32` on `32×155K`). `int6` matches/beats `fp4_moe` with `8/8` gates PASS. |
| `LMCACHE_L1_SIZE_GB=128` | **Rejected** | `cudaHostRegister` MMU page tables cost `~536 MiB/GPU`, triggering OOM alongside dense graphs. `64 GiB` is 100% OOM-free. |
| Per-card undervolt/OC (`+225/1590`, `+150/1560`) | **Rejected** | Hit `Xid 172/48` (GPC SRAM ECC) on one unlocked 128-SM card under real vLLM transients. Stock V/F + `270 W` is 100% Xid-free. |
| `ld.global.cg` on cross-QPI zero-copy host reads | **Rejected** | Bypassing L1 fragmented 128B PCIe bursts into 32B sectors (`+5–6 µs` slower at `M=144..192`). |
