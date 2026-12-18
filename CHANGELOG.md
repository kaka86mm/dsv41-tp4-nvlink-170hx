# Changelog

All notable changes to this project are documented in this file.

## [v0.5.0] — 2026-12-18

### Added
- **HierNv12 `H2_INT6` 6-Bit Packed Prefill AllReduce (`VLLM_HIER_AR_H2_INT6=1`, [`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py), [`verification/patch_h2_int6.py`](verification/patch_h2_int6.py))**:
  - Adds two zero-spill SM80 prefill AllReduce kernels (`hier_nv12_rs_int6` 37 regs, `hier_nv12_add_ag_int6` 40 regs, `0 B stack / 0 B spill`), compressing each 32-unit (256 BF16) superblock from `272 B` (INT8) to **`208 B`** (`192 B` 4-lane shuffle-packed 6-bit offset-binary + `16 B` FP16 scales, exact 16B aligned, **`-23.5%` cross-socket PCIe/QPI DMA bytes**, `0 B` extra VRAM/SHM).
  - Enforces rank-symmetric `max_len_u` capacity gating, `65504 * 31` outlier clamping (`|v|=1e8` finite), and symmetric local dequantized half-sum for **exact 4-rank `bd == 0` bit-parity**.
  - Verified on 4× CMP 170HX (`verification/verify_h2_int6.py --gpu-test`): **`bd == 0`**, `cos = 0.999758`, 20-round interleaving race-free, and **`1.161×–1.174×` faster than `H2_INT8`** (`M=4096`: `1,637.7 → 1,395.5 µs`; `1.92×` faster than `H2_BF16`).
- **HostKV Zero-Miss Decode Early-Exit + Zero-Sync Device-Driven Prefill Gather ([`kernels/hostkv_sm80_kernels.cu`](kernels/hostkv_sm80_kernels.cu), [`overlays/host_kv_offload.py`](overlays/host_kv_offload.py))**:
  - **Rank-symmetric 1-warp zero-miss early-exit** in `hisparse_gather_nv12_split_kernel` (`48` regs, `0 B spill`): skips all 8 cross-GPU NV12 system barriers per decode step whenever `swap_c[0..T-1]` is all `<= 0` (100% of short-context steps and warm Hot-Buffer hit steps) without incrementing `seq`, staying 100% CUDA-Graph replay safe.
  - **Device-driven zero-sync prefill gather** (`sm80_prefill_gather_nv12_split_dev`, 9th HostKV kernel, `24` regs, `0 B spill`, gated by `VLLM_DSV41_HOST_KV_ZERO_SYNC_PREFILL=1`): reads dedup counters directly on GPU, achieving **0 CPU-GPU syncs** for all chunks `N <= _dedup_cap` (`T <= 341`, 100% of warm-reuse tail chunks) and eliminating the dedup→gather GPU bubble on `T = 4096` chunks while remaining 100% fail-closed on overflow.
  - Verified `13/13` CPU + `29/29` 4-GPU checks PASS (incl. 50× alternating active/zero-miss CUDA Graph replay and `HOSTKV_HOST_LD_CG=1 vs 0` A/B confirming `LD_CG=1` wins on decode throughput & register count).
- **Hybrid-Occupancy `BM=64` SM80 BF16-TC MoE ([`kernels/mxfp4_bf16tc_sm80.cu`](kernels/mxfp4_bf16tc_sm80.cu), [`verification/bench_bf16tc_occ.py`](verification/bench_bf16tc_occ.py))**:
  - Eliminates redundant `s_A_dst[4]`, `a_bytes[4]`, and `s_off1` register arrays across all 12 kernels; for `BM=64 w2` (`FUSE_SWIGLU=false`, short 8-tile K-loop), replaces `a_ptrs[4]` with base-pointer `A_k` + SMEM `s_a_row` reload to hit **`127–128` regs (`4 CTAs/SM`, `150.5 KiB <= 164 KiB` SMEM, `0 B spill`)**, while keeping in-register `a_ptrs` + `3 CTAs/SM` (`136` regs, `48 KiB` L1) for the 80-tile `w13` K-loop.
  - Verified 42/42 GPU accuracy checks (`cos >= 0.999986`, bitwise `max_diff = 0.0`) and **`+3.1%` speedup at production `M=2048` split-MoE chunk** (`+5.8%` at `M=512`).
- **A/B-Verified Dense Dispatch & Sparse MLA Findings (`VLLM_OPT_DENSE_HDLAB_SEL=0`, `VLLM_DSV41_SPARSE_MLA_HEAD32=0`)**:
  - Single-GPU microbenchmark on real TP=4 shapes proved upstream `ksplit_nobar` (`VLLM_OPT_DENSE_HDLAB_SEL=0`) beats HDLAB dense GEMM by **`+8.0%–10.7%`** on `o_proj (2048×5120)` and `shared_down (576×5120)` at `M=48..192` (~0.75 ms/step saved) while freeing **`34 MiB/GPU`** workspace VRAM.
  - Controlled 1-variable live A/B proved `VLLM_DSV41_SPARSE_MLA_HEAD32=0` outperforms `HEAD32=1` across cold prefill (`+1.2%–8.0%`), short `C=32` decode (`-1.47 ms/step`), and 120K `C=32` decode.

### Benchmarks (`v0.5.0` vs `v0.4.0`, `DeepSeek-V4.1-Flash-1214`, `270W`, `HostKV=1`, `running=0->0`)
- **Cold Prefill (`cached_tokens=0`, exact token-matched vs `v0.4.0`)**:
  - `32K` (`44.5K`): `14,525.1 →` **`14,925.9 tok/s`** (`2.981 s`, **`+2.8%`**)
  - `64K` (`86.4K`): `14,096.0 →` **`14,260.6 tok/s`** (`6.059 s`, **`+1.2%`**)
  - `128K` (`172.7K`): `13,167.4 →` **`13,396.3 tok/s`** (`12.893 s`, **`+1.7%`**)
  - `256K` (`332.9K`): `11,502.4 →` **`11,858.2 tok/s`** (`28.073 s`, **`+3.1%`**)
  - `32 × 118K` concurrent priming (`3.76M` unique tokens, `wave=4`): `13,575.0 →` **`14,069.2 tok/s`** (`267.6 s`, **`+3.6%`**, `0` preemptions)
- **Short-Context Decode (`max_tokens=500`)**:
  - `C=1` **breaks sub-10 ms across all `counting` & `prose` modes with `HostKV=1`**: `counting` **`607.4 tok/s (9.68 ms)`** @ `T=0.0` (`-0.32 ms`) & **`591.2 tok/s (9.94 ms)`** @ `T=1.0, p=0.95` (`-0.33 ms`, **`+3.3%`**); `code` **`458.0 tok/s (10.11 ms)`** (`+4.3%`); `prose` **`263.9 tok/s (9.76 ms)`** @ `T=1.0, p=0.95` (`-0.41 ms`, **`+5.2%`**).
  - `C=8`: `code` **`1,645.3 tok/s (21.77 ms)`** @ `T=0.0` (`+4.9%`, `-1.08 ms`) & **`1,378.2 tok/s (23.74 ms)`** @ `T=1.0, p=0.95` (`+3.6%`); `prose` **`1,003.6 tok/s (20.18 ms)`** @ `T=0.0` (`+5.1%`, `-1.74 ms`).
  - `C=32`: `counting` **`4,197.6 tok/s (44.23 ms)`** @ `T=0.0` (`+0.7%`); `code` **`2,946.1 tok/s (48.11 ms)`** (`-1.05 ms`); `prose` **`1,935.2 tok/s (39.03 ms)`** (`+1.9%`, `-1.79 ms`) & **`1,805.3 tok/s`** @ `T=1.0, p=0.95`.
- **120K Pure Concurrent Decode (`3.76M` unique HostKV, `99.2–99.4%` hit, `0` preemptions)**:
  - `C=1` (`T=1.0, p=0.95`): `counting` **`512.8`** (`11.46 ms`, `-0.23 ms`), `code` **`316.2`** (`11.21 ms`, **`+5.3%`**), `prose` **`225.0`** (`11.00 ms`, `-0.46 ms` step).
  - `C=8` (`T=1.0, p=0.95`): `counting` **`2,095.9`** (`22.13 ms`), `code` **`1,050.4`** (**`+7.5%`**), `prose` **`804.4`** (`23.38 ms`, `-0.50 ms` step).
  - `C=32`: `counting` **`3,483.3`** (`T=0.0`, `53.11 ms`) / **`3,470.9`** (`T=1.0, p=0.95`, `53.49 ms`); `code` **`2,080.7`** (`T=0.0`, **`+2.8%`**) / **`1,982.2`** (`T=1.0, p=0.95`, **`+3.3%`**, `49.73 ms`, `-0.91 ms`); `prose` **`1,590.9`** (`T=1.0, p=0.95`, med `42.12 ms`).
- **Quality & Hardware Health**: `8/8` live gates PASS (incl. 147K cold needle **`14,159 tok/s`**, 147K warm reuse **`0.68 s / 99.6%`**, native vision, 3-tool parallel calling, structured JSON, seeded determinism), **46/46** deployed zero-spill SM80 kernels, `1,131–1,181 MiB/GPU` post-boot free VRAM, `48/48` NVLink active, `0` OOM, `0` Xids, `0` preemptions.

## [v0.4.0] — 2026-12-18

### Added
- **Official `DeepSeek-V4.1-Flash-1214` Support + Dual-NV12 Host-RAM Sparse KV Offload (`3.46M–7.64M` Active KV, `0` Preemptions)**:
  - **Zero-Spill HostKV SM80 Kernels ([`kernels/hostkv_sm80_kernels.cu`](kernels/hostkv_sm80_kernels.cu), 8 kernels, `0 B stack / 0 B spill`)**: CUDA IPC handle management, full CUDA-Graph safe `sm80_hisparse_gather_nv12_split` (1/2-split intra-island decode gather), `sm80_prefill_gather_nv12_split` (1/2-split prefill gather), `sm80_prefill_dedup_remap` ($O(N)$ zero-sort dedup), and `sm80_prefill_dedup_nv12_split` (`kMaxGrid=96`).
  - **NUMA-Local 2× Island Mirrors + Hardened Overlay ([`overlays/host_kv_offload.py`](overlays/host_kv_offload.py), [`verification/patch_host_kv_offload.py`](verification/patch_host_kv_offload.py))**: allocates two `5.28 GiB` NUMA-local HostKV mirrors (`mbind=True` on NUMA 0 & NUMA 1), eliminates cross-QPI PCIe reads during both decode and prefill, adds `VLLM_DSV41_HOST_KV_NV12_STAGING_MB=48` (clamped `[16, 64]`), enforces `numa_mirror_active` + 16B alignment preconditions, and hardens `sm80_prefill_dedup_nv12_split` fallback to rank-local `hisparse_gather_compact` so independent island `atomicCAS` permutations can never be mixed across islands.
  - Expands active KV capacity from `1.06M–1.32M` to **`3,459,085–7,643,462` tokens (`3.30×–7.29×` @ 1M)**, enabling true **32-way × 120K (`3.81M` unique prefixes)** zero-queue, zero-preemption concurrent serving.
- **Certified Exact TP-Local `top_p` / `top_k` Async Sampling ([`kernels/tp_local_topp_sm80.cu`](kernels/tp_local_topp_sm80.cu), 5 kernels, `0 B stack / 0 B spill`)**:
  - `sm80_tp_local_topk64_lse` reduces each rank's vocab shard to an exact local top-64 + log-sum-exp + fail-closed `cut_val` certificate (`528 B/row`, 1-ULP `nextafterf` safety margin, no `--use_fast_math`), followed by `sm80_tp_topk_topp_sample[_async]` and `sm80_tp_topk_topp_verify_spec[_async]` (`VLLM_OPT_TP_LOCAL_TOP_P=1`, `VLLM_OPT_TP_LOCAL_TOP_P_ASYNC=1`).
  - Eliminates the `T=1.0, top_p=0.95` logits AllGather tax at `C=32` (`43.89 ms` vs `T=0.0` `44.42 ms` on counting; `40.78 ms` vs `40.82 ms` on prose) with zero host-sync stall in steady state.
- **`HierNv12 v9` Packed `INT6` Fused Decode Collectives (`VLLM_HIER_V9_AR_DTYPE=int6`, [`overlays/host_shm_all_reduce.py`](overlays/host_shm_all_reduce.py))**:
  - Adds 6-bit packed `INT6` (`hier_v9_h1_int6_post_collapse<false/true>`, `0 B spill`, `96` regs, `84 B` smem) alongside `int8`/`fp4` variants, cutting cross-socket decode AR payload by `25%` vs INT8 while preserving full accuracy (8/8 live quality gates PASS) and outperforming `fp4_moe` on 27-point `C=32` counting/prose.
- **Dynamic YOCO Skip-Tail (`overlays/model_state.py`), In-Place Engram (`overlays/engram.py`), & DSpark Mixed-Trim (`overlays/dflash_speculator.py`, `overlays/ampere_indexer.py`)**:
  - `VLLM_DSV41_YOCO_DYNAMIC_SKIP=1`: dynamically skips redundant early-chunk decoder SWA replay layers (`min_remaining=448`, `window=128`, priority & multimodal guarded), hardened against partial-trim (`kept_lens < window`) and `PIECEWISE + graph_uses_replay_batch` premature state clearing (verified 6/6 in [`verification/test_yoco_skip_tail.py`](verification/test_yoco_skip_tail.py)).
  - `VLLM_DSV41_ENGRAM_INPLACE=1`: performs `_post_wkv` in-place for `M >= 256` outside CUDA graph capture, reclaiming **`160.0 MiB/GPU`** peak prefill VRAM.
  - `VLLM_DSV41_DSPARK_MIXED_TRIM=1`, `VLLM_DSV41_INDEXER_MIXED_DECODE_SHARD=1`, `VLLM_OPT_BF16TC_MIN_M=193`, `VLLM_LONG_PREFILL_THRESHOLD=4096`, `VLLM_KV_CACHE_MEMORY=1600000000`, and parameterized `LMCACHE_L2_MAX_GB=120` LRU cap + `overlays/lmcache_mq.py`.
- **4-Library Zero-Spill Source Build & Expanded Verification Suite**:
  - [`kernels/build.sh`](kernels/build.sh) now builds all 4 SM80 libraries (`libmxfp4_bf16tc.so`, `libsm80_kernels.so`, `libhostkv_sm80.so`, `libtp_local_topp_sm80.so`) and enforces strict `0 B stack / 0 B spill` across all **43/43** deployed kernels.
  - Added [`verification/verify_host_kv_overlay.py`](verification/verify_host_kv_overlay.py) (`55/55` CPU), [`verification/verify_hostkv_sm80.py`](verification/verify_hostkv_sm80.py) (`12/12` CPU), [`verification/verify_track_e_topp.py`](verification/verify_track_e_topp.py) (`32/32` CPU), [`verification/test_yoco_skip_tail.py`](verification/test_yoco_skip_tail.py) (`6/6`), [`verification/verify_hier_v9_quant.py`](verification/verify_hier_v9_quant.py), [`benchmarks/verify_1214_gates.py`](benchmarks/verify_1214_gates.py) (`8/8` live gates), [`benchmarks/bench_longctx_decode.py`](benchmarks/bench_longctx_decode.py), and [`benchmarks/stress_32way_longctx.py`](benchmarks/stress_32way_longctx.py).

### Benchmarks (`v0.4.0`, `DeepSeek-V4.1-Flash-1214`, `270W`, `HostKV=1`, `ar_dtype=int6`, `running=0->0`)
- **Cold Prefill (`cached_tokens=0`)**:
  - `32K` (`44.5K`): **`14,525.1 tok/s`** (`3.063 s`, `+19.4%` vs stock HostKV)
  - `64K` (`86.4K`): **`14,096.0 tok/s`** (`6.132 s`, `+17.7%` vs stock HostKV)
  - `128K` (`172.8K`): **`13,167.4 tok/s`** (`13.123 s`, `+16.2%` vs stock HostKV)
  - `256K` (`333.1K`): **`11,502.4 tok/s`** (`28.957 s`, `+12.0%` vs stock HostKV)
  - `32 × 119K` concurrent priming (`3.81M` unique tokens, `wave=4`): **`13,575.0 tok/s`** (`280.5 s`, `0` preemptions)
- **Short-Context Decode (`T=1.0, top_p=0.95` production sampling)**:
  - `C=1`: counting **`572.4`** (`10.27 ms`) | code **`408.8`** (`10.54 ms`) | prose **`250.8`** (`10.17 ms`)
  - `C=8`: counting **`2,529.5`** (`18.42 ms`) | code **`1,330.4`** (`24.08 ms`) | prose **`921.1`** (`21.62 ms`)
  - `C=32`: counting **`4,211.9 tok/s`** (`43.89 ms`, **`+10.4%` vs `v0.3.0` `top_p=0.95`**, beats `T=0.0` `4,167.4 / 44.42 ms`) | code **`2,417.2`** (`55.09 ms`) | prose **`1,802.4`** (`40.78 ms`, **`+6.7%` vs `v0.3.0` `top_p=0.95`**)
- **120K Pure Concurrent Decode (`32 × 119K = 3.81M` active unique prefixes, `99.8%` cache hit, `0` preemptions, `T=1.0, top_p=0.95`)**:
  - `C=1`: counting **`503.2`** (`11.69 ms`) | code **`300.2`** (`11.48 ms`) | prose **`233.1`** (`11.46 ms`)
  - `C=8`: counting **`2,077.8`** (`22.37 ms`) | code **`976.8`** (`23.90 ms`) | prose **`819.7`** (`23.88 ms`)
  - `C=32`: counting **`3,454.2 tok/s`** (`107.9/req`, `53.78 ms`) | code **`1,919.7 tok/s`** (`60.0/req`, `50.64 ms`, med `42.35 ms`) | prose **`1,591.2 tok/s`** (`49.7/req`, `43.27 ms`, med `41.90 ms`)
- **Quality & Hardware Health**: `8/8` live gates PASS (incl. 147K cold needle `13,576 tok/s`, 147K warm reuse `0.72 s / 99.6%`, native vision, 3-tool parallel calling, structured JSON, seeded determinism), post-boot free VRAM `1,141–1,189 MiB/GPU`, post-stress free VRAM `319–365 MiB/GPU`, `0` OOM, `0` Xids, `0` preemptions, `48/48` NVLink active lanes (1 transient GPU 0↔1 Link 10 hardware recovery during 3.81M stress, 0 runtime errors).

## [v0.3.0] — 2026-12-13

### Added
- **Original Zero-Spill SM80 BF16-TC Grouped MoE (`kernels/mxfp4_bf16tc_sm80.cu`, Track B-v2)**:
  - Single FP32 accumulator (`acc[M_TILES][4][4]`, 64 regs vs dual-stripe 128 regs) + single-multiply prescaled UE8M0 dequant (`(e+126)<<7` exact for `e <= 128`) + zero reference-tail launch + adaptive `BM=32 (4-stage, M<=1536)` / `BM=64 (3-stage, M>1536)` + lowered `VLLM_OPT_BF16TC_MIN_M=256`.
  - All 12 kernels verified **`0 B stack / 0 B spill`** (`ptxas -v`), `out_cos = 0.9999866`, beating both Marlin and `hdlab BM=64` by **`1.14×–1.51×`** across `M=48..4096`.
- **`HierNv12 v8.1` + `v9` Fused Decode Collectives & `RS/AG-INT8` (`overlays/host_shm_all_reduce.py`, Tracks A & C)**:
  - `HierNv12 v8.1`: split-exact slot sizing (`-108.8 MiB/GPU` VRAM, `-79.1 MiB` host SHM), unified `_hier_seq_h12` counter across all H1/H2 kernels (`advance_seq_all`), isolated `flat`/`flat_v7`/`flat_v8` data banks, lowered `H1_INT8_MIN=61440` (`M>=6`), and `HOST_ALLREDUCE_MAX_SIZE=40 MiB` (`4096`-token chunks).
  - `HierNv12 v9` (`VLLM_HIER_V9_MHC_FUSE=1`): 4 zero-spill fused kernels (`hier_v9_flat_post_collapse<false/true>` for `M<=6` and `hier_v9_h1_int8_post_collapse<false/true>` for `M=7..192`) fusing `mhc_post_collapse` + RMSNorm + `moe_sum` + `shared_add` into the collective CTA, cutting `M=192` decode AR+collapse by `-1.39 ms/step` in CUDA Graph (`bd == 0`, `|v|=1e8` outlier finite/zero-NaN).
  - `HierNv12-RS/AG-INT8` (6 zero-spill kernels, `bd == 0`, cross-block race fixed across non-32-multiple sizes) + tightened `cublasLt` alignment (`(m & 255) == 0 or m in (1344, 2752)`).
- **Single-Term BF16 `mHC` Mixing (`overlays/ampere_mhc.py`, Track D-v2)**:
  - `CoefficientsMmaBf16` (`m16n8k16`) halves `fn` HBM weight traffic (`157 → 78.6 MB/step`) and MMA count (`2× → 1×`) with versioned `weakref.finalize` `_FN_BF16_CACHE` (`cos >= 0.9999996`, `+0.138 ms @ M=6` to `+0.405 ms @ M=192` on an 80-tensor HBM pool, `0` capture misses).
- **Wave-2 Track E — `T > 0` TP-Local Probabilistic Sampling & Chunked `HierNv12` AllGather (`overlays/model_runner.py`, `overlays/cuda_communicator.py`)**:
  - **Path 1 (`VLLM_OPT_TP_LOCAL_PROB_SAMPLE=1`)**: wires 6 zero-spill IEEE-754 `argmax_sm80.cu` kernels (Philox-4x32-10 Gumbel-Max + TP-sharded Leviathan verify/resample) to compress `[192, 32320]` BF16 logits AllGather (**`49.64 MB`**) into **`14.34 KB`** (`3,633.0 → 240.0 µs`, **`15.14×`**), achieving **`T=1.0 top_p=1.0` parity with `T=0.0`** at `C=32` (`4,075.1 tok/s / 45.52 ms` vs `4,051.9 / 45.58 ms`, beating `top_p=0.95` by `-3.05 ms / +6.78%`). Fail-closed on LoRA (`base_layer`/`lora_config`), `yoco_prefill_only`, watermarks, added vocab, `top_p/top_k/min_p`, penalties, logprobs, grammar, and malformed `cu_num_logits_np`/`decode_query_len`.
  - **Path 2 (`VLLM_HIER_AG_CHUNKED=1`)**: bit-exact row-chunked `HierNv12` AllGather (`3,633.0 → 2,525.9 µs`, **`1.44×`**, `0 B` extra static VRAM, `16 MiB` transient cap, CUDA-Graph safe) accelerating `top_p<1` / fallback sampling paths.
- **Shared `INT8-g128` Marlin `lm_head` + `4096` Prefill Chunks + Piecewise Prefill CUDA Graphs**:
  - `overlays/dspark_fp8_head.py` + `overlays/dspark.py` + `overlays/model.py`: one shared INT8-g128 head (`cos=0.999974`, `KL=0.0030`, `-155.3 MiB/GPU` vs BF16, `-313.2 MiB/GPU` vs BF16+FP8) unlocking `MAX_NUM_BATCHED_TOKENS=4096` without OOM.
  - `FULL_AND_PIECEWISE` prefill CUDA graphs (`16,32,64,128,192`): collapses short TTFT **`170–188 ms → 52–83 ms` (`-51% to -72%`, `3.3×`)** and 16K warm prefill `159 → 62 ms` (`2.6×`).
- **Zero-VRAM HDLAB SM80 Prefill Port (`kernels/hdlab_sm80/`, `kernels/build.sh`)**:
  - Clean Apache-2.0 source subset from `pora1245/hdlab-vllm-sm80@dd09518` plus zero-VRAM `_ext` C ABI reusing PyTorch's cuBLAS/cuBLASLt handle (`-82 MiB/GPU`, `0` `expandable_segments` OOM warnings) and one-command source build script with strict 0-spill `ptxas -v` verification.
- **Reproducible Verification & Benchmark Suites (`verification/`, `benchmarks/bench_track_e_steady.py`)**:
  - `119/119` CPU selftests + `165/165` 4-GPU Track E verification (CPU-Gloo deadlock-free reduction, true empty-residual Suite 2d, slot-0-free `NaN`-poisoned Suite 2e, fail-closed Suite 3), plus Track A/C/D-v2 GPU suites and committed JSONLs.

### Benchmarks (`v0.2.0` → `v0.3.0`)
- **Cold Prefill (`c=1`, `cached_tokens=0`)**:
  - `64K` (`53.7K`): `10,320 → 13,120 tok/s` (**+27.1%**, `+76.1%` vs 230W PyNCCL)
  - `128K` (`107.3K`): `10,684 → 13,478 tok/s` (**+26.2%**, `+72.4%` vs baseline)
  - `256K` (`214.7K`): `10,145 → 12,867 tok/s` (**+26.8%**, `+69.1%` vs baseline)
  - `512K` (`429.6K`): `9,258 → 11,833 tok/s` (**+27.8%**, `+63.9%` vs baseline)
  - **Concurrent Prefill**: `16K×4 = 12,763 tok/s`, `4K×16 = 13,044 tok/s`, `1K×64 = 12,212 tok/s`
- **Decode (`T=0`)**: `C=1` `counting 579.2 → 623.5` (`9.53 ms`, spot `637.1`), `code 526.3 → 547.8` (`10.28 ms`), `prose 227.3 → 236.6` (`8.82 ms`); `C=32` `counting 4,037.7 → 4,081.4` (`46.74 ms`), `prose 1,878.2 → 1,937.8` (`27.13 ms`).
- **Decode (`T=1.0`, Track E)**: `counting C=32` `T=1.0 top_p=1.0` hits **`4,075.1 tok/s (45.52 ms)`** (exact parity with `T=0.0` `4,051.9 / 45.58 ms`, beating `top_p=0.95` `3,816.5 / 48.57 ms` by `-3.05 ms / +6.78%`); `code C=32` `-2.21 ms / +3.23%`; `prose C=32` `-1.65 ms / +2.72%`.
- **Stability**: `1,061,528–1,324,302` active GPU KV tokens intact, `1,167–1,427 MiB/GPU` free VRAM headroom, `7/7` quality gates PASS, `32/32` mixed + `6/6` fallbacks PASS, `48/48` NVLink `0` error delta, `0` OOM, `0` Xid.

## [v0.2.0] — 2026-12-11

### Added
- **`HierNv12 v7` zero-spill SM80 CUDA kernels** (`overlays/host_shm_all_reduce.py`, **`0 bytes stack / 0 bytes spill`** via `-Xptxas -v`, **`+0.0 MiB`** extra VRAM by reusing `my_slice`, `rank_bit_diff == 0` across all 23 verified sizes):
  - `flat_oneshot_4_v7` (`<= 16 KiB` BF16, `M=1` decode): scalar register cache + NUMA-local arrival flags + L1-coalesced peer reads + vectorized `BF16x8` + tight spin (`12.80 → 10.65 us`, `-16.8%`).
  - `hier_striped_int8_v7` (`240 KiB – 1.5 MiB`, `M=24..144`, `32` blocks): single-kernel zero-copy per-32-element symmetric block INT8 with superblock-aligned NV12 phases (`M=144`: `213.4 → 103.7 us`, **`-51.4%`**).
  - `hier_striped_int8_fd_v7` (`1.5 – 2.0 MiB`, `M=192`, `24` blocks / `4` tiles): warp-specialized **full-duplex** PCIe TX (warps 0..15) / RX (warps 16..31) pipelined in one CUDA Graph node with explicit PTX `st.release.cta.shared` / `ld.acquire.cta.shared` (`M=192`: `212.6 → 127.2 us`, **`-40.1%`**).
  - `hier_striped_bf16_fd_v7`: opt-in 100% lossless full-duplex BF16 path (`VLLM_HIER_AR_H1_INT8_MIN=0`).
- **Expanded H1 ceiling & tuned 122–128 SM parameters**:
  - `VLLM_HIER_AR_H1_MAX=2097152` (`2.0 MiB`) keeps `c=24` (`1.41 MiB`) and `c=32` (`1.875 MiB`) decode inside single-kernel H1 instead of falling into 24-node CUDA-graph H2.
  - `VLLM_HIER_AR_H1_BLOCKS=16`, `VLLM_HIER_AR_H2_BLOCKS=24`, `VLLM_HIER_AR_H2_CHUNKS=6` tuned for unlocked 122–128 SM CMP 170HX cards.
- **Mixed speculative width CUDA Graphs (`VLLM_DSV41_MIXED_SPEC_FULL_GRAPH=1`)**: captures `16..192` mixed-width graphs (`+0.08 GiB` net over dense buckets, `1.60 GiB` total), keeping adaptive-width `prose c=6/8/12` steps inside CUDA Graphs (`prose c=8` broke `1,028 tok/s`, `c=12` jumped `+18.5%`).

### Fixed
- **Symmetric cross-island `bd=0` fix in `H2_INT8` (`hier_nv12_rs_int8` / `hier_nv12_add_ag_int8`)**: eliminated a subtle 1-ULP cross-island asymmetry (local FP32 scale + BF16 round vs remote FP16 scale) so all 4 GPUs now produce bit-identical (`rank_bit_diff == 0`) activations across both decode and prefill.
- **Defensive grid clamping** (`[1, MAX_BLOCKS]`) and isolated per-kernel flag banks in `HostHeader` / `IpcHeader`.

### Benchmarks (`v0.1.0` → `v0.2.0`)
- **Cold Prefill (`c=1`)**: `64K` `9,803 → 10,320`, `128K` `10,289 → 10,684` (**new peak**), `256K` `9,570 → 10,145` (**>10K at 256K**), `512K` `8,371 → 9,258` (**+10.6%**).
- **High-Concurrency Decode**: `c=24 code` `2,494 → 3,113 tok/s` (**+24.8%**), `c=24 counting` `2,899 → 3,571 tok/s` (**+23.2%**), `c=32 prose` `1,698 → 1,878 tok/s` (**+10.6%**), `c=32 code` `3,005 → 3,467 tok/s` (**+15.4%**), `c=32 counting` `3,395 → 4,038 tok/s` (**+18.9%, broke 4K tok/s!**).
- **Quality gates**: `c=6` (6/6) & `c=24` (24/24) concurrent exact arithmetic PASS, 115K Needle PASS (`7.32s`), Multimodal Vision PASS (`0.98s`), `0` OOM, `0` Xids.

## [v0.1.0] — 2026-12-11

### Added
- **HierNv12 v6 read-only overlay for `canoziia/vllm-sm80`** (Python 3.14 / PyTorch 2.14 / CUDA 13.2):
  - `overlays/host_shm_all_reduce.py` ported with `-std=c++20` and `<c10/cuda/CUDAStream.h>`, verified bit-exact (`rank_bit_diff=0`) against PyNCCL (`4.59×` at 10 KB, `2.97×` at 60 KB, `2.02×` at 20–30 MB).
  - `overlays/cuda_communicator.py` hooking `HostShmAllreduce` (`all_reduce` / `all_gather` / `destroy`) into TP4 `CudaCommunicator`.
  - `overlays/model.py` hooking `hostshm` into `_run_layers_prefill_ar_overlap` on `comm_stream`.
  - Optional Block-32 INT8 cross-socket prefill compression (`VLLM_HIER_AR_H2_INT8=1`, `1.882×` less QPI traffic for `>1 MiB` messages; decode remains 100% lossless BF16).
- **Dense CUDA Graph bucket configuration** (`1,2,3,4,6,8,12,16,24,32` × widths `2–6`, 50 main + 10 DSpark graphs, `+0.23 GiB` VRAM) eliminating non-power-of-2 padding cliffs (`+11.1%` to `+16.5%` at `c=24`).
- **3-tier KV cache recipe** (`1.19M–1.41M` GPU L0 + `64 GiB` LMCache L1 RAM + `500 GiB` L2 NVMe) tuned cleanly inside the `79.30 GiB` usable HBM envelope with zero OOMs and zero `expandable_segments` retries.
- **Operations & verification suite**: `ops/start-tp4.sh` (with root-owned `/dev/shm` cleanup), `ops/env.example`, `ops/cap-refresh.sh` (270W power limit persistence), and `benchmarks/verify_needle_multimodal.py`.
- **Bilingual documentation & visual assets**: `README.md`, `README.zh-CN.md`, `docs/OPTIMIZATION.md`, `docs/OPTIMIZATION.zh-CN.md`, and 4 engineering SVGs (`hero-banner`, `architecture`, `bench-en`, `bench-zh`).
