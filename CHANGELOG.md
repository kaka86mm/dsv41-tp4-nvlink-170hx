# Changelog

All notable changes to this project are documented in this file.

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
