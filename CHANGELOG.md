# Changelog

All notable changes to this project are documented in this file.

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
