# Changelog

All notable changes to this project are documented in this file.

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
