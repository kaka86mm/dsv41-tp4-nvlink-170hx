# Optimization Ledger, VRAM Budget & Pitfalls

English · [简体中文](OPTIMIZATION.zh-CN.md)

This document records the exact engineering details, memory accounting, porting fixes, and **negative experiments** from tuning `DeepSeek-V4.1-Flash` (`canoziia/vllm-sm80`) on 4× CMP 170HX 80GB in Dual-NV12 TP=4 topology.

---

## 1. Exact VRAM Ledger (`79.30 GiB` Usable per GPU)

On 80 GB CMP 170HX cards (`81,920 MiB` nominal), ECC/driver overhead leaves **`79.30 GiB` (`81,203 MiB`)** usable for CUDA processes.

| Component | Per-GPU VRAM | Notes |
|---|---:|---|
| Model weights (`DeepSeek-V4.1-Flash-1017` TP4) | `72.66 GiB` | `tp4_fused` enables `VLLM_DSV41_OFFLOAD_VISION_EMBED=1` by default (vision+aligner `0.904 GiB` + text embed `0.308 GiB` already offloaded) |
| GPU L0 KV pool (`VLLM_KV_CACHE_MEMORY=1300000000`) | `1.21 GiB` | `1,190,368–1,411,079` active tokens (`1.14×–1.35×` 1M context; hard 1M floor is `1.12 GiB` / `1.22 GB`) |
| CUDA Graphs (`61` total: dense + mixed-width + DSpark) | `1.60 GiB` | Dense buckets `1,2,3,4,6,8,12,16,24,32:2-5` + `MIXED_SPEC_FULL_GRAPH=1` (`16..192`) |
| `HierNv12 v7` workspace (`<= 32 MiB`) | `0.20 GiB` | `208.4 MiB/GPU` (`shm=161.5 MiB`, `+0.0 MiB` extra VRAM vs v6 via `my_slice` reuse) |
| LMCache L1 SHM GPU page tables (`64 GiB` L1) | `0.26 GiB` | Empirically **`~4.2 MiB/GPU` per GiB of L1 RAM** from `cudaHostRegister` in `engine_driven` mode |
| CUDA context + NVLink IPC peer mapping | `~1.60 GiB` | Includes `~488 MiB` peer IPC mapping per island partner |
| **Idle / Peak 512K+c=32 VRAM** | **`80.1 / 81.0 GiB`** | **0 OOMs / 0 Xids (`>880 MiB` headroom)** |

---

## 2. Porting `HierNv12 v6` to PyTorch 2.14 / CUDA 13.2 / Python 3.14

Three targeted fixes were required to run `host_shm_all_reduce.py` inside `ghcr.io/canoziia/vllm-sm80:latest`:

1. **C++20 compilation**: PyTorch 2.14 headers require `-std=c++20` (replaces `-std=c++17`).
2. **Header hygiene**: Replace `#include <ATen/cuda/CUDAContext.h>` and `at::cuda::getCurrentCUDAStream` with `#include <c10/cuda/CUDAStream.h>` and `c10::cuda::getCurrentCUDAStream` (avoids missing `cusparse.h` and CUDA 13.2 header shadowing).
3. **Standalone import**: Remove legacy `vllm.sm80.distributed.pcie_p2p` imports not present in `vllm-sm80`.

### `HierNv12 v7` Zero-Spill Kernel Suite (`v0.2.0`)

Audited via `-Xptxas -v` (**0 bytes stack frame / 0 bytes spill** on all new kernels) and 4-GPU `rank_bit_diff == 0` across all 23 sizes (`M=1..3072`) + 40× staggered alternating-sign race stress:

| Size Regime | Kernel | v6 Prod Latency | **v7 Latency** | Delta (80×/step) |
|---|---|---:|---:|---:|
| `<= 16 KiB` (`M=1`) | `flat_oneshot_4_v7` (BF16 lossless) | `12.80 us` | **`10.65 us`** | `-0.17 ms` (`-16.8%`) |
| `240 KiB – 1.5 MiB` (`M=24..144`) | `hier_striped_int8_v7` (`32` blk, `bd=0`) | `39.2 – 213.4 us` | **`31.8 – 103.7 us`** | **`-8.78 ms` @ `M=144`** |
| `1.5 – 2.0 MiB` (`M=192`) | `hier_striped_int8_fd_v7` (full-duplex `24` blk / `4` tiles, `bd=0`) | `212.6 us` | **`127.2 us`** | **`-6.83 ms` @ `M=192`** |
| `10 – 30 MiB` (Prefill) | `H2_INT8` (`24` blk / `6` chk, symmetric `bd=0` fix) | `500 – 1311 us` | **`478 – 1265 us`** | `-1.1 to -3.7 ms/chunk` |

> Set `VLLM_HIER_AR_H1_INT8_MIN=0` for 100% lossless BF16 decode (uses `hier_striped_bf16_fd_v7` full-duplex at `>= 768 KiB`: `M=144` `126.9 us`, `M=192` `162.7 us`).

---

## 3. Critical Pitfalls & Bugs Hit During Deployment

1. **Upstream `pcie_dma_ring.py:302` crash without cross-socket P2P**:
   - `logger.info_once(..., all_ok)` raises `TypeError: unhashable type: 'list'` when cross-QPI P2P is absent.
   - **Fix**: Set `VLLM_DSV41_PREFILL_DMA_RING=0` and `VLLM_DSV41_PREFILL_ROW_SHARD=0` so prefill runs `_run_layers_prefill_ar_overlap` with `HierNv12 v6`.
2. **Stale root-owned `/dev/shm/lmcache_l1_pool_dsv41` silent fallback**:
   - If a previous container exits abnormally, a root-owned `/dev/shm/lmcache_l1_pool_dsv41` remains. On restart, `lmcache-server` silently falls back to non-SHM RAM, and 8 minutes later vLLM workers crash with `Multi-group CUDA engine_driven mode requires SHM transport`.
   - **Fix**: `ops/start-tp4.sh` explicitly runs `sudo rm -f /dev/shm/lmcache_l1_pool_dsv41 /dev/shm/psm_* /dev/shm/sem.mp-*` after stopping containers.
3. **Systemd power-cap timer silently resetting `270W → 230W`**:
   - If your host has a periodic power-cap timer (e.g., enforcing 230 W every 10 minutes), manual `nvidia-smi -pl 270` gets silently reverted mid-benchmark. Always update the timer script (`ops/cap-refresh.sh`) and verify post-stress `power.limit` in `nvidia-smi`.
4. **Engram NUMA placement**:
   - Setting `VLLM_DSV41_ENGRAM_NUMA_INTERLEAVE=0` + `VLLM_DSV41_ENGRAM_NUMA_BIND=1` binds each rank's `23.60 GiB` pinned Engram table to its local PCIe NUMA node (`MPOL_PREFERRED`), avoiding cross-QPI Engram reads during prefill.

---

## 4. Negative Experiments (What Did NOT Work)

| Experiment | Outcome | Why |
|---|---|---|
| `VLLM_DSV41_HOST_KV_OFFLOAD=1` | **Rejected** | Cold prefill dropped **-22% to -24%** on PCIe Gen3 + QPI, and mixed prefill+decode (`code c=8`) crashed with `CUDA error: unknown error`. |
| `VLLM_MAX_NUM_BATCHED_TOKENS=4096` | **Rejected** | OOM during 4K prefill activations even after trimming KV to `1.40 GB` (`1.5 GiB` idle free). Also note `4096 × 5120 × 2 = 40 MiB` would exceed default `32 MiB` `VLLM_HOST_ALLREDUCE_MAX_SIZE`. `3072` is the hard 80 GB ceiling. |
| `LMCACHE_L1_SIZE_GB=128` | **Rejected** | `cudaHostRegister` MMU page tables cost `~536 MiB/GPU`, triggering OOM during sampler warmup or prefill alongside dense CUDA graphs. `64 GiB` is 100% OOM-free. |
| `VLLM_HIER_AR_FLAT_MAX=65536` | **Rejected** | Slightly regressed `c=1..8` `code/counting` compared to `32768`. |
| Per-card undervolt/OC (`+225/1590` & `+150/1560`) | **Rejected** | Passed 16/16 hot 95% VRAM sweeps (`HBM 60–62°C`) + `329,360` bit-exact GEMMs cleanly, yet one unlocked 128-SM card hit `Xid 172/48` (uncorrectable GPC SRAM ECC error) under real vLLM mixed-kernel `di/dt` transients at both `+225/1590` and `+150/1560`. Stock V/F + `270 W` is 100% Xid-free. |
| Fused `HierNv12` + `mhc_post_collapse` | **Rejected** | Even at `0 bytes spill` (`__launch_bounds__(640, 1)`), embedding row-wise RMSNorm into AllReduce CTAs serialized multi-row reductions and delayed NV12 scatter (`+0.8` to `+10 us` slower than unfused `HierNv12` + `ampere/mhc.py`'s parallel `5.2 us` kernel). |
| `ld.global.cg` on cross-QPI zero-copy host reads | **Rejected** | Bypassing L1 fragmented 128B coalesced PCIe read bursts into 32B sectors (`+5–6 us` slower at `M=144..192`). Keeping L1-cached reads after `ld.acquire.sys` flag invalidation won across all decode sizes. |
