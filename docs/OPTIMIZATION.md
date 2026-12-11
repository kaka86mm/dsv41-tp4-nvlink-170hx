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
| CUDA Graphs (`50` main + `10` DSpark) | `1.52 GiB` | Dense buckets `1,2,3,4,6,8,12,16,24,32:2-5` (`+0.23 GiB` vs 30 power-of-2 graphs) |
| `HierNv12 v6` workspace (`<= 32 MiB`) | `0.20 GiB` | `208.3 MiB/GPU` (`shm=153.5 MiB`) |
| LMCache L1 SHM GPU page tables (`64 GiB` L1) | `0.26 GiB` | Empirically **`~4.2 MiB/GPU` per GiB of L1 RAM** from `cudaHostRegister` in `engine_driven` mode |
| CUDA context + NVLink IPC peer mapping | `~1.60 GiB` | Includes `~488 MiB` peer IPC mapping per island partner |
| **Idle / Peak 512K+c=32 VRAM** | **`80.1 / 80.9 GiB`** | **0 OOMs / 0 `expandable_segments` retries** |

---

## 2. Porting `HierNv12 v6` to PyTorch 2.14 / CUDA 13.2 / Python 3.14

Three targeted fixes were required to run `host_shm_all_reduce.py` inside `ghcr.io/canoziia/vllm-sm80:latest`:

1. **C++20 compilation**: PyTorch 2.14 headers require `-std=c++20` (replaces `-std=c++17`).
2. **Header hygiene**: Replace `#include <ATen/cuda/CUDAContext.h>` and `at::cuda::getCurrentCUDAStream` with `#include <c10/cuda/CUDAStream.h>` and `c10::cuda::getCurrentCUDAStream` (avoids missing `cusparse.h` and CUDA 13.2 header shadowing).
3. **Standalone import**: Remove legacy `vllm.sm80.distributed.pcie_p2p` imports not present in `vllm-sm80`.

### Microbenchmark vs PyNCCL (`4× CMP 170HX`, Dual-NV12 + QPI)

- Bit-exact check (`BF16` / `FP32` and in-place `10–20 MB`): **`rank_bit_diff = 0`**
- AllReduce speedup: **`4.59×`** @ 10 KB, **`2.97×`** @ 60 KB, **`2.02×`** @ 20–30 MB
- AllGather speedup: **`3.00×`** @ 16 KB/rank, **`1.44×`** @ 4 MB/rank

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
