# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-staged all-reduce for multiple GPUs on one node without peer-to-peer.

Why this exists
---------------
On PCIe-only parts whose driver refuses peer access -- the NVIDIA CMP 170HX
(GA100) is the case this was built for -- every CUDA-IPC collective disables
itself. `CustomAllreduce` returns early ("not supported on more than two
PCIe-only GPUs"), `SymmMemCommunicator` and the FlashInfer PCIe-IPC path need
the same peer mappings, and every all-reduce falls through to NCCL's SHM
transport. NCCL's ring then needs 2(N-1) sequential host-staged hops, so a
32 KiB decode message costs about as much as one 16x larger: it is
latency-bound, not bandwidth-bound.

This communicator replaces the IPC device buffers of vLLM's own one-shot
algorithm (`csrc/custom_all_reduce.cuh`) with **shared host memory**: one POSIX
shm segment mmap'd by all TP ranks, so they share the same physical pages, and
`cudaHostRegister(Mapped|Portable)` in each rank so every GPU has a device
pointer to them. Ranks synchronise on flags in that same host memory and the
kernels read peers' contributions zero-copy over PCIe. No peer access, no IPC
handles.

Three algorithms, dispatched on message size only (so every rank picks the same
one):

  * one-shot below `TWO_SHOT_MIN_BYTES`: publish N bytes, barrier, reduce all
    ranks' slots. 4N host bytes per rank, one barrier.
  * two-shot at or above it: reduce-scatter then all-gather. 2.5N host bytes
    per rank, two barriers. Wins once bandwidth dominates the barrier.
  * at or above `DMA_MIN_BYTES` the publish goes through a D2H
    `cudaMemcpyAsync` instead of kernel stores, because host writes from a
    kernel run at 4.01 GB/s against 6.70 for the copy engine.

Measured on 4x CMP 170HX, PCIe Gen2 x16, against NCCL in the same process:
8 KiB 2.04x, 32 KiB 1.06x, 64 KiB 1.59x, 128 KiB 1.43x, 256 KiB 1.41x; 16 MiB
is left to NCCL (0.99x) because prefill is already near wire speed.

Exactness
---------
Contributions are reduced in fixed rank order 0..N-1 with FP32 accumulation, so
the result is bitwise identical run to run and bitwise identical on every rank.
Because NCCL's RING_LL accumulates in BF16 while this accumulates in FP32, the
error against an exact FP64 sum is *lower* than NCCL's, not higher. No
precision shortcuts of any kind.

CUDA graphs
-----------
Capturable. The generation counter that drives the flag protocol lives in a
device tensor the kernel itself increments, never in a kernel argument, so a
captured graph replays correctly: replay k performs all-reduce k. There is no
host-side spin, no host sync, and no allocation whose address can move. This is
essential here -- the target model issues most of its decode all-reduces from
inside one captured graph.

Safety
------
Every in-kernel spin is bounded by a `clock64()` budget. On timeout the block
sets an error word in the shared header and returns without writing its output,
so a peer that dies turns into a loud error rather than a wedged GPU. The host
side checks those words periodically and raises.

Setup is collective: every step ends in an agreement over the CPU group, so
either every rank enables the host path or every rank falls back to NCCL. A
rank whose setup fails can never go on alone and leave its peers waiting in a
collective it will not join.

Enabling
--------
Off by default. `VLLM_HOST_ALLREDUCE=1` turns it on. It then stands
aside for vLLM's own `CustomAllreduce` only when the operator has asked for
that, by also setting `VLLM_CUSTOM_ALLREDUCE_PCIE_P2P=1` -- the same env
that lets `CustomAllreduce` accept PCIe peer-to-peer above two GPUs -- and peer
access is really present. The two fast paths are therefore mutually exclusive
by choice, not by what the driver happens to report: installing a P2P-capable
driver on its own does not silently turn `VLLM_HOST_ALLREDUCE=1` into
NCCL. With the flag off, not one byte of this module's state is constructed and
the dispatch chain in `CudaCommunicator.all_reduce` is byte-identical to
upstream.
"""

from __future__ import annotations

import ctypes
import hashlib
import mmap
import os
import time

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

SUPPORTED_WORLD_SIZES = (2, 4, 8)

# --------------------------------------------------------------------------
# Tunables, all measured on 4x CMP 170HX.
# The thresholds below use those measurements.
# --------------------------------------------------------------------------
MAX_BLOCKS = 32            # must match MAX_BLOCKS in the CUDA source
MAX_RANKS = 8              # must match MAX_RANKS in the CUDA source
HEADER_BYTES = 256 * 1024  # must match HEADER_BYTES in the CUDA source
FLAG_STRIDE = 128          # bytes per flag line; must match `struct Flag`
N_BARRIERS = 2             # must match the first extent of `Header::arrive`
PAGE = 4096

DEFAULT_THREADS = 1024
# Grid cap.  Every block runs its own barrier, and a barrier costs one 128-byte
# host line written plus NR-1 read *per block*, so blocks are not free: at the
# 32-block cap a single barrier moves 4 KiB of flags per rank and 32 blocks
# shred the host reads into nunits/(nb*NR)-unit runs.  The whole kernel is
# PCIe-bound, not SM-bound, so one wide block wins.  Verified by a parameter sweep.
DEFAULT_BLOCK_CAP = 1
DEFAULT_HOST_CAP = 512 * 1024   # above this, fall back to NCCL
DEFAULT_SPIN_TIMEOUT_S = 5.0
SM_CLOCK_HZ = 2.0e9        # upper bound on the GA100 SM clock, for the spin timeout
# One-shot moves 4N host bytes per rank, two-shot 2.5N but pays a second
# barrier, so two-shot wins once the bandwidth term dominates the ~5-10 us
# barrier.  Measured crossover, not a model.
TWO_SHOT_MIN_BYTES = 64 * 1024
# At or above this, publish with the copy engine instead of kernel stores: a
# D2H cudaMemcpyAsync into the registered shm pages runs at 6.70 GB/s against
# 4.01 for kernel stores with all four cards busy.  The
# copy-engine path also costs ~10 us of setup and forfeits the store-drain
# overlap the in-kernel publish gets for free, so it only pays once the publish
# is large: measured a clear win at 256 KiB and a loss at 64-128 KiB.
DMA_MIN_BYTES = 256 * 1024

_SUPPORTED = (torch.bfloat16, torch.float32)

# Pauses before re-trying a refused `cudaHostRegister` (see `_register`). Setup
# runs once per process, so the worst case costs well under a second.
REGISTER_RETRY_DELAYS_S = (0.05, 0.2, 0.5)

# --------------------------------------------------------------------------
CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

#define CUDA_CHECK(expr)                                                      \
  do {                                                                        \
    cudaError_t _e = (expr);                                                  \
    TORCH_CHECK(_e == cudaSuccess, "CUDA error: ", cudaGetErrorString(_e));   \
  } while (0)

#define CU_CHECK(expr)                                                        \
  do {                                                                        \
    CUresult _r = (expr);                                                     \
    if (_r != CUDA_SUCCESS) {                                                 \
      const char* _s = nullptr;                                               \
      cuGetErrorString(_r, &_s);                                              \
      TORCH_CHECK(false, "CU error: ", _s ? _s : "unknown");                  \
    }                                                                         \
  } while (0)

namespace hostshm {

constexpr int MAX_BLOCKS = 32;
constexpr int MAX_RANKS = 8;
constexpr int64_t HEADER_BYTES = 256 * 1024;

// One flag per 128-byte line: four GPUs writing different words of one line
// through the root complex is the classic way to make a PCIe barrier slow.
struct alignas(128) Flag {
  uint32_t v;
  uint32_t pad[31];
};

struct Header {
  // [barrier][generation parity][block][rank].  Two barriers: the one-shot
  // path uses arrive[0] only, the two-shot path uses both.
  Flag arrive[2][2][MAX_BLOCKS][MAX_RANKS];  // 2*2*32*8*128 = 131072 B
  Flag err[MAX_RANKS];                       //         8*128 =   1024 B
};
static_assert(sizeof(Header) <= HEADER_BYTES, "header does not fit");

// Shared-segment layout, in units of slot_bytes after the header:
//
//   [2][NR]  scatter_p    generation-double-buffered, written by kernel stores
//   [2]      gather       generation-double-buffered, one shared buffer
//   [NR]     scatter_dma  NOT double-buffered, written by the copy engine
//
// `scatter_dma` needs no parity, which is what makes a capturable copy-engine
// publish possible at all: a graph node's address cannot depend on a counter
// living in device memory.  It is safe single-buffered because barrier 1 of the
// two-shot already proves every peer has finished reading our scatter slot -
// a peer releases arrive[1] only after its reduce, and its reduce is the only
// thing that reads us.  The gather buffer does need parity, because nothing
// orders a fast rank's next-generation gather write against a slow peer's
// current-generation gather read.  The one-shot has no second barrier, so it
// keeps using `scatter_p`.
__device__ __forceinline__ uint8_t* gather_base(uint8_t* base, int p, int nr,
                                                int64_t slot_bytes) {
  return base + HEADER_BYTES +
         (static_cast<int64_t>(2) * nr + p) * slot_bytes;
}

__device__ __forceinline__ uint8_t* scatter_dma_base(uint8_t* base, int nr,
                                                     int64_t slot_bytes) {
  return base + HEADER_BYTES + (static_cast<int64_t>(2) * nr + 2) * slot_bytes;
}

template <typename T, int N>
struct __align__(sizeof(T) * N) Vec {
  T d[N];
};

__device__ __forceinline__ float up(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float up(float x) { return x; }
__device__ __forceinline__ void down(float x, __nv_bfloat16* o) { *o = __float2bfloat16(x); }
__device__ __forceinline__ void down(float x, float* o) { *o = x; }

__device__ __forceinline__ void st_flag_release(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%1], %0;" ::"r"(v), "l"(p) : "memory");
}

__device__ __forceinline__ uint32_t ld_flag_acquire(uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// Bounded block-scope barrier: publish `gen` for this block, then wait for the
// NR-1 peers.  Plain st.release.sys / ld.acquire.sys, never atomics - global
// atomics on this part collapse under contention.  Returns true if the wait hit
// its clock64() budget, in which case the caller must bail instead of hanging.
template <int NR>
__device__ __forceinline__ bool block_barrier(Flag* row, uint32_t gen, int rank,
                                              unsigned long long spin_cycles,
                                              int* aborted) {
  const int tid = threadIdx.x;
  if (tid == 0) *aborted = 0;
  __syncthreads();
  __threadfence_system();
  if (tid == 0) st_flag_release(&row[rank].v, gen);
  if (tid < NR && tid != rank) {
    uint32_t* f = &row[tid].v;
    const long long t0 = clock64();
    while (ld_flag_acquire(f) != gen) {
      if ((unsigned long long)(clock64() - t0) > spin_cycles) {
        *aborted = 1;
        break;
      }
#if __CUDA_ARCH__ >= 700
      __nanosleep(32);
#endif
    }
  }
  __syncthreads();
  return *aborted != 0;
}

// Never hang: flag the timeout, advance the counter so the next call is not
// stuck in the same generation, and leave `out` untouched so validation shouts.
__device__ __forceinline__ void bail(Header* h, uint32_t* seq, int b, int rank,
                                     uint32_t gen) {
  if (threadIdx.x == 0) {
    h->err[rank].v = gen | 0x80000000u;
    seq[b] = gen;
  }
}

// One-shot: publish own slot, barrier, reduce all slots in fixed rank order.
template <typename T, int N, int NR>
__global__ void __launch_bounds__(1024, 1)
oneshot(const Vec<T, N>* __restrict__ inp,
        Vec<T, N>* __restrict__ out,
        uint8_t* __restrict__ base,
        uint32_t* __restrict__ seq,
        int rank,
        int64_t nunits,
        int64_t slot_bytes,
        unsigned long long spin_cycles) {
  Header* h = reinterpret_cast<Header*>(base);
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq[b] + 1u;
  const int p = static_cast<int>(gen & 1u);

  // Our own contribution is already in device memory, so phase 3 reads it from
  // `inp` instead of pulling our own slot back over PCIe: host reads per rank
  // drop from 4N to 3N.  Same values in the same fixed rank order, so the
  // result stays bitwise identical run-to-run and across ranks.
  uint8_t* const slots =
      base + HEADER_BYTES + static_cast<int64_t>(p) * NR * slot_bytes;
  Vec<T, N>* const mine =
      reinterpret_cast<Vec<T, N>*>(slots + static_cast<int64_t>(rank) * slot_bytes);
  const Vec<T, N>* src[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    src[r] = (r == rank)
                 ? inp
                 : reinterpret_cast<const Vec<T, N>*>(
                       slots + static_cast<int64_t>(r) * slot_bytes);
  }

  const int64_t per = (nunits + nb - 1) / nb;
  const int64_t lo = static_cast<int64_t>(b) * per;
  const int64_t hi = (lo + per) < nunits ? (lo + per) : nunits;

  // ---- phase 1: publish this block's stripe of our contribution ----------
  for (int64_t i = lo + tid; i < hi; i += nt) mine[i] = inp[i];
  __shared__ int aborted;

  // ---- phase 2: bounded wait for the peers' stripe ----------------------
  if (block_barrier<NR>(h->arrive[0][p][b], gen, rank, spin_cycles, &aborted)) {
    bail(h, seq, b, rank, gen);
    return;
  }

  // ---- phase 3: reduce in fixed rank order 0..NR-1, FP32 accumulate ------
  for (int64_t i = lo + tid; i < hi; i += nt) {
    float acc[N];
#pragma unroll
    for (int k = 0; k < N; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      Vec<T, N> v = src[r][i];
#pragma unroll
      for (int k = 0; k < N; ++k) acc[k] += up(v.d[k]);
    }
    Vec<T, N> o;
#pragma unroll
    for (int k = 0; k < N; ++k) down(acc[k], &o.d[k]);
    out[i] = o;
  }

  if (tid == 0) seq[b] = gen;
}

// Two-shot: reduce-scatter into a shared gather buffer, then all-gather.
//
// Host bytes per rank fall from the one-shot's 4N (write N, read 3N) to 2.5N
// (write 3N/4 then N/4, read 3N/4 then 3N/4), at the cost of a second barrier.
// Block b owns stripe [lo, hi); within that stripe rank c owns sub-chunk c:
//   1. publish the stripe minus our own sub-chunk - the peers' sub-chunks are
//      the only part of it anybody ever reads from us;
//   2. barrier, then reduce our own sub-chunk from the NR-1 peer slots plus
//      `inp`, in fixed rank order, and publish that result once;
//   3. barrier, then copy the NR-1 peer-reduced sub-chunks into `out`.
// Sub-chunk c is summed by rank c alone and broadcast verbatim, so all ranks
// see bitwise identical bytes, and the accumulation order is still 0..NR-1.
template <typename T, int N, int NR>
__global__ void __launch_bounds__(1024, 1)
twoshot(const Vec<T, N>* __restrict__ inp,
        Vec<T, N>* __restrict__ out,
        uint8_t* __restrict__ base,
        uint32_t* __restrict__ seq,
        int rank,
        int64_t nunits,
        int64_t slot_bytes,
        unsigned long long spin_cycles) {
  Header* h = reinterpret_cast<Header*>(base);
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq[b] + 1u;
  const int p = static_cast<int>(gen & 1u);

  uint8_t* const slots =
      base + HEADER_BYTES + static_cast<int64_t>(p) * NR * slot_bytes;
  Vec<T, N>* const mine =
      reinterpret_cast<Vec<T, N>*>(slots + static_cast<int64_t>(rank) * slot_bytes);
  // Each sub-chunk of the gather buffer is written only by its owner, so the NR
  // ranks write disjoint ranges of one shared buffer - no per-rank copies.
  Vec<T, N>* const gath = reinterpret_cast<Vec<T, N>*>(
      base + HEADER_BYTES + static_cast<int64_t>(2) * NR * slot_bytes +
      static_cast<int64_t>(p) * slot_bytes);
  const Vec<T, N>* src[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    src[r] = (r == rank)
                 ? inp
                 : reinterpret_cast<const Vec<T, N>*>(
                       slots + static_cast<int64_t>(r) * slot_bytes);
  }

  const int64_t per = (nunits + nb - 1) / nb;
  const int64_t lo = static_cast<int64_t>(b) * per;
  const int64_t hi = (lo + per) < nunits ? (lo + per) : nunits;
  const int64_t len = hi > lo ? hi - lo : 0;
  // A function of (nunits, nb, NR) only, so every rank agrees on the split.
  const int64_t m0 = lo + (len * static_cast<int64_t>(rank)) / NR;
  const int64_t m1 = lo + (len * static_cast<int64_t>(rank + 1)) / NR;

  __shared__ int aborted;

  // ---- 1: publish the peers' sub-chunks of our contribution --------------
  for (int64_t i = lo + tid; i < m0; i += nt) mine[i] = inp[i];
  for (int64_t i = m1 + tid; i < hi; i += nt) mine[i] = inp[i];
  if (block_barrier<NR>(h->arrive[0][p][b], gen, rank, spin_cycles, &aborted)) {
    bail(h, seq, b, rank, gen);
    return;
  }

  // ---- 2: reduce our sub-chunk, fixed rank order, FP32 accumulate --------
  for (int64_t i = m0 + tid; i < m1; i += nt) {
    float acc[N];
#pragma unroll
    for (int k = 0; k < N; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      Vec<T, N> v = src[r][i];
#pragma unroll
      for (int k = 0; k < N; ++k) acc[k] += up(v.d[k]);
    }
    Vec<T, N> o;
#pragma unroll
    for (int k = 0; k < N; ++k) down(acc[k], &o.d[k]);
    gath[i] = o;
    out[i] = o;   // our own quarter of the result never goes back over PCIe
  }
  if (block_barrier<NR>(h->arrive[1][p][b], gen, rank, spin_cycles, &aborted)) {
    bail(h, seq, b, rank, gen);
    return;
  }

  // ---- 3: gather the peers' reduced sub-chunks ---------------------------
  for (int64_t i = lo + tid; i < m0; i += nt) out[i] = gath[i];
  for (int64_t i = m1 + tid; i < hi; i += nt) out[i] = gath[i];

  if (tid == 0) seq[b] = gen;
}

// Two-shot whose publish is done by the copy engine, not by kernel stores.
//
// Kernel stores into mapped host memory run at 4.01 GB/s, but a D2H
// cudaMemcpyAsync into the same cudaHostRegister'd pages runs at 6.70 GB/s with
// all four cards transferring at once - 1.67x, on the direction that is over
// half the candidate's cost.  The alternative considered
// was DMA on the *read* side, where zero-copy already matches the copy engine.
//
// So the launcher issues the two contiguous D2H copies of our contribution
// (the stripe minus our own sub-chunk) on the same stream, and this kernel
// starts at the barrier.  Stream ordering guarantees the copies have landed
// before the flag is released, and the kernel has no host stores outstanding at
// that point, so the release fence is cheap here - measurements showed a fence costs
// what it has to drain.
//
// Identical byte counts, accumulation order and owner-computed-and-broadcast
// structure as `twoshot`; only who performs the publish changes.
template <typename T, int N, int NR>
__global__ void __launch_bounds__(1024, 1)
twoshot_dma(const Vec<T, N>* __restrict__ inp,
            Vec<T, N>* __restrict__ out,
            uint8_t* __restrict__ base,
            uint32_t* __restrict__ seq,
            int rank,
            int64_t nunits,
            int64_t slot_bytes,
            unsigned long long spin_cycles) {
  Header* h = reinterpret_cast<Header*>(base);
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq[0] + 1u;
  const int p = static_cast<int>(gen & 1u);

  uint8_t* const slots = scatter_dma_base(base, NR, slot_bytes);
  Vec<T, N>* const gath =
      reinterpret_cast<Vec<T, N>*>(gather_base(base, p, NR, slot_bytes));
  const Vec<T, N>* src[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    src[r] = (r == rank)
                 ? inp
                 : reinterpret_cast<const Vec<T, N>*>(
                       slots + static_cast<int64_t>(r) * slot_bytes);
  }

  const int64_t m0 = (nunits * static_cast<int64_t>(rank)) / NR;
  const int64_t m1 = (nunits * static_cast<int64_t>(rank + 1)) / NR;

  __shared__ int aborted;

  // ---- 1: the copy engine already published; just announce it ------------
  if (block_barrier<NR>(h->arrive[0][p][0], gen, rank, spin_cycles, &aborted)) {
    bail(h, seq, 0, rank, gen);
    return;
  }

  // ---- 2: reduce our sub-chunk, fixed rank order, FP32 accumulate --------
  for (int64_t i = m0 + tid; i < m1; i += nt) {
    float acc[N];
#pragma unroll
    for (int k = 0; k < N; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      Vec<T, N> v = src[r][i];
#pragma unroll
      for (int k = 0; k < N; ++k) acc[k] += up(v.d[k]);
    }
    Vec<T, N> o;
#pragma unroll
    for (int k = 0; k < N; ++k) down(acc[k], &o.d[k]);
    gath[i] = o;
    out[i] = o;
  }
  if (block_barrier<NR>(h->arrive[1][p][0], gen, rank, spin_cycles, &aborted)) {
    bail(h, seq, 0, rank, gen);
    return;
  }

  // ---- 3: gather the peers' reduced sub-chunks ---------------------------
  for (int64_t i = tid; i < m0; i += nt) out[i] = gath[i];
  for (int64_t i = m1 + tid; i < nunits; i += nt) out[i] = gath[i];

  if (tid == 0) seq[0] = gen;
}

}  // namespace hostshm

// ---------------------------------------------------------------------------
// A failed registration is not fatal to the process (the caller falls back to
// NCCL), so the error must not stay behind as the runtime's last error: the
// next unrelated kernel-launch check would report it as its own.
int64_t host_register(int64_t ptr, int64_t nbytes) {
  void* p = reinterpret_cast<void*>(ptr);
  cudaError_t e = cudaHostRegister(p, static_cast<size_t>(nbytes),
                                   cudaHostRegisterMapped | cudaHostRegisterPortable);
  if (e != cudaSuccess) {
    (void)cudaGetLastError();
    TORCH_CHECK(false, "cudaHostRegister: ", cudaGetErrorString(e),
                " (", static_cast<int>(e), ")");
  }
  void* dev = nullptr;
  e = cudaHostGetDevicePointer(&dev, p, 0);
  if (e != cudaSuccess) {
    (void)cudaGetLastError();
    cudaHostUnregister(p);
    (void)cudaGetLastError();
    TORCH_CHECK(false, "cudaHostGetDevicePointer: ", cudaGetErrorString(e),
                " (", static_cast<int>(e), ")");
  }
  return reinterpret_cast<int64_t>(dev);
}

void host_unregister(int64_t ptr) {
  cudaHostUnregister(reinterpret_cast<void*>(ptr));
}

#define LAUNCH(KERNEL, T, N, NR)                                               \
  hostshm::KERNEL<T, N, NR><<<blocks, threads, 0, stream>>>(                   \
      reinterpret_cast<const hostshm::Vec<T, N>*>(inp.data_ptr()),             \
      reinterpret_cast<hostshm::Vec<T, N>*>(out.data_ptr()),                   \
      reinterpret_cast<uint8_t*>(dev_base),                                    \
      reinterpret_cast<uint32_t*>(seq.data_ptr()), static_cast<int>(rank),     \
      nunits, slot_bytes, static_cast<unsigned long long>(spin_cycles))

#define DISPATCH_NR(KERNEL, T, N)                                              \
  switch (world) {                                                             \
    case 2: LAUNCH(KERNEL, T, N, 2); break;                                    \
    case 4: LAUNCH(KERNEL, T, N, 4); break;                                    \
    case 8: LAUNCH(KERNEL, T, N, 8); break;                                    \
    default: TORCH_CHECK(false, "unsupported world size ", world);             \
  }

#define DISPATCH_T(KERNEL)                                                     \
  if (inp.scalar_type() == at::kBFloat16) {                                    \
    DISPATCH_NR(KERNEL, __nv_bfloat16, 8);                                     \
  } else if (inp.scalar_type() == at::kFloat) {                                \
    DISPATCH_NR(KERNEL, float, 4);                                             \
  } else {                                                                     \
    TORCH_CHECK(false, "unsupported dtype ", inp.dtype());                     \
  }

void all_reduce(at::Tensor inp, at::Tensor out, int64_t dev_base, int64_t host_base,
                at::Tensor seq,
                int64_t rank, int64_t world, int64_t slot_bytes, int64_t blocks,
                int64_t threads, int64_t spin_cycles, int64_t algo) {
  TORCH_CHECK(inp.is_cuda() && out.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous(), "inputs must be contiguous");
  TORCH_CHECK(inp.dtype() == out.dtype() && inp.numel() == out.numel(), "shape/dtype mismatch");
  TORCH_CHECK(seq.is_cuda() && seq.scalar_type() == at::kInt, "seq must be an int32 CUDA tensor");
  TORCH_CHECK(blocks >= 1 && blocks <= hostshm::MAX_BLOCKS, "bad block count ", blocks);
  TORCH_CHECK(threads >= 32 && threads <= 1024 && (threads % 32) == 0, "bad thread count");
  TORCH_CHECK(seq.numel() >= hostshm::MAX_BLOCKS, "seq too small");

  const int64_t nbytes = inp.numel() * inp.element_size();
  TORCH_CHECK(nbytes % 16 == 0, "host path needs a 16-byte multiple, got ", nbytes);
  TORCH_CHECK(nbytes <= slot_bytes, "message ", nbytes, " exceeds slot ", slot_bytes);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(inp.data_ptr()) % 16 == 0, "inp not 16B aligned");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0, "out not 16B aligned");

  const int64_t nunits = nbytes / 16;
  auto stream = c10::cuda::getCurrentCUDAStream();
  // algo: 0 one-shot, 1 two-shot, 2 two-shot with a copy-engine publish.
  if (algo == 2) {
    // The publish is the stripe minus our own sub-chunk: two contiguous runs,
    // issued on this stream so the kernel below sees them completed.  The
    // destination is the single-buffered `scatter_dma` slot, so the address does
    // not depend on the device-side generation counter and the copy is a plain
    // graph node under capture.
    TORCH_CHECK(blocks == 1, "dma publish needs a single block, got ", blocks);
    TORCH_CHECK(host_base != 0, "dma publish needs the host base pointer");
    const int64_t m0 = (nunits * rank) / world;
    const int64_t m1 = (nunits * (rank + 1)) / world;
    uint8_t* const dst = reinterpret_cast<uint8_t*>(host_base) +
                         hostshm::HEADER_BYTES +
                         (2 * world + 2 + rank) * slot_bytes;
    const uint8_t* const srcb = reinterpret_cast<const uint8_t*>(inp.data_ptr());
    if (m0 > 0)
      CUDA_CHECK(cudaMemcpyAsync(dst, srcb, static_cast<size_t>(m0 * 16),
                                 cudaMemcpyDeviceToHost, stream));
    if (m1 < nunits)
      CUDA_CHECK(cudaMemcpyAsync(dst + m1 * 16, srcb + m1 * 16,
                                 static_cast<size_t>((nunits - m1) * 16),
                                 cudaMemcpyDeviceToHost, stream));
    DISPATCH_T(twoshot_dma);
  } else if (algo == 1) {
    DISPATCH_T(twoshot);
  } else {
    DISPATCH_T(oneshot);
  }
  CUDA_CHECK(cudaGetLastError());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("host_register", &host_register, "cudaHostRegister + GetDevicePointer");
  m.def("host_unregister", &host_unregister, "cudaHostUnregister");
  m.def("all_reduce", &all_reduce,
        "host-staged one-shot / two-shot / dma-publish two-shot all-reduce");
}
"""

# --------------------------------------------------------------------------
_MODULE = None


def _build_dir() -> str:
    """Where the JIT extension is cached.

    Never inside the vLLM source tree: a build artefact there would show up as a
    dirty working tree and be shipped in a wheel. TORCH_EXTENSIONS_DIR, else
    ~/.cache/vllm/host_shm_all_reduce.
    """
    d = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "vllm", "host_shm_all_reduce"
    )
    d = os.path.abspath(d)
    os.makedirs(d, exist_ok=True)
    return d


def _load_module():
    """Compile (or reuse) the extension.  Frozen across calls."""
    global _MODULE
    if _MODULE is not None:
        return _MODULE
    from torch.utils.cpp_extension import load

    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0")
    build = _build_dir()
    tag = hashlib.sha1(CUDA_SRC.encode()).hexdigest()[:10]
    name = f"hostshm_allreduce_{tag}"
    src = os.path.join(build, f"{name}.cu")
    if not os.path.exists(src):
        tmp = src + f".{os.getpid()}"
        with open(tmp, "w") as f:
            f.write(CUDA_SRC)
        os.replace(tmp, src)
    _MODULE = load(
        name=name,
        sources=[src],
        build_directory=build,
        extra_cflags=["-O3", "-std=c++20"],
        # No --use_fast_math: it would change rounding, and precision is frozen.
        extra_cuda_cflags=["-O3", "-std=c++20", "--expt-relaxed-constexpr",
                           "-gencode", "arch=compute_80,code=sm_80"],
        verbose=False,
    )
    return _MODULE



def _round_up(x: int, m: int) -> int:
    return ((x + m - 1) // m) * m


def _p2p_fully_connected(world_size: int) -> bool:
    """True only when EVERY ordered pair (i, j) of visible devices has P2P.

    CustomAllreduce requires a full P2P mesh across the TP group. A partial
    topology (e.g. dual 2xNV12 islands (0,1)+(2,3) without cross-socket P2P)
    causes CustomAllreduce to disable itself, so HostShmAllreduce must NOT
    stand aside unless all pairs support P2P.
    """
    try:
        for i in range(world_size):
            for j in range(world_size):
                if i == j:
                    continue
                vi = current_platform.logical_device_id_to_visible_device_id(i)
                vj = current_platform.logical_device_id_to_visible_device_id(j)
                if not torch.cuda.can_device_access_peer(vi, vj):
                    return False
        return world_size > 1
    except Exception as exc:  # a probe failure is not a reason to take over
        logger.debug("host-shm all-reduce: P2P probe failed (%s)", exc)
        return False


def _p2p_unavailable(world_size: int) -> bool:
    """Backwards-compatible helper: True when full-mesh P2P is unavailable."""
    return not _p2p_fully_connected(world_size)


def _detect_dual_nv12_islands(world_size: int) -> bool:
    """True when world_size==4 has two P2P islands (0,1) and (2,3) with no
    cross-island P2P (e.g. dual-socket Xeon + dual NV12 CMP 170HX)."""
    if world_size != 4:
        return False
    if os.environ.get("VLLM_HIER_AR_DISABLE", "0") == "1":
        return False
    try:
        v = [current_platform.logical_device_id_to_visible_device_id(i) for i in range(4)]
        i0 = (torch.cuda.can_device_access_peer(v[0], v[1])
              and torch.cuda.can_device_access_peer(v[1], v[0]))
        i1 = (torch.cuda.can_device_access_peer(v[2], v[3])
              and torch.cuda.can_device_access_peer(v[3], v[2]))
        cross = torch.cuda.can_device_access_peer(v[0], v[2])
        return bool(i0 and i1 and not cross)
    except Exception as exc:
        logger.debug("host-shm all-reduce: dual-island probe failed (%s)", exc)
        return False


HIER_IPC_HEADER_BYTES = 192 * 1024
HIER_MAX_CHUNKS = 16
# >>> HIER_V9_COAL_V2:py_consts BEGIN
HIER_V9_COAL_MAX_BLOCKS = 64
# <<< HIER_V9_COAL_V2:py_consts END

HIER_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>
#include <vector>

#define CUDA_CHECK(expr)                                                      \
  do {                                                                        \
    cudaError_t _e = (expr);                                                  \
    TORCH_CHECK(_e == cudaSuccess, "CUDA error: ", cudaGetErrorString(_e));   \
  } while (0)

#define CU_CHECK(expr)                                                        \
  do {                                                                        \
    CUresult _r = (expr);                                                     \
    if (_r != CUDA_SUCCESS) {                                                 \
      const char* _s = nullptr;                                               \
      cuGetErrorString(_r, &_s);                                              \
      TORCH_CHECK(false, "CU error: ", _s ? _s : "unknown");                  \
    }                                                                         \
  } while (0)

namespace hiernv12 {

constexpr int MAX_BLOCKS = 32;
constexpr int MAX_CHUNKS = 16;
// >>> HIER_V9_COAL_V2:consts BEGIN
constexpr int V9_COAL_MAX_BLOCKS = 64;
// <<< HIER_V9_COAL_V2:consts END
constexpr int MAX_FD_TILES = 4;
constexpr int64_t HEADER_BYTES = 256 * 1024;
constexpr int64_t IPC_HEADER_BYTES = 192 * 1024;

struct alignas(128) Flag {
  uint32_t v;
  uint32_t pad[31];
};

struct HostHeader {
  Flag flat_arrive[2][4];
  Flag h1_ch0[2][MAX_BLOCKS];
  Flag h1_ch1[2][MAX_BLOCKS];
  Flag pipe_arr_ch0[2][MAX_CHUNKS];
  Flag pipe_arr_ch1[2][MAX_CHUNKS];
  Flag pipe_done_ch0[2][MAX_CHUNKS];
  Flag pipe_done_ch1[2][MAX_CHUNKS];
  Flag memop_arr_ch0[2][MAX_CHUNKS];
  Flag memop_arr_ch1[2][MAX_CHUNKS];
  Flag memop_done_ch0[2][MAX_CHUNKS];
  Flag memop_done_ch1[2][MAX_CHUNKS];
  Flag ag_flat_arr[2][4];
  Flag ag_ch0[2];
  Flag ag_ch1[2];
  Flag ag_done_ch0[2];
  Flag ag_done_ch1[2];
  Flag err[4];
  // HierNv12 v7 isolated flag banks (placed after err[4] to preserve err_offset)
  Flag flat_v7_arrive[2][4];
  Flag h1_i8_ch0[2][MAX_BLOCKS];
  Flag h1_i8_ch1[2][MAX_BLOCKS];
  Flag h1_fd_ch0[2][MAX_BLOCKS][MAX_FD_TILES];
  Flag h1_fd_ch1[2][MAX_BLOCKS][MAX_FD_TILES];
  Flag h1_bfd_ch0[2][16][MAX_FD_TILES];
  Flag h1_bfd_ch1[2][16][MAX_FD_TILES];
  // HierNv12 v8 multi-CTA 1-shot flat (grid=M<=16, 640 threads, 0-spill)
  Flag flat_v8_arrive[2][16][4];
  // >>> HIER_V9_EXT:host_flags BEGIN
  // Track #3: ag_h1 cross-island same-channel host barrier banks.
  // Placed after all existing fields so err[4] and other offsets are unchanged.
  Flag ag_h1_ch0[2][MAX_BLOCKS];
  Flag ag_h1_ch1[2][MAX_BLOCKS];
  // <<< HIER_V9_EXT:host_flags END
  // >>> HIER_V9_COAL_V2:host_flags BEGIN
  Flag v9_coal_ch0[2][V9_COAL_MAX_BLOCKS];
  Flag v9_coal_ch1[2][V9_COAL_MAX_BLOCKS];
  // <<< HIER_V9_COAL_V2:host_flags END
};
static_assert(sizeof(HostHeader) <= HEADER_BYTES, "HostHeader too large");

struct IpcHeader {
  Flag in_ready[2][MAX_BLOCKS];
  Flag out_ready[2][MAX_BLOCKS];
  Flag rs_ready[2][MAX_BLOCKS];
  Flag ag_ready[2][MAX_BLOCKS];
  Flag ag_out[2][MAX_BLOCKS];
  Flag i8_in_ready[2][MAX_BLOCKS];
  Flag i8_out_ready[2][MAX_BLOCKS];
  Flag fd_in_ready[2][MAX_BLOCKS];
  Flag fd_out_ready[2][MAX_BLOCKS];
  Flag bfd_in_ready[2][16];
  Flag bfd_out_ready[2][16];
  // Track C: HierNv12 v9 cross-island AllGather barrier.  AG_INT8 banks
  // `ag_ready` against its own sequence counters, so a v9 generation could
  // alias a stale AG value there; `rs_ready` is v9's first barrier.
  Flag v9_ag[2][MAX_BLOCKS];
  // >>> HIER_V9_EXT:ipc_flags BEGIN
  // Track #3: zero-VRAM ag_h1 ping-pong interval banks (added after v9_ag).
  Flag ag_h1_nv12[2][MAX_BLOCKS];
  Flag ag_h1_done[2][MAX_BLOCKS];
  // <<< HIER_V9_EXT:ipc_flags END
  // >>> HIER_V9_COAL_V2:ipc_flags BEGIN
  Flag v9_coal_rs[2][V9_COAL_MAX_BLOCKS];
  Flag v9_coal_ag[2][V9_COAL_MAX_BLOCKS];
  // <<< HIER_V9_COAL_V2:ipc_flags END
};
static_assert(sizeof(IpcHeader) <= IPC_HEADER_BYTES, "IpcHeader too large");

template <typename T, int N>
struct __align__(sizeof(T) * N) Vec {
  T d[N];
};

__device__ __forceinline__ float up(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float up(float x) { return x; }
__device__ __forceinline__ void down(float x, __nv_bfloat16* o) { *o = __float2bfloat16(x); }
__device__ __forceinline__ void down(float x, float* o) { *o = x; }

__device__ __forceinline__ void st_rel(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%1], %0;" ::"r"(v), "l"(p) : "memory");
}

__device__ __forceinline__ uint32_t ld_acq(uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

template <typename V>
__device__ __forceinline__ void st_cg_16(V* dst, const V& v) {
  const uint4 u = *reinterpret_cast<const uint4*>(&v);
  asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(dst), "r"(u.x), "r"(u.y), "r"(u.z), "r"(u.w) : "memory");
}

__device__ __forceinline__ void st_cg_8(void* dst, uint2 u) {
  asm volatile("st.global.cg.v2.u32 [%0], {%1, %2};"
               :: "l"(dst), "r"(u.x), "r"(u.y) : "memory");
}

__device__ __forceinline__ void st_cg_2(void* dst, uint16_t v) {
  asm volatile("st.global.cg.u16 [%0], %1;" :: "l"(dst), "h"(v) : "memory");
}

__device__ __forceinline__ void st_cg_4(void* dst, uint32_t v) {
  asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(dst), "r"(v) : "memory");
}

__device__ __forceinline__ void st_rel_cta_shared(uint32_t* p, uint32_t v) {
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("st.release.cta.shared.u32 [%0], %1;" :: "r"(saddr), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_acq_cta_shared(const uint32_t* p) {
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  uint32_t v;
  asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(v) : "r"(saddr) : "memory");
  return v;
}

struct __align__(16) BF16x8 {
  __nv_bfloat162 p[4];
};

__device__ __forceinline__ BF16x8 add_bf16x8(const BF16x8& a, const BF16x8& b) {
  BF16x8 o;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float2 fa = __bfloat1622float2(a.p[k]);
    float2 fb = __bfloat1622float2(b.p[k]);
    o.p[k] = __float22bfloat162_rn(make_float2(fa.x + fb.x, fa.y + fb.y));
  }
  return o;
}

__device__ __forceinline__ BF16x8 add4_bf16x8(const BF16x8& v0, const BF16x8& v1,
                                              const BF16x8& v2, const BF16x8& v3) {
  BF16x8 o;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float2 f0 = __bfloat1622float2(v0.p[k]);
    float2 f1 = __bfloat1622float2(v1.p[k]);
    float2 f2 = __bfloat1622float2(v2.p[k]);
    float2 f3 = __bfloat1622float2(v3.p[k]);
    o.p[k] = __float22bfloat162_rn(make_float2(
        ((f0.x + f1.x) + f2.x) + f3.x,
        ((f0.y + f1.y) + f2.y) + f3.y));
  }
  return o;
}

__device__ __forceinline__ bool spin_eq_tight(uint32_t* f, uint32_t gen,
                                              unsigned long long spin_cycles) {
  const long long t0 = clock64();
  while (ld_acq(f) != gen) {
    if ((unsigned long long)(clock64() - t0) > spin_cycles) {
      return true;
    }
  }
  return false;
}

__device__ __forceinline__ bool spin_eq(uint32_t* f, uint32_t gen,
                                        unsigned long long spin_cycles) {
  const long long t0 = clock64();
  while (ld_acq(f) != gen) {
    if ((unsigned long long)(clock64() - t0) > spin_cycles) {
      return true;
    }
#if __CUDA_ARCH__ >= 700
    __nanosleep(16);
#endif
  }
  return false;
}

__device__ __forceinline__ bool spin_eq_h2(uint32_t* f, uint32_t gen,
                                           unsigned long long spin_cycles) {
  const long long t0 = clock64();
  while (ld_acq(f) != gen) {
    if ((unsigned long long)(clock64() - t0) > spin_cycles) {
      return true;
    }
#if __CUDA_ARCH__ >= 700
    __nanosleep(256);
#endif
  }
  return false;
}

__device__ __forceinline__ void record_err(HostHeader* h, int rank, uint32_t gen) {
  if (threadIdx.x == 0) {
    h->err[rank].v = gen | 0x80000000u;
  }
}

__device__ __forceinline__ void advance_seq_all(
    uint32_t* __restrict__ seq, int b, int nb, int tid, uint32_t gen) {
  if (tid == 0) seq[b] = gen;
  if (b == 0 && tid >= nb && tid < V9_COAL_MAX_BLOCKS) seq[tid] = gen;
}
// >>> HIER_V9_COAL_V2:advance_seq_v9 BEGIN
__device__ __forceinline__ void advance_seq_v9(
    uint32_t* __restrict__ seq, int b, int nb, int tid, uint32_t gen,
    int seq_len) {
  if (tid == 0) seq[b] = gen;
  if (b == 0 && tid >= nb && tid < V9_COAL_MAX_BLOCKS && tid < seq_len) {
    seq[tid] = gen;
  }
}

inline int hier_v9_cap_seq_len(int64_t numel) {
  return static_cast<int>(
      (numel < V9_COAL_MAX_BLOCKS) ? numel : V9_COAL_MAX_BLOCKS);
}
// <<< HIER_V9_COAL_V2:advance_seq_v9 END

template <typename T, int N>
__global__ void __launch_bounds__(512, 2)
flat_oneshot_4(const Vec<T, N>* __restrict__ inp,
               Vec<T, N>* __restrict__ out,
               uint8_t* __restrict__ local_ipc,
               uint8_t* __restrict__ peer_ipc,
               uint8_t* __restrict__ host0,
               uint8_t* __restrict__ host1,
               uint32_t* __restrict__ seq_flat,
               int rank,
               int64_t nunits,
               int64_t flat_slot_bytes,
               unsigned long long spin_cycles) {
  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  const uint32_t gen = seq_flat[0] + 1u;
  const int p = static_cast<int>(gen & 1u);

  HostHeader* h0 = reinterpret_cast<HostHeader*>(host0);
  const int island = rank >> 1;
  const int local_idx = rank & 1;
  uint8_t* my_seg = (island == 0) ? host0 : host1;
  uint8_t* peer_seg = (island == 0) ? host1 : host0;
  Vec<T, N>* mine = reinterpret_cast<Vec<T, N>*>(
      my_seg + HEADER_BYTES + static_cast<int64_t>(p * 2 + local_idx) * flat_slot_bytes);
  Vec<T, N>* dst_nv12 = reinterpret_cast<Vec<T, N>*>(
      peer_ipc + IPC_HEADER_BYTES + static_cast<int64_t>(p) * flat_slot_bytes);

  for (int64_t i = tid; i < nunits; i += nt) {
    Vec<T, N> v = inp[i];
    st_cg_16(&mine[i], v);
    st_cg_16(&dst_nv12[i], v);
  }

  __shared__ int aborted;
  if (tid == 0) aborted = 0;
  __syncthreads();
  // st.global.cg bypasses L1 into L2/NVLink/PCIe; BAR.SYNC + st.release.sys
  // emits a single MEMBAR.ALL.SYS + ERRBAR + STG.E.STRONG.SYS on sm_80.
  if (tid == 0) st_rel(&h0->flat_arrive[p][rank].v, gen);
  if (tid < 4 && tid != rank) {
    if (spin_eq(&h0->flat_arrive[p][tid].v, gen, spin_cycles)) {
      aborted = 1;
    }
  }
  __syncthreads();
  if (aborted) {
    record_err(h0, rank, gen);
    if (tid == 0) seq_flat[0] = gen;
    return;
  }

  const Vec<T, N>* src_partner = reinterpret_cast<const Vec<T, N>*>(
      local_ipc + IPC_HEADER_BYTES + static_cast<int64_t>(p) * flat_slot_bytes);
  const Vec<T, N>* src_peer0 = reinterpret_cast<const Vec<T, N>*>(
      peer_seg + HEADER_BYTES + static_cast<int64_t>(p * 2 + 0) * flat_slot_bytes);
  const Vec<T, N>* src_peer1 = reinterpret_cast<const Vec<T, N>*>(
      peer_seg + HEADER_BYTES + static_cast<int64_t>(p * 2 + 1) * flat_slot_bytes);

  const Vec<T, N>* s0 = (island == 0) ? ((local_idx == 0) ? inp : src_partner) : src_peer0;
  const Vec<T, N>* s1 = (island == 0) ? ((local_idx == 1) ? inp : src_partner) : src_peer1;
  const Vec<T, N>* s2 = (island == 1) ? ((local_idx == 0) ? inp : src_partner) : src_peer0;
  const Vec<T, N>* s3 = (island == 1) ? ((local_idx == 1) ? inp : src_partner) : src_peer1;

  for (int64_t i = tid; i < nunits; i += nt) {
    Vec<T, N> v0 = s0[i];
    Vec<T, N> v1 = s1[i];
    Vec<T, N> v2 = s2[i];
    Vec<T, N> v3 = s3[i];
    Vec<T, N> o;
#pragma unroll
    for (int k = 0; k < N; ++k) {
      float acc = ((up(v0.d[k]) + up(v1.d[k])) + up(v2.d[k])) + up(v3.d[k]);
      down(acc, &o.d[k]);
    }
    out[i] = o;
  }
  if (tid == 0) seq_flat[0] = gen;
}

template <typename T, int N>
__global__ void __launch_bounds__(1024, 1)
hier_striped_zc(const Vec<T, N>* __restrict__ inp,
                Vec<T, N>* __restrict__ out,
                uint8_t* __restrict__ local_ipc,
                uint8_t* __restrict__ peer_ipc,
                uint8_t* __restrict__ my_host,
                uint8_t* __restrict__ peer_host,
                uint32_t* __restrict__ seq_h1,
                int rank,
                int64_t nunits,
                int64_t split_u,
                int64_t ipc_h1_base,
                int64_t ipc_slot_bytes,
                int64_t h1_base_off,
                int64_t h1_slot_bytes,
                unsigned long long spin_cycles) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq_h1[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int island = rank >> 1;
  const int is_ch0 = rank & 1;

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);
  HostHeader* phh = reinterpret_cast<HostHeader*>(peer_host);

  const int64_t send_off = is_ch0 ? split_u : 0;
  const int64_t send_len = is_ch0 ? (nunits - split_u) : split_u;
  const int64_t my_off = is_ch0 ? 0 : split_u;
  const int64_t my_len = is_ch0 ? split_u : (nunits - split_u);

  const int64_t s_per = (send_len + nb - 1) / nb;
  const int64_t s_lo = static_cast<int64_t>(b) * s_per;
  const int64_t s_hi = (s_lo + s_per) < send_len ? (s_lo + s_per) : send_len;
  Vec<T, N>* dst_in = reinterpret_cast<Vec<T, N>*>(
      peer_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  for (int64_t i = s_lo + tid; i < s_hi; i += nt) {
    st_cg_16(&dst_in[i], inp[send_off + i]);
  }

  __shared__ int aborted;
  if (tid == 0) aborted = 0;
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->in_ready[p][b].v, gen);
    if (spin_eq(&lh->in_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_all(seq_h1, b, nb, tid, gen);
    return;
  }

  const Vec<T, N>* src_in = reinterpret_cast<const Vec<T, N>*>(
      local_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  const int64_t m_per = (my_len + nb - 1) / nb;
  const int64_t m_lo = static_cast<int64_t>(b) * m_per;
  const int64_t m_hi = (m_lo + m_per) < my_len ? (m_lo + m_per) : my_len;

  const int64_t h_off = h1_base_off + static_cast<int64_t>(p * 2 + is_ch0) * h1_slot_bytes;
  Vec<T, N>* my_hbuf = reinterpret_cast<Vec<T, N>*>(my_host + h_off);
  for (int64_t i = m_lo + tid; i < m_hi; i += nt) {
    Vec<T, N> vp = src_in[i];
    Vec<T, N> vl = inp[my_off + i];
    Vec<T, N> s;
#pragma unroll
    for (int k = 0; k < N; ++k) down(up(vp.d[k]) + up(vl.d[k]), &s.d[k]);
    st_cg_16(&my_hbuf[i], s);
  }

  __syncthreads();
  if (tid == 0) {
    Flag* mf = is_ch0 ? &mhh->h1_ch0[p][b] : &mhh->h1_ch1[p][b];
    Flag* pf = is_ch0 ? &phh->h1_ch0[p][b] : &phh->h1_ch1[p][b];
    st_rel(&mf->v, gen);
    if (spin_eq(&pf->v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_all(seq_h1, b, nb, tid, gen);
    return;
  }

  const Vec<T, N>* peer_hbuf = reinterpret_cast<const Vec<T, N>*>(peer_host + h_off);
  Vec<T, N>* dst_out = reinterpret_cast<Vec<T, N>*>(
      peer_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);
  for (int64_t i = m_lo + tid; i < m_hi; i += nt) {
    Vec<T, N> vp = src_in[i];
    Vec<T, N> vl = inp[my_off + i];
    Vec<T, N> phv = peer_hbuf[i];
    Vec<T, N> o;
#pragma unroll
    for (int k = 0; k < N; ++k) {
      T local_t;
      down(up(vp.d[k]) + up(vl.d[k]), &local_t);
      float fm = up(local_t);
      float fp = up(phv.d[k]);
      float tot = (island == 0) ? (fm + fp) : (fp + fm);
      down(tot, &o.d[k]);
    }
    out[my_off + i] = o;
    st_cg_16(&dst_out[i], o);
  }

  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->out_ready[p][b].v, gen);
    if (spin_eq(&lh->out_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_all(seq_h1, b, nb, tid, gen);
    return;
  }

  const Vec<T, N>* src_out = reinterpret_cast<const Vec<T, N>*>(
      local_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);
  for (int64_t i = s_lo + tid; i < s_hi; i += nt) {
    out[send_off + i] = src_out[i];
  }
  advance_seq_all(seq_h1, b, nb, tid, gen);
}

// =========================================================================
// HierNv12 v7 Kernels (0-spill, sm_80 verified, rank_bit_diff == 0)
// =========================================================================

// v7 FLAT (<= 16 KiB BF16, M=1 decode): 0-spill scalar reg cache, NUMA-local flags,
// L1-coalesced peer reads, BF162 vector math, tight spin.
__global__ void __launch_bounds__(640, 2)
flat_oneshot_4_v7(const BF16x8* __restrict__ inp,
                  BF16x8* __restrict__ out,
                  uint8_t* __restrict__ local_ipc,
                  uint8_t* __restrict__ peer_ipc,
                  uint8_t* __restrict__ host0,
                  uint8_t* __restrict__ host1,
                  uint32_t* __restrict__ seq_flat_v7,
                  int rank,
                  int64_t nunits,
                  int64_t ipc_flat_base,
                  int64_t host_flat_base,
                  int64_t flat_slot_bytes,
                  unsigned long long spin_cycles) {
  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  const uint32_t gen = seq_flat_v7[0] + 1u;
  const int p = static_cast<int>(gen & 1u);

  const int island = rank >> 1;
  const int local_idx = rank & 1;
  uint8_t* my_seg = (island == 0) ? host0 : host1;
  uint8_t* peer_seg = (island == 0) ? host1 : host0;
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_seg);
  HostHeader* phh = reinterpret_cast<HostHeader*>(peer_seg);

  BF16x8* mine = reinterpret_cast<BF16x8*>(
      my_seg + host_flat_base + static_cast<int64_t>(p * 2 + local_idx) * flat_slot_bytes);
  BF16x8* dst_nv12 = reinterpret_cast<BF16x8*>(
      peer_ipc + ipc_flat_base + static_cast<int64_t>(p) * flat_slot_bytes);

  BF16x8 v_first;
  if (tid < nunits) {
    v_first = inp[tid];
    st_cg_16(&mine[tid], v_first);
    st_cg_16(&dst_nv12[tid], v_first);
  }
  for (int64_t i = tid + nt; i < nunits; i += nt) {
    BF16x8 v = inp[i];
    st_cg_16(&mine[i], v);
    st_cg_16(&dst_nv12[i], v);
  }

  __shared__ int aborted;
  if (tid == 0) aborted = 0;
  __syncthreads();
  if (tid == 0) st_rel(&mhh->flat_v7_arrive[p][rank].v, gen);
  if (tid < 4 && tid != rank) {
    uint32_t* flag_ptr = ((tid >> 1) == island)
        ? &mhh->flat_v7_arrive[p][tid].v
        : &phh->flat_v7_arrive[p][tid].v;
    if (spin_eq_tight(flag_ptr, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    if (tid == 0) seq_flat_v7[0] = gen;
    return;
  }

  const BF16x8* src_partner = reinterpret_cast<const BF16x8*>(
      local_ipc + ipc_flat_base + static_cast<int64_t>(p) * flat_slot_bytes);
  const BF16x8* src_peer0 = reinterpret_cast<const BF16x8*>(
      peer_seg + host_flat_base + static_cast<int64_t>(p * 2 + 0) * flat_slot_bytes);
  const BF16x8* src_peer1 = reinterpret_cast<const BF16x8*>(
      peer_seg + host_flat_base + static_cast<int64_t>(p * 2 + 1) * flat_slot_bytes);

  if (tid < nunits) {
    BF16x8 v_part = src_partner[tid];
    BF16x8 v_r0 = src_peer0[tid];
    BF16x8 v_r1 = src_peer1[tid];
    BF16x8 v0 = (island == 0) ? ((local_idx == 0) ? v_first : v_part) : v_r0;
    BF16x8 v1 = (island == 0) ? ((local_idx == 1) ? v_first : v_part) : v_r1;
    BF16x8 v2 = (island == 1) ? ((local_idx == 0) ? v_first : v_part) : v_r0;
    BF16x8 v3 = (island == 1) ? ((local_idx == 1) ? v_first : v_part) : v_r1;
    out[tid] = add4_bf16x8(v0, v1, v2, v3);
  }
  for (int64_t i = tid + nt; i < nunits; i += nt) {
    BF16x8 v_self = inp[i];
    BF16x8 v_part = src_partner[i];
    BF16x8 v_r0 = src_peer0[i];
    BF16x8 v_r1 = src_peer1[i];
    BF16x8 v0 = (island == 0) ? ((local_idx == 0) ? v_self : v_part) : v_r0;
    BF16x8 v1 = (island == 0) ? ((local_idx == 1) ? v_self : v_part) : v_r1;
    BF16x8 v2 = (island == 1) ? ((local_idx == 0) ? v_self : v_part) : v_r0;
    BF16x8 v3 = (island == 1) ? ((local_idx == 1) ? v_self : v_part) : v_r1;
    out[i] = add4_bf16x8(v0, v1, v2, v3);
  }
  if (tid == 0) seq_flat_v7[0] = gen;
}

// v8 FLAT multi-CTA (M=1..16 rows of 5120 BF16, 10..160 KiB): 1 CTA/row (640 threads),
// 0-spill, NUMA-local per-row flags, 1 barrier, bit-exact canonical reduction (bd=0).
__global__ void __launch_bounds__(640, 2)
flat_oneshot_4_v8(const BF16x8* __restrict__ inp,
                  BF16x8* __restrict__ out,
                  uint8_t* __restrict__ local_ipc,
                  uint8_t* __restrict__ peer_ipc,
                  uint8_t* __restrict__ host0,
                  uint8_t* __restrict__ host1,
                  uint32_t* __restrict__ seq_flat_v8,
                  int rank,
                  int64_t ipc_flat_base,
                  int64_t host_flat_base,
                  int64_t flat_slot_bytes,
                  unsigned long long spin_cycles) {
  constexpr int ROW_UNITS = 640; // 5120 BF16 / 8
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t idx = static_cast<int64_t>(row) * ROW_UNITS + tid;
  const uint32_t gen = seq_flat_v8[row] + 1u;
  const int p = static_cast<int>(gen & 1u);

  const int island = rank >> 1;
  const int local_idx = rank & 1;
  uint8_t* my_seg = (island == 0) ? host0 : host1;
  uint8_t* peer_seg = (island == 0) ? host1 : host0;
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_seg);
  HostHeader* phh = reinterpret_cast<HostHeader*>(peer_seg);

  BF16x8* mine = reinterpret_cast<BF16x8*>(
      my_seg + host_flat_base + static_cast<int64_t>(p * 2 + local_idx) * flat_slot_bytes);
  BF16x8* dst_nv12 = reinterpret_cast<BF16x8*>(
      peer_ipc + ipc_flat_base + static_cast<int64_t>(p) * flat_slot_bytes);

  const BF16x8 v_self = inp[idx];
  st_cg_16(&mine[idx], v_self);
  st_cg_16(&dst_nv12[idx], v_self);

  __shared__ int aborted;
  if (tid == 0) aborted = 0;
  __syncthreads();

  if (tid == 0) st_rel(&mhh->flat_v8_arrive[p][row][rank].v, gen);
  if (tid < 4 && tid != rank) {
    uint32_t* fptr = ((tid >> 1) == island)
        ? &mhh->flat_v8_arrive[p][row][tid].v
        : &phh->flat_v8_arrive[p][row][tid].v;
    if (spin_eq(fptr, gen, spin_cycles)) atomicExch(&aborted, 1);
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    if (tid == 0) seq_flat_v8[row] = gen;
    return;
  }

  const BF16x8* src_partner = reinterpret_cast<const BF16x8*>(
      local_ipc + ipc_flat_base + static_cast<int64_t>(p) * flat_slot_bytes);
  const BF16x8* src_peer0 = reinterpret_cast<const BF16x8*>(
      peer_seg + host_flat_base + static_cast<int64_t>(p * 2 + 0) * flat_slot_bytes);
  const BF16x8* src_peer1 = reinterpret_cast<const BF16x8*>(
      peer_seg + host_flat_base + static_cast<int64_t>(p * 2 + 1) * flat_slot_bytes);

  const BF16x8 v_part = src_partner[idx];
  const BF16x8 v_r0 = src_peer0[idx];
  const BF16x8 v_r1 = src_peer1[idx];
  const BF16x8 v0 = (island == 0) ? ((local_idx == 0) ? v_self : v_part) : v_r0;
  const BF16x8 v1 = (island == 0) ? ((local_idx == 1) ? v_self : v_part) : v_r1;
  const BF16x8 v2 = (island == 1) ? ((local_idx == 0) ? v_self : v_part) : v_r0;
  const BF16x8 v3 = (island == 1) ? ((local_idx == 1) ? v_self : v_part) : v_r1;
  out[idx] = add4_bf16x8(v0, v1, v2, v3);
  if (tid == 0) seq_flat_v8[row] = gen;
}

// v7 H1_INT8 (single-kernel zero-copy per-32 block symmetric INT8, bd=0, 0-spill)
__global__ void __launch_bounds__(1024, 1)
hier_striped_int8_v7(const BF16x8* __restrict__ inp,
                     BF16x8* __restrict__ out,
                     uint8_t* __restrict__ local_q_scratch,
                     uint8_t* __restrict__ local_ipc,
                     uint8_t* __restrict__ peer_ipc,
                     uint8_t* __restrict__ my_host,
                     uint8_t* __restrict__ peer_host,
                     uint32_t* __restrict__ seq_h1_i8,
                     int rank,
                     int64_t nunits,
                     int64_t split_u,
                     int64_t ipc_h1_base,
                     int64_t ipc_slot_bytes,
                     int64_t h1_base_off,
                     int64_t h1_slot_bytes,
                     unsigned long long spin_cycles) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq_h1_i8[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int island = rank >> 1;
  const int is_ch0 = rank & 1;

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);
  HostHeader* phh = reinterpret_cast<HostHeader*>(peer_host);

  const int64_t send_off = is_ch0 ? split_u : 0;
  const int64_t send_len = is_ch0 ? (nunits - split_u) : split_u;
  const int64_t my_off = is_ch0 ? 0 : split_u;
  const int64_t my_len = is_ch0 ? split_u : (nunits - split_u);

  const int64_t n_sb_s = send_len >> 5;
  const int64_t sb_s_per = (n_sb_s + nb - 1) / nb;
  const int64_t s_lo = (static_cast<int64_t>(b) * sb_s_per) << 5;
  const int64_t s_hi_raw = (static_cast<int64_t>(b + 1) * sb_s_per) << 5;
  const int64_t s_hi = s_hi_raw < send_len ? s_hi_raw : send_len;
  BF16x8* dst_in = reinterpret_cast<BF16x8*>(
      peer_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  for (int64_t i = s_lo + tid; i < s_hi; i += nt) {
    st_cg_16(&dst_in[i], inp[send_off + i]);
  }

  __shared__ int aborted;
  if (tid == 0) aborted = 0;
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->i8_in_ready[p][b].v, gen);
    if (spin_eq_tight(&lh->i8_in_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_all(seq_h1_i8, b, nb, tid, gen);
    return;
  }

  const BF16x8* src_in = reinterpret_cast<const BF16x8*>(
      local_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  const int64_t n_sb = my_len >> 5;
  const int64_t sb_per = (n_sb + nb - 1) / nb;
  const int64_t sb_lo = static_cast<int64_t>(b) * sb_per;
  const int64_t sb_hi = (sb_lo + sb_per) < n_sb ? (sb_lo + sb_per) : n_sb;

  const int warp_in_blk = tid >> 5;
  const int warps_per_blk = nt >> 5;
  const int lane = tid & 31;

  const int64_t h_off = h1_base_off + static_cast<int64_t>(p * 2 + is_ch0) * h1_slot_bytes;
  uint8_t* my_qh = my_host + h_off;
  const uint8_t* peer_qh = peer_host + h_off;

  for (int64_t sb = sb_lo + warp_in_blk; sb < sb_hi; sb += warps_per_blk) {
    const int64_t i = (sb << 5) + lane;
    BF16x8 vp = src_in[i];
    BF16x8 vl = inp[my_off + i];
    float f[8];
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 fp = __bfloat1622float2(vp.p[k]);
      float2 fl = __bfloat1622float2(vl.p[k]);
      float v0 = fp.x + fl.x;
      float v1 = fp.y + fl.y;
      f[2 * k] = v0;
      f[2 * k + 1] = v1;
      amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    const __half sc_h = __float2half((amax > 1e-12f) ? (amax / 127.0f) : 0.0f);

    uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int q0 = max(-127, min(127, __float2int_rn(f[k] * inv_sc)));
      int q1 = max(-127, min(127, __float2int_rn(f[k + 4] * inv_sc)));
      w0 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) << (k * 8);
      w1 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << (k * 8);
    }
    uint8_t* h_sb = my_qh + sb * 272;
    uint8_t* l_sb = local_q_scratch + sb * 272;
    uint2 qw = make_uint2(w0, w1);
    st_cg_8(&reinterpret_cast<uint2*>(h_sb)[lane], qw);
    reinterpret_cast<uint2*>(l_sb)[lane] = qw;
    if ((lane & 3) == 0) {
      st_cg_2(&reinterpret_cast<uint16_t*>(h_sb + 256)[lane >> 2], __half_as_ushort(sc_h));
      reinterpret_cast<__half*>(l_sb + 256)[lane >> 2] = sc_h;
    }
  }

  __syncthreads();
  if (tid == 0) {
    Flag* mf = is_ch0 ? &mhh->h1_i8_ch0[p][b] : &mhh->h1_i8_ch1[p][b];
    Flag* pf = is_ch0 ? &phh->h1_i8_ch0[p][b] : &phh->h1_i8_ch1[p][b];
    st_rel(&mf->v, gen);
    if (spin_eq_tight(&pf->v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_all(seq_h1_i8, b, nb, tid, gen);
    return;
  }

  BF16x8* dst_out = reinterpret_cast<BF16x8*>(
      peer_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);

  for (int64_t sb = sb_lo + warp_in_blk; sb < sb_hi; sb += warps_per_blk) {
    const int64_t i = (sb << 5) + lane;
    const uint8_t* l_sb = local_q_scratch + sb * 272;
    const uint8_t* p_sb = peer_qh + sb * 272;
    const uint2 lw = reinterpret_cast<const uint2*>(l_sb)[lane];
    const uint2 pw = reinterpret_cast<const uint2*>(p_sb)[lane];
    const float lsc = __half2float(reinterpret_cast<const __half*>(l_sb + 256)[lane >> 2]);
    const float psc = __half2float(reinterpret_cast<const __half*>(p_sb + 256)[lane >> 2]);

    BF16x8 o;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      uint32_t lu = (k == 0) ? lw.x : lw.y;
      uint32_t pu = (k == 0) ? pw.x : pw.y;
      float lm0 = static_cast<float>(static_cast<int8_t>(lu & 0xffu)) * lsc;
      float lm1 = static_cast<float>(static_cast<int8_t>((lu >> 8) & 0xffu)) * lsc;
      float lm2 = static_cast<float>(static_cast<int8_t>((lu >> 16) & 0xffu)) * lsc;
      float lm3 = static_cast<float>(static_cast<int8_t>((lu >> 24) & 0xffu)) * lsc;
      float pm0 = static_cast<float>(static_cast<int8_t>(pu & 0xffu)) * psc;
      float pm1 = static_cast<float>(static_cast<int8_t>((pu >> 8) & 0xffu)) * psc;
      float pm2 = static_cast<float>(static_cast<int8_t>((pu >> 16) & 0xffu)) * psc;
      float pm3 = static_cast<float>(static_cast<int8_t>((pu >> 24) & 0xffu)) * psc;
      float s0 = (island == 0) ? (lm0 + pm0) : (pm0 + lm0);
      float s1 = (island == 0) ? (lm1 + pm1) : (pm1 + lm1);
      float s2 = (island == 0) ? (lm2 + pm2) : (pm2 + lm2);
      float s3 = (island == 0) ? (lm3 + pm3) : (pm3 + lm3);
      o.p[2 * k] = __float22bfloat162_rn(make_float2(s0, s1));
      o.p[2 * k + 1] = __float22bfloat162_rn(make_float2(s2, s3));
    }
    out[my_off + i] = o;
    st_cg_16(&dst_out[i], o);
  }

  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->i8_out_ready[p][b].v, gen);
    if (spin_eq_tight(&lh->i8_out_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_all(seq_h1_i8, b, nb, tid, gen);
    return;
  }

  const BF16x8* src_out = reinterpret_cast<const BF16x8*>(
      local_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);
  for (int64_t i = s_lo + tid; i < s_hi; i += nt) {
    out[send_off + i] = src_out[i];
  }
  advance_seq_all(seq_h1_i8, b, nb, tid, gen);
}

// v7 H1_INT8_FD (warp-specialized full-duplex PCIe TX/RX INT8, 0-spill, bd=0)
__global__ void __launch_bounds__(1024, 1)
hier_striped_int8_fd_v7(const BF16x8* __restrict__ inp,
                        BF16x8* __restrict__ out,
                        uint8_t* __restrict__ local_q_scratch,
                        uint8_t* __restrict__ local_ipc,
                        uint8_t* __restrict__ peer_ipc,
                        uint8_t* __restrict__ my_host,
                        uint8_t* __restrict__ peer_host,
                        uint32_t* __restrict__ seq_h1_fd,
                        int rank,
                        int64_t nunits,
                        int64_t split_u,
                        int64_t ipc_h1_base,
                        int64_t ipc_slot_bytes,
                        int64_t h1_base_off,
                        int64_t h1_slot_bytes,
                        int ntiles,
                        unsigned long long spin_cycles) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq_h1_fd[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int island = rank >> 1;
  const int is_ch0 = rank & 1;

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);
  HostHeader* phh = reinterpret_cast<HostHeader*>(peer_host);

  const int64_t send_off = is_ch0 ? split_u : 0;
  const int64_t send_len = is_ch0 ? (nunits - split_u) : split_u;
  const int64_t my_off = is_ch0 ? 0 : split_u;
  const int64_t my_len = is_ch0 ? split_u : (nunits - split_u);

  const int64_t n_sb_s = send_len >> 5;
  const int64_t sb_s_per = (n_sb_s + nb - 1) / nb;
  const int64_t s_lo = (static_cast<int64_t>(b) * sb_s_per) << 5;
  const int64_t s_hi_raw = (static_cast<int64_t>(b + 1) * sb_s_per) << 5;
  const int64_t s_hi = s_hi_raw < send_len ? s_hi_raw : send_len;
  BF16x8* dst_in = reinterpret_cast<BF16x8*>(
      peer_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  for (int64_t i = s_lo + tid; i < s_hi; i += nt) {
    st_cg_16(&dst_in[i], inp[send_off + i]);
  }

  __shared__ int aborted;
  __shared__ uint32_t local_tile_done[MAX_FD_TILES];
  if (tid == 0) aborted = 0;
  if (tid < MAX_FD_TILES) local_tile_done[tid] = 0;
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->fd_in_ready[p][b].v, gen);
    if (spin_eq_tight(&lh->fd_in_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_all(seq_h1_fd, b, nb, tid, gen);
    return;
  }

  const BF16x8* src_in = reinterpret_cast<const BF16x8*>(
      local_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  const int64_t n_sb = my_len >> 5;
  const int64_t sb_per = (n_sb + nb - 1) / nb;
  const int64_t sb_lo = static_cast<int64_t>(b) * sb_per;
  const int64_t sb_hi = (sb_lo + sb_per) < n_sb ? (sb_lo + sb_per) : n_sb;
  const int64_t sb_cnt = (sb_hi > sb_lo) ? (sb_hi - sb_lo) : 0;

  const int64_t h_off = h1_base_off + static_cast<int64_t>(p * 2 + is_ch0) * h1_slot_bytes;
  uint8_t* my_qh = my_host + h_off;
  const uint8_t* peer_qh = peer_host + h_off;
  BF16x8* dst_out = reinterpret_cast<BF16x8*>(
      peer_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);

  const int T = ntiles;
  const int64_t t_per = (sb_cnt + T - 1) / T;
  const int half_nt = nt >> 1;
  const int lane = tid & 31;

  if (tid < half_nt) {
    const int pwarp = tid >> 5;
    for (int t = 0; t < T; ++t) {
      const int64_t lo = sb_lo + static_cast<int64_t>(t) * t_per;
      const int64_t hi = (lo + t_per) < sb_hi ? (lo + t_per) : sb_hi;
      for (int64_t sb = lo + pwarp; sb < hi; sb += 16) {
        const int64_t i = (sb << 5) + lane;
        BF16x8 vp = src_in[i];
        BF16x8 vl = inp[my_off + i];
        float f[8];
        float amax = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float2 fp = __bfloat1622float2(vp.p[k]);
          float2 fl = __bfloat1622float2(vl.p[k]);
          float v0 = fp.x + fl.x;
          float v1 = fp.y + fl.y;
          f[2 * k] = v0;
          f[2 * k + 1] = v1;
          amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        const __half sc_h = __float2half((amax > 1e-12f) ? (amax / 127.0f) : 0.0f);
        uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          int q0 = max(-127, min(127, __float2int_rn(f[k] * inv_sc)));
          int q1 = max(-127, min(127, __float2int_rn(f[k + 4] * inv_sc)));
          w0 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) << (k * 8);
          w1 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << (k * 8);
        }
        uint8_t* h_sb = my_qh + sb * 272;
        uint8_t* l_sb = local_q_scratch + sb * 272;
        uint2 qw = make_uint2(w0, w1);
        st_cg_8(&reinterpret_cast<uint2*>(h_sb)[lane], qw);
        reinterpret_cast<uint2*>(l_sb)[lane] = qw;
        if ((lane & 3) == 0) {
          reinterpret_cast<__half*>(h_sb + 256)[lane >> 2] = sc_h;
          reinterpret_cast<__half*>(l_sb + 256)[lane >> 2] = sc_h;
        }
      }
      asm volatile("bar.sync 1, 512;" ::: "memory");
      if (tid == 0) {
        __threadfence_block();
        st_rel_cta_shared(&local_tile_done[t], 1u);
        Flag* mf = is_ch0 ? &mhh->h1_fd_ch0[p][b][t] : &mhh->h1_fd_ch1[p][b][t];
        st_rel(&mf->v, gen);
      }
    }
  } else {
    const int ctid = tid - half_nt;
    const int cwarp = ctid >> 5;
    for (int t = 0; t < T; ++t) {
      const int64_t lo = sb_lo + static_cast<int64_t>(t) * t_per;
      const int64_t hi = (lo + t_per) < sb_hi ? (lo + t_per) : sb_hi;
      if (ctid == 0) {
        Flag* pf = is_ch0 ? &phh->h1_fd_ch0[p][b][t] : &phh->h1_fd_ch1[p][b][t];
        if (spin_eq_tight(&pf->v, gen, spin_cycles)) aborted = 1;
        while (!aborted && ld_acq_cta_shared(&local_tile_done[t]) == 0u) {}
      }
      asm volatile("bar.sync 2, 512;" ::: "memory");
      if (aborted) break;
      for (int64_t sb = lo + cwarp; sb < hi; sb += 16) {
        const int64_t i = (sb << 5) + lane;
        const uint8_t* l_sb = local_q_scratch + sb * 272;
        const uint8_t* p_sb = peer_qh + sb * 272;
        const uint2 lw = reinterpret_cast<const uint2*>(l_sb)[lane];
        const uint2 pw = reinterpret_cast<const uint2*>(p_sb)[lane];
        const float lsc = __half2float(reinterpret_cast<const __half*>(l_sb + 256)[lane >> 2]);
        const float psc = __half2float(reinterpret_cast<const __half*>(p_sb + 256)[lane >> 2]);
        BF16x8 o;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          uint32_t lu = (k == 0) ? lw.x : lw.y;
          uint32_t pu = (k == 0) ? pw.x : pw.y;
          float lm0 = static_cast<float>(static_cast<int8_t>(lu & 0xffu)) * lsc;
          float lm1 = static_cast<float>(static_cast<int8_t>((lu >> 8) & 0xffu)) * lsc;
          float lm2 = static_cast<float>(static_cast<int8_t>((lu >> 16) & 0xffu)) * lsc;
          float lm3 = static_cast<float>(static_cast<int8_t>((lu >> 24) & 0xffu)) * lsc;
          float pm0 = static_cast<float>(static_cast<int8_t>(pu & 0xffu)) * psc;
          float pm1 = static_cast<float>(static_cast<int8_t>((pu >> 8) & 0xffu)) * psc;
          float pm2 = static_cast<float>(static_cast<int8_t>((pu >> 16) & 0xffu)) * psc;
          float pm3 = static_cast<float>(static_cast<int8_t>((pu >> 24) & 0xffu)) * psc;
          float s0 = (island == 0) ? (lm0 + pm0) : (pm0 + lm0);
          float s1 = (island == 0) ? (lm1 + pm1) : (pm1 + lm1);
          float s2 = (island == 0) ? (lm2 + pm2) : (pm2 + lm2);
          float s3 = (island == 0) ? (lm3 + pm3) : (pm3 + lm3);
          o.p[2 * k] = __float22bfloat162_rn(make_float2(s0, s1));
          o.p[2 * k + 1] = __float22bfloat162_rn(make_float2(s2, s3));
        }
        out[my_off + i] = o;
        st_cg_16(&dst_out[i], o);
      }
    }
  }

  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_all(seq_h1_fd, b, nb, tid, gen);
    return;
  }

  if (tid == 0) {
    st_rel(&ph->fd_out_ready[p][b].v, gen);
    if (spin_eq_tight(&lh->fd_out_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_all(seq_h1_fd, b, nb, tid, gen);
    return;
  }

  const BF16x8* src_out = reinterpret_cast<const BF16x8*>(
      local_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);
  for (int64_t i = s_lo + tid; i < s_hi; i += nt) {
    out[send_off + i] = src_out[i];
  }
  advance_seq_all(seq_h1_fd, b, nb, tid, gen);
}

// v7 H1_BF16_FD (lossless BF16 warp-specialized full-duplex PCIe TX/RX, 0-spill, bd=0)
__global__ void __launch_bounds__(1024, 1)
hier_striped_bf16_fd_v7(const BF16x8* __restrict__ inp,
                        BF16x8* __restrict__ out,
                        BF16x8* __restrict__ local_scratch,
                        uint8_t* __restrict__ local_ipc,
                        uint8_t* __restrict__ peer_ipc,
                        uint8_t* __restrict__ my_host,
                        uint8_t* __restrict__ peer_host,
                        uint32_t* __restrict__ seq_h1_fd,
                        int rank,
                        int64_t nunits,
                        int64_t split_u,
                        int64_t ipc_h1_base,
                        int64_t ipc_slot_bytes,
                        int64_t h1_base_off,
                        int64_t h1_slot_bytes,
                        int ntiles,
                        unsigned long long spin_cycles) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq_h1_fd[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int island = rank >> 1;
  const int is_ch0 = rank & 1;

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);
  HostHeader* phh = reinterpret_cast<HostHeader*>(peer_host);

  const int64_t send_off = is_ch0 ? split_u : 0;
  const int64_t send_len = is_ch0 ? (nunits - split_u) : split_u;
  const int64_t my_off = is_ch0 ? 0 : split_u;
  const int64_t my_len = is_ch0 ? split_u : (nunits - split_u);

  const int64_t s_per = (send_len + nb - 1) / nb;
  const int64_t s_lo = static_cast<int64_t>(b) * s_per;
  const int64_t s_hi = (s_lo + s_per) < send_len ? (s_lo + s_per) : send_len;
  BF16x8* dst_in = reinterpret_cast<BF16x8*>(
      peer_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  for (int64_t i = s_lo + tid; i < s_hi; i += nt) {
    st_cg_16(&dst_in[i], inp[send_off + i]);
  }

  __shared__ int aborted;
  __shared__ uint32_t local_tile_done[MAX_FD_TILES];
  if (tid == 0) aborted = 0;
  if (tid < MAX_FD_TILES) local_tile_done[tid] = 0;
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->bfd_in_ready[p][b].v, gen);
    if (spin_eq_tight(&lh->bfd_in_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_all(seq_h1_fd, b, nb, tid, gen);
    return;
  }

  const BF16x8* src_in = reinterpret_cast<const BF16x8*>(
      local_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  const int64_t m_per = (my_len + nb - 1) / nb;
  const int64_t m_lo = static_cast<int64_t>(b) * m_per;
  const int64_t m_hi = (m_lo + m_per) < my_len ? (m_lo + m_per) : my_len;
  const int64_t m_cnt = (m_hi > m_lo) ? (m_hi - m_lo) : 0;

  const int64_t h_off = h1_base_off + static_cast<int64_t>(p * 2 + is_ch0) * h1_slot_bytes;
  BF16x8* my_hbuf = reinterpret_cast<BF16x8*>(my_host + h_off);
  const BF16x8* peer_hbuf = reinterpret_cast<const BF16x8*>(peer_host + h_off);
  BF16x8* dst_out = reinterpret_cast<BF16x8*>(
      peer_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);

  const int T = ntiles;
  const int64_t t_per = (m_cnt + T - 1) / T;
  const int half_nt = nt >> 1;

  if (tid < half_nt) {
    for (int t = 0; t < T; ++t) {
      const int64_t lo = m_lo + static_cast<int64_t>(t) * t_per;
      const int64_t hi = (lo + t_per) < m_hi ? (lo + t_per) : m_hi;
      for (int64_t i = lo + tid; i < hi; i += half_nt) {
        BF16x8 s = add_bf16x8(src_in[i], inp[my_off + i]);
        local_scratch[i] = s;
        st_cg_16(&my_hbuf[i], s);
      }
      asm volatile("bar.sync 1, 512;" ::: "memory");
      if (tid == 0) {
        __threadfence_block();
        st_rel_cta_shared(&local_tile_done[t], 1u);
        Flag* mf = is_ch0 ? &mhh->h1_bfd_ch0[p][b][t] : &mhh->h1_bfd_ch1[p][b][t];
        st_rel(&mf->v, gen);
      }
    }
  } else {
    const int ctid = tid - half_nt;
    for (int t = 0; t < T; ++t) {
      const int64_t lo = m_lo + static_cast<int64_t>(t) * t_per;
      const int64_t hi = (lo + t_per) < m_hi ? (lo + t_per) : m_hi;
      if (ctid == 0) {
        Flag* pf = is_ch0 ? &phh->h1_bfd_ch0[p][b][t] : &phh->h1_bfd_ch1[p][b][t];
        if (spin_eq_tight(&pf->v, gen, spin_cycles)) aborted = 1;
        while (!aborted && ld_acq_cta_shared(&local_tile_done[t]) == 0u) {}
      }
      asm volatile("bar.sync 2, 512;" ::: "memory");
      if (aborted) break;
      for (int64_t i = lo + ctid; i < hi; i += half_nt) {
        BF16x8 local_s = local_scratch[i];
        BF16x8 phv = peer_hbuf[i];
        BF16x8 o = (island == 0) ? add_bf16x8(local_s, phv) : add_bf16x8(phv, local_s);
        out[my_off + i] = o;
        st_cg_16(&dst_out[i], o);
      }
    }
  }

  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_all(seq_h1_fd, b, nb, tid, gen);
    return;
  }

  if (tid == 0) {
    st_rel(&ph->bfd_out_ready[p][b].v, gen);
    if (spin_eq_tight(&lh->bfd_out_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_all(seq_h1_fd, b, nb, tid, gen);
    return;
  }

  const BF16x8* src_out = reinterpret_cast<const BF16x8*>(
      local_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);
  for (int64_t i = s_lo + tid; i < s_hi; i += nt) {
    out[send_off + i] = src_out[i];
  }
  advance_seq_all(seq_h1_fd, b, nb, tid, gen);
}

template <typename T, int N>
__global__ void __launch_bounds__(1024, 1)
hier_nv12_rs(const Vec<T, N>* __restrict__ inp,
             Vec<T, N>* __restrict__ my_slice_buf,
             uint8_t* __restrict__ local_ipc,
             uint8_t* __restrict__ peer_ipc,
             uint8_t* __restrict__ my_host,
             uint32_t* __restrict__ seq_h2,
             int rank,
             int64_t nunits,
             int64_t split_u,
             int64_t ipc_h1_base,
             int64_t ipc_slot_bytes,
             unsigned long long spin_cycles) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq_h2[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int is_ch0 = rank & 1;

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);

  const int64_t send_off = is_ch0 ? split_u : 0;
  const int64_t send_len = is_ch0 ? (nunits - split_u) : split_u;
  const int64_t my_off = is_ch0 ? 0 : split_u;
  const int64_t my_len = is_ch0 ? split_u : (nunits - split_u);

  const int64_t s_per = (send_len + nb - 1) / nb;
  const int64_t s_lo = static_cast<int64_t>(b) * s_per;
  const int64_t s_hi = (s_lo + s_per) < send_len ? (s_lo + s_per) : send_len;

  Vec<T, N>* dst_in = reinterpret_cast<Vec<T, N>*>(
      peer_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  for (int64_t i = s_lo + tid; i < s_hi; i += nt) {
    st_cg_16(&dst_in[i], inp[send_off + i]);
  }

  __shared__ int aborted;
  if (tid == 0) aborted = 0;
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->rs_ready[p][b].v, gen);
    if (spin_eq_h2(&lh->rs_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    return;
  }

  const Vec<T, N>* src_in = reinterpret_cast<const Vec<T, N>*>(
      local_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  const int64_t m_per = (my_len + nb - 1) / nb;
  const int64_t m_lo = static_cast<int64_t>(b) * m_per;
  const int64_t m_hi = (m_lo + m_per) < my_len ? (m_lo + m_per) : my_len;

  for (int64_t i = m_lo + tid; i < m_hi; i += nt) {
    Vec<T, N> vp = src_in[i];
    Vec<T, N> vl = inp[my_off + i];
    Vec<T, N> s;
#pragma unroll
    for (int k = 0; k < N; ++k) down(up(vp.d[k]) + up(vl.d[k]), &s.d[k]);
    my_slice_buf[i] = s;
  }
}

__global__ void __launch_bounds__(32, 1)
pipe_signal_arr(uint8_t* __restrict__ my_host, uint32_t* __restrict__ seq_h2,
                int rank, int chunk) {
  if (threadIdx.x != 0) return;
  const uint32_t gen = seq_h2[0] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int is_ch0 = rank & 1;
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);
  Flag* f = is_ch0 ? &mhh->pipe_arr_ch0[p][chunk] : &mhh->pipe_arr_ch1[p][chunk];
  __threadfence_system();
  st_rel(&f->v, gen);
}

__global__ void __launch_bounds__(32, 1)
pipe_wait_arr(uint8_t* __restrict__ my_host, uint8_t* __restrict__ peer_host,
              uint32_t* __restrict__ seq_h2, int rank, int chunk,
              unsigned long long spin_cycles) {
  if (threadIdx.x != 0) return;
  const uint32_t gen = seq_h2[0] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int is_ch0 = rank & 1;
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);
  HostHeader* phh = reinterpret_cast<HostHeader*>(peer_host);
  Flag* pf = is_ch0 ? &phh->pipe_arr_ch0[p][chunk] : &phh->pipe_arr_ch1[p][chunk];
  if (spin_eq(&pf->v, gen, spin_cycles)) {
    mhh->err[rank].v = gen | 0x80000000u;
  }
}

__global__ void __launch_bounds__(32, 1)
pipe_signal_done(uint8_t* __restrict__ my_host, uint32_t* __restrict__ seq_h2,
                 int rank, int chunk) {
  if (threadIdx.x != 0) return;
  const uint32_t gen = seq_h2[0] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int is_ch0 = rank & 1;
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);
  Flag* f = is_ch0 ? &mhh->pipe_done_ch0[p][chunk] : &mhh->pipe_done_ch1[p][chunk];
  __threadfence_system();
  st_rel(&f->v, gen);
}

__global__ void __launch_bounds__(32, 1)
pipe_wait_done(uint8_t* __restrict__ my_host, uint8_t* __restrict__ peer_host,
               uint32_t* __restrict__ seq_h2, int rank, int last_chunk,
               unsigned long long spin_cycles) {
  if (threadIdx.x != 0) return;
  const uint32_t gen = seq_h2[0] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int is_ch0 = rank & 1;
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);
  HostHeader* phh = reinterpret_cast<HostHeader*>(peer_host);
  Flag* pf = is_ch0 ? &phh->pipe_done_ch0[p][last_chunk] : &phh->pipe_done_ch1[p][last_chunk];
  if (spin_eq(&pf->v, gen, spin_cycles)) {
    mhh->err[rank].v = gen | 0x80000000u;
  }
}

template <typename T, int N>
__global__ void __launch_bounds__(1024, 1)
hier_nv12_add_ag(const Vec<T, N>* __restrict__ my_slice_buf,
                 const Vec<T, N>* __restrict__ peer_slice_buf,
                 Vec<T, N>* __restrict__ out,
                 uint8_t* __restrict__ local_ipc,
                 uint8_t* __restrict__ peer_ipc,
                 uint8_t* __restrict__ my_host,
                 uint32_t* __restrict__ seq_h2,
                 int rank,
                 int64_t nunits,
                 int64_t split_u,
                 int64_t ipc_h1_base,
                 int64_t ipc_slot_bytes,
                 unsigned long long spin_cycles) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq_h2[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int island = rank >> 1;
  const int is_ch0 = rank & 1;

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);

  const int64_t my_off = is_ch0 ? 0 : split_u;
  const int64_t my_len = is_ch0 ? split_u : (nunits - split_u);
  const int64_t p_off = is_ch0 ? split_u : 0;
  const int64_t p_len = is_ch0 ? (nunits - split_u) : split_u;

  const int64_t m_per = (my_len + nb - 1) / nb;
  const int64_t m_lo = static_cast<int64_t>(b) * m_per;
  const int64_t m_hi = (m_lo + m_per) < my_len ? (m_lo + m_per) : my_len;

  Vec<T, N>* dst_ag = reinterpret_cast<Vec<T, N>*>(
      peer_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);
  for (int64_t i = m_lo + tid; i < m_hi; i += nt) {
    Vec<T, N> vm = my_slice_buf[i];
    Vec<T, N> vp = peer_slice_buf[i];
    Vec<T, N> o;
#pragma unroll
    for (int k = 0; k < N; ++k) {
      float fm = up(vm.d[k]);
      float fp = up(vp.d[k]);
      float tot = (island == 0) ? (fm + fp) : (fp + fm);
      down(tot, &o.d[k]);
    }
    out[my_off + i] = o;
    st_cg_16(&dst_ag[i], o);
  }

  __shared__ int aborted;
  if (tid == 0) aborted = 0;
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->ag_ready[p][b].v, gen);
    if (spin_eq_h2(&lh->ag_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_all(seq_h2, b, nb, tid, gen);
    return;
  }

  const Vec<T, N>* src_ag = reinterpret_cast<const Vec<T, N>*>(
      local_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);
  const int64_t p_per = (p_len + nb - 1) / nb;
  const int64_t p_lo = static_cast<int64_t>(b) * p_per;
  const int64_t p_hi = (p_lo + p_per) < p_len ? (p_lo + p_per) : p_len;
  for (int64_t i = p_lo + tid; i < p_hi; i += nt) {
    out[p_off + i] = src_ag[i];
  }
  advance_seq_all(seq_h2, b, nb, tid, gen);
}

// =========================================================================
// HierNv12 v6 Prefill Block-32 Symmetric INT8 Cross-Socket Compression
// 1 superblock = 32 uint4 units = 256 BF16 elems = 8 groups of 32 elems
// Packed superblock = 256 B INT8 + 16 B FP16 scales = 272 B (1.882x smaller)
// Local island sum stays exact BF16; only remote island half-sum is INT8.
// =========================================================================
__global__ void __launch_bounds__(1024, 1)
hier_nv12_rs_int8(const Vec<__nv_bfloat16, 8>* __restrict__ inp,
                  Vec<__nv_bfloat16, 8>* __restrict__ my_slice_buf,
                  uint8_t* __restrict__ local_ipc,
                  uint8_t* __restrict__ peer_ipc,
                  uint8_t* __restrict__ my_host,
                  uint32_t* __restrict__ seq_h2,
                  int rank,
                  int64_t nunits,
                  int64_t split_u,
                  int64_t ipc_h1_base,
                  int64_t ipc_slot_bytes,
                  unsigned long long spin_cycles) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq_h2[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int is_ch0 = rank & 1;

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);

  const int64_t send_off = is_ch0 ? split_u : 0;
  const int64_t send_len = is_ch0 ? (nunits - split_u) : split_u;
  const int64_t my_off = is_ch0 ? 0 : split_u;
  const int64_t my_len = is_ch0 ? split_u : (nunits - split_u);

  const int64_t n_sb_s = send_len >> 5;
  const int64_t sb_s_per = (n_sb_s + nb - 1) / nb;
  const int64_t s_lo = (static_cast<int64_t>(b) * sb_s_per) << 5;
  const int64_t s_hi_raw = (static_cast<int64_t>(b + 1) * sb_s_per) << 5;
  const int64_t s_hi = s_hi_raw < send_len ? s_hi_raw : send_len;

  Vec<__nv_bfloat16, 8>* dst_in = reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
      peer_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  for (int64_t i = s_lo + tid; i < s_hi; i += nt) {
    st_cg_16(&dst_in[i], inp[send_off + i]);
  }

  __shared__ int aborted;
  if (tid == 0) aborted = 0;
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->rs_ready[p][b].v, gen);
    if (spin_eq_h2(&lh->rs_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    return;
  }

  const Vec<__nv_bfloat16, 8>* src_in = reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(
      local_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  const int64_t n_sb = my_len >> 5;
  const int64_t sb_per = (n_sb + nb - 1) / nb;
  const int64_t sb_lo = static_cast<int64_t>(b) * sb_per;
  const int64_t sb_hi = (sb_lo + sb_per) < n_sb ? (sb_lo + sb_per) : n_sb;
  const int warp_in_blk = tid >> 5;
  const int warps_per_blk = nt >> 5;
  const int lane = tid & 31;
  uint8_t* q_base = reinterpret_cast<uint8_t*>(my_slice_buf) + my_len * 16;

  for (int64_t sb = sb_lo + warp_in_blk; sb < sb_hi; sb += warps_per_blk) {
    const int64_t i = (sb << 5) + lane;
    Vec<__nv_bfloat16, 8> vp = src_in[i];
    Vec<__nv_bfloat16, 8> vl = inp[my_off + i];
    float f[8];
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float v = up(vp.d[k]) + up(vl.d[k]);
      f[k] = v;
      amax = fmaxf(amax, fabsf(v));
    }

    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    const __half sc_h = __float2half((amax > 1e-12f) ? (amax / 127.0f) : 0.0f);
    const float sc_q = __half2float(sc_h);

    uint32_t w0 = 0u, w1 = 0u;
    Vec<__nv_bfloat16, 8> sq;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int q = __float2int_rn(f[k] * inv_sc);
      q = max(-127, min(127, q));
      w0 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (k * 8);
      down(static_cast<float>(q) * sc_q, &sq.d[k]);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int q = __float2int_rn(f[k + 4] * inv_sc);
      q = max(-127, min(127, q));
      w1 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (k * 8);
      down(static_cast<float>(q) * sc_q, &sq.d[k + 4]);
    }
    // Store symmetric dequantized local half-sum so all 4 ranks produce bit-identical outputs (bd=0).
    my_slice_buf[i] = sq;
    uint8_t* sb_ptr = q_base + sb * 272;
    reinterpret_cast<uint2*>(sb_ptr)[lane] = make_uint2(w0, w1);
    if ((lane & 3) == 0) {
      reinterpret_cast<__half*>(sb_ptr + 256)[lane >> 2] = sc_h;
    }
  }
}

__global__ void __launch_bounds__(1024, 1)
hier_nv12_add_ag_int8(const Vec<__nv_bfloat16, 8>* __restrict__ my_slice_buf,
                      const uint8_t* __restrict__ peer_q_buf,
                      Vec<__nv_bfloat16, 8>* __restrict__ out,
                      uint8_t* __restrict__ local_ipc,
                      uint8_t* __restrict__ peer_ipc,
                      uint8_t* __restrict__ my_host,
                      uint32_t* __restrict__ seq_h2,
                      int rank,
                      int64_t nunits,
                      int64_t split_u,
                      int64_t ipc_h1_base,
                      int64_t ipc_slot_bytes,
                      unsigned long long spin_cycles) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq_h2[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int island = rank >> 1;
  const int is_ch0 = rank & 1;

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);

  const int64_t my_off = is_ch0 ? 0 : split_u;
  const int64_t my_len = is_ch0 ? split_u : (nunits - split_u);
  const int64_t p_off = is_ch0 ? split_u : 0;
  const int64_t p_len = is_ch0 ? (nunits - split_u) : split_u;

  const int64_t n_sb = my_len >> 5;
  const int64_t sb_per = (n_sb + nb - 1) / nb;
  const int64_t sb_lo = static_cast<int64_t>(b) * sb_per;
  const int64_t sb_hi = (sb_lo + sb_per) < n_sb ? (sb_lo + sb_per) : n_sb;
  const int warp_in_blk = tid >> 5;
  const int warps_per_blk = nt >> 5;
  const int lane = tid & 31;

  Vec<__nv_bfloat16, 8>* dst_ag = reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
      peer_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);
  for (int64_t sb = sb_lo + warp_in_blk; sb < sb_hi; sb += warps_per_blk) {
    const int64_t i = (sb << 5) + lane;
    const uint8_t* sb_ptr = peer_q_buf + sb * 272;
    Vec<__nv_bfloat16, 8> vm = my_slice_buf[i];
    uint2 pq = reinterpret_cast<const uint2*>(sb_ptr)[lane];
    const float sc = __half2float(reinterpret_cast<const __half*>(sb_ptr + 256)[lane >> 2]);
    Vec<__nv_bfloat16, 8> o;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float fm = up(vm.d[k]);
      __nv_bfloat16 fp_bf;
      down(static_cast<float>(static_cast<int8_t>((pq.x >> (k * 8)) & 0xffu)) * sc, &fp_bf);
      float fp = up(fp_bf);
      down((island == 0) ? (fm + fp) : (fp + fm), &o.d[k]);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float fm = up(vm.d[k + 4]);
      __nv_bfloat16 fp_bf;
      down(static_cast<float>(static_cast<int8_t>((pq.y >> (k * 8)) & 0xffu)) * sc, &fp_bf);
      float fp = up(fp_bf);
      down((island == 0) ? (fm + fp) : (fp + fm), &o.d[k + 4]);
    }
    out[my_off + i] = o;
    st_cg_16(&dst_ag[i], o);
  }

  __shared__ int aborted;
  if (tid == 0) aborted = 0;
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->ag_ready[p][b].v, gen);
    if (spin_eq_h2(&lh->ag_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_all(seq_h2, b, nb, tid, gen);
    return;
  }

  const Vec<__nv_bfloat16, 8>* src_ag = reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(
      local_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);
  const int64_t n_sb_p = p_len >> 5;
  const int64_t sb_p_per = (n_sb_p + nb - 1) / nb;
  const int64_t p_lo = (static_cast<int64_t>(b) * sb_p_per) << 5;
  const int64_t p_hi_raw = (static_cast<int64_t>(b + 1) * sb_p_per) << 5;
  const int64_t p_hi = p_hi_raw < p_len ? p_hi_raw : p_len;
  for (int64_t i = p_lo + tid; i < p_hi; i += nt) {
    out[p_off + i] = src_ag[i];
  }
  advance_seq_all(seq_h2, b, nb, tid, gen);
}

// >>> H2_INT6_PATCH:kernels BEGIN
// =========================================================================
// Track H2_INT6: HierNv12 6-bit packed prefill all-reduce superblock.
// 1 superblock = 32 uint4 units = 256 BF16 elems = 8 x 4-lane groups.
// Layout: 24 B packed per 4-lane group x 8 groups = 192 B data, followed by
// 8 x 2 B FP16 scales = 16 B, total 208 B (13 x 16 B, 16-byte aligned).
// 6-bit elements are offset-binary: u in [0..62] -> signed int(u) - 31.
// =========================================================================
constexpr int H2_Q6_SB_BYTES = 208;

__device__ __forceinline__ Vec<__nv_bfloat16, 8> h2_q6_dequant(
    uint32_t lo, uint16_t hi, float sc) {
  const uint32_t hi32 = static_cast<uint32_t>(hi);
  const uint32_t u0 = lo & 63u;
  const uint32_t u1 = (lo >> 6) & 63u;
  const uint32_t u2 = (lo >> 12) & 63u;
  const uint32_t u3 = (lo >> 18) & 63u;
  const uint32_t u4 = (lo >> 24) & 63u;
  const uint32_t u5 = ((lo >> 30) & 3u) | ((hi32 & 15u) << 2);
  const uint32_t u6 = (hi32 >> 4) & 63u;
  const uint32_t u7 = (hi32 >> 10) & 63u;
  Vec<__nv_bfloat16, 8> o;
  down(static_cast<float>(static_cast<int>(u0) - 31) * sc, &o.d[0]);
  down(static_cast<float>(static_cast<int>(u1) - 31) * sc, &o.d[1]);
  down(static_cast<float>(static_cast<int>(u2) - 31) * sc, &o.d[2]);
  down(static_cast<float>(static_cast<int>(u3) - 31) * sc, &o.d[3]);
  down(static_cast<float>(static_cast<int>(u4) - 31) * sc, &o.d[4]);
  down(static_cast<float>(static_cast<int>(u5) - 31) * sc, &o.d[5]);
  down(static_cast<float>(static_cast<int>(u6) - 31) * sc, &o.d[6]);
  down(static_cast<float>(static_cast<int>(u7) - 31) * sc, &o.d[7]);
  return o;
}

__global__ void __launch_bounds__(1024, 1)
hier_nv12_rs_int6(const Vec<__nv_bfloat16, 8>* __restrict__ inp,
                  Vec<__nv_bfloat16, 8>* __restrict__ my_slice_buf,
                  uint8_t* __restrict__ local_ipc,
                  uint8_t* __restrict__ peer_ipc,
                  uint8_t* __restrict__ my_host,
                  uint32_t* __restrict__ seq_h2,
                  int rank,
                  int64_t nunits,
                  int64_t split_u,
                  int64_t ipc_h1_base,
                  int64_t ipc_slot_bytes,
                  unsigned long long spin_cycles) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq_h2[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int is_ch0 = rank & 1;

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);

  const int64_t send_off = is_ch0 ? split_u : 0;
  const int64_t send_len = is_ch0 ? (nunits - split_u) : split_u;
  const int64_t my_off = is_ch0 ? 0 : split_u;
  const int64_t my_len = is_ch0 ? split_u : (nunits - split_u);

  const int64_t n_sb_s = send_len >> 5;
  const int64_t sb_s_per = (n_sb_s + nb - 1) / nb;
  const int64_t s_lo = (static_cast<int64_t>(b) * sb_s_per) << 5;
  const int64_t s_hi_raw = (static_cast<int64_t>(b + 1) * sb_s_per) << 5;
  const int64_t s_hi = s_hi_raw < send_len ? s_hi_raw : send_len;

  Vec<__nv_bfloat16, 8>* dst_in = reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
      peer_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  for (int64_t i = s_lo + tid; i < s_hi; i += nt) {
    st_cg_16(&dst_in[i], inp[send_off + i]);
  }

  __shared__ int aborted;
  if (tid == 0) aborted = 0;
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->rs_ready[p][b].v, gen);
    if (spin_eq_h2(&lh->rs_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    return;
  }

  const Vec<__nv_bfloat16, 8>* src_in = reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(
      local_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  const int64_t n_sb = my_len >> 5;
  const int64_t sb_per = (n_sb + nb - 1) / nb;
  const int64_t sb_lo = static_cast<int64_t>(b) * sb_per;
  const int64_t sb_hi = (sb_lo + sb_per) < n_sb ? (sb_lo + sb_per) : n_sb;
  const int warp_in_blk = tid >> 5;
  const int warps_per_blk = nt >> 5;
  const int lane = tid & 31;
  const int qsub = lane & 3;
  const int qgrp = lane >> 2;
  uint8_t* q_base = reinterpret_cast<uint8_t*>(my_slice_buf) + my_len * 16;

  for (int64_t sb = sb_lo + warp_in_blk; sb < sb_hi; sb += warps_per_blk) {
    const int64_t i = (sb << 5) + lane;
    Vec<__nv_bfloat16, 8> vp = src_in[i];
    Vec<__nv_bfloat16, 8> vl = inp[my_off + i];
    float f[8];
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float v = up(vp.d[k]) + up(vl.d[k]);
      f[k] = v;
      amax = fmaxf(amax, fabsf(v));
    }

    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float amax_c = fminf(amax, 65504.0f * 31.0f);
    const bool live = (amax_c > 1e-12f);
    const float inv_sc = live ? (31.0f / amax_c) : 0.0f;
    const __half sc_h = __float2half(live ? (amax_c / 31.0f) : 0.0f);
    const float sc_q = __half2float(sc_h);

    uint32_t lo = 0u;
    uint32_t hi_u32 = 0u;
    {
      const uint32_t u0 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[0] * inv_sc))) + 31);
      const uint32_t u1 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[1] * inv_sc))) + 31);
      const uint32_t u2 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[2] * inv_sc))) + 31);
      const uint32_t u3 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[3] * inv_sc))) + 31);
      const uint32_t u4 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[4] * inv_sc))) + 31);
      const uint32_t u5 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[5] * inv_sc))) + 31);
      const uint32_t u6 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[6] * inv_sc))) + 31);
      const uint32_t u7 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[7] * inv_sc))) + 31);
      lo = u0 | (u1 << 6) | (u2 << 12) | (u3 << 18) | (u4 << 24) | ((u5 & 3u) << 30);
      hi_u32 = (u5 >> 2) | (u6 << 4) | (u7 << 10);
    }
    // Symmetric local half-sum: dequantize the exact quantized values so all
    // 4 ranks produce bit-identical outputs (bd == 0).
    my_slice_buf[i] = h2_q6_dequant(lo, static_cast<uint16_t>(hi_u32), sc_q);

    const uint32_t lo_nxt = __shfl_down_sync(0xffffffffu, lo, 1, 4);
    const uint32_t hi_nxt = __shfl_down_sync(0xffffffffu, hi_u32, 1, 4);
    uint8_t* sb_ptr = q_base + sb * H2_Q6_SB_BYTES;
    if (qsub < 3) {
      uint2 pk;
      if (qsub == 0) {
        pk.x = lo;
        pk.y = hi_u32 | ((lo_nxt & 0xffffu) << 16);
      } else if (qsub == 1) {
        pk.x = (lo >> 16) | (hi_u32 << 16);
        pk.y = lo_nxt;
      } else {
        pk.x = hi_u32 | ((lo_nxt & 0xffffu) << 16);
        pk.y = (lo_nxt >> 16) | (hi_nxt << 16);
      }
      reinterpret_cast<uint2*>(sb_ptr)[qgrp * 3 + qsub] = pk;
    }
    if (qsub == 0) {
      reinterpret_cast<__half*>(sb_ptr + 192)[qgrp] = sc_h;
    }
  }
}

__global__ void __launch_bounds__(1024, 1)
hier_nv12_add_ag_int6(const Vec<__nv_bfloat16, 8>* __restrict__ my_slice_buf,
                      const uint8_t* __restrict__ peer_q_buf,
                      Vec<__nv_bfloat16, 8>* __restrict__ out,
                      uint8_t* __restrict__ local_ipc,
                      uint8_t* __restrict__ peer_ipc,
                      uint8_t* __restrict__ my_host,
                      uint32_t* __restrict__ seq_h2,
                      int rank,
                      int64_t nunits,
                      int64_t split_u,
                      int64_t ipc_h1_base,
                      int64_t ipc_slot_bytes,
                      unsigned long long spin_cycles) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq_h2[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int island = rank >> 1;
  const int is_ch0 = rank & 1;

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);

  const int64_t my_off = is_ch0 ? 0 : split_u;
  const int64_t my_len = is_ch0 ? split_u : (nunits - split_u);
  const int64_t p_off = is_ch0 ? split_u : 0;
  const int64_t p_len = is_ch0 ? (nunits - split_u) : split_u;

  const int64_t n_sb = my_len >> 5;
  const int64_t sb_per = (n_sb + nb - 1) / nb;
  const int64_t sb_lo = static_cast<int64_t>(b) * sb_per;
  const int64_t sb_hi = (sb_lo + sb_per) < n_sb ? (sb_lo + sb_per) : n_sb;
  const int warp_in_blk = tid >> 5;
  const int warps_per_blk = nt >> 5;
  const int lane = tid & 31;
  const int qsub = lane & 3;
  const int qgrp = lane >> 2;

  Vec<__nv_bfloat16, 8>* dst_ag = reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
      peer_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);
  for (int64_t sb = sb_lo + warp_in_blk; sb < sb_hi; sb += warps_per_blk) {
    const int64_t i = (sb << 5) + lane;
    const uint8_t* sb_ptr = peer_q_buf + sb * H2_Q6_SB_BYTES;
    const uint2 pk = (qsub < 3)
        ? reinterpret_cast<const uint2*>(sb_ptr)[qgrp * 3 + qsub]
        : make_uint2(0u, 0u);
    const uint32_t prev_x = __shfl_up_sync(0xffffffffu, pk.x, 1, 4);
    const uint32_t prev_y = __shfl_up_sync(0xffffffffu, pk.y, 1, 4);
    uint32_t plo;
    uint16_t phi;
    if (qsub == 0) {
      plo = pk.x;
      phi = static_cast<uint16_t>(pk.y & 0xffffu);
    } else if (qsub == 1) {
      plo = (prev_y >> 16) | ((pk.x & 0xffffu) << 16);
      phi = static_cast<uint16_t>(pk.x >> 16);
    } else if (qsub == 2) {
      plo = prev_y;
      phi = static_cast<uint16_t>(pk.x & 0xffffu);
    } else {
      plo = (prev_x >> 16) | ((prev_y & 0xffffu) << 16);
      phi = static_cast<uint16_t>(prev_y >> 16);
    }
    const float sc = __half2float(reinterpret_cast<const __half*>(sb_ptr + 192)[qgrp]);
    const Vec<__nv_bfloat16, 8> vp = h2_q6_dequant(plo, phi, sc);
    const Vec<__nv_bfloat16, 8> vm = my_slice_buf[i];
    Vec<__nv_bfloat16, 8> o;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      down((island == 0) ? (up(vm.d[k]) + up(vp.d[k]))
                         : (up(vp.d[k]) + up(vm.d[k])), &o.d[k]);
    }
    out[my_off + i] = o;
    st_cg_16(&dst_ag[i], o);
  }

  __shared__ int aborted;
  if (tid == 0) aborted = 0;
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->ag_ready[p][b].v, gen);
    if (spin_eq_h2(&lh->ag_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_all(seq_h2, b, nb, tid, gen);
    return;
  }

  const Vec<__nv_bfloat16, 8>* src_ag = reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(
      local_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);
  const int64_t n_sb_p = p_len >> 5;
  const int64_t sb_p_per = (n_sb_p + nb - 1) / nb;
  const int64_t p_lo = (static_cast<int64_t>(b) * sb_p_per) << 5;
  const int64_t p_hi_raw = (static_cast<int64_t>(b + 1) * sb_p_per) << 5;
  const int64_t p_hi = p_hi_raw < p_len ? p_hi_raw : p_len;
  for (int64_t i = p_lo + tid; i < p_hi; i += nt) {
    out[p_off + i] = src_ag[i];
  }
  advance_seq_all(seq_h2, b, nb, tid, gen);
}
// <<< H2_INT6_PATCH:kernels END
// >>> V090_H2_ENGRAM_BCAST:kernels v1 BEGIN
// =========================================================================
// Track W4: H2_INT6 drop BF16 roundtrip + coalesced 13 x uint4 SMEM pack
// + Engram 1-to-3 HierNv12 BF16 broadcast kernels.
// 0 B extra VRAM, bd == 0: the fast INT6 kernels preserve the exact 208 B
// superblock wire layout and the exact island addition order.
// =========================================================================
__global__ void __launch_bounds__(1024, 1)
hier_nv12_rs_int6_fast(const Vec<__nv_bfloat16, 8>* __restrict__ inp,
                       Vec<__nv_bfloat16, 8>* __restrict__ my_slice_buf,
                       uint8_t* __restrict__ local_ipc,
                       uint8_t* __restrict__ peer_ipc,
                       uint8_t* __restrict__ my_host,
                       uint32_t* __restrict__ seq_h2,
                       int rank,
                       int64_t nunits,
                       int64_t split_u,
                       int64_t ipc_h1_base,
                       int64_t ipc_slot_bytes,
                       unsigned long long spin_cycles) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq_h2[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int is_ch0 = rank & 1;

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);

  const int64_t send_off = is_ch0 ? split_u : 0;
  const int64_t send_len = is_ch0 ? (nunits - split_u) : split_u;
  const int64_t my_off = is_ch0 ? 0 : split_u;
  const int64_t my_len = is_ch0 ? split_u : (nunits - split_u);

  const int64_t n_sb_s = send_len >> 5;
  const int64_t sb_s_per = (n_sb_s + nb - 1) / nb;
  const int64_t s_lo = (static_cast<int64_t>(b) * sb_s_per) << 5;
  const int64_t s_hi_raw = (static_cast<int64_t>(b + 1) * sb_s_per) << 5;
  const int64_t s_hi = s_hi_raw < send_len ? s_hi_raw : send_len;

  Vec<__nv_bfloat16, 8>* dst_in = reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
      peer_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  for (int64_t i = s_lo + tid; i < s_hi; i += nt) {
    st_cg_16(&dst_in[i], inp[send_off + i]);
  }

  __shared__ int aborted;
  if (tid == 0) aborted = 0;
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->rs_ready[p][b].v, gen);
    if (spin_eq_h2(&lh->rs_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    return;
  }

  const Vec<__nv_bfloat16, 8>* src_in = reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(
      local_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  const int64_t n_sb = my_len >> 5;
  const int64_t sb_per = (n_sb + nb - 1) / nb;
  const int64_t sb_lo = static_cast<int64_t>(b) * sb_per;
  const int64_t sb_hi = (sb_lo + sb_per) < n_sb ? (sb_lo + sb_per) : n_sb;
  const int warp_in_blk = tid >> 5;
  const int warps_per_blk = nt >> 5;
  const int lane = tid & 31;
  const int qsub = lane & 3;
  const int qgrp = lane >> 2;
  __shared__ uint4 s_pk[32][13];
  uint8_t* q_base = reinterpret_cast<uint8_t*>(my_slice_buf) + my_len * 16;

  for (int64_t sb = sb_lo + warp_in_blk; sb < sb_hi; sb += warps_per_blk) {
    const int64_t i = (sb << 5) + lane;
    Vec<__nv_bfloat16, 8> vp = src_in[i];
    Vec<__nv_bfloat16, 8> vl = inp[my_off + i];
    float f[8];
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float v = up(vp.d[k]) + up(vl.d[k]);
      f[k] = v;
      amax = fmaxf(amax, fabsf(v));
    }

    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float amax_c = fminf(amax, 65504.0f * 31.0f);
    const bool live = (amax_c > 1e-12f);
    const float inv_sc = live ? (31.0f / amax_c) : 0.0f;
    const __half sc_h = __float2half(live ? (amax_c / 31.0f) : 0.0f);
    const float sc_q = __half2float(sc_h);

    uint32_t lo = 0u;
    uint32_t hi_u32 = 0u;
    {
      const uint32_t u0 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[0] * inv_sc))) + 31);
      const uint32_t u1 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[1] * inv_sc))) + 31);
      const uint32_t u2 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[2] * inv_sc))) + 31);
      const uint32_t u3 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[3] * inv_sc))) + 31);
      const uint32_t u4 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[4] * inv_sc))) + 31);
      const uint32_t u5 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[5] * inv_sc))) + 31);
      const uint32_t u6 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[6] * inv_sc))) + 31);
      const uint32_t u7 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[7] * inv_sc))) + 31);
      lo = u0 | (u1 << 6) | (u2 << 12) | (u3 << 18) | (u4 << 24) | ((u5 & 3u) << 30);
      hi_u32 = (u5 >> 2) | (u6 << 4) | (u7 << 10);
    }
    // No BF16 roundtrip: the exact dequantized bytes are reconstructed from
    // the packed 208 B superblock below; nothing is written to my_slice_buf[i].
    const uint32_t lo_nxt = __shfl_down_sync(0xffffffffu, lo, 1, 4);
    const uint32_t hi_nxt = __shfl_down_sync(0xffffffffu, hi_u32, 1, 4);
    uint2* sp2 = reinterpret_cast<uint2*>(s_pk[warp_in_blk]);
    if (qsub < 3) {
      uint2 pk;
      if (qsub == 0) {
        pk.x = lo;
        pk.y = hi_u32 | ((lo_nxt & 0xffffu) << 16);
      } else if (qsub == 1) {
        pk.x = (lo >> 16) | (hi_u32 << 16);
        pk.y = lo_nxt;
      } else {
        pk.x = hi_u32 | ((lo_nxt & 0xffffu) << 16);
        pk.y = (lo_nxt >> 16) | (hi_nxt << 16);
      }
      sp2[qgrp * 3 + qsub] = pk;
    }
    if (qsub == 0) {
      reinterpret_cast<__half*>(&s_pk[warp_in_blk][12])[qgrp] = sc_h;
    }
    __syncwarp();
    uint8_t* sb_ptr = q_base + sb * H2_Q6_SB_BYTES;
    if (lane < 13) {
      reinterpret_cast<uint4*>(sb_ptr)[lane] = s_pk[warp_in_blk][lane];
    }
    __syncwarp();
  }
}

__global__ void __launch_bounds__(1024, 1)
hier_nv12_add_ag_int6_fast(const uint8_t* __restrict__ my_slice_buf,
                           const uint8_t* __restrict__ peer_q_buf,
                           Vec<__nv_bfloat16, 8>* __restrict__ out,
                           uint8_t* __restrict__ local_ipc,
                           uint8_t* __restrict__ peer_ipc,
                           uint8_t* __restrict__ my_host,
                           uint32_t* __restrict__ seq_h2,
                           int rank,
                           int64_t nunits,
                           int64_t split_u,
                           int64_t ipc_h1_base,
                           int64_t ipc_slot_bytes,
                           unsigned long long spin_cycles) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq_h2[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int island = rank >> 1;
  const int is_ch0 = rank & 1;

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);

  const int64_t my_off = is_ch0 ? 0 : split_u;
  const int64_t my_len = is_ch0 ? split_u : (nunits - split_u);
  const int64_t p_off = is_ch0 ? split_u : 0;
  const int64_t p_len = is_ch0 ? (nunits - split_u) : split_u;

  const int64_t n_sb = my_len >> 5;
  const int64_t sb_per = (n_sb + nb - 1) / nb;
  const int64_t sb_lo = static_cast<int64_t>(b) * sb_per;
  const int64_t sb_hi = (sb_lo + sb_per) < n_sb ? (sb_lo + sb_per) : n_sb;
  const int warp_in_blk = tid >> 5;
  const int warps_per_blk = nt >> 5;
  const int lane = tid & 31;
  const int qsub = lane & 3;
  const int qgrp = lane >> 2;
  __shared__ uint4 s_pk[32][13];
  const uint8_t* my_q_buf = reinterpret_cast<const uint8_t*>(my_slice_buf) + my_len * 16;

  Vec<__nv_bfloat16, 8>* dst_ag = reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
      peer_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);
  for (int64_t sb = sb_lo + warp_in_blk; sb < sb_hi; sb += warps_per_blk) {
    const int64_t i = (sb << 5) + lane;
    const uint8_t* my_sb = my_q_buf + sb * H2_Q6_SB_BYTES;
    if (lane < 13) {
      s_pk[warp_in_blk][lane] = reinterpret_cast<const uint4*>(my_sb)[lane];
    }
    __syncwarp();
    const uint2* sp2 = reinterpret_cast<const uint2*>(s_pk[warp_in_blk]);
    const uint2 pk_m = (qsub < 3)
        ? sp2[qgrp * 3 + qsub]
        : make_uint2(0u, 0u);
    const uint32_t prev_xm = __shfl_up_sync(0xffffffffu, pk_m.x, 1, 4);
    const uint32_t prev_ym = __shfl_up_sync(0xffffffffu, pk_m.y, 1, 4);
    uint32_t plo_m;
    uint16_t phi_m;
    if (qsub == 0) {
      plo_m = pk_m.x;
      phi_m = static_cast<uint16_t>(pk_m.y & 0xffffu);
    } else if (qsub == 1) {
      plo_m = (prev_ym >> 16) | ((pk_m.x & 0xffffu) << 16);
      phi_m = static_cast<uint16_t>(pk_m.x >> 16);
    } else if (qsub == 2) {
      plo_m = prev_ym;
      phi_m = static_cast<uint16_t>(pk_m.x & 0xffffu);
    } else {
      plo_m = (prev_xm >> 16) | ((prev_ym & 0xffffu) << 16);
      phi_m = static_cast<uint16_t>(prev_ym >> 16);
    }
    const float sc_m = __half2float(
        reinterpret_cast<const __half*>(&s_pk[warp_in_blk][12])[qgrp]);
    const Vec<__nv_bfloat16, 8> vm = h2_q6_dequant(plo_m, phi_m, sc_m);
    __syncwarp();

    const uint8_t* peer_sb = peer_q_buf + sb * H2_Q6_SB_BYTES;
    if (lane < 13) {
      s_pk[warp_in_blk][lane] = reinterpret_cast<const uint4*>(peer_sb)[lane];
    }
    __syncwarp();
    const uint2 pk_p = (qsub < 3)
        ? sp2[qgrp * 3 + qsub]
        : make_uint2(0u, 0u);
    const uint32_t prev_xp = __shfl_up_sync(0xffffffffu, pk_p.x, 1, 4);
    const uint32_t prev_yp = __shfl_up_sync(0xffffffffu, pk_p.y, 1, 4);
    uint32_t plo_p;
    uint16_t phi_p;
    if (qsub == 0) {
      plo_p = pk_p.x;
      phi_p = static_cast<uint16_t>(pk_p.y & 0xffffu);
    } else if (qsub == 1) {
      plo_p = (prev_yp >> 16) | ((pk_p.x & 0xffffu) << 16);
      phi_p = static_cast<uint16_t>(pk_p.x >> 16);
    } else if (qsub == 2) {
      plo_p = prev_yp;
      phi_p = static_cast<uint16_t>(pk_p.x & 0xffffu);
    } else {
      plo_p = (prev_xp >> 16) | ((prev_yp & 0xffffu) << 16);
      phi_p = static_cast<uint16_t>(prev_yp >> 16);
    }
    const float sc_p = __half2float(
        reinterpret_cast<const __half*>(&s_pk[warp_in_blk][12])[qgrp]);
    const Vec<__nv_bfloat16, 8> vp = h2_q6_dequant(plo_p, phi_p, sc_p);
    __syncwarp();

    Vec<__nv_bfloat16, 8> o;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      down((island == 0) ? (up(vm.d[k]) + up(vp.d[k]))
                         : (up(vp.d[k]) + up(vm.d[k])), &o.d[k]);
    }
    out[my_off + i] = o;
    st_cg_16(&dst_ag[i], o);
  }

  __shared__ int aborted;
  if (tid == 0) aborted = 0;
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->ag_ready[p][b].v, gen);
    if (spin_eq_h2(&lh->ag_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_all(seq_h2, b, nb, tid, gen);
    return;
  }

  const Vec<__nv_bfloat16, 8>* src_ag = reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(
      local_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);
  const int64_t n_sb_p = p_len >> 5;
  const int64_t sb_p_per = (n_sb_p + nb - 1) / nb;
  const int64_t p_lo = (static_cast<int64_t>(b) * sb_p_per) << 5;
  const int64_t p_hi_raw = (static_cast<int64_t>(b + 1) * sb_p_per) << 5;
  const int64_t p_hi = p_hi_raw < p_len ? p_hi_raw : p_len;
  for (int64_t i = p_lo + tid; i < p_hi; i += nt) {
    out[p_off + i] = src_ag[i];
  }
  advance_seq_all(seq_h2, b, nb, tid, gen);
}

// ---- Engram 1-to-3 BF16 broadcast: Stage 1 source-island NV12 split -------
__global__ void __launch_bounds__(1024, 1)
hier_nv12_bcast_stage1(const Vec<__nv_bfloat16, 8>* __restrict__ inp,
                       Vec<__nv_bfloat16, 8>* __restrict__ out,
                       uint8_t* __restrict__ local_ipc,
                       uint8_t* __restrict__ peer_ipc,
                       uint8_t* __restrict__ my_host,
                       uint32_t* __restrict__ seq_h2,
                       int rank,
                       int src_rank,
                       int64_t nunits,
                       int64_t split_u,
                       int64_t ipc_h1_base,
                       int64_t ipc_slot_bytes,
                       unsigned long long spin_cycles) {
  const int island = rank >> 1;
  const int src_island = src_rank >> 1;
  if (island != src_island) return;
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  const uint32_t gen = seq_h2[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int is_ch0 = rank & 1;

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);

  const int64_t my_off = is_ch0 ? 0 : split_u;
  const int64_t my_len = is_ch0 ? split_u : (nunits - split_u);
  const int64_t p_off = is_ch0 ? split_u : 0;
  const int64_t p_len = is_ch0 ? (nunits - split_u) : split_u;
  const int64_t m_per = (my_len + nb - 1) / nb;
  const int64_t m_lo = static_cast<int64_t>(b) * m_per;
  const int64_t m_hi = (m_lo + m_per) < my_len ? (m_lo + m_per) : my_len;
  const int64_t p_per = (p_len + nb - 1) / nb;
  const int64_t p_lo = static_cast<int64_t>(b) * p_per;
  const int64_t p_hi = (p_lo + p_per) < p_len ? (p_lo + p_per) : p_len;

  Vec<__nv_bfloat16, 8>* dst_in = reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
      peer_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  __shared__ int aborted;
  if (tid == 0) aborted = 0;
  __syncthreads();
  if (rank == src_rank) {
    for (int64_t i = p_lo + tid; i < p_hi; i += nt) {
      st_cg_16(&dst_in[i], inp[p_off + i]);
    }
    if (out != inp) {
      for (int64_t i = m_lo + tid; i < m_hi; i += nt) {
        out[my_off + i] = inp[my_off + i];
      }
    }
    __syncthreads();
    if (tid == 0) {
      st_rel(&ph->rs_ready[p][b].v, gen);
    }
  } else {
    if (tid == 0) {
      if (spin_eq_h2(&lh->rs_ready[p][b].v, gen, spin_cycles)) aborted = 1;
    }
    __syncthreads();
    if (aborted) {
      record_err(mhh, rank, gen);
      return;
    }
    const Vec<__nv_bfloat16, 8>* src_in = reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(
        local_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
    for (int64_t i = m_lo + tid; i < m_hi; i += nt) {
      out[my_off + i] = src_in[i];
    }
  }
}

// ---- Engram 1-to-3 BF16 broadcast: Stage 3 dual-island NV12 finalize ------
__global__ void __launch_bounds__(1024, 1)
hier_nv12_bcast_stage3(const Vec<__nv_bfloat16, 8>* __restrict__ inp,
                       Vec<__nv_bfloat16, 8>* __restrict__ out,
                       uint8_t* __restrict__ local_ipc,
                       uint8_t* __restrict__ peer_ipc,
                       uint8_t* __restrict__ my_host,
                       uint32_t* __restrict__ seq_h2,
                       int rank,
                       int src_rank,
                       int64_t nunits,
                       int64_t split_u,
                       int64_t ipc_h1_base,
                       int64_t ipc_slot_bytes,
                       unsigned long long spin_cycles) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  const uint32_t gen = seq_h2[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int island = rank >> 1;
  const int src_island = src_rank >> 1;
  const int is_ch0 = rank & 1;

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);

  const int64_t my_off = is_ch0 ? 0 : split_u;
  const int64_t my_len = is_ch0 ? split_u : (nunits - split_u);
  const int64_t p_off = is_ch0 ? split_u : 0;
  const int64_t p_len = is_ch0 ? (nunits - split_u) : split_u;
  const int64_t m_per = (my_len + nb - 1) / nb;
  const int64_t m_lo = static_cast<int64_t>(b) * m_per;
  const int64_t m_hi = (m_lo + m_per) < my_len ? (m_lo + m_per) : my_len;
  const int64_t p_per = (p_len + nb - 1) / nb;
  const int64_t p_lo = static_cast<int64_t>(b) * p_per;
  const int64_t p_hi = (p_lo + p_per) < p_len ? (p_lo + p_per) : p_len;

  Vec<__nv_bfloat16, 8>* dst_ag = reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
      peer_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);
  const Vec<__nv_bfloat16, 8>* src_ag = reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(
      local_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);
  __shared__ int aborted;
  if (tid == 0) aborted = 0;
  __syncthreads();
  if (island != src_island) {
    for (int64_t i = m_lo + tid; i < m_hi; i += nt) {
      st_cg_16(&dst_ag[i], out[my_off + i]);
    }
    __syncthreads();
    if (tid == 0) {
      st_rel(&ph->ag_ready[p][b].v, gen);
      if (spin_eq_h2(&lh->ag_ready[p][b].v, gen, spin_cycles)) aborted = 1;
    }
    __syncthreads();
  } else if (rank == src_rank) {
    for (int64_t i = m_lo + tid; i < m_hi; i += nt) {
      st_cg_16(&dst_ag[i], inp[my_off + i]);
    }
    if (out != inp) {
      for (int64_t i = p_lo + tid; i < p_hi; i += nt) {
        out[p_off + i] = inp[p_off + i];
      }
    }
    __syncthreads();
    if (tid == 0) {
      st_rel(&ph->ag_ready[p][b].v, gen);
      if (spin_eq_h2(&lh->ag_ready[p][b].v, gen, spin_cycles)) aborted = 1;
    }
    __syncthreads();
  } else {
    if (tid == 0) {
      if (spin_eq_h2(&lh->ag_ready[p][b].v, gen, spin_cycles)) aborted = 1;
    }
    __syncthreads();
    if (!aborted) {
      for (int64_t i = p_lo + tid; i < p_hi; i += nt) {
        out[p_off + i] = src_ag[i];
      }
    }
    __syncthreads();
    if (tid == 0) {
      st_rel(&ph->ag_ready[p][b].v, gen);
    }
  }
  if (aborted) {
    record_err(mhh, rank, gen);
  } else if (island != src_island) {
    for (int64_t i = p_lo + tid; i < p_hi; i += nt) {
      out[p_off + i] = src_ag[i];
    }
  }
  advance_seq_all(seq_h2, b, nb, tid, gen);
}

// <<< V090_H2_ENGRAM_BCAST:kernels v1 END

// =========================================================================
// Track A: HierNv12-RS (quarter-sharded ReduceScatter) + HierNv12-AG-INT8.
//
// world=4 on two Dual-NV12 islands (0,1)+(2,3): island = rank >> 1,
// is_ch0 = rank & 1, NVLink partner = rank ^ 1, cross-island PCIe peer =
// rank ^ 2.  RS turns [4*S, H] into [S, H]; AG-INT8 turns [S, H] into
// [4*S, H].  Both drive the unified hier sequence counter
// (`gen = seq_h2[b] + 1u; p = gen & 1u`) and the last stage of every
// collective ends in advance_seq_all(), so arbitrary
// H1 <-> H2 <-> RS <-> AG_INT8 interleavings stay race-free.
//
// 0 B extra VRAM, 0 B extra SHM, 0 B spill: ipc_h1_base slots 0..3 (0..1 the
// NVLink island pair exchange, 2..3 the AG cross push), the 2 slots of
// hier_dma_base_off, _hier_my_slice / _hier_peer_slice, and the existing
// memop_arr / memop_done banks driven by the same host_gen counter H2 uses.
//
// INT8 payload is the v6 block-32 symmetric superblock of
// hier_nv12_rs_int8: 1 superblock = 32 uint4 units = 256 BF16 elems =
// 8 groups of 32 elems, packed as 256 B INT8 + 8 x 2 B FP16 scales = 272 B
// (1 superblock is 17 x 16 B, so every superblock is 16-byte aligned).
// =========================================================================

__device__ __forceinline__ Vec<__nv_bfloat16, 8> hier_q8_dequant_unit(
    const uint8_t* __restrict__ sb_ptr, int lane) {
  const uint2 pq = reinterpret_cast<const uint2*>(sb_ptr)[lane];
  const float sc = __half2float(reinterpret_cast<const __half*>(sb_ptr + 256)[lane >> 2]);
  Vec<__nv_bfloat16, 8> o;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    down(static_cast<float>(static_cast<int8_t>((pq.x >> (k * 8)) & 0xffu)) * sc, &o.d[k]);
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    down(static_cast<float>(static_cast<int8_t>((pq.y >> (k * 8)) & 0xffu)) * sc, &o.d[k + 4]);
  }
  return o;
}

// ---- Stage 1 of RS: island pair exchange over NVLink --------------------
// Push `inp[partner_q]` to peer_ipc slot p [0, q_units) and
// `inp[partner_peer_q]` to peer_ipc slot p [q_units, 2*q_units), then wait
// for the partner's mirror push.  Total 2 * q_bytes <= ipc_slot_bytes.
__device__ __forceinline__ void hier_rs_push_quarters(
    const Vec<__nv_bfloat16, 8>* __restrict__ inp,
    uint8_t* __restrict__ peer_ipc,
    int rank, int b, int nb, int tid, int nt,
    int64_t q_units, int64_t ipc_h1_base, int64_t ipc_slot_bytes,
    uint32_t gen) {
  const int p = static_cast<int>(gen & 1u);
  const int64_t partner_q = static_cast<int64_t>(rank ^ 1);
  const int64_t partner_peer_q = static_cast<int64_t>(rank ^ 3);
  Vec<__nv_bfloat16, 8>* dst_in = reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
      peer_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  const int64_t per = (q_units + nb - 1) / nb;
  const int64_t lo = static_cast<int64_t>(b) * per;
  const int64_t hi = (lo + per) < q_units ? (lo + per) : q_units;
  for (int64_t i = lo + tid; i < hi; i += nt) {
    Vec<__nv_bfloat16, 8> v = inp[partner_q * q_units + i];
    st_cg_16(&dst_in[i], v);
  }
  for (int64_t i = lo + tid; i < hi; i += nt) {
    Vec<__nv_bfloat16, 8> v = inp[partner_peer_q * q_units + i];
    st_cg_16(&dst_in[q_units + i], v);
  }
}

__global__ void __launch_bounds__(1024, 1)
hier_nv12_rs_quarter_bf16(const Vec<__nv_bfloat16, 8>* __restrict__ inp,
                          Vec<__nv_bfloat16, 8>* __restrict__ my_slice_buf,
                          uint8_t* __restrict__ local_ipc,
                          uint8_t* __restrict__ peer_ipc,
                          uint8_t* __restrict__ my_host,
                          uint32_t* __restrict__ seq_h2,
                          int rank,
                          int64_t q_units,
                          int64_t ipc_h1_base,
                          int64_t ipc_slot_bytes,
                          unsigned long long spin_cycles) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq_h2[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int64_t my_q = static_cast<int64_t>(rank);

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);

  hier_rs_push_quarters(inp, peer_ipc, rank, b, nb, tid, nt, q_units,
                        ipc_h1_base, ipc_slot_bytes, gen);

  __shared__ int aborted;
  if (tid == 0) aborted = 0;
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->rs_ready[p][b].v, gen);
    if (spin_eq_h2(&lh->rs_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    // Stage 3 owns the `seq_h2` advance for this generation: Stage 3 always
    // runs on the same stream, so aborting here must not advance it a second
    // time (the Stage-3 launch that follows would then be one generation
    // ahead of the partner's).
    record_err(mhh, rank, gen);
    return;
  }

  const Vec<__nv_bfloat16, 8>* src_in = reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(
      local_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  const int64_t peer_q = static_cast<int64_t>(rank ^ 2);
  const int64_t per = (q_units + nb - 1) / nb;
  const int64_t lo = static_cast<int64_t>(b) * per;
  const int64_t hi = (lo + per) < q_units ? (lo + per) : q_units;
  for (int64_t i = lo + tid; i < hi; i += nt) {
    // Local quarter (my_q = rank): island half-sum stays local in my_slice_buf[0..q_units).
    Vec<__nv_bfloat16, 8> vp = src_in[i];
    Vec<__nv_bfloat16, 8> vl = inp[my_q * q_units + i];
    Vec<__nv_bfloat16, 8> s;
#pragma unroll
    for (int k = 0; k < 8; ++k) down(up(vp.d[k]) + up(vl.d[k]), &s.d[k]);
    my_slice_buf[i] = s;
    // Cross-island quarter (peer_q = rank ^ 2): island half-sum staged in
    // my_slice_buf[q_units..2*q_units) for PCIe DMA to peer = rank ^ 2.
    Vec<__nv_bfloat16, 8> vp2 = src_in[q_units + i];
    Vec<__nv_bfloat16, 8> vl2 = inp[peer_q * q_units + i];
    Vec<__nv_bfloat16, 8> s2;
#pragma unroll
    for (int k = 0; k < 8; ++k) down(up(vp2.d[k]) + up(vl2.d[k]), &s2.d[k]);
    my_slice_buf[q_units + i] = s2;
  }
}

__global__ void __launch_bounds__(1024, 1)
hier_nv12_rs_quarter_int8(const Vec<__nv_bfloat16, 8>* __restrict__ inp,
                          Vec<__nv_bfloat16, 8>* __restrict__ my_slice_buf,
                          uint8_t* __restrict__ local_ipc,
                          uint8_t* __restrict__ peer_ipc,
                          uint8_t* __restrict__ my_host,
                          uint32_t* __restrict__ seq_h2,
                          int rank,
                          int64_t q_units,
                          int64_t ipc_h1_base,
                          int64_t ipc_slot_bytes,
                          unsigned long long spin_cycles) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq_h2[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int64_t my_q = static_cast<int64_t>(rank);

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);

  // The block-32 superblock is the unit of the rs_ready handshake: block b
  // pushes exactly the superblocks block b of the partner reads (same formula,
  // same nb on every rank), so a per-block barrier can never release a reader
  // onto units a different block of the partner has yet to push.  The raw
  // 16-byte partition the BF16 family uses is only race-free because there
  // the reader consumes the whole quarter in one go.
  // q_units % 32 == 0 is guaranteed by the launcher (and TORCH_CHECK'ed).
  const int64_t n_sb = q_units >> 5;
  const int64_t sb_per = (n_sb + nb - 1) / nb;
  const int64_t sb_lo = static_cast<int64_t>(b) * sb_per;
  const int64_t sb_hi = (sb_lo + sb_per) < n_sb ? (sb_lo + sb_per) : n_sb;
  const int64_t partner_q = static_cast<int64_t>(rank ^ 1);
  const int64_t partner_peer_q = static_cast<int64_t>(rank ^ 3);
  Vec<__nv_bfloat16, 8>* dst_in = reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
      peer_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  for (int64_t i = (sb_lo << 5) + tid; i < (sb_hi << 5); i += nt) {
    st_cg_16(&dst_in[i], inp[partner_q * q_units + i]);
  }
  for (int64_t i = (sb_lo << 5) + tid; i < (sb_hi << 5); i += nt) {
    st_cg_16(&dst_in[q_units + i], inp[partner_peer_q * q_units + i]);
  }

  __shared__ int aborted;
  if (tid == 0) aborted = 0;
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->rs_ready[p][b].v, gen);
    if (spin_eq_h2(&lh->rs_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    // Stage 1, not the seq_h2 owner: Stage 3 advances the counter on this very
    // stream, so advancing here too would double-bump the generation.
    record_err(mhh, rank, gen);
    return;
  }

  const Vec<__nv_bfloat16, 8>* src_in = reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(
      local_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  const int64_t peer_q = static_cast<int64_t>(rank ^ 2);
  // Exact BF16 island half-sum of my_q in my_slice_buf[0..q_units) (stays
  // local on this GPU); block-32 INT8 superblocks of peer_q's island half-sum
  // at byte offset q_units * 16 for PCIe DMA to peer = rank ^ 2.  The
  // [sb_lo, sb_hi) partition is the one already used for the push above.
  const int warp_in_blk = tid >> 5;
  const int warps_per_blk = nt >> 5;
  const int lane = tid & 31;
  uint8_t* q_base = reinterpret_cast<uint8_t*>(my_slice_buf) + q_units * 16;

  for (int64_t sb = sb_lo + warp_in_blk; sb < sb_hi; sb += warps_per_blk) {
    const int64_t i = (sb << 5) + lane;
    {
      Vec<__nv_bfloat16, 8> vp = src_in[i];
      Vec<__nv_bfloat16, 8> vl = inp[my_q * q_units + i];
      Vec<__nv_bfloat16, 8> s;
#pragma unroll
      for (int k = 0; k < 8; ++k) down(up(vp.d[k]) + up(vl.d[k]), &s.d[k]);
      my_slice_buf[i] = s;
    }

    Vec<__nv_bfloat16, 8> vp2 = src_in[q_units + i];
    Vec<__nv_bfloat16, 8> vl2 = inp[peer_q * q_units + i];
    float f[8];
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float v = up(vp2.d[k]) + up(vl2.d[k]);
      f[k] = v;
      amax = fmaxf(amax, fabsf(v));
    }

    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    // Clamp before the FP16 round trip: an unscaled outlier would make the
    // scale exceed 65504 and turn __float2half into Inf, and the dequant side
    // would then compute 0 * Inf = NaN.  Saturating is what the shard
    // tolerance allows; 65504 * 127 is the largest amax with a finite scale.
    const float amax_c = fminf(amax, 65504.0f * 127.0f);
    const bool live = amax_c > 1e-12f;
    const float inv_sc = live ? (127.0f / amax_c) : 0.0f;
    const __half sc_h = __float2half(live ? (amax_c / 127.0f) : 0.0f);
    uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int q = __float2int_rn(f[k] * inv_sc);
      q = max(-127, min(127, q));
      w0 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (k * 8);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int q = __float2int_rn(f[k + 4] * inv_sc);
      q = max(-127, min(127, q));
      w1 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (k * 8);
    }
    uint8_t* sb_ptr = q_base + sb * 272;
    reinterpret_cast<uint2*>(sb_ptr)[lane] = make_uint2(w0, w1);
    if ((lane & 3) == 0) {
      reinterpret_cast<__half*>(sb_ptr + 256)[lane >> 2] = sc_h;
    }
  }
}

// ---- Stage 3 of RS: pure local HBM add, no NVLink sync -----------------
__global__ void __launch_bounds__(1024, 1)
hier_nv12_rs_add_local_bf16(const Vec<__nv_bfloat16, 8>* __restrict__ my_slice_buf,
                            const Vec<__nv_bfloat16, 8>* __restrict__ peer_slice_buf,
                            Vec<__nv_bfloat16, 8>* __restrict__ out_shard,
                            uint32_t* __restrict__ seq_h2,
                            int rank,
                            int64_t q_units) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  const uint32_t gen = seq_h2[b] + 1u;
  const int island = rank >> 1;

  const int64_t per = (q_units + nb - 1) / nb;
  const int64_t lo = static_cast<int64_t>(b) * per;
  const int64_t hi = (lo + per) < q_units ? (lo + per) : q_units;
  for (int64_t i = lo + tid; i < hi; i += nt) {
    Vec<__nv_bfloat16, 8> vm = my_slice_buf[i];
    Vec<__nv_bfloat16, 8> vp = peer_slice_buf[i];
    Vec<__nv_bfloat16, 8> o;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float fm = up(vm.d[k]);
      float fp = up(vp.d[k]);
      down((island == 0) ? (fm + fp) : (fp + fm), &o.d[k]);
    }
    out_shard[i] = o;
  }
  advance_seq_all(seq_h2, b, nb, tid, gen);
}

__global__ void __launch_bounds__(1024, 1)
hier_nv12_rs_add_local_int8(const Vec<__nv_bfloat16, 8>* __restrict__ my_slice_buf,
                            const uint8_t* __restrict__ peer_q_buf,
                            Vec<__nv_bfloat16, 8>* __restrict__ out_shard,
                            uint32_t* __restrict__ seq_h2,
                            int rank,
                            int64_t q_units) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  const uint32_t gen = seq_h2[b] + 1u;
  const int island = rank >> 1;

  const int64_t n_sb = q_units >> 5;
  const int64_t sb_per = (n_sb + nb - 1) / nb;
  const int64_t sb_lo = static_cast<int64_t>(b) * sb_per;
  const int64_t sb_hi = (sb_lo + sb_per) < n_sb ? (sb_lo + sb_per) : n_sb;
  const int warp_in_blk = tid >> 5;
  const int warps_per_blk = nt >> 5;
  const int lane = tid & 31;

  for (int64_t sb = sb_lo + warp_in_blk; sb < sb_hi; sb += warps_per_blk) {
    const int64_t i = (sb << 5) + lane;
    Vec<__nv_bfloat16, 8> vm = my_slice_buf[i];
    Vec<__nv_bfloat16, 8> vp = hier_q8_dequant_unit(peer_q_buf + sb * 272, lane);
    Vec<__nv_bfloat16, 8> o;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float fm = up(vm.d[k]);
      float fp = up(vp.d[k]);
      down((island == 0) ? (fm + fp) : (fp + fm), &o.d[k]);
    }
    out_shard[i] = o;
  }
  advance_seq_all(seq_h2, b, nb, tid, gen);
}

// ---- Stage 1 of AG-INT8: quantize once, publish twice ------------------
__global__ void __launch_bounds__(1024, 1)
hier_nv12_ag_quant_push(const Vec<__nv_bfloat16, 8>* __restrict__ shard,
                        Vec<__nv_bfloat16, 8>* __restrict__ out_full,
                        uint8_t* __restrict__ my_slice_buf,
                        uint8_t* __restrict__ local_ipc,
                        uint8_t* __restrict__ peer_ipc,
                        uint8_t* __restrict__ my_host,
                        uint32_t* __restrict__ seq_h2,
                        int rank,
                        int64_t q_units,
                        int64_t ipc_h1_base,
                        int64_t ipc_slot_bytes,
                        unsigned long long spin_cycles) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq_h2[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int64_t my_q = static_cast<int64_t>(rank);
  const int64_t partner_q = static_cast<int64_t>(rank ^ 1);

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);

  const int64_t n_sb = q_units >> 5;
  const int64_t sb_per = (n_sb + nb - 1) / nb;
  const int64_t sb_lo = static_cast<int64_t>(b) * sb_per;
  const int64_t sb_hi = (sb_lo + sb_per) < n_sb ? (sb_lo + sb_per) : n_sb;
  const int warp_in_blk = tid >> 5;
  const int warps_per_blk = nt >> 5;
  const int lane = tid & 31;

  uint8_t* dst_q = peer_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes;
  for (int64_t sb = sb_lo + warp_in_blk; sb < sb_hi; sb += warps_per_blk) {
    const int64_t i = (sb << 5) + lane;
    Vec<__nv_bfloat16, 8> vs = shard[i];
    float f[8];
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      f[k] = up(vs.d[k]);
      amax = fmaxf(amax, fabsf(f[k]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    // Same clamp as the RS pack: a saturated scale keeps 0 * Inf out of the
    // dequant path (which the reader of the pushed superblock runs as well).
    const float amax_c = fminf(amax, 65504.0f * 127.0f);
    const bool live = amax_c > 1e-12f;
    const float inv_sc = live ? (127.0f / amax_c) : 0.0f;
    const __half sc_h = __float2half(live ? (amax_c / 127.0f) : 0.0f);
    const float sc_q = __half2float(sc_h);
    uint32_t w0 = 0u, w1 = 0u;
    Vec<__nv_bfloat16, 8> sq;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int q = __float2int_rn(f[k] * inv_sc);
      q = max(-127, min(127, q));
      w0 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (k * 8);
      down(static_cast<float>(q) * sc_q, &sq.d[k]);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int q = __float2int_rn(f[k + 4] * inv_sc);
      q = max(-127, min(127, q));
      w1 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (k * 8);
      down(static_cast<float>(q) * sc_q, &sq.d[k + 4]);
    }
    // Every rank sees this quarter as the dequantized value, so all four
    // ranks hold bit-identical bytes for every quarter (bd == 0).
    out_full[my_q * q_units + i] = sq;
    uint8_t* sb_ptr = my_slice_buf + sb * 272;
    uint8_t* psb_ptr = dst_q + sb * 272;
    reinterpret_cast<uint2*>(sb_ptr)[lane] = make_uint2(w0, w1);
    // The published copy is written with the same streaming stores the v9
    // epilogue uses (`st_cg_8` / `st_cg_2`), so the pack stays a pure store
    // stream on both sides of the NVLink push.
    st_cg_8(&reinterpret_cast<uint2*>(psb_ptr)[lane], make_uint2(w0, w1));
    if ((lane & 3) == 0) {
      reinterpret_cast<__half*>(sb_ptr + 256)[lane >> 2] = sc_h;
      st_cg_2(&reinterpret_cast<uint16_t*>(psb_ptr + 256)[lane >> 2],
              __half_as_ushort(sc_h));
    }
  }

  __shared__ int aborted;
  if (tid == 0) aborted = 0;
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->rs_ready[p][b].v, gen);
    if (spin_eq_h2(&lh->rs_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    // Stage 3 is the single seq_h2 writer of this collective and always runs
    // on the same stream: advancing here as well would double-bump the
    // generation, so only the error is recorded.
    record_err(mhh, rank, gen);
    return;
  }

  const uint8_t* src_q = local_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes;
  for (int64_t sb = sb_lo + warp_in_blk; sb < sb_hi; sb += warps_per_blk) {
    const int64_t i = (sb << 5) + lane;
    out_full[partner_q * q_units + i] = hier_q8_dequant_unit(src_q + sb * 272, lane);
  }
}

// ---- Stage 3 of AG-INT8: forward across the island, dequantize ----------
__global__ void __launch_bounds__(1024, 1)
hier_nv12_ag_dequant_cross(const uint8_t* __restrict__ peer_slice_q,
                           Vec<__nv_bfloat16, 8>* __restrict__ out_full,
                           uint8_t* __restrict__ local_ipc,
                           uint8_t* __restrict__ peer_ipc,
                           uint8_t* __restrict__ my_host,
                           uint32_t* __restrict__ seq_h2,
                           int rank,
                           int64_t q_units,
                           int64_t ipc_h1_base,
                           int64_t ipc_slot_bytes,
                           unsigned long long spin_cycles) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq_h2[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int64_t peer_q = static_cast<int64_t>(rank ^ 2);
  const int64_t peer_peer_q = static_cast<int64_t>(rank ^ 3);

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);

  // The superblock (17 uint4) is the unit of the ag_ready handshake: block b
  // pushes exactly the uint4 range of the superblocks block b of the partner
  // reads, so a per-block barrier can never release a reader onto bytes a
  // different block still has to push (a raw uint4 partition races whenever
  // n_sb % nb != 0).
  const int64_t n_sb = q_units >> 5;
  const int64_t sb_per = (n_sb + nb - 1) / nb;
  const int64_t sb_lo = static_cast<int64_t>(b) * sb_per;
  const int64_t sb_hi = (sb_lo + sb_per) < n_sb ? (sb_lo + sb_per) : n_sb;

  uint4* dst_ag = reinterpret_cast<uint4*>(
      peer_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);
  const uint4* src_sb = reinterpret_cast<const uint4*>(peer_slice_q);
  for (int64_t j = (sb_lo * 17) + tid; j < (sb_hi * 17); j += nt) {
    st_cg_16(&dst_ag[j], src_sb[j]);
  }

  const int warp_in_blk = tid >> 5;
  const int warps_per_blk = nt >> 5;
  const int lane = tid & 31;

  for (int64_t sb = sb_lo + warp_in_blk; sb < sb_hi; sb += warps_per_blk) {
    const int64_t i = (sb << 5) + lane;
    out_full[peer_q * q_units + i] = hier_q8_dequant_unit(peer_slice_q + sb * 272, lane);
  }

  __shared__ int aborted;
  if (tid == 0) aborted = 0;
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->ag_ready[p][b].v, gen);
    if (spin_eq_h2(&lh->ag_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_all(seq_h2, b, nb, tid, gen);
    return;
  }

  const uint8_t* src_q = local_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes;
  for (int64_t sb = sb_lo + warp_in_blk; sb < sb_hi; sb += warps_per_blk) {
    const int64_t i = (sb << 5) + lane;
    out_full[peer_peer_q * q_units + i] = hier_q8_dequant_unit(src_q + sb * 272, lane);
  }
  advance_seq_all(seq_h2, b, nb, tid, gen);
}

// =========================================================================
// Track C: HierNv12 v9 -- row-aligned fused Decode collectives.
//
// One collective per layer, with the all-reduce, the MoE finalize, the
// post-mix, the collapse and the RMSNorm in the same kernel: the reduced row
// never leaves registers between the sum and `layer_input`.
//
//   H = 5120 BF16 = 640 x Vec<bf16, 8> = 20 warps of 32 lanes
//   HC = 4 residual streams, top_k = 6, two NVLink islands (0,1) + (2,3)
//   island = rank >> 1, is_ch0 = rank & 1, NVLink partner = rank ^ 1
//
// `hier_v9_flat_post_collapse` (M <= VLLM_HIER_V9_BF16_MAX_ROWS, default 6)
//   grid = M, block = 640 = one complete row: block b owns row b and thread
//   tid owns unit tid, so there is no loop and no index arithmetic.  1 launch,
//   2 latency bounds, 0 B spill; the BF16 island push, island sum and cross
//   island sum are bit-identical to `flat_oneshot_4_v8` (bd == 0 on all four
//   ranks).
//
// `hier_v9_h1_int8_post_collapse` (M <= 192)
//   grid = nb <= 32, block = 640 = 20 warps: warp w owns INT8 superblock w
//   (32 units = 256 BF16 = 8 groups of 4 lanes = 32 elements) and lane owns
//   unit w * 32 + lane, a 1-to-1 match with the epilogue and with
//   `hier_q8_dequant_unit`.  Rows split 50/50 between the two partners, the
//   272 B superblock crosses PCIe (same payload as H1_INT8), and each block
//   pushes exactly the rows its partner reads (same partition formula, same
//   nb on all four ranks).  The quantized words of the block's own rows stay
//   in registers across the host barrier, so the island half-sum is never
//   re-read from HBM.
//
// Both families drive the unified hier sequence counter
// (`gen = seq_h12[b] + 1u; p = gen & 1u`) and end in advance_seq_all(), so
// arbitrary H1 <-> H2 <-> RS <-> AG_INT8 <-> v9 interleavings stay race-free.
// Buffers are the existing ipc_h1_base slots 0..3 and the four h1 host slots
// (2 MiB each); the NVLink barriers use IpcHeader.rs_ready and the v9-only
// IpcHeader.v9_ag (AG_INT8 banks ag_ready with its *own* sequence counter, so
// a v9 generation could alias a stale AG value there), the PCIe barriers the
// h1_ch0/h1_ch1 (BF16 family) and h1_i8_ch0/h1_i8_ch1 (INT8 family) banks
// that already ride seq_h12 for the same slots.
// =========================================================================

constexpr int V9_HIDDEN = 5120;
constexpr int V9_UNITS = 640;                 // 5120 BF16 / 8, 20 warps
constexpr int V9_WARPS = V9_UNITS / 32;
constexpr int V9_HC = 4;
constexpr int V9_TOPK = 6;
constexpr int V9_ROW_BYTES = V9_HIDDEN * 2;   // one BF16 row of the payload
constexpr int V9_SB_BYTES = 272;              // 32 x 8 INT8 + 8 x FP16 scales
constexpr int V9_SB_PER_ROW = V9_UNITS / 32;  // 20 superblocks of 32 units
constexpr int V9_ROW_Q_BYTES = V9_SB_PER_ROW * V9_SB_BYTES;
constexpr int V9_CAPACITY = 192;              // MAX_BLOCKS * 6 rows
constexpr int V9_MAX_PER_BLOCK = 3;           // ceil(96 / 32) rows per CTA

// The pre-all-reduce sublayer output of one unit of row `r`: `x` itself, or
// the MoE's still-open top-k reduction `shared + sum_k w_k * routes[k]`
// (FP32 accumulation, one BF16 rounding at the end, the order
// `ampere_all_reduce`'s finalize kernels use).
template <bool kFinalize>
__device__ __forceinline__ Vec<__nv_bfloat16, 8> hier_v9_sublayer(
    const Vec<__nv_bfloat16, 8>* __restrict__ sublayer,
    const float* __restrict__ route_w,
    const Vec<__nv_bfloat16, 8>* __restrict__ shared,
    int64_t r, int64_t u) {
  Vec<__nv_bfloat16, 8> out;
  if constexpr (!kFinalize) {
    out = sublayer[r * V9_UNITS + u];
  } else {
    const Vec<__nv_bfloat16, 8> r0 = sublayer[(r * V9_TOPK) * V9_UNITS + u];
    const float w0 = route_w[r * V9_TOPK];
    float acc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = up(r0.d[e]) * w0;
#pragma unroll
    for (int k = 1; k < V9_TOPK; ++k) {
      const Vec<__nv_bfloat16, 8> rk =
          sublayer[(r * V9_TOPK + k) * V9_UNITS + u];
      const float wk = route_w[r * V9_TOPK + k];
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[e] = fmaf(up(rk.d[e]), wk, acc[e]);
    }
    const Vec<__nv_bfloat16, 8> sh = shared[r * V9_UNITS + u];
#pragma unroll
    for (int e = 0; e < 8; ++e) down(acc[e] + up(sh.d[e]), &out.d[e]);
  }
  return out;
}

// PostCollapse + RMSNorm of one row, all in registers: exactly the op order of
// `ampere_mhc.PostCollapse.finish_row` (post-mix with fma over the four
// streams, BF16 round, fma collapse, BF16 round, butterfly square sum,
// rsqrt(mean + eps), BF16 normed row).  `col_f` is kept for the norm step, so
// `streams` is never re-read; `s_sums` is reused by the next row, hence the
// trailing barrier.
__device__ __forceinline__ void hier_v9_epilogue(
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ pre_mix,
    const Vec<__nv_bfloat16, 8>* __restrict__ residual,
    const Vec<__nv_bfloat16, 8>* __restrict__ norm_weight,
    Vec<__nv_bfloat16, 8>* __restrict__ streams,
    Vec<__nv_bfloat16, 8>* __restrict__ layer_input,
    Vec<__nv_bfloat16, 8>* __restrict__ aux,
    int64_t r, int u, float norm_eps,
    const float (&xf)[8], float* s_sums) {
  const int64_t row = r * V9_UNITS;
  const int64_t srow = r * (V9_HC * V9_UNITS);

  float post[V9_HC];
  float pre[V9_HC];
  float comb[V9_HC][V9_HC];
#pragma unroll
  for (int j = 0; j < V9_HC; ++j) post[j] = post_mix[r * V9_HC + j];
#pragma unroll
  for (int j = 0; j < V9_HC; ++j) {
    pre[j] = (pre_mix != nullptr) ? pre_mix[r * V9_HC + j]
                                  : (j == 0 ? 1.0f : 0.0f);
  }
#pragma unroll
  for (int k = 0; k < V9_HC; ++k) {
#pragma unroll
    for (int j = 0; j < V9_HC; ++j) {
      comb[k][j] = comb_mix[r * (V9_HC * V9_HC) + k * V9_HC + j];
    }
  }

  Vec<__nv_bfloat16, 8> r_in[V9_HC];
#pragma unroll
  for (int k = 0; k < V9_HC; ++k) {
    r_in[k] = residual[srow + k * V9_UNITS + u];
  }

  float col_acc[8];
  float aux_acc[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    col_acc[e] = 0.0f;
    aux_acc[e] = 0.0f;
  }

#pragma unroll
  for (int j = 0; j < V9_HC; ++j) {
    Vec<__nv_bfloat16, 8> o;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      float val = post[j] * xf[e];
#pragma unroll
      for (int k = 0; k < V9_HC; ++k) {
        val = fmaf(comb[k][j], up(r_in[k].d[e]), val);
      }
      down(val, &o.d[e]);
      const float rjf = up(o.d[e]);
      col_acc[e] = (j == 0) ? (pre[0] * rjf) : fmaf(pre[j], rjf, col_acc[e]);
      if (aux != nullptr) aux_acc[e] += rjf;
    }
    streams[srow + j * V9_UNITS + u] = o;
  }

  if (aux != nullptr) {
    Vec<__nv_bfloat16, 8> o;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      down(0.25f * aux_acc[e], &o.d[e]);
    }
    aux[row + u] = o;
  }

  Vec<__nv_bfloat16, 8> col_bf16;
  float col_f[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    down(col_acc[e], &col_bf16.d[e]);
    col_f[e] = up(col_bf16.d[e]);
  }

  float sq = 0.0f;
#pragma unroll
  for (int e = 0; e < 8; ++e) sq = fmaf(col_f[e], col_f[e], sq);
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off);
  }
  if ((u & 31) == 0) s_sums[u >> 5] = sq;
  __syncthreads();
  float total = s_sums[0];
#pragma unroll
  for (int w = 1; w < V9_WARPS; ++w) total += s_sums[w];
  const float inv_rms = rsqrtf(total / static_cast<float>(V9_HIDDEN) + norm_eps);

  const Vec<__nv_bfloat16, 8> w = norm_weight[u];
  Vec<__nv_bfloat16, 8> li;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    down(col_f[e] * inv_rms * up(w.d[e]), &li.d[e]);
  }
  layer_input[row + u] = li;
  __syncthreads();  // s_sums is rewritten by the next row of this block
}

// Dequantize one lane of an INT8 superblock held in registers (the 272 B
// superblock's own copy of it); `hier_q8_dequant_unit` is the memory twin.
__device__ __forceinline__ Vec<__nv_bfloat16, 8> hier_v9_dequant_reg(
    uint2 q, float sc) {
  Vec<__nv_bfloat16, 8> o;
  const uint32_t words[2] = {q.x, q.y};
#pragma unroll
  for (int k = 0; k < 2; ++k) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      down(static_cast<float>(
               static_cast<int8_t>((words[k] >> (j * 8)) & 0xffu)) * sc,
           &o.d[k * 4 + j]);
    }
  }
  return o;
}

// Skill note: blockIdx IS the row here, and threadIdx.x IS the unit, so this
// kernel has no loop over rows and no loop over units at all.
template <bool kFinalize>
__global__ void __launch_bounds__(V9_UNITS, 1)
hier_v9_flat_post_collapse(
    const Vec<__nv_bfloat16, 8>* __restrict__ sublayer,
    const float* __restrict__ route_w,
    const Vec<__nv_bfloat16, 8>* __restrict__ shared,
    const Vec<__nv_bfloat16, 8>* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ pre_mix,
    const Vec<__nv_bfloat16, 8>* __restrict__ norm_weight,
    Vec<__nv_bfloat16, 8>* __restrict__ streams,
    Vec<__nv_bfloat16, 8>* __restrict__ layer_input,
    Vec<__nv_bfloat16, 8>* __restrict__ aux,
    uint8_t* __restrict__ local_ipc,
    uint8_t* __restrict__ peer_ipc,
    uint8_t* __restrict__ my_host,
    uint8_t* __restrict__ peer_host,
    uint32_t* __restrict__ seq_h12,
    int rank,
    int64_t ipc_h1_base,
    int64_t ipc_slot_bytes,
    int64_t h1_base_off,
    int64_t h1_slot_bytes,
    float norm_eps,
    unsigned long long spin_cycles,
    int seq_len) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int u = tid;
  const int64_t r = static_cast<int64_t>(b);

  const uint32_t gen = seq_h12[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int island = rank >> 1;
  const int is_ch0 = rank & 1;

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);
  HostHeader* phh = reinterpret_cast<HostHeader*>(peer_host);

  const Vec<__nv_bfloat16, 8> v =
      hier_v9_sublayer<kFinalize>(sublayer, route_w, shared, r, u);
  const int64_t unit = r * V9_UNITS + u;
  st_cg_16(&reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
               peer_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes)[unit],
           v);

  __shared__ int aborted;
  __shared__ float s_sums[V9_WARPS];
  if (tid == 0) aborted = 0;
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->rs_ready[p][b].v, gen);
    if (spin_eq(&lh->rs_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
    return;
  }

  const Vec<__nv_bfloat16, 8>* local_slot =
      reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(
          local_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  const Vec<__nv_bfloat16, 8> vp = local_slot[unit];
  Vec<__nv_bfloat16, 8> isl;
#pragma unroll
  for (int e = 0; e < 8; ++e) down(up(v.d[e]) + up(vp.d[e]), &isl.d[e]);

  const int64_t h_off =
      h1_base_off + static_cast<int64_t>(p * 2 + is_ch0) * h1_slot_bytes;
  Vec<__nv_bfloat16, 8>* my_h =
      reinterpret_cast<Vec<__nv_bfloat16, 8>*>(my_host + h_off);
  const Vec<__nv_bfloat16, 8>* peer_h =
      reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(peer_host + h_off);
  st_cg_16(&my_h[unit], isl);

  __syncthreads();
  if (tid == 0) {
    Flag* mf = is_ch0 ? &mhh->h1_ch0[p][b] : &mhh->h1_ch1[p][b];
    Flag* pf = is_ch0 ? &phh->h1_ch0[p][b] : &phh->h1_ch1[p][b];
    st_rel(&mf->v, gen);
    if (spin_eq(&pf->v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
    return;
  }

  const Vec<__nv_bfloat16, 8> peer_isl = peer_h[unit];
  float xf[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float mine = up(isl.d[e]);
    const float peer = up(peer_isl.d[e]);
    const float tot = (island == 0) ? (mine + peer) : (peer + mine);
    __nv_bfloat16 rb;
    down(tot, &rb);
    xf[e] = up(rb);
  }

  hier_v9_epilogue(post_mix, comb_mix, pre_mix, residual, norm_weight, streams,
                   layer_input, aux, r, u, norm_eps, xf, s_sums);
  advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
}

// 20 warps == 20 INT8 superblocks per row, 32 lanes == 32 units per
// superblock, so the pack, the dequant and the epilogue share one thread map.
template <bool kFinalize>
__global__ void __launch_bounds__(V9_UNITS, 1)
hier_v9_h1_int8_post_collapse(
    const Vec<__nv_bfloat16, 8>* __restrict__ sublayer,
    const float* __restrict__ route_w,
    const Vec<__nv_bfloat16, 8>* __restrict__ shared,
    const Vec<__nv_bfloat16, 8>* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ pre_mix,
    const Vec<__nv_bfloat16, 8>* __restrict__ norm_weight,
    Vec<__nv_bfloat16, 8>* __restrict__ streams,
    Vec<__nv_bfloat16, 8>* __restrict__ layer_input,
    Vec<__nv_bfloat16, 8>* __restrict__ aux,
    uint8_t* __restrict__ local_ipc,
    uint8_t* __restrict__ peer_ipc,
    uint8_t* __restrict__ my_host,
    uint8_t* __restrict__ peer_host,
    uint32_t* __restrict__ seq_h12,
    int rank,
    int64_t ipc_h1_base,
    int64_t ipc_slot_bytes,
    int64_t h1_base_off,
    int64_t h1_slot_bytes,
    float norm_eps,
    unsigned long long spin_cycles,
    int nrows,
    int seq_len) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int u = tid;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint32_t gen = seq_h12[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int island = rank >> 1;
  const int is_ch0 = rank & 1;

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);
  HostHeader* phh = reinterpret_cast<HostHeader*>(peer_host);

  // Rows split 50/50 between the two NVLink partners.  `nb` is the same on all
  // four ranks and the partition formula is the same on both channels, so the
  // rows block b pushes are exactly the rows block b of the partner reads.
  const int m_ch0 = (nrows + 1) >> 1;
  const int my_cnt = is_ch0 ? (nrows - m_ch0) : m_ch0;
  const int pt_cnt = is_ch0 ? m_ch0 : (nrows - m_ch0);
  const int my_base = is_ch0 ? m_ch0 : 0;
  const int pt_base = is_ch0 ? 0 : m_ch0;
  const int my_per = (my_cnt + nb - 1) / nb;
  const int pt_per = (pt_cnt + nb - 1) / nb;
  const int my_lo = b * my_per;
  const int my_hi = (my_lo + my_per) < my_cnt ? (my_lo + my_per) : my_cnt;
  const int pt_lo = b * pt_per;
  const int pt_hi = (pt_lo + pt_per) < pt_cnt ? (pt_lo + pt_per) : pt_cnt;

  const int64_t h_off =
      h1_base_off + static_cast<int64_t>(p * 2 + is_ch0) * h1_slot_bytes;
  uint8_t* my_qh = my_host + h_off;
  const uint8_t* peer_qh = peer_host + h_off;

  Vec<__nv_bfloat16, 8>* peer_slot =
      reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
          peer_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  const Vec<__nv_bfloat16, 8>* local_slot =
      reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(
          local_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);

  __shared__ int aborted;
  __shared__ float s_sums[V9_WARPS];
  if (tid == 0) aborted = 0;
  __syncthreads();

  // Step 1: the partner channel's rows, pushed over NVLink.
  for (int t = pt_lo; t < pt_hi; ++t) {
    const int64_t r = static_cast<int64_t>(pt_base + t);
    const Vec<__nv_bfloat16, 8> v =
        hier_v9_sublayer<kFinalize>(sublayer, route_w, shared, r, u);
    st_cg_16(&peer_slot[r * V9_UNITS + u], v);
  }

  // Step 2: NVLink arrival.
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->rs_ready[p][b].v, gen);
    if (spin_eq(&lh->rs_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
    return;
  }

  // Step 3: island sum of my rows, packed to the 272 B superblock and kept in
  // registers for the cross-island sum below.
  uint2 qw[V9_MAX_PER_BLOCK];
  float qsc[V9_MAX_PER_BLOCK];
#pragma unroll
  for (int t = 0; t < V9_MAX_PER_BLOCK; ++t) {
    const int rr = my_lo + t;
    if (rr < my_hi) {
      const int64_t r = static_cast<int64_t>(my_base + rr);
      const int64_t unit = r * V9_UNITS + u;
      const Vec<__nv_bfloat16, 8> v =
          hier_v9_sublayer<kFinalize>(sublayer, route_w, shared, r, u);
      const Vec<__nv_bfloat16, 8> vp = local_slot[unit];
      float f[8];
      float amax = 0.0f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float s = up(v.d[e]) + up(vp.d[e]);
        f[e] = s;
        amax = fmaxf(amax, fabsf(s));
      }
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      // Clamp before the FP16 round trip: an outlier that pushes the scale
      // past 65504 would round to Inf, and `0 * Inf = NaN` on the dequant
      // side would then poison the RMSNorm.  Saturating keeps every byte
      // finite; the shard tolerance is unaffected for normal activations.
      const float amax_c = fminf(amax, 65504.0f * 127.0f);
      const bool live = amax_c > 1e-12f;
      const float inv_sc = live ? (127.0f / amax_c) : 0.0f;
      const __half sc_h = __float2half(live ? (amax_c / 127.0f) : 0.0f);
      uint32_t w0 = 0u;
      uint32_t w1 = 0u;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int q0 = max(-127, min(127, __float2int_rn(f[k] * inv_sc)));
        const int q1 = max(-127, min(127, __float2int_rn(f[k + 4] * inv_sc)));
        w0 |= static_cast<uint32_t>(
                  static_cast<uint8_t>(static_cast<int8_t>(q0)))
              << (k * 8);
        w1 |= static_cast<uint32_t>(
                  static_cast<uint8_t>(static_cast<int8_t>(q1)))
              << (k * 8);
      }
      const uint2 q = make_uint2(w0, w1);
      uint8_t* h_sb = my_qh + (r * V9_SB_PER_ROW + warp) * V9_SB_BYTES;
      st_cg_8(&reinterpret_cast<uint2*>(h_sb)[lane], q);
      if ((lane & 3) == 0) {
        st_cg_2(&reinterpret_cast<uint16_t*>(h_sb + 256)[lane >> 2],
                __half_as_ushort(sc_h));
      }
      qw[t] = q;
      qsc[t] = __half2float(sc_h);
    }
  }

  // Step 4: PCIe arrival (ch0 and ch1 own disjoint host slots and banks).
  __syncthreads();
  if (tid == 0) {
    Flag* mf = is_ch0 ? &mhh->h1_i8_ch0[p][b] : &mhh->h1_i8_ch1[p][b];
    Flag* pf = is_ch0 ? &phh->h1_i8_ch0[p][b] : &phh->h1_i8_ch1[p][b];
    st_rel(&mf->v, gen);
    if (spin_eq(&pf->v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
    return;
  }

  Vec<__nv_bfloat16, 8>* dst_out =
      reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
          peer_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);

  // Step 5: cross-island sum of my rows -- pushed to the partner and fused
  // straight into their epilogue (84 B smem -> full L1 cache, 0 B spill).
#pragma unroll
  for (int t = 0; t < V9_MAX_PER_BLOCK; ++t) {
    const int rr = my_lo + t;
    if (rr < my_hi) {
      const int64_t r = static_cast<int64_t>(my_base + rr);
      const uint8_t* p_sb = peer_qh + (r * V9_SB_PER_ROW + warp) * V9_SB_BYTES;
      const Vec<__nv_bfloat16, 8> pv = hier_q8_dequant_unit(p_sb, lane);
      const Vec<__nv_bfloat16, 8> sq = hier_v9_dequant_reg(qw[t], qsc[t]);
      Vec<__nv_bfloat16, 8> tv;
      float xf[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float mine = up(sq.d[e]);
        const float peer = up(pv.d[e]);
        const float tot = (island == 0) ? (mine + peer) : (peer + mine);
        down(tot, &tv.d[e]);
        xf[e] = up(tv.d[e]);
      }
      st_cg_16(&dst_out[r * V9_UNITS + u], tv);
      hier_v9_epilogue(post_mix, comb_mix, pre_mix, residual, norm_weight,
                       streams, layer_input, aux, r, u, norm_eps, xf, s_sums);
    }
  }

  // Step 6: the partner's totals for its rows, fused into their epilogue.
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->v9_ag[p][b].v, gen);
    if (spin_eq(&lh->v9_ag[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
    return;
  }

  const Vec<__nv_bfloat16, 8>* src_out =
      reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(
          local_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);
  for (int t = pt_lo; t < pt_hi; ++t) {
    const int64_t r = static_cast<int64_t>(pt_base + t);
    const Vec<__nv_bfloat16, 8> tv = src_out[r * V9_UNITS + u];
    float xf[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) xf[e] = up(tv.d[e]);
    hier_v9_epilogue(post_mix, comb_mix, pre_mix, residual, norm_weight,
                     streams, layer_input, aux, r, u, norm_eps, xf, s_sums);
  }
  advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
}

// =========================================================================
// HierNv12 v9 Compressed Cross-Island Variants:
//   - INT6 block-32 (208 B/sb = 128B lo32 + 64B hi16 + 16B fp16 scales, -23.5%)
//   - FP4-E2M1 block-16 (160 B/sb = 128B nibbles + 32B fp16 scales, -41.2%)
// Both preserve bit-exact 4-rank parity, 0 B extra VRAM/SHM, and 0 B spill.
// =========================================================================
// 64B-aligned separate-scales row layouts:
//   INT6: 20 warps * 192B data (3840B = 60*64B) + 20 warps * 16B scales (320B = 5*64B) = 4160B (65*64B)
//   FP4 : 20 warps * 128B data (2560B = 40*64B) + 20 warps * 32B scales (640B = 10*64B) = 3200B (50*64B)
constexpr int V9_Q6_DATA_BYTES = V9_SB_PER_ROW * 192;
constexpr int V9_Q6_SC_BYTES = V9_SB_PER_ROW * 16;
constexpr int V9_ROW_Q6_BYTES = V9_Q6_DATA_BYTES + V9_Q6_SC_BYTES;
constexpr int V9_Q4_DATA_BYTES = V9_SB_PER_ROW * 128;
constexpr int V9_Q4_SC_BYTES = V9_SB_PER_ROW * 32;
constexpr int V9_ROW_Q4_BYTES = V9_Q4_DATA_BYTES + V9_Q4_SC_BYTES;

__device__ __forceinline__ Vec<__nv_bfloat16, 8> hier_v9_q6_dequant(
    uint32_t lo, uint16_t hi, float sc) {
  const uint32_t hi32 = static_cast<uint32_t>(hi);
  const uint32_t u0 = lo & 63u;
  const uint32_t u1 = (lo >> 6) & 63u;
  const uint32_t u2 = (lo >> 12) & 63u;
  const uint32_t u3 = (lo >> 18) & 63u;
  const uint32_t u4 = (lo >> 24) & 63u;
  const uint32_t u5 = ((lo >> 30) & 3u) | ((hi32 & 15u) << 2);
  const uint32_t u6 = (hi32 >> 4) & 63u;
  const uint32_t u7 = (hi32 >> 10) & 63u;
  Vec<__nv_bfloat16, 8> o;
  down(static_cast<float>(static_cast<int>(u0) - 31) * sc, &o.d[0]);
  down(static_cast<float>(static_cast<int>(u1) - 31) * sc, &o.d[1]);
  down(static_cast<float>(static_cast<int>(u2) - 31) * sc, &o.d[2]);
  down(static_cast<float>(static_cast<int>(u3) - 31) * sc, &o.d[3]);
  down(static_cast<float>(static_cast<int>(u4) - 31) * sc, &o.d[4]);
  down(static_cast<float>(static_cast<int>(u5) - 31) * sc, &o.d[5]);
  down(static_cast<float>(static_cast<int>(u6) - 31) * sc, &o.d[6]);
  down(static_cast<float>(static_cast<int>(u7) - 31) * sc, &o.d[7]);
  return o;
}

__device__ __forceinline__ uint32_t hier_v9_fp4_encode(float v) {
  const uint32_t s = (v < 0.0f) ? 8u : 0u;
  const float a = fabsf(v);
  const uint32_t m =
      static_cast<uint32_t>(a >= 0.25f) +
      static_cast<uint32_t>(a >= 0.75f) +
      static_cast<uint32_t>(a >= 1.25f) +
      static_cast<uint32_t>(a >= 1.75f) +
      static_cast<uint32_t>(a >= 2.50f) +
      static_cast<uint32_t>(a >= 3.50f) +
      static_cast<uint32_t>(a >= 5.00f);
  return s | m;
}

__device__ __forceinline__ float hier_v9_fp4_decode(uint32_t code) {
  const uint32_t m = code & 7u;
  const float v = (m <= 4u)
      ? (0.5f * static_cast<float>(m))
      : ((m == 5u) ? 3.0f : ((m == 6u) ? 4.0f : 6.0f));
  return (code & 8u) ? -v : v;
}

__device__ __forceinline__ Vec<__nv_bfloat16, 8> hier_v9_fp4_dequant(
    uint32_t q, float sc) {
  Vec<__nv_bfloat16, 8> o;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    down(hier_v9_fp4_decode((q >> (e * 4)) & 0xfu) * sc, &o.d[e]);
  }
  return o;
}

template <bool kFinalize>
__global__ void __launch_bounds__(V9_UNITS, 1)
hier_v9_h1_int6_post_collapse(
    const Vec<__nv_bfloat16, 8>* __restrict__ sublayer,
    const float* __restrict__ route_w,
    const Vec<__nv_bfloat16, 8>* __restrict__ shared,
    const Vec<__nv_bfloat16, 8>* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ pre_mix,
    const Vec<__nv_bfloat16, 8>* __restrict__ norm_weight,
    Vec<__nv_bfloat16, 8>* __restrict__ streams,
    Vec<__nv_bfloat16, 8>* __restrict__ layer_input,
    Vec<__nv_bfloat16, 8>* __restrict__ aux,
    uint8_t* __restrict__ local_ipc,
    uint8_t* __restrict__ peer_ipc,
    uint8_t* __restrict__ my_host,
    uint8_t* __restrict__ peer_host,
    uint32_t* __restrict__ seq_h12,
    int rank,
    int64_t ipc_h1_base,
    int64_t ipc_slot_bytes,
    int64_t h1_base_off,
    int64_t h1_slot_bytes,
    float norm_eps,
    unsigned long long spin_cycles,
    int nrows,
    int seq_len) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int u = tid;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint32_t gen = seq_h12[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int island = rank >> 1;
  const int is_ch0 = rank & 1;

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);
  HostHeader* phh = reinterpret_cast<HostHeader*>(peer_host);

  const int m_ch0 = (nrows + 1) >> 1;
  const int my_cnt = is_ch0 ? (nrows - m_ch0) : m_ch0;
  const int pt_cnt = is_ch0 ? m_ch0 : (nrows - m_ch0);
  const int my_base = is_ch0 ? m_ch0 : 0;
  const int pt_base = is_ch0 ? 0 : m_ch0;
  const int my_per = (my_cnt + nb - 1) / nb;
  const int pt_per = (pt_cnt + nb - 1) / nb;
  const int my_lo = b * my_per;
  const int my_hi = (my_lo + my_per) < my_cnt ? (my_lo + my_per) : my_cnt;
  const int pt_lo = b * pt_per;
  const int pt_hi = (pt_lo + pt_per) < pt_cnt ? (pt_lo + pt_per) : pt_cnt;

  const int64_t h_off =
      h1_base_off + static_cast<int64_t>(p * 2 + is_ch0) * h1_slot_bytes;
  uint8_t* my_qh = my_host + h_off;
  const uint8_t* peer_qh = peer_host + h_off;

  Vec<__nv_bfloat16, 8>* peer_slot =
      reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
          peer_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  const Vec<__nv_bfloat16, 8>* local_slot =
      reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(
          local_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);

  __shared__ int aborted;
  __shared__ float s_sums[V9_WARPS];
  if (tid == 0) aborted = 0;
  __syncthreads();

  for (int t = pt_lo; t < pt_hi; ++t) {
    const int64_t r = static_cast<int64_t>(pt_base + t);
    const Vec<__nv_bfloat16, 8> v =
        hier_v9_sublayer<kFinalize>(sublayer, route_w, shared, r, u);
    st_cg_16(&peer_slot[r * V9_UNITS + u], v);
  }

  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->rs_ready[p][b].v, gen);
    if (spin_eq(&lh->rs_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
    return;
  }

  uint32_t qlo[V9_MAX_PER_BLOCK];
  uint32_t qhi_sc[V9_MAX_PER_BLOCK];
#pragma unroll
  for (int t = 0; t < V9_MAX_PER_BLOCK; ++t) {
    const int rr = my_lo + t;
    if (rr < my_hi) {
      const int64_t r = static_cast<int64_t>(my_base + rr);
      const int64_t unit = r * V9_UNITS + u;
      const Vec<__nv_bfloat16, 8> v =
          hier_v9_sublayer<kFinalize>(sublayer, route_w, shared, r, u);
      const Vec<__nv_bfloat16, 8> vp = local_slot[unit];
      float f[8];
      float amax = 0.0f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float sv = up(v.d[e]) + up(vp.d[e]);
        f[e] = sv;
        amax = fmaxf(amax, fabsf(sv));
      }
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      const float amax_c = fminf(amax, 65504.0f * 31.0f);
      const bool live = amax_c > 1e-12f;
      const float inv_sc = live ? (31.0f / amax_c) : 0.0f;
      const uint32_t sc_u = static_cast<uint32_t>(
          __half_as_ushort(__float2half(live ? (amax_c / 31.0f) : 0.0f)));
      uint8_t* h_row = my_qh + r * V9_ROW_Q6_BYTES;
      {
        const uint32_t sc_a = __shfl_sync(0xffffffffu, sc_u, (lane & 3) * 8);
        const uint32_t sc_b = __shfl_sync(0xffffffffu, sc_u, (lane & 3) * 8 + 4);
        if (lane < 4) {
          st_cg_4(&reinterpret_cast<uint32_t*>(h_row + V9_Q6_DATA_BYTES)[warp * 4 + lane],
                  sc_a | (sc_b << 16));
        }
      }
      uint32_t lo = 0u;
      uint32_t hi_u32 = 0u;
      {
        const uint32_t u0 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[0] * inv_sc))) + 31);
        const uint32_t u1 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[1] * inv_sc))) + 31);
        const uint32_t u2 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[2] * inv_sc))) + 31);
        const uint32_t u3 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[3] * inv_sc))) + 31);
        const uint32_t u4 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[4] * inv_sc))) + 31);
        const uint32_t u5 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[5] * inv_sc))) + 31);
        const uint32_t u6 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[6] * inv_sc))) + 31);
        const uint32_t u7 = static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[7] * inv_sc))) + 31);
        lo = u0 | (u1 << 6) | (u2 << 12) | (u3 << 18) | (u4 << 24) | ((u5 & 3u) << 30);
        hi_u32 = (u5 >> 2) | (u6 << 4) | (u7 << 10);
      }
      const uint32_t lo_nxt = __shfl_down_sync(0xffffffffu, lo, 1, 4);
      const uint32_t hi_nxt = __shfl_down_sync(0xffffffffu, hi_u32, 1, 4);
      const int qsub = lane & 3;
      const int qgrp = lane >> 2;
      if (qsub < 3) {
        uint2 pk;
        if (qsub == 0) {
          pk.x = lo;
          pk.y = hi_u32 | ((lo_nxt & 0xffffu) << 16);
        } else if (qsub == 1) {
          pk.x = (lo >> 16) | (hi_u32 << 16);
          pk.y = lo_nxt;
        } else {
          pk.x = hi_u32 | ((lo_nxt & 0xffffu) << 16);
          pk.y = (lo_nxt >> 16) | (hi_nxt << 16);
        }
        st_cg_8(&reinterpret_cast<uint2*>(h_row)[warp * 24 + qgrp * 3 + qsub], pk);
      }
      qlo[t] = lo;
      qhi_sc[t] = hi_u32 | (sc_u << 16);
    }
  }

  __syncthreads();
  if (tid == 0) {
    Flag* mf = is_ch0 ? &mhh->h1_i8_ch0[p][b] : &mhh->h1_i8_ch1[p][b];
    Flag* pf = is_ch0 ? &phh->h1_i8_ch0[p][b] : &phh->h1_i8_ch1[p][b];
    st_rel(&mf->v, gen);
    if (spin_eq(&pf->v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
    return;
  }

  Vec<__nv_bfloat16, 8>* dst_out =
      reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
          peer_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);

#pragma unroll
  for (int t = 0; t < V9_MAX_PER_BLOCK; ++t) {
    const int rr = my_lo + t;
    if (rr < my_hi) {
      const int64_t r = static_cast<int64_t>(my_base + rr);
      const uint8_t* p_row = peer_qh + r * V9_ROW_Q6_BYTES;
      const int qsub = lane & 3;
      const int qgrp = lane >> 2;
      uint2 pk = (qsub < 3)
          ? reinterpret_cast<const uint2*>(p_row)[warp * 24 + qgrp * 3 + qsub]
          : make_uint2(0u, 0u);
      const uint32_t prev_x = __shfl_up_sync(0xffffffffu, pk.x, 1, 4);
      const uint32_t prev_y = __shfl_up_sync(0xffffffffu, pk.y, 1, 4);
      uint32_t plo;
      uint16_t phi;
      if (qsub == 0) {
        plo = pk.x;
        phi = static_cast<uint16_t>(pk.y & 0xffffu);
      } else if (qsub == 1) {
        plo = (prev_y >> 16) | ((pk.x & 0xffffu) << 16);
        phi = static_cast<uint16_t>(pk.x >> 16);
      } else if (qsub == 2) {
        plo = prev_y;
        phi = static_cast<uint16_t>(pk.x & 0xffffu);
      } else {
        plo = (prev_x >> 16) | ((prev_y & 0xffffu) << 16);
        phi = static_cast<uint16_t>(prev_y >> 16);
      }
      const float psc = __half2float(
          reinterpret_cast<const __half*>(p_row + V9_Q6_DATA_BYTES)[warp * 8 + qgrp]);
      const Vec<__nv_bfloat16, 8> pv = hier_v9_q6_dequant(plo, phi, psc);
      const Vec<__nv_bfloat16, 8> sq = hier_v9_q6_dequant(
          qlo[t], static_cast<uint16_t>(qhi_sc[t] & 0xffffu),
          __half2float(__ushort_as_half(static_cast<uint16_t>(qhi_sc[t] >> 16))));
      Vec<__nv_bfloat16, 8> tv;
      float xf[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float mine = up(sq.d[e]);
        const float peer = up(pv.d[e]);
        const float tot = (island == 0) ? (mine + peer) : (peer + mine);
        down(tot, &tv.d[e]);
        xf[e] = up(tv.d[e]);
      }
      st_cg_16(&dst_out[r * V9_UNITS + u], tv);
      hier_v9_epilogue(post_mix, comb_mix, pre_mix, residual, norm_weight,
                       streams, layer_input, aux, r, u, norm_eps, xf, s_sums);
    }
  }

  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->v9_ag[p][b].v, gen);
    if (spin_eq(&lh->v9_ag[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
    return;
  }

  const Vec<__nv_bfloat16, 8>* src_out =
      reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(
          local_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);
  for (int t = pt_lo; t < pt_hi; ++t) {
    const int64_t r = static_cast<int64_t>(pt_base + t);
    const Vec<__nv_bfloat16, 8> tv = src_out[r * V9_UNITS + u];
    float xf[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) xf[e] = up(tv.d[e]);
    hier_v9_epilogue(post_mix, comb_mix, pre_mix, residual, norm_weight,
                     streams, layer_input, aux, r, u, norm_eps, xf, s_sums);
  }
  advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
}

template <bool kFinalize>
__global__ void __launch_bounds__(V9_UNITS, 1)
hier_v9_h1_fp4_post_collapse(
    const Vec<__nv_bfloat16, 8>* __restrict__ sublayer,
    const float* __restrict__ route_w,
    const Vec<__nv_bfloat16, 8>* __restrict__ shared,
    const Vec<__nv_bfloat16, 8>* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ pre_mix,
    const Vec<__nv_bfloat16, 8>* __restrict__ norm_weight,
    Vec<__nv_bfloat16, 8>* __restrict__ streams,
    Vec<__nv_bfloat16, 8>* __restrict__ layer_input,
    Vec<__nv_bfloat16, 8>* __restrict__ aux,
    uint8_t* __restrict__ local_ipc,
    uint8_t* __restrict__ peer_ipc,
    uint8_t* __restrict__ my_host,
    uint8_t* __restrict__ peer_host,
    uint32_t* __restrict__ seq_h12,
    int rank,
    int64_t ipc_h1_base,
    int64_t ipc_slot_bytes,
    int64_t h1_base_off,
    int64_t h1_slot_bytes,
    float norm_eps,
    unsigned long long spin_cycles,
    int nrows,
    int seq_len) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int u = tid;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint32_t gen = seq_h12[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int island = rank >> 1;
  const int is_ch0 = rank & 1;

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);
  HostHeader* phh = reinterpret_cast<HostHeader*>(peer_host);

  const int m_ch0 = (nrows + 1) >> 1;
  const int my_cnt = is_ch0 ? (nrows - m_ch0) : m_ch0;
  const int pt_cnt = is_ch0 ? m_ch0 : (nrows - m_ch0);
  const int my_base = is_ch0 ? m_ch0 : 0;
  const int pt_base = is_ch0 ? 0 : m_ch0;
  const int my_per = (my_cnt + nb - 1) / nb;
  const int pt_per = (pt_cnt + nb - 1) / nb;
  const int my_lo = b * my_per;
  const int my_hi = (my_lo + my_per) < my_cnt ? (my_lo + my_per) : my_cnt;
  const int pt_lo = b * pt_per;
  const int pt_hi = (pt_lo + pt_per) < pt_cnt ? (pt_lo + pt_per) : pt_cnt;

  const int64_t h_off =
      h1_base_off + static_cast<int64_t>(p * 2 + is_ch0) * h1_slot_bytes;
  uint8_t* my_qh = my_host + h_off;
  const uint8_t* peer_qh = peer_host + h_off;

  Vec<__nv_bfloat16, 8>* peer_slot =
      reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
          peer_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  const Vec<__nv_bfloat16, 8>* local_slot =
      reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(
          local_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);

  __shared__ int aborted;
  __shared__ float s_sums[V9_WARPS];
  if (tid == 0) aborted = 0;
  __syncthreads();

  for (int t = pt_lo; t < pt_hi; ++t) {
    const int64_t r = static_cast<int64_t>(pt_base + t);
    const Vec<__nv_bfloat16, 8> v =
        hier_v9_sublayer<kFinalize>(sublayer, route_w, shared, r, u);
    st_cg_16(&peer_slot[r * V9_UNITS + u], v);
  }

  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->rs_ready[p][b].v, gen);
    if (spin_eq(&lh->rs_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
    return;
  }

  uint32_t qw[V9_MAX_PER_BLOCK];
  uint32_t qsc_p[(V9_MAX_PER_BLOCK + 1) / 2];
#pragma unroll
  for (int t = 0; t < (V9_MAX_PER_BLOCK + 1) / 2; ++t) qsc_p[t] = 0u;
#pragma unroll
  for (int t = 0; t < V9_MAX_PER_BLOCK; ++t) {
    const int rr = my_lo + t;
    if (rr < my_hi) {
      const int64_t r = static_cast<int64_t>(my_base + rr);
      const int64_t unit = r * V9_UNITS + u;
      const Vec<__nv_bfloat16, 8> v =
          hier_v9_sublayer<kFinalize>(sublayer, route_w, shared, r, u);
      const Vec<__nv_bfloat16, 8> vp = local_slot[unit];
      float f[8];
      float amax = 0.0f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float sv = up(v.d[e]) + up(vp.d[e]);
        f[e] = sv;
        amax = fmaxf(amax, fabsf(sv));
      }
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      const float amax_c = fminf(amax, 65504.0f * 6.0f);
      const bool live = amax_c > 1e-12f;
      const float inv_sc = live ? (6.0f / amax_c) : 0.0f;
      const uint32_t sc_u = static_cast<uint32_t>(
          __half_as_ushort(__float2half(live ? (amax_c / 6.0f) : 0.0f)));
      uint8_t* h_row = my_qh + r * V9_ROW_Q4_BYTES;
      {
        const uint32_t sc_a = __shfl_sync(0xffffffffu, sc_u, (lane & 7) * 4);
        const uint32_t sc_b = __shfl_sync(0xffffffffu, sc_u, (lane & 7) * 4 + 2);
        if (lane < 8) {
          st_cg_4(&reinterpret_cast<uint32_t*>(h_row + V9_Q4_DATA_BYTES)[warp * 8 + lane],
                  sc_a | (sc_b << 16));
        }
      }
      uint32_t q = 0u;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        q |= hier_v9_fp4_encode(f[e] * inv_sc) << (e * 4);
      }
      st_cg_4(&reinterpret_cast<uint32_t*>(h_row)[warp * 32 + lane], q);
      qw[t] = q;
      if ((t & 1) == 0) qsc_p[t >> 1] = sc_u;
      else qsc_p[t >> 1] |= (sc_u << 16);
    }
  }

  __syncthreads();
  if (tid == 0) {
    Flag* mf = is_ch0 ? &mhh->h1_i8_ch0[p][b] : &mhh->h1_i8_ch1[p][b];
    Flag* pf = is_ch0 ? &phh->h1_i8_ch0[p][b] : &phh->h1_i8_ch1[p][b];
    st_rel(&mf->v, gen);
    if (spin_eq(&pf->v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
    return;
  }

  Vec<__nv_bfloat16, 8>* dst_out =
      reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
          peer_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);

#pragma unroll
  for (int t = 0; t < V9_MAX_PER_BLOCK; ++t) {
    const int rr = my_lo + t;
    if (rr < my_hi) {
      const int64_t r = static_cast<int64_t>(my_base + rr);
      const uint8_t* p_row = peer_qh + r * V9_ROW_Q4_BYTES;
      const uint32_t pq = reinterpret_cast<const uint32_t*>(p_row)[warp * 32 + lane];
      const float psc = __half2float(
          reinterpret_cast<const __half*>(p_row + V9_Q4_DATA_BYTES)[warp * 16 + (lane >> 1)]);
      const Vec<__nv_bfloat16, 8> pv = hier_v9_fp4_dequant(pq, psc);
      const uint16_t my_sc_u = static_cast<uint16_t>(
          ((t & 1) == 0) ? (qsc_p[t >> 1] & 0xffffu) : (qsc_p[t >> 1] >> 16));
      const Vec<__nv_bfloat16, 8> sq = hier_v9_fp4_dequant(
          qw[t], __half2float(__ushort_as_half(my_sc_u)));
      Vec<__nv_bfloat16, 8> tv;
      float xf[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float mine = up(sq.d[e]);
        const float peer = up(pv.d[e]);
        const float tot = (island == 0) ? (mine + peer) : (peer + mine);
        down(tot, &tv.d[e]);
        xf[e] = up(tv.d[e]);
      }
      st_cg_16(&dst_out[r * V9_UNITS + u], tv);
      hier_v9_epilogue(post_mix, comb_mix, pre_mix, residual, norm_weight,
                       streams, layer_input, aux, r, u, norm_eps, xf, s_sums);
    }
  }

  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->v9_ag[p][b].v, gen);
    if (spin_eq(&lh->v9_ag[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
    return;
  }

  const Vec<__nv_bfloat16, 8>* src_out =
      reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(
          local_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);
  for (int t = pt_lo; t < pt_hi; ++t) {
    const int64_t r = static_cast<int64_t>(pt_base + t);
    const Vec<__nv_bfloat16, 8> tv = src_out[r * V9_UNITS + u];
    float xf[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) xf[e] = up(tv.d[e]);
    hier_v9_epilogue(post_mix, comb_mix, pre_mix, residual, norm_weight,
                     streams, layer_input, aux, r, u, norm_eps, xf, s_sums);
  }
  advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
}

// =========================================================================
// HierNv12 v5 AllGather (bit-exact byte copy, isolated IPC & Host slots)
// =========================================================================
__global__ void __launch_bounds__(512, 2)
flat_ag_4(const uint4* __restrict__ inp,
          uint4* __restrict__ out,
          uint8_t* __restrict__ local_ipc,
          uint8_t* __restrict__ peer_ipc,
          uint8_t* __restrict__ host0,
          uint8_t* __restrict__ host1,
          uint32_t* __restrict__ seq_ag_flat,
          int rank, int64_t nunits,
          int64_t ipc_ag_flat_base, int64_t host_ag_flat_base, int64_t ag_flat_slot,
          unsigned long long spin_cycles) {
  const int tid = threadIdx.x, nt = blockDim.x;
  const uint32_t gen = seq_ag_flat[0] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int island = rank >> 1, local_idx = rank & 1;
  HostHeader* h0 = reinterpret_cast<HostHeader*>(host0);
  uint8_t* my_seg = (island == 0) ? host0 : host1;
  uint8_t* peer_seg = (island == 0) ? host1 : host0;
  uint4* mine = reinterpret_cast<uint4*>(
      my_seg + host_ag_flat_base + static_cast<int64_t>(p * 2 + local_idx) * ag_flat_slot);
  uint4* dst_nv = reinterpret_cast<uint4*>(
      peer_ipc + ipc_ag_flat_base + static_cast<int64_t>(p) * ag_flat_slot);

  for (int64_t i = tid; i < nunits; i += nt) {
    uint4 v = inp[i];
    st_cg_16(&mine[i], v);
    st_cg_16(&dst_nv[i], v);
    out[static_cast<int64_t>(rank) * nunits + i] = v;
  }

  __shared__ int aborted;
  if (tid == 0) aborted = 0;
  __syncthreads();
  if (tid == 0) st_rel(&h0->ag_flat_arr[p][rank].v, gen);
  if (tid < 4 && tid != rank) {
    if (spin_eq(&h0->ag_flat_arr[p][tid].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(h0, rank, gen);
    if (tid == 0) seq_ag_flat[0] = gen;
    return;
  }

  const uint4* src_partner = reinterpret_cast<const uint4*>(
      local_ipc + ipc_ag_flat_base + static_cast<int64_t>(p) * ag_flat_slot);
  const uint4* src_p0 = reinterpret_cast<const uint4*>(
      peer_seg + host_ag_flat_base + static_cast<int64_t>(p * 2 + 0) * ag_flat_slot);
  const uint4* src_p1 = reinterpret_cast<const uint4*>(
      peer_seg + host_ag_flat_base + static_cast<int64_t>(p * 2 + 1) * ag_flat_slot);
  const int partner = rank ^ 1;
  const int rem0 = (1 - island) * 2;
  const int rem1 = rem0 + 1;
  for (int64_t i = tid; i < nunits; i += nt) {
    out[static_cast<int64_t>(partner) * nunits + i] = src_partner[i];
    out[static_cast<int64_t>(rem0) * nunits + i] = src_p0[i];
    out[static_cast<int64_t>(rem1) * nunits + i] = src_p1[i];
  }
  if (tid == 0) seq_ag_flat[0] = gen;
}

// >>> V090_TINY_AG:kernel BEGIN
// HierNv12 v5 Tiny-AG: arbitrary-byte all-gather reusing the existing
// seq_ag_flat / ag_flat_arr ping-pong protocol and 16B-aligned IPC/host slots.
// Byte tails are zero-padded and packed into 4-byte words for coalesced
// st.global.cg.u32 writes (no PTX u8 stores), then read back byte-exactly.
__global__ void __launch_bounds__(256, 2)
flat_ag_4_bytes(const uint8_t* __restrict__ inp,
                uint8_t* __restrict__ out,
                uint8_t* __restrict__ local_ipc,
                uint8_t* __restrict__ peer_ipc,
                uint8_t* __restrict__ host0,
                uint8_t* __restrict__ host1,
                uint32_t* __restrict__ seq_ag_flat,
                int rank, int64_t nbytes,
                int64_t ipc_ag_flat_base, int64_t host_ag_flat_base,
                int64_t ag_flat_slot,
                unsigned long long spin_cycles) {
  const int tid = threadIdx.x, nt = blockDim.x;
  const uint32_t gen = seq_ag_flat[0] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int island = rank >> 1, local_idx = rank & 1;
  HostHeader* h0 = reinterpret_cast<HostHeader*>(host0);
  uint8_t* my_seg = (island == 0) ? host0 : host1;
  uint8_t* peer_seg = (island == 0) ? host1 : host0;
  uint8_t* mine = my_seg + host_ag_flat_base
                + static_cast<int64_t>(p * 2 + local_idx) * ag_flat_slot;
  uint8_t* dst_nv = peer_ipc + ipc_ag_flat_base
                  + static_cast<int64_t>(p) * ag_flat_slot;
  uint32_t* mine_u32 = reinterpret_cast<uint32_t*>(mine);
  uint32_t* dst_nv_u32 = reinterpret_cast<uint32_t*>(dst_nv);
  uint32_t* out_u32 = reinterpret_cast<uint32_t*>(out);
  const bool aligned4 =
      ((nbytes & 3) == 0) &&
      ((reinterpret_cast<uintptr_t>(inp) & 3) == 0) &&
      ((reinterpret_cast<uintptr_t>(out) & 3) == 0);

  if (aligned4) {
    const int64_t nw = nbytes >> 2;
    const uint32_t* inp_u32 = reinterpret_cast<const uint32_t*>(inp);
    for (int64_t i = tid; i < nw; i += nt) {
      const uint32_t v = inp_u32[i];
      st_cg_4(&mine_u32[i], v);
      st_cg_4(&dst_nv_u32[i], v);
      out_u32[static_cast<int64_t>(rank) * nw + i] = v;
    }
  } else {
    const int64_t nwords = (nbytes + 3) >> 2;
    for (int64_t w = tid; w < nwords; w += nt) {
      const int64_t base = w << 2;
      uint32_t v = 0u;
      if (base + 0 < nbytes) v |= static_cast<uint32_t>(inp[base + 0]);
      if (base + 1 < nbytes) v |= static_cast<uint32_t>(inp[base + 1]) << 8;
      if (base + 2 < nbytes) v |= static_cast<uint32_t>(inp[base + 2]) << 16;
      if (base + 3 < nbytes) v |= static_cast<uint32_t>(inp[base + 3]) << 24;
      st_cg_4(&mine_u32[w], v);
      st_cg_4(&dst_nv_u32[w], v);
    }
    for (int64_t i = tid; i < nbytes; i += nt) {
      out[static_cast<int64_t>(rank) * nbytes + i] = inp[i];
    }
  }

  __shared__ int aborted;
  if (tid == 0) aborted = 0;
  __syncthreads();
  if (tid == 0) st_rel(&h0->ag_flat_arr[p][rank].v, gen);
  if (tid < 4 && tid != rank) {
    if (spin_eq(&h0->ag_flat_arr[p][tid].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(h0, rank, gen);
    if (tid == 0) seq_ag_flat[0] = gen;
    return;
  }

  const uint8_t* src_partner = local_ipc + ipc_ag_flat_base
                             + static_cast<int64_t>(p) * ag_flat_slot;
  const uint8_t* src_p0 = peer_seg + host_ag_flat_base
                        + static_cast<int64_t>(p * 2 + 0) * ag_flat_slot;
  const uint8_t* src_p1 = peer_seg + host_ag_flat_base
                        + static_cast<int64_t>(p * 2 + 1) * ag_flat_slot;
  const int partner = rank ^ 1;
  const int rem0 = (1 - island) * 2;
  const int rem1 = rem0 + 1;
  if (aligned4) {
    const int64_t nw = nbytes >> 2;
    const uint32_t* sp_u32 = reinterpret_cast<const uint32_t*>(src_partner);
    const uint32_t* s0_u32 = reinterpret_cast<const uint32_t*>(src_p0);
    const uint32_t* s1_u32 = reinterpret_cast<const uint32_t*>(src_p1);
    for (int64_t i = tid; i < nw; i += nt) {
      out_u32[static_cast<int64_t>(partner) * nw + i] = sp_u32[i];
      out_u32[static_cast<int64_t>(rem0) * nw + i] = s0_u32[i];
      out_u32[static_cast<int64_t>(rem1) * nw + i] = s1_u32[i];
    }
  } else {
    for (int64_t i = tid; i < nbytes; i += nt) {
      out[static_cast<int64_t>(partner) * nbytes + i] = src_partner[i];
      out[static_cast<int64_t>(rem0) * nbytes + i] = src_p0[i];
      out[static_cast<int64_t>(rem1) * nbytes + i] = src_p1[i];
    }
  }
  if (tid == 0) seq_ag_flat[0] = gen;
}
// <<< V090_TINY_AG:kernel END

__global__ void __launch_bounds__(1024, 1)
ag_stage1_nv12(const uint4* __restrict__ inp,
               uint4* __restrict__ out,
               uint8_t* __restrict__ peer_ipc,
               uint8_t* __restrict__ my_host,
               uint32_t* __restrict__ seq_ag_dma,
               int rank, int64_t nunits,
               int64_t ipc_ag_dma_base, int64_t ag_dma_slot) {
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  const uint32_t gen = seq_ag_dma[0] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int64_t per = (nunits + nb - 1) / nb;
  const int64_t lo = static_cast<int64_t>(b) * per;
  const int64_t hi = (lo + per) < nunits ? (lo + per) : nunits;
  uint4* dst_nv = reinterpret_cast<uint4*>(
      peer_ipc + ipc_ag_dma_base + static_cast<int64_t>(p) * ag_dma_slot);
  uint4* out_me = out + static_cast<int64_t>(rank) * nunits;
  for (int64_t i = lo + tid; i < hi; i += nt) {
    uint4 v = inp[i];
    out_me[i] = v;
    st_cg_16(&dst_nv[i], v);
  }
  if (b == 0 && tid == 0) {
    HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);
    Flag* f = (rank & 1) ? &mhh->ag_ch0[p] : &mhh->ag_ch1[p];
    st_rel(&f->v, gen);
  }
}

__global__ void __launch_bounds__(32, 1)
ag_wait_peer(uint8_t* __restrict__ my_host, uint8_t* __restrict__ peer_host,
             uint32_t* __restrict__ seq_ag_dma, int rank, unsigned long long spin_cycles) {
  if (threadIdx.x != 0) return;
  const uint32_t gen = seq_ag_dma[0] + 1u;
  const int p = static_cast<int>(gen & 1u);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);
  HostHeader* phh = reinterpret_cast<HostHeader*>(peer_host);
  Flag* pf = (rank & 1) ? &phh->ag_ch0[p] : &phh->ag_ch1[p];
  if (spin_eq(&pf->v, gen, spin_cycles)) mhh->err[rank].v = gen | 0x80000000u;
}

__global__ void __launch_bounds__(32, 1)
ag_sig_done(uint8_t* __restrict__ my_host, uint32_t* __restrict__ seq_ag_dma, int rank) {
  if (threadIdx.x != 0) return;
  const uint32_t gen = seq_ag_dma[0] + 1u;
  const int p = static_cast<int>(gen & 1u);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);
  Flag* mf = (rank & 1) ? &mhh->ag_done_ch0[p] : &mhh->ag_done_ch1[p];
  st_rel(&mf->v, gen);
}

__global__ void __launch_bounds__(32, 1)
ag_wait_done(uint8_t* __restrict__ my_host, uint8_t* __restrict__ peer_host,
             uint32_t* __restrict__ seq_ag_dma, int rank, unsigned long long spin_cycles) {
  if (threadIdx.x != 0) return;
  const uint32_t gen = seq_ag_dma[0] + 1u;
  const int p = static_cast<int>(gen & 1u);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);
  HostHeader* phh = reinterpret_cast<HostHeader*>(peer_host);
  Flag* pf = (rank & 1) ? &phh->ag_done_ch0[p] : &phh->ag_done_ch1[p];
  if (spin_eq(&pf->v, gen, spin_cycles)) mhh->err[rank].v = gen | 0x80000000u;
}

__global__ void __launch_bounds__(1024, 1)
ag_stage3_nv12(uint4* __restrict__ out,
               uint8_t* __restrict__ local_ipc,
               uint8_t* __restrict__ peer_ipc,
               uint8_t* __restrict__ my_host,
               uint32_t* __restrict__ seq_ag_dma,
               int rank, int64_t nunits,
               int64_t ipc_ag_dma_base, int64_t ag_dma_slot,
               unsigned long long spin_cycles) {
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  const uint32_t gen = seq_ag_dma[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int partner = rank ^ 1;
  const int rem_same = rank ^ 2;
  const int rem_other = partner ^ 2;
  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);

  const int64_t per = (nunits + nb - 1) / nb;
  const int64_t lo = static_cast<int64_t>(b) * per;
  const int64_t hi = (lo + per) < nunits ? (lo + per) : nunits;

  const uint4* my_rem = out + static_cast<int64_t>(rem_same) * nunits;
  uint4* dst_rem = reinterpret_cast<uint4*>(
      peer_ipc + ipc_ag_dma_base + static_cast<int64_t>(2 + p) * ag_dma_slot);
  for (int64_t i = lo + tid; i < hi; i += nt) st_cg_16(&dst_rem[i], my_rem[i]);

  __shared__ int aborted;
  if (tid == 0) aborted = 0;
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->ag_out[p][b].v, gen);
    if (spin_eq(&lh->ag_out[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    if (tid == 0) seq_ag_dma[b] = gen;
    return;
  }

  const uint4* src_partner = reinterpret_cast<const uint4*>(
      local_ipc + ipc_ag_dma_base + static_cast<int64_t>(p) * ag_dma_slot);
  const uint4* src_rem_other = reinterpret_cast<const uint4*>(
      local_ipc + ipc_ag_dma_base + static_cast<int64_t>(2 + p) * ag_dma_slot);
  uint4* out_partner = out + static_cast<int64_t>(partner) * nunits;
  uint4* out_rem_other = out + static_cast<int64_t>(rem_other) * nunits;
  for (int64_t i = lo + tid; i < hi; i += nt) {
    out_partner[i] = src_partner[i];
    out_rem_other[i] = src_rem_other[i];
  }
  if (tid == 0) seq_ag_dma[b] = gen;
}

// >>> HIER_V9_EXT:kernels BEGIN
// =========================================================================
// Track #3: HierNv12 zero-fork single-kernel AllGather for <= 128 KiB/rank
// (`hier_ag_h1_4<kInPlace, kSideBySide>`).
//
// 0 B extra VRAM/SHM: 4 x 128 KiB sub-slots are carved at the base of the
// existing ag_dma IPC/host regions (>= 4 MiB each) and ag_h1 runs on the same
// stream, so it cannot overlap an ag_dma launch.  Dedicated `seq_ag_h1`
// counters keep its generation independent from `ag_dma`.
//   island = rank >> 1, is_ch0 = rank & 1, partner = rank ^ 1,
//   rem_same = rank ^ 2, rem_other = rank ^ 3.
// =========================================================================
constexpr int64_t AG_H1_SLOT_BYTES = 128 * 1024;

template <bool kSideBySide>
__device__ __forceinline__ int64_t ag_h1_out_index(
    int64_t dst_rank, int64_t i, int64_t nunits, int64_t row_u) {
  if constexpr (kSideBySide) {
    const int64_t row = i / row_u;
    const int64_t col = i - row * row_u;
    return (row * 4 + dst_rank) * row_u + col;
  } else {
    return dst_rank * nunits + i;
  }
}

template <bool kInPlace, bool kSideBySide>
__global__ void __launch_bounds__(256, 4)
hier_ag_h1_4(const uint4* __restrict__ inp,
             uint4* __restrict__ out,
             uint8_t* __restrict__ local_ipc,
             uint8_t* __restrict__ peer_ipc,
             uint8_t* __restrict__ my_host,
             uint8_t* __restrict__ peer_host,
             uint32_t* __restrict__ seq_ag_h1,
             int rank,
             int64_t nunits,
             int64_t row_u,
             int64_t ipc_ag_h1_base,
             int64_t host_ag_h1_base,
             unsigned long long spin_cycles) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq_ag_h1[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int is_ch0 = rank & 1;
  const int partner = rank ^ 1;
  const int rem_same = rank ^ 2;
  const int rem_other = rank ^ 3;

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);
  HostHeader* phh = reinterpret_cast<HostHeader*>(peer_host);

  const int64_t per = (nunits + nb - 1) / nb;
  const int64_t lo = static_cast<int64_t>(b) * per;
  const int64_t hi = (lo + per) < nunits ? (lo + per) : nunits;

  uint4* peer_slot = reinterpret_cast<uint4*>(
      peer_ipc + ipc_ag_h1_base +
      static_cast<int64_t>(p) * AG_H1_SLOT_BYTES);
  uint4* my_h_slot = reinterpret_cast<uint4*>(
      my_host + host_ag_h1_base +
      static_cast<int64_t>(p * 2 + is_ch0) * AG_H1_SLOT_BYTES);

  // Phase 1: publish local payload to local out (unless in-place), NVLink
  // partner IPC slot p, and own-island host channel slot.
  for (int64_t i = lo + tid; i < hi; i += nt) {
    const uint4 v = inp[i];
    if constexpr (!kInPlace) {
      out[ag_h1_out_index<kSideBySide>(rank, i, nunits, row_u)] = v;
    }
    st_cg_16(&peer_slot[i], v);
    st_cg_16(&my_h_slot[i], v);
  }

  __shared__ int aborted;
  if (tid == 0) aborted = 0;
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->ag_h1_nv12[p][b].v, gen);
    Flag* mf = is_ch0 ? &mhh->ag_h1_ch0[p][b] : &mhh->ag_h1_ch1[p][b];
    Flag* pf = is_ch0 ? &phh->ag_h1_ch0[p][b] : &phh->ag_h1_ch1[p][b];
    st_rel(&mf->v, gen);
    if (spin_eq(&lh->ag_h1_nv12[p][b].v, gen, spin_cycles)) aborted = 1;
    if (spin_eq(&pf->v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_all(seq_ag_h1, b, nb, tid, gen);
    return;
  }

  const uint4* local_slot = reinterpret_cast<const uint4*>(
      local_ipc + ipc_ag_h1_base +
      static_cast<int64_t>(p) * AG_H1_SLOT_BYTES);
  const uint4* peer_h_slot = reinterpret_cast<const uint4*>(
      peer_host + host_ag_h1_base +
      static_cast<int64_t>(p * 2 + is_ch0) * AG_H1_SLOT_BYTES);
  uint4* fwd_slot = reinterpret_cast<uint4*>(
      peer_ipc + ipc_ag_h1_base +
      static_cast<int64_t>(2 + p) * AG_H1_SLOT_BYTES);

  // Phase 2: partner's payload from local IPC; remote same-channel payload
  // from the peer host segment, written to out and forwarded across NVLink.
  for (int64_t i = lo + tid; i < hi; i += nt) {
    const uint4 vp = local_slot[i];
    out[ag_h1_out_index<kSideBySide>(partner, i, nunits, row_u)] = vp;
    const uint4 vr = peer_h_slot[i];
    out[ag_h1_out_index<kSideBySide>(rem_same, i, nunits, row_u)] = vr;
    st_cg_16(&fwd_slot[i], vr);
  }

  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->ag_h1_done[p][b].v, gen);
    if (spin_eq(&lh->ag_h1_done[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_all(seq_ag_h1, b, nb, tid, gen);
    return;
  }

  const uint4* local_fwd = reinterpret_cast<const uint4*>(
      local_ipc + ipc_ag_h1_base +
      static_cast<int64_t>(2 + p) * AG_H1_SLOT_BYTES);

  // Phase 3: partner-forwarded remote payload -> out[rem_other].
  for (int64_t i = lo + tid; i < hi; i += nt) {
    out[ag_h1_out_index<kSideBySide>(rem_other, i, nunits, row_u)] =
        local_fwd[i];
  }
  advance_seq_all(seq_ag_h1, b, nb, tid, gen);
}

// =========================================================================
// Track #5a: HierNv12 v9 2-barrier flat INT6 PostCollapse (M = 2..6).
// Stage 1: BF16 island exchange on NVLink (exactly flat_post_collapse).
// Stage 2: each warp (32 lanes = 32 units = 256 BF16) quantizes its island
// half-sum into a 208 B offset-binary 6-bit superblock (192 B data + 16 B
// FP16 scales) in the existing h1 host slot at 4160 B/row, then the host
// barrier releases the peer island's row.  Total: 2 barriers, 0 B spill.
// =========================================================================
static_assert(V9_ROW_Q6_BYTES == 4160, "flat_int6 row must be 4160 B");
static_assert(V9_ROW_Q6_BYTES % 64 == 0, "flat_int6 row must be 64 B aligned");

template <bool kFinalize>
__global__ void __launch_bounds__(V9_UNITS, 1)
hier_v9_flat_int6_post_collapse(
    const Vec<__nv_bfloat16, 8>* __restrict__ sublayer,
    const float* __restrict__ route_w,
    const Vec<__nv_bfloat16, 8>* __restrict__ shared,
    const Vec<__nv_bfloat16, 8>* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ pre_mix,
    const Vec<__nv_bfloat16, 8>* __restrict__ norm_weight,
    Vec<__nv_bfloat16, 8>* __restrict__ streams,
    Vec<__nv_bfloat16, 8>* __restrict__ layer_input,
    Vec<__nv_bfloat16, 8>* __restrict__ aux,
    uint8_t* __restrict__ local_ipc,
    uint8_t* __restrict__ peer_ipc,
    uint8_t* __restrict__ my_host,
    uint8_t* __restrict__ peer_host,
    uint32_t* __restrict__ seq_h12,
    int rank,
    int64_t ipc_h1_base,
    int64_t ipc_slot_bytes,
    int64_t h1_base_off,
    int64_t h1_slot_bytes,
    float norm_eps,
    unsigned long long spin_cycles,
    int seq_len) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int u = tid;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qsub = lane & 3;
  const int qgrp = lane >> 2;
  const int64_t r = static_cast<int64_t>(b);

  const uint32_t gen = seq_h12[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int island = rank >> 1;
  const int is_ch0 = rank & 1;

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);
  HostHeader* phh = reinterpret_cast<HostHeader*>(peer_host);

  const Vec<__nv_bfloat16, 8> v =
      hier_v9_sublayer<kFinalize>(sublayer, route_w, shared, r, u);
  st_cg_16(&reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
               peer_ipc + ipc_h1_base +
               static_cast<int64_t>(p) * ipc_slot_bytes)[r * V9_UNITS + u],
           v);

  __shared__ int aborted;
  __shared__ float s_sums[V9_WARPS];
  if (tid == 0) aborted = 0;
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->rs_ready[p][b].v, gen);
    if (spin_eq(&lh->rs_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
    return;
  }

  const Vec<__nv_bfloat16, 8> vp =
      reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(
          local_ipc + ipc_h1_base +
          static_cast<int64_t>(p) * ipc_slot_bytes)[r * V9_UNITS + u];
  Vec<__nv_bfloat16, 8> isl;
  float f[8];
  float amax = 0.0f;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    down(up(v.d[e]) + up(vp.d[e]), &isl.d[e]);
    f[e] = up(isl.d[e]);
    amax = fmaxf(amax, fabsf(f[e]));
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  const float amax_c = fminf(amax, 65504.0f * 31.0f);
  const bool live = amax_c > 1e-12f;
  const float inv_sc = live ? (31.0f / amax_c) : 0.0f;
  const uint32_t sc_u = static_cast<uint32_t>(
      __half_as_ushort(__float2half(live ? (amax_c / 31.0f) : 0.0f)));

  const int64_t h_off =
      h1_base_off + static_cast<int64_t>(p * 2 + is_ch0) * h1_slot_bytes;
  uint8_t* h_row = my_host + h_off + r * V9_ROW_Q6_BYTES;
  {
    const uint32_t sc_a =
        __shfl_sync(0xffffffffu, sc_u, (lane & 3) * 8);
    const uint32_t sc_b =
        __shfl_sync(0xffffffffu, sc_u, (lane & 3) * 8 + 4);
    if (lane < 4) {
      st_cg_4(&reinterpret_cast<uint32_t*>(h_row + V9_Q6_DATA_BYTES)
                   [warp * 4 + lane],
              sc_a | (sc_b << 16));
    }
  }
  uint32_t lo = 0u;
  uint32_t hi_u32 = 0u;
  {
    const uint32_t u0 =
        static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[0] * inv_sc))) + 31);
    const uint32_t u1 =
        static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[1] * inv_sc))) + 31);
    const uint32_t u2 =
        static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[2] * inv_sc))) + 31);
    const uint32_t u3 =
        static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[3] * inv_sc))) + 31);
    const uint32_t u4 =
        static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[4] * inv_sc))) + 31);
    const uint32_t u5 =
        static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[5] * inv_sc))) + 31);
    const uint32_t u6 =
        static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[6] * inv_sc))) + 31);
    const uint32_t u7 =
        static_cast<uint32_t>(max(-31, min(31, __float2int_rn(f[7] * inv_sc))) + 31);
    lo = u0 | (u1 << 6) | (u2 << 12) | (u3 << 18) | (u4 << 24) | ((u5 & 3u) << 30);
    hi_u32 = (u5 >> 2) | (u6 << 4) | (u7 << 10);
  }
  const uint32_t lo_nxt = __shfl_down_sync(0xffffffffu, lo, 1, 4);
  const uint32_t hi_nxt = __shfl_down_sync(0xffffffffu, hi_u32, 1, 4);
  if (qsub < 3) {
    uint2 pk;
    if (qsub == 0) {
      pk.x = lo;
      pk.y = hi_u32 | ((lo_nxt & 0xffffu) << 16);
    } else if (qsub == 1) {
      pk.x = (lo >> 16) | (hi_u32 << 16);
      pk.y = lo_nxt;
    } else {
      pk.x = hi_u32 | ((lo_nxt & 0xffffu) << 16);
      pk.y = (lo_nxt >> 16) | (hi_nxt << 16);
    }
    st_cg_8(&reinterpret_cast<uint2*>(h_row)[warp * 24 + qgrp * 3 + qsub],
            pk);
  }

  __syncthreads();
  if (tid == 0) {
    Flag* mf = is_ch0 ? &mhh->h1_ch0[p][b] : &mhh->h1_ch1[p][b];
    Flag* pf = is_ch0 ? &phh->h1_ch0[p][b] : &phh->h1_ch1[p][b];
    st_rel(&mf->v, gen);
    if (spin_eq(&pf->v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
    return;
  }

  const uint8_t* p_row = peer_host + h_off + r * V9_ROW_Q6_BYTES;
  const uint2 pk = (qsub < 3)
      ? reinterpret_cast<const uint2*>(p_row)[warp * 24 + qgrp * 3 + qsub]
      : make_uint2(0u, 0u);
  const uint32_t prev_x = __shfl_up_sync(0xffffffffu, pk.x, 1, 4);
  const uint32_t prev_y = __shfl_up_sync(0xffffffffu, pk.y, 1, 4);
  uint32_t plo;
  uint16_t phi;
  if (qsub == 0) {
    plo = pk.x;
    phi = static_cast<uint16_t>(pk.y & 0xffffu);
  } else if (qsub == 1) {
    plo = (prev_y >> 16) | ((pk.x & 0xffffu) << 16);
    phi = static_cast<uint16_t>(pk.x >> 16);
  } else if (qsub == 2) {
    plo = prev_y;
    phi = static_cast<uint16_t>(pk.x & 0xffffu);
  } else {
    plo = (prev_x >> 16) | ((prev_y & 0xffffu) << 16);
    phi = static_cast<uint16_t>(prev_y >> 16);
  }
  const float psc = __half2float(
      reinterpret_cast<const __half*>(p_row + V9_Q6_DATA_BYTES)[warp * 8 + qgrp]);
  const Vec<__nv_bfloat16, 8> pv = hier_v9_q6_dequant(plo, phi, psc);
  const Vec<__nv_bfloat16, 8> sq =
      hier_v9_q6_dequant(lo, static_cast<uint16_t>(hi_u32),
                         __half2float(__ushort_as_half(static_cast<uint16_t>(sc_u))));
  float xf[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float mine = up(sq.d[e]);
    const float peer = up(pv.d[e]);
    const float tot = (island == 0) ? (mine + peer) : (peer + mine);
    __nv_bfloat16 rb;
    down(tot, &rb);
    xf[e] = up(rb);
  }
  hier_v9_epilogue(post_mix, comb_mix, pre_mix, residual, norm_weight, streams,
                   layer_input, aux, r, u, norm_eps, xf, s_sums);
  advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
}

// <<< HIER_V9_EXT:kernels END
// >>> HIER_V9_COAL:kernels BEGIN
// =========================================================================
// HIER_V9_COAL: zero-spill coalesced 13 x uint4 INT6 half-duplex (`kQMode=4`)
// and register-resident T=2 pipelined (`kQMode=5`) v9 decode collectives.
//
// Wire row is 4,160 B = 20 warps * 208 B (13 uint4):
//   warp w bytes [w*208 .. w*208+191] = 24 packed uint2 (= 12 uint4) data
//   warp w bytes [w*208+192 .. w*208+207] = 4 uint32 scale pairs (= 1 uint4)
// Every warp stages its 208 B in `s_q6_pk[warp]` then issues one 13-lane
// `st_cg_16` burst; RX uses regular L1-cached `uint4` loads.  Both kernels
// preserve bit-identical math and protocol outcomes vs legacy integer INT6.
// =========================================================================
constexpr int V9_Q6_COAL_ROW_BYTES = V9_WARPS * 13 * 16;  // 4160 B
static_assert(V9_Q6_COAL_ROW_BYTES == 4160,
              "HIER_V9_COAL row wire size must be 4160 B");
static_assert(V9_Q6_COAL_ROW_BYTES == V9_ROW_Q6_BYTES,
              "HIER_V9_COAL row wire size must match V9_ROW_Q6_BYTES");
static_assert((V9_Q6_COAL_ROW_BYTES % 64) == 0,
              "HIER_V9_COAL row wire size must be 64 B aligned");
static_assert((208 % 16) == 0 && (V9_WARPS * 208 % 64) == 0,
              "HIER_V9_COAL warp slice must stay 16 B aligned");

// One owned row: identical NV12 sum + amax + 6-bit pack as legacy
// `hier_v9_h1_int6_post_collapse`, but staged into per-warp SMEM and emitted
// as one coalesced 13-lane `st_cg_16` burst (208 B = 12 x uint4 data + 1 x
// uint4 scales).  Returns (lo, hi_u32 | sc_u << 16) for the later RX dequant.
template <bool kFinalize>
__device__ __forceinline__ uint2 hier_v9_q6_coal_tx_row(
    const Vec<__nv_bfloat16, 8>* __restrict__ sublayer,
    const float* __restrict__ route_w,
    const Vec<__nv_bfloat16, 8>* __restrict__ shared,
    const Vec<__nv_bfloat16, 8>* __restrict__ local_slot,
    uint8_t* __restrict__ h_row,
    int64_t r,
    int u,
    int warp,
    int lane,
    uint4* __restrict__ s_row) {
  const int64_t unit = r * V9_UNITS + u;
  const Vec<__nv_bfloat16, 8> v =
      hier_v9_sublayer<kFinalize>(sublayer, route_w, shared, r, u);
  const Vec<__nv_bfloat16, 8> vp = local_slot[unit];
  float f[8];
  float amax = 0.0f;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float sv = up(v.d[e]) + up(vp.d[e]);
    f[e] = sv;
    amax = fmaxf(amax, fabsf(sv));
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  const float amax_c = fminf(amax, 65504.0f * 31.0f);
  const bool live = amax_c > 1e-12f;
  const float inv_sc = live ? (31.0f / amax_c) : 0.0f;
  const uint32_t sc_u = static_cast<uint32_t>(
      __half_as_ushort(__float2half(live ? (amax_c / 31.0f) : 0.0f)));
  {
    const uint32_t sc_a = __shfl_sync(0xffffffffu, sc_u, (lane & 3) * 8);
    const uint32_t sc_b = __shfl_sync(0xffffffffu, sc_u, (lane & 3) * 8 + 4);
    if (lane < 4) {
      reinterpret_cast<uint32_t*>(&s_row[12])[lane] = sc_a | (sc_b << 16);
    }
  }
  uint32_t lo = 0u;
  uint32_t hi_u32 = 0u;
  {
    const uint32_t u0 = static_cast<uint32_t>(
        max(-31, min(31, __float2int_rn(f[0] * inv_sc))) + 31);
    const uint32_t u1 = static_cast<uint32_t>(
        max(-31, min(31, __float2int_rn(f[1] * inv_sc))) + 31);
    const uint32_t u2 = static_cast<uint32_t>(
        max(-31, min(31, __float2int_rn(f[2] * inv_sc))) + 31);
    const uint32_t u3 = static_cast<uint32_t>(
        max(-31, min(31, __float2int_rn(f[3] * inv_sc))) + 31);
    const uint32_t u4 = static_cast<uint32_t>(
        max(-31, min(31, __float2int_rn(f[4] * inv_sc))) + 31);
    const uint32_t u5 = static_cast<uint32_t>(
        max(-31, min(31, __float2int_rn(f[5] * inv_sc))) + 31);
    const uint32_t u6 = static_cast<uint32_t>(
        max(-31, min(31, __float2int_rn(f[6] * inv_sc))) + 31);
    const uint32_t u7 = static_cast<uint32_t>(
        max(-31, min(31, __float2int_rn(f[7] * inv_sc))) + 31);
    lo = u0 | (u1 << 6) | (u2 << 12) | (u3 << 18) | (u4 << 24) |
         ((u5 & 3u) << 30);
    hi_u32 = (u5 >> 2) | (u6 << 4) | (u7 << 10);
  }
  const uint32_t lo_nxt = __shfl_down_sync(0xffffffffu, lo, 1, 4);
  const uint32_t hi_nxt = __shfl_down_sync(0xffffffffu, hi_u32, 1, 4);
  const int qsub = lane & 3;
  const int qgrp = lane >> 2;
  if (qsub < 3) {
    uint2 pk;
    if (qsub == 0) {
      pk.x = lo;
      pk.y = hi_u32 | ((lo_nxt & 0xffffu) << 16);
    } else if (qsub == 1) {
      pk.x = (lo >> 16) | (hi_u32 << 16);
      pk.y = lo_nxt;
    } else {
      pk.x = hi_u32 | ((lo_nxt & 0xffffu) << 16);
      pk.y = (lo_nxt >> 16) | (hi_nxt << 16);
    }
    reinterpret_cast<uint2*>(s_row)[qgrp * 3 + qsub] = pk;
  }
  __syncwarp();
  if (lane < 13) {
    const uint4 pk4 = s_row[lane];
    st_cg_16(&reinterpret_cast<uint4*>(h_row)[warp * 13 + lane], pk4);
  }
  __syncwarp();
  return make_uint2(lo, hi_u32 | (sc_u << 16));
}

// One owned row RX: regular L1-cached uint4 load (no cache-bypass store
// qualifier), SMEM staging, identical unpack/dequant + island order + NV12
// dst_out store + fused epilogue.
__device__ __forceinline__ void hier_v9_q6_coal_rx_row(
    const uint8_t* __restrict__ p_row,
    uint4* __restrict__ s_row,
    int warp,
    int lane,
    int u,
    uint32_t qlo,
    uint32_t qhi_sc,
    int island,
    Vec<__nv_bfloat16, 8>* __restrict__ dst_out,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ pre_mix,
    const Vec<__nv_bfloat16, 8>* __restrict__ residual,
    const Vec<__nv_bfloat16, 8>* __restrict__ norm_weight,
    Vec<__nv_bfloat16, 8>* __restrict__ streams,
    Vec<__nv_bfloat16, 8>* __restrict__ layer_input,
    Vec<__nv_bfloat16, 8>* __restrict__ aux,
    int64_t r,
    float norm_eps,
    float* s_sums) {
  if (lane < 13) {
    s_row[lane] = reinterpret_cast<const uint4*>(p_row)[warp * 13 + lane];
  }
  __syncwarp();
  const int qsub = lane & 3;
  const int qgrp = lane >> 2;
  uint2 pk = (qsub < 3)
      ? reinterpret_cast<const uint2*>(s_row)[qgrp * 3 + qsub]
      : make_uint2(0u, 0u);
  const uint32_t prev_x = __shfl_up_sync(0xffffffffu, pk.x, 1, 4);
  const uint32_t prev_y = __shfl_up_sync(0xffffffffu, pk.y, 1, 4);
  uint32_t plo;
  uint16_t phi;
  if (qsub == 0) {
    plo = pk.x;
    phi = static_cast<uint16_t>(pk.y & 0xffffu);
  } else if (qsub == 1) {
    plo = (prev_y >> 16) | ((pk.x & 0xffffu) << 16);
    phi = static_cast<uint16_t>(pk.x >> 16);
  } else if (qsub == 2) {
    plo = prev_y;
    phi = static_cast<uint16_t>(pk.x & 0xffffu);
  } else {
    plo = (prev_x >> 16) | ((prev_y & 0xffffu) << 16);
    phi = static_cast<uint16_t>(prev_y >> 16);
  }
  const float psc = __half2float(
      reinterpret_cast<const __half*>(s_row + 12)[qgrp]);
  __syncwarp();
  const Vec<__nv_bfloat16, 8> pv = hier_v9_q6_dequant(plo, phi, psc);
  const Vec<__nv_bfloat16, 8> sq = hier_v9_q6_dequant(
      qlo, static_cast<uint16_t>(qhi_sc & 0xffffu),
      __half2float(__ushort_as_half(static_cast<uint16_t>(qhi_sc >> 16))));
  Vec<__nv_bfloat16, 8> tv;
  float xf[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float mine = up(sq.d[e]);
    const float peer = up(pv.d[e]);
    const float tot = (island == 0) ? (mine + peer) : (peer + mine);
    down(tot, &tv.d[e]);
    xf[e] = up(tv.d[e]);
  }
  st_cg_16(&dst_out[r * V9_UNITS + u], tv);
  hier_v9_epilogue(post_mix, comb_mix, pre_mix, residual, norm_weight,
                   streams, layer_input, aux, r, u, norm_eps, xf, s_sums);
  __syncwarp();
}

template <bool kFinalize>
__global__ void __launch_bounds__(V9_UNITS, 1)
hier_v9_h1_int6_coal_post_collapse(
    const Vec<__nv_bfloat16, 8>* __restrict__ sublayer,
    const float* __restrict__ route_w,
    const Vec<__nv_bfloat16, 8>* __restrict__ shared,
    const Vec<__nv_bfloat16, 8>* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ pre_mix,
    const Vec<__nv_bfloat16, 8>* __restrict__ norm_weight,
    Vec<__nv_bfloat16, 8>* __restrict__ streams,
    Vec<__nv_bfloat16, 8>* __restrict__ layer_input,
    Vec<__nv_bfloat16, 8>* __restrict__ aux,
    uint8_t* __restrict__ local_ipc,
    uint8_t* __restrict__ peer_ipc,
    uint8_t* __restrict__ my_host,
    uint8_t* __restrict__ peer_host,
    uint32_t* __restrict__ seq_h12,
    int rank,
    int64_t ipc_h1_base,
    int64_t ipc_slot_bytes,
    int64_t h1_base_off,
    int64_t h1_slot_bytes,
    float norm_eps,
    unsigned long long spin_cycles,
    int nrows,
    int seq_len) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int u = tid;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint32_t gen = seq_h12[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int island = rank >> 1;
  const int is_ch0 = rank & 1;

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);
  HostHeader* phh = reinterpret_cast<HostHeader*>(peer_host);

  const int m_ch0 = (nrows + 1) >> 1;
  const int my_cnt = is_ch0 ? (nrows - m_ch0) : m_ch0;
  const int pt_cnt = is_ch0 ? m_ch0 : (nrows - m_ch0);
  const int my_base = is_ch0 ? m_ch0 : 0;
  const int pt_base = is_ch0 ? 0 : m_ch0;
  const int my_per = (my_cnt + nb - 1) / nb;
  const int pt_per = (pt_cnt + nb - 1) / nb;
  const int my_lo = b * my_per;
  const int my_hi = (my_lo + my_per) < my_cnt ? (my_lo + my_per) : my_cnt;
  const int pt_lo = b * pt_per;
  const int pt_hi = (pt_lo + pt_per) < pt_cnt ? (pt_lo + pt_per) : pt_cnt;

  const int64_t h_off =
      h1_base_off + static_cast<int64_t>(p * 2 + is_ch0) * h1_slot_bytes;
  uint8_t* my_qh = my_host + h_off;
  const uint8_t* peer_qh = peer_host + h_off;

  Vec<__nv_bfloat16, 8>* peer_slot =
      reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
          peer_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  const Vec<__nv_bfloat16, 8>* local_slot =
      reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(
          local_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);

  __shared__ int aborted;
  __shared__ float s_sums[V9_WARPS];
  __shared__ uint4 s_q6_pk[V9_WARPS][13];
  if (tid == 0) aborted = 0;
  __syncthreads();

  for (int t = pt_lo; t < pt_hi; ++t) {
    const int64_t r = static_cast<int64_t>(pt_base + t);
    const Vec<__nv_bfloat16, 8> v =
        hier_v9_sublayer<kFinalize>(sublayer, route_w, shared, r, u);
    st_cg_16(&peer_slot[r * V9_UNITS + u], v);
  }

  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->rs_ready[p][b].v, gen);
    if (spin_eq(&lh->rs_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
    return;
  }

  uint32_t qlo[V9_MAX_PER_BLOCK];
  uint32_t qhi_sc[V9_MAX_PER_BLOCK];
#pragma unroll
  for (int t = 0; t < V9_MAX_PER_BLOCK; ++t) {
    const int rr = my_lo + t;
    if (rr < my_hi) {
      const int64_t r = static_cast<int64_t>(my_base + rr);
      uint8_t* h_row = my_qh + r * V9_ROW_Q6_BYTES;
      const uint2 q = hier_v9_q6_coal_tx_row<kFinalize>(
          sublayer, route_w, shared, local_slot, h_row, r, u, warp, lane,
          s_q6_pk[warp]);
      qlo[t] = q.x;
      qhi_sc[t] = q.y;
    }
  }

  __syncthreads();
  if (tid == 0) {
    Flag* mf = is_ch0 ? &mhh->h1_i8_ch0[p][b] : &mhh->h1_i8_ch1[p][b];
    Flag* pf = is_ch0 ? &phh->h1_i8_ch0[p][b] : &phh->h1_i8_ch1[p][b];
    st_rel(&mf->v, gen);
    if (spin_eq(&pf->v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
    return;
  }

  Vec<__nv_bfloat16, 8>* dst_out =
      reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
          peer_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);

#pragma unroll
  for (int t = 0; t < V9_MAX_PER_BLOCK; ++t) {
    const int rr = my_lo + t;
    if (rr < my_hi) {
      const int64_t r = static_cast<int64_t>(my_base + rr);
      const uint8_t* p_row = peer_qh + r * V9_ROW_Q6_BYTES;
      hier_v9_q6_coal_rx_row(
          p_row, s_q6_pk[warp], warp, lane, u, qlo[t], qhi_sc[t], island,
          dst_out, post_mix, comb_mix, pre_mix, residual, norm_weight,
          streams, layer_input, aux, r, norm_eps, s_sums);
    }
  }

  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->v9_ag[p][b].v, gen);
    if (spin_eq(&lh->v9_ag[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
    return;
  }

  const Vec<__nv_bfloat16, 8>* src_out =
      reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(
          local_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);
  for (int t = pt_lo; t < pt_hi; ++t) {
    const int64_t r = static_cast<int64_t>(pt_base + t);
    const Vec<__nv_bfloat16, 8> tv = src_out[r * V9_UNITS + u];
    float xf[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) xf[e] = up(tv.d[e]);
    hier_v9_epilogue(post_mix, comb_mix, pre_mix, residual, norm_weight,
                     streams, layer_input, aux, r, u, norm_eps, xf, s_sums);
  }
  advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
}

template <bool kFinalize>
__global__ void __launch_bounds__(V9_UNITS, 1)
hier_v9_h1_int6_t2_post_collapse(
    const Vec<__nv_bfloat16, 8>* __restrict__ sublayer,
    const float* __restrict__ route_w,
    const Vec<__nv_bfloat16, 8>* __restrict__ shared,
    const Vec<__nv_bfloat16, 8>* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ pre_mix,
    const Vec<__nv_bfloat16, 8>* __restrict__ norm_weight,
    Vec<__nv_bfloat16, 8>* __restrict__ streams,
    Vec<__nv_bfloat16, 8>* __restrict__ layer_input,
    Vec<__nv_bfloat16, 8>* __restrict__ aux,
    uint8_t* __restrict__ local_ipc,
    uint8_t* __restrict__ peer_ipc,
    uint8_t* __restrict__ my_host,
    uint8_t* __restrict__ peer_host,
    uint32_t* __restrict__ seq_h12,
    int rank,
    int64_t ipc_h1_base,
    int64_t ipc_slot_bytes,
    int64_t h1_base_off,
    int64_t h1_slot_bytes,
    float norm_eps,
    unsigned long long spin_cycles,
    int nrows,
    int seq_len) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int u = tid;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint32_t gen = seq_h12[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int island = rank >> 1;
  const int is_ch0 = rank & 1;

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);
  HostHeader* phh = reinterpret_cast<HostHeader*>(peer_host);

  const int m_ch0 = (nrows + 1) >> 1;
  const int my_cnt = is_ch0 ? (nrows - m_ch0) : m_ch0;
  const int my_base = is_ch0 ? m_ch0 : 0;
  const int my_per = (my_cnt + nb - 1) / nb;
  const int my_lo = b * my_per;
  const int my_hi = (my_lo + my_per) < my_cnt ? (my_lo + my_per) : my_cnt;
  const int my_cnt_b = (my_hi > my_lo) ? (my_hi - my_lo) : 0;
  const int t0_cnt = (my_cnt_b + 1) / 2;
  const int my_row0 = my_base + my_lo;

  const int64_t h_off =
      h1_base_off + static_cast<int64_t>(p * 2 + is_ch0) * h1_slot_bytes;
  uint8_t* my_qh = my_host + h_off;
  const uint8_t* peer_qh = peer_host + h_off;

  Vec<__nv_bfloat16, 8>* peer_slot =
      reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
          peer_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  const Vec<__nv_bfloat16, 8>* local_slot =
      reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(
          local_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);

  __shared__ int aborted;
  __shared__ int s_pt_range[2];
  __shared__ float s_sums[V9_WARPS];
  __shared__ uint4 s_q6_pk[V9_WARPS][13];
  __shared__ uint2 s_qsave[V9_MAX_PER_BLOCK][V9_UNITS];
  if (tid == 0) {
    aborted = 0;
    const int pt_cnt = is_ch0 ? m_ch0 : (nrows - m_ch0);
    const int pt_base = is_ch0 ? 0 : m_ch0;
    const int pt_per = (pt_cnt + nb - 1) / nb;
    const int pt_lo = b * pt_per;
    const int pt_hi = (pt_lo + pt_per) < pt_cnt ? (pt_lo + pt_per) : pt_cnt;
    s_pt_range[0] = pt_base + pt_lo;
    s_pt_range[1] = pt_base + pt_hi;
  }
  __syncthreads();

  // Stage 1: NV12 RS push + barrier.
  for (int r_i = s_pt_range[0]; r_i < s_pt_range[1]; ++r_i) {
    const int64_t r = static_cast<int64_t>(r_i);
    const Vec<__nv_bfloat16, 8> v =
        hier_v9_sublayer<kFinalize>(sublayer, route_w, shared, r, u);
    st_cg_16(&peer_slot[r * V9_UNITS + u], v);
  }
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->rs_ready[p][b].v, gen);
    if (spin_eq(&lh->rs_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
    return;
  }

  // Stage 2: Tile 0 compute + coalesced 13-lane TX.  Release mf0
  // non-blocking so Tile 0 PCIe DMA + remote flag propagation start now.
  // Stash packed q6 words in bank-conflict-free SMEM (15 KiB) so Tile 1
  // live ranges never spill registers across Stage 4's epilogue.
#pragma unroll
  for (int t = 0; t < V9_MAX_PER_BLOCK; ++t) {
    if (t < t0_cnt) {
      const int64_t r = static_cast<int64_t>(my_row0 + t);
      uint8_t* h_row = my_qh + r * V9_ROW_Q6_BYTES;
      s_qsave[t][u] = hier_v9_q6_coal_tx_row<kFinalize>(
          sublayer, route_w, shared, local_slot, h_row, r, u, warp, lane,
          s_q6_pk[warp]);
    }
  }
  __syncthreads();
  if (tid == 0) {
    Flag* mf0 = is_ch0 ? &mhh->h1_fd_ch0[p][b][0]
                       : &mhh->h1_fd_ch1[p][b][0];
    st_rel(&mf0->v, gen);
  }

  // Stage 3: Tile 1 compute + coalesced TX (overlaps Tile 0 PCIe TX).
  // Release mf1, then wait ONLY for peer Tile 0.
#pragma unroll
  for (int t = 0; t < V9_MAX_PER_BLOCK; ++t) {
    if (t >= t0_cnt && t < my_cnt_b) {
      const int64_t r = static_cast<int64_t>(my_row0 + t);
      uint8_t* h_row = my_qh + r * V9_ROW_Q6_BYTES;
      s_qsave[t][u] = hier_v9_q6_coal_tx_row<kFinalize>(
          sublayer, route_w, shared, local_slot, h_row, r, u, warp, lane,
          s_q6_pk[warp]);
    }
  }
  __syncthreads();
  if (tid == 0) {
    Flag* mf1 = is_ch0 ? &mhh->h1_fd_ch0[p][b][1]
                       : &mhh->h1_fd_ch1[p][b][1];
    Flag* pf0 = is_ch0 ? &phh->h1_fd_ch0[p][b][0]
                       : &phh->h1_fd_ch1[p][b][0];
    st_rel(&mf1->v, gen);
    if (spin_eq(&pf0->v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
    return;
  }

  Vec<__nv_bfloat16, 8>* dst_out =
      reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
          peer_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);

  // Stage 4: Tile 0 coalesced RX + dequant + NV12 dst_out + epilogue
  // (overlaps 100% with Tile 1 PCIe TX and remote flag arrival).
#pragma unroll
  for (int t = 0; t < V9_MAX_PER_BLOCK; ++t) {
    if (t < t0_cnt) {
      const int64_t r = static_cast<int64_t>(my_row0 + t);
      const uint8_t* p_row = peer_qh + r * V9_ROW_Q6_BYTES;
      const uint2 q = s_qsave[t][u];
      hier_v9_q6_coal_rx_row(
          p_row, s_q6_pk[warp], warp, lane, u, q.x, q.y, island,
          dst_out, post_mix, comb_mix, pre_mix, residual, norm_weight,
          streams, layer_input, aux, r, norm_eps, s_sums);
    }
  }

  // Stage 5: wait peer Tile 1, Tile 1 RX + epilogue, NV12 AG barrier,
  // partner rows' epilogue, advance sequence.
  __syncthreads();
  if (tid == 0) {
    Flag* pf1 = is_ch0 ? &phh->h1_fd_ch0[p][b][1]
                       : &phh->h1_fd_ch1[p][b][1];
    if (spin_eq(&pf1->v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
    return;
  }
#pragma unroll
  for (int t = 0; t < V9_MAX_PER_BLOCK; ++t) {
    if (t >= t0_cnt && t < my_cnt_b) {
      const int64_t r = static_cast<int64_t>(my_row0 + t);
      const uint8_t* p_row = peer_qh + r * V9_ROW_Q6_BYTES;
      const uint2 q = s_qsave[t][u];
      hier_v9_q6_coal_rx_row(
          p_row, s_q6_pk[warp], warp, lane, u, q.x, q.y, island,
          dst_out, post_mix, comb_mix, pre_mix, residual, norm_weight,
          streams, layer_input, aux, r, norm_eps, s_sums);
    }
  }
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->v9_ag[p][b].v, gen);
    if (spin_eq(&lh->v9_ag[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
    return;
  }

  const Vec<__nv_bfloat16, 8>* src_out =
      reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(
          local_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);
  for (int r_i = s_pt_range[0]; r_i < s_pt_range[1]; ++r_i) {
    const int64_t r = static_cast<int64_t>(r_i);
    const Vec<__nv_bfloat16, 8> tv = src_out[r * V9_UNITS + u];
    float xf[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) xf[e] = up(tv.d[e]);
    hier_v9_epilogue(post_mix, comb_mix, pre_mix, residual, norm_weight,
                     streams, layer_input, aux, r, u, norm_eps, xf, s_sums);
  }
  advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
}

// <<< HIER_V9_COAL:kernels END
// >>> HIER_V9_COAL_V2:kernels BEGIN
// =========================================================================
// HIER_V9_COAL_V2: 64 B-aligned 192 B + 16 B wire layout, decoupled RX with
// overlapped owned epilogues, and cross-QPI push/pull direction template.
//
// Row wire size remains exactly 4,160 B (20 warps):
//   [0..3839]   20 warps x 12 uint4 = 192 B/warp (3 exact 64 B cache lines)
//   [3840..4159] 20 warps x 1 uint4 = 16 B scales (64 B-aligned bank start)
// =========================================================================
constexpr int V9_Q6_COAL_V2_DATA_BYTES = V9_WARPS * 12 * 16;  // 3840 B
constexpr int V9_Q6_COAL_V2_SC_BYTES = V9_WARPS * 16;         // 320 B
constexpr int V9_Q6_COAL_V2_ROW_BYTES =
    V9_Q6_COAL_V2_DATA_BYTES + V9_Q6_COAL_V2_SC_BYTES;        // 4160 B
static_assert(V9_Q6_COAL_V2_DATA_BYTES == 3840,
              "HIER_V9_COAL_V2 data bank must be 3840 B");
static_assert(V9_Q6_COAL_V2_DATA_BYTES == V9_Q6_DATA_BYTES,
              "HIER_V9_COAL_V2 data bank must match V9_Q6_DATA_BYTES");
static_assert((V9_Q6_COAL_V2_DATA_BYTES % 64) == 0,
              "HIER_V9_COAL_V2 data bank must be 64 B aligned");
static_assert((V9_WARPS * 12 * 16) % 64 == 0,
              "HIER_V9_COAL_V2 per-warp stride must stay 64 B aligned");
static_assert(V9_Q6_COAL_V2_ROW_BYTES == V9_ROW_Q6_BYTES,
              "HIER_V9_COAL_V2 row wire size must match V9_ROW_Q6_BYTES");
static_assert(V9_Q6_COAL_V2_ROW_BYTES == 4160,
              "HIER_V9_COAL_V2 row wire size must be 4160 B");

template <bool kFinalize>
__device__ __forceinline__ uint2 hier_v9_q6_coal_v2_tx_row(
    const Vec<__nv_bfloat16, 8>* __restrict__ sublayer,
    const float* __restrict__ route_w,
    const Vec<__nv_bfloat16, 8>* __restrict__ shared,
    const Vec<__nv_bfloat16, 8>* __restrict__ local_slot,
    uint8_t* __restrict__ h_row,
    int64_t r,
    int u,
    int warp,
    int lane,
    uint4* __restrict__ s_row) {
  const int64_t unit = r * V9_UNITS + u;
  const Vec<__nv_bfloat16, 8> v =
      hier_v9_sublayer<kFinalize>(sublayer, route_w, shared, r, u);
  const Vec<__nv_bfloat16, 8> vp = local_slot[unit];
  float f[8];
  float amax = 0.0f;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float sv = up(v.d[e]) + up(vp.d[e]);
    f[e] = sv;
    amax = fmaxf(amax, fabsf(sv));
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  const float amax_c = fminf(amax, 65504.0f * 31.0f);
  const bool live = amax_c > 1e-12f;
  const float inv_sc = live ? (31.0f / amax_c) : 0.0f;
  const uint32_t sc_u = static_cast<uint32_t>(
      __half_as_ushort(__float2half(live ? (amax_c / 31.0f) : 0.0f)));
  {
    const uint32_t sc_a = __shfl_sync(0xffffffffu, sc_u, (lane & 3) * 8);
    const uint32_t sc_b = __shfl_sync(0xffffffffu, sc_u, (lane & 3) * 8 + 4);
    if (lane < 4) {
      reinterpret_cast<uint32_t*>(&s_row[12])[lane] = sc_a | (sc_b << 16);
    }
  }
  uint32_t lo = 0u;
  uint32_t hi_u32 = 0u;
  {
    const uint32_t u0 = static_cast<uint32_t>(
        max(-31, min(31, __float2int_rn(f[0] * inv_sc))) + 31);
    const uint32_t u1 = static_cast<uint32_t>(
        max(-31, min(31, __float2int_rn(f[1] * inv_sc))) + 31);
    const uint32_t u2 = static_cast<uint32_t>(
        max(-31, min(31, __float2int_rn(f[2] * inv_sc))) + 31);
    const uint32_t u3 = static_cast<uint32_t>(
        max(-31, min(31, __float2int_rn(f[3] * inv_sc))) + 31);
    const uint32_t u4 = static_cast<uint32_t>(
        max(-31, min(31, __float2int_rn(f[4] * inv_sc))) + 31);
    const uint32_t u5 = static_cast<uint32_t>(
        max(-31, min(31, __float2int_rn(f[5] * inv_sc))) + 31);
    const uint32_t u6 = static_cast<uint32_t>(
        max(-31, min(31, __float2int_rn(f[6] * inv_sc))) + 31);
    const uint32_t u7 = static_cast<uint32_t>(
        max(-31, min(31, __float2int_rn(f[7] * inv_sc))) + 31);
    lo = u0 | (u1 << 6) | (u2 << 12) | (u3 << 18) | (u4 << 24) |
         ((u5 & 3u) << 30);
    hi_u32 = (u5 >> 2) | (u6 << 4) | (u7 << 10);
  }
  const uint32_t lo_nxt = __shfl_down_sync(0xffffffffu, lo, 1, 4);
  const uint32_t hi_nxt = __shfl_down_sync(0xffffffffu, hi_u32, 1, 4);
  const int qsub = lane & 3;
  const int qgrp = lane >> 2;
  if (qsub < 3) {
    uint2 pk;
    if (qsub == 0) {
      pk.x = lo;
      pk.y = hi_u32 | ((lo_nxt & 0xffffu) << 16);
    } else if (qsub == 1) {
      pk.x = (lo >> 16) | (hi_u32 << 16);
      pk.y = lo_nxt;
    } else {
      pk.x = hi_u32 | ((lo_nxt & 0xffffu) << 16);
      pk.y = (lo_nxt >> 16) | (hi_nxt << 16);
    }
    reinterpret_cast<uint2*>(s_row)[qgrp * 3 + qsub] = pk;
  }
  __syncwarp();
  if (lane < 12) {
    const uint4 pk4 = s_row[lane];
    st_cg_16(&reinterpret_cast<uint4*>(h_row)[warp * 12 + lane], pk4);
  } else if (lane == 12) {
    const uint4 sc4 = s_row[12];
    st_cg_16(&reinterpret_cast<uint4*>(h_row + 3840)[warp], sc4);
  }
  __syncwarp();
  return make_uint2(lo, hi_u32 | (sc_u << 16));
}

__device__ __forceinline__ void hier_v9_q6_coal_v2_rx_stage(
    const uint8_t* __restrict__ p_row,
    uint4* __restrict__ s_row,
    int warp,
    int lane) {
  if (lane < 12) {
    s_row[lane] = reinterpret_cast<const uint4*>(p_row)[warp * 12 + lane];
  } else if (lane == 12) {
    s_row[12] = reinterpret_cast<const uint4*>(p_row + 3840)[warp];
  }
  __syncwarp();
}

__device__ __forceinline__ Vec<__nv_bfloat16, 8> hier_v9_q6_coal_v2_rx_sum(
    const uint8_t* __restrict__ p_row,
    uint4* __restrict__ s_row,
    int warp,
    int lane,
    uint32_t qlo,
    uint32_t qhi_sc,
    int island) {
  hier_v9_q6_coal_v2_rx_stage(p_row, s_row, warp, lane);
  const int qsub = lane & 3;
  const int qgrp = lane >> 2;
  uint2 pk = (qsub < 3)
      ? reinterpret_cast<const uint2*>(s_row)[qgrp * 3 + qsub]
      : make_uint2(0u, 0u);
  const uint32_t prev_x = __shfl_up_sync(0xffffffffu, pk.x, 1, 4);
  const uint32_t prev_y = __shfl_up_sync(0xffffffffu, pk.y, 1, 4);
  uint32_t plo;
  uint16_t phi;
  if (qsub == 0) {
    plo = pk.x;
    phi = static_cast<uint16_t>(pk.y & 0xffffu);
  } else if (qsub == 1) {
    plo = (prev_y >> 16) | ((pk.x & 0xffffu) << 16);
    phi = static_cast<uint16_t>(pk.x >> 16);
  } else if (qsub == 2) {
    plo = prev_y;
    phi = static_cast<uint16_t>(pk.x & 0xffffu);
  } else {
    plo = (prev_x >> 16) | ((prev_y & 0xffffu) << 16);
    phi = static_cast<uint16_t>(prev_y >> 16);
  }
  const float psc = __half2float(
      reinterpret_cast<const __half*>(s_row + 12)[qgrp]);
  __syncwarp();
  const Vec<__nv_bfloat16, 8> pv = hier_v9_q6_dequant(plo, phi, psc);
  const Vec<__nv_bfloat16, 8> sq = hier_v9_q6_dequant(
      qlo, static_cast<uint16_t>(qhi_sc & 0xffffu),
      __half2float(__ushort_as_half(static_cast<uint16_t>(qhi_sc >> 16))));
  Vec<__nv_bfloat16, 8> tv;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float mine = up(sq.d[e]);
    const float peer = up(pv.d[e]);
    const float tot = (island == 0) ? (mine + peer) : (peer + mine);
    down(tot, &tv.d[e]);
  }
  return tv;
}

template <bool kFinalize, bool kPushToPeer>
__global__ void __launch_bounds__(V9_UNITS, 1)
hier_v9_h1_int6_coal_v2_post_collapse(
    const Vec<__nv_bfloat16, 8>* __restrict__ sublayer,
    const float* __restrict__ route_w,
    const Vec<__nv_bfloat16, 8>* __restrict__ shared,
    const Vec<__nv_bfloat16, 8>* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ pre_mix,
    const Vec<__nv_bfloat16, 8>* __restrict__ norm_weight,
    Vec<__nv_bfloat16, 8>* __restrict__ streams,
    Vec<__nv_bfloat16, 8>* __restrict__ layer_input,
    Vec<__nv_bfloat16, 8>* __restrict__ aux,
    uint8_t* __restrict__ local_ipc,
    uint8_t* __restrict__ peer_ipc,
    uint8_t* __restrict__ my_host,
    uint8_t* __restrict__ peer_host,
    uint32_t* __restrict__ seq_h12,
    int rank,
    int64_t ipc_h1_base,
    int64_t ipc_slot_bytes,
    int64_t h1_base_off,
    int64_t h1_slot_bytes,
    float norm_eps,
    unsigned long long spin_cycles,
    int nrows,
    int seq_len) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int u = tid;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint32_t gen = seq_h12[b] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int island = rank >> 1;
  const int is_ch0 = rank & 1;

  IpcHeader* lh = reinterpret_cast<IpcHeader*>(local_ipc);
  IpcHeader* ph = reinterpret_cast<IpcHeader*>(peer_ipc);
  HostHeader* mhh = reinterpret_cast<HostHeader*>(my_host);
  HostHeader* phh = reinterpret_cast<HostHeader*>(peer_host);

  const int m_ch0 = (nrows + 1) >> 1;
  const int my_cnt = is_ch0 ? (nrows - m_ch0) : m_ch0;
  const int pt_cnt = is_ch0 ? m_ch0 : (nrows - m_ch0);
  const int my_base = is_ch0 ? m_ch0 : 0;
  const int pt_base = is_ch0 ? 0 : m_ch0;
  const int my_per = (my_cnt + nb - 1) / nb;
  const int pt_per = (pt_cnt + nb - 1) / nb;
  const int my_lo = b * my_per;
  const int my_hi = (my_lo + my_per) < my_cnt ? (my_lo + my_per) : my_cnt;
  const int pt_lo = b * pt_per;
  const int pt_hi = (pt_lo + pt_per) < pt_cnt ? (pt_lo + pt_per) : pt_cnt;

  const int64_t h_off =
      h1_base_off + static_cast<int64_t>(p * 2 + is_ch0) * h1_slot_bytes;
  uint8_t* tx_qh = kPushToPeer ? (peer_host + h_off) : (my_host + h_off);
  const uint8_t* rx_qh = kPushToPeer ? (my_host + h_off) : (peer_host + h_off);

  Vec<__nv_bfloat16, 8>* peer_slot =
      reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
          peer_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);
  const Vec<__nv_bfloat16, 8>* local_slot =
      reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(
          local_ipc + ipc_h1_base + static_cast<int64_t>(p) * ipc_slot_bytes);

  __shared__ int aborted;
  __shared__ float s_sums[V9_WARPS];
  __shared__ uint4 s_q6_pk[V9_WARPS][13];
  if (tid == 0) aborted = 0;
  __syncthreads();

  for (int t = pt_lo; t < pt_hi; ++t) {
    const int64_t r = static_cast<int64_t>(pt_base + t);
    const Vec<__nv_bfloat16, 8> v =
        hier_v9_sublayer<kFinalize>(sublayer, route_w, shared, r, u);
    st_cg_16(&peer_slot[r * V9_UNITS + u], v);
  }

  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->v9_coal_rs[p][b].v, gen);
    if (spin_eq(&lh->v9_coal_rs[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
    return;
  }

  uint32_t qlo[V9_MAX_PER_BLOCK];
  uint32_t qhi_sc[V9_MAX_PER_BLOCK];
#pragma unroll
  for (int t = 0; t < V9_MAX_PER_BLOCK; ++t) {
    const int rr = my_lo + t;
    if (rr < my_hi) {
      const int64_t r = static_cast<int64_t>(my_base + rr);
      uint8_t* h_row = tx_qh + r * V9_ROW_Q6_BYTES;
      const uint2 q = hier_v9_q6_coal_v2_tx_row<kFinalize>(
          sublayer, route_w, shared, local_slot, h_row, r, u, warp, lane,
          s_q6_pk[warp]);
      qlo[t] = q.x;
      qhi_sc[t] = q.y;
    }
  }

  __syncthreads();
  if (tid == 0) {
    HostHeader* sig_hh = kPushToPeer ? phh : mhh;
    HostHeader* wait_hh = kPushToPeer ? mhh : phh;
    Flag* sf = is_ch0 ? &sig_hh->v9_coal_ch0[p][b]
                      : &sig_hh->v9_coal_ch1[p][b];
    Flag* wf = is_ch0 ? &wait_hh->v9_coal_ch0[p][b]
                      : &wait_hh->v9_coal_ch1[p][b];
    st_rel(&sf->v, gen);
    if (spin_eq(&wf->v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
    return;
  }

  Vec<__nv_bfloat16, 8>* dst_out =
      reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
          peer_ipc + ipc_h1_base +
          static_cast<int64_t>(2 + p) * ipc_slot_bytes);

  // Pass 3: register-resident RX + NV12 dst_out + inline owned epilogues
  // (zero HBM stash roundtrip). Signal v9_coal_ag right after the
  // last owned row's dst_out write so the NV12 partner wakes while this rank
  // executes its final owned-row epilogue directly from registers.
  if (my_lo >= my_hi) {
    if (tid == 0) {
      st_rel(&ph->v9_coal_ag[p][b].v, gen);
    }
  } else {
#pragma unroll
    for (int t = 0; t < V9_MAX_PER_BLOCK; ++t) {
      const int rr = my_lo + t;
      if (rr < my_hi) {
        const int64_t r = static_cast<int64_t>(my_base + rr);
        const uint8_t* p_row = rx_qh + r * V9_ROW_Q6_BYTES;
        const Vec<__nv_bfloat16, 8> tv = hier_v9_q6_coal_v2_rx_sum(
            p_row, s_q6_pk[warp], warp, lane, qlo[t], qhi_sc[t], island);
        st_cg_16(&dst_out[r * V9_UNITS + u], tv);
        if (rr == my_hi - 1) {
          __syncthreads();
          if (tid == 0) {
            st_rel(&ph->v9_coal_ag[p][b].v, gen);
          }
        }
        float xf[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) xf[e] = up(tv.d[e]);
        hier_v9_epilogue(post_mix, comb_mix, pre_mix, residual, norm_weight,
                         streams, layer_input, aux, r, u, norm_eps, xf, s_sums);
      }
    }
  }

  if (tid == 0) {
    if (spin_eq(&lh->v9_coal_ag[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
    return;
  }

  const Vec<__nv_bfloat16, 8>* src_out =
      reinterpret_cast<const Vec<__nv_bfloat16, 8>*>(
          local_ipc + ipc_h1_base +
          static_cast<int64_t>(2 + p) * ipc_slot_bytes);
  for (int t = pt_lo; t < pt_hi; ++t) {
    const int64_t r = static_cast<int64_t>(pt_base + t);
    const Vec<__nv_bfloat16, 8> tv = src_out[r * V9_UNITS + u];
    float xf[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) xf[e] = up(tv.d[e]);
    hier_v9_epilogue(post_mix, comb_mix, pre_mix, residual, norm_weight,
                     streams, layer_input, aux, r, u, norm_eps, xf, s_sums);
  }
  advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);
}
// <<< HIER_V9_COAL_V2:kernels END
}  // namespace hiernv12

int64_t err_offset() {
  return static_cast<int64_t>(offsetof(hiernv12::HostHeader, err));
}

int64_t host_register(int64_t host_ptr, int64_t nbytes) {
  void* p = reinterpret_cast<void*>(host_ptr);
  CUDA_CHECK(cudaHostRegister(p, static_cast<size_t>(nbytes),
                              cudaHostRegisterMapped | cudaHostRegisterPortable));
  void* dev = nullptr;
  CUDA_CHECK(cudaHostGetDevicePointer(&dev, p, 0));
  return reinterpret_cast<int64_t>(dev);
}

void host_unregister(int64_t host_ptr) {
  CUDA_CHECK(cudaHostUnregister(reinterpret_cast<void*>(host_ptr)));
}

void enable_peer_access(int64_t peer_dev) {
  cudaError_t e = cudaDeviceEnablePeerAccess(static_cast<int>(peer_dev), 0);
  if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
    TORCH_CHECK(false, "cudaDeviceEnablePeerAccess failed: ", cudaGetErrorString(e));
  }
  cudaGetLastError();
}

std::vector<uint8_t> get_ipc_handle(at::Tensor buf) {
  cudaIpcMemHandle_t h;
  CUDA_CHECK(cudaIpcGetMemHandle(&h, buf.data_ptr()));
  std::vector<uint8_t> out(sizeof(cudaIpcMemHandle_t));
  memcpy(out.data(), &h, sizeof(cudaIpcMemHandle_t));
  return out;
}

int64_t open_ipc_handle(std::vector<uint8_t> raw) {
  TORCH_CHECK(raw.size() == sizeof(cudaIpcMemHandle_t), "bad ipc handle size");
  cudaIpcMemHandle_t h;
  memcpy(&h, raw.data(), sizeof(cudaIpcMemHandle_t));
  void* ptr = nullptr;
  CUDA_CHECK(cudaIpcOpenMemHandle(&ptr, h, cudaIpcMemLazyEnablePeerAccess));
  return reinterpret_cast<int64_t>(ptr);
}

void close_ipc_handle(int64_t ptr) {
  if (ptr != 0) cudaIpcCloseMemHandle(reinterpret_cast<void*>(ptr));
}

int64_t create_stream() {
  cudaStream_t s = nullptr;
  int lo = 0, hi = 0;
  CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
  CUDA_CHECK(cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, hi));
  return reinterpret_cast<int64_t>(s);
}

void destroy_stream(int64_t s) {
  if (s != 0) cudaStreamDestroy(reinterpret_cast<cudaStream_t>(s));
}

int64_t create_event() {
  cudaEvent_t ev = nullptr;
  CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
  return reinterpret_cast<int64_t>(ev);
}

void destroy_event(int64_t ev) {
  if (ev != 0) cudaEventDestroy(reinterpret_cast<cudaEvent_t>(ev));
}

void launch_flat(at::Tensor inp, at::Tensor out,
                 int64_t local_ipc, int64_t peer_ipc,
                 int64_t host0_dev, int64_t host1_dev,
                 at::Tensor seq_flat, int64_t rank,
                 int64_t flat_slot_bytes, int64_t spin_cycles) {
  const int64_t nunits = (inp.numel() * inp.element_size()) / 16;
  auto stream = c10::cuda::getCurrentCUDAStream();
  if (inp.scalar_type() == at::kBFloat16) {
    hiernv12::flat_oneshot_4<__nv_bfloat16, 8><<<1, 512, 0, stream>>>(
        reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(inp.data_ptr()),
        reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(out.data_ptr()),
        reinterpret_cast<uint8_t*>(local_ipc),
        reinterpret_cast<uint8_t*>(peer_ipc),
        reinterpret_cast<uint8_t*>(host0_dev),
        reinterpret_cast<uint8_t*>(host1_dev),
        reinterpret_cast<uint32_t*>(seq_flat.data_ptr()),
        static_cast<int>(rank), nunits, flat_slot_bytes,
        static_cast<unsigned long long>(spin_cycles));
  } else if (inp.scalar_type() == at::kFloat) {
    hiernv12::flat_oneshot_4<float, 4><<<1, 512, 0, stream>>>(
        reinterpret_cast<const hiernv12::Vec<float, 4>*>(inp.data_ptr()),
        reinterpret_cast<hiernv12::Vec<float, 4>*>(out.data_ptr()),
        reinterpret_cast<uint8_t*>(local_ipc),
        reinterpret_cast<uint8_t*>(peer_ipc),
        reinterpret_cast<uint8_t*>(host0_dev),
        reinterpret_cast<uint8_t*>(host1_dev),
        reinterpret_cast<uint32_t*>(seq_flat.data_ptr()),
        static_cast<int>(rank), nunits, flat_slot_bytes,
        static_cast<unsigned long long>(spin_cycles));
  } else {
    TORCH_CHECK(false, "unsupported dtype ", inp.dtype());
  }
  CUDA_CHECK(cudaGetLastError());
}

void launch_flat_v7(at::Tensor inp, at::Tensor out,
                    int64_t local_ipc, int64_t peer_ipc,
                    int64_t host0_dev, int64_t host1_dev,
                    at::Tensor seq_flat_v7, int64_t rank,
                    int64_t ipc_flat_base, int64_t host_flat_base,
                    int64_t flat_slot_bytes, int64_t spin_cycles) {
  const int64_t nunits = (inp.numel() * inp.element_size()) / 16;
  TORCH_CHECK(nunits * 16 <= flat_slot_bytes, "launch_flat_v7 exceeds flat_slot_bytes");
  auto stream = c10::cuda::getCurrentCUDAStream();
  hiernv12::flat_oneshot_4_v7<<<1, 640, 0, stream>>>(
      reinterpret_cast<const hiernv12::BF16x8*>(inp.data_ptr()),
      reinterpret_cast<hiernv12::BF16x8*>(out.data_ptr()),
      reinterpret_cast<uint8_t*>(local_ipc),
      reinterpret_cast<uint8_t*>(peer_ipc),
      reinterpret_cast<uint8_t*>(host0_dev),
      reinterpret_cast<uint8_t*>(host1_dev),
      reinterpret_cast<uint32_t*>(seq_flat_v7.data_ptr()),
      static_cast<int>(rank), nunits, ipc_flat_base, host_flat_base,
      flat_slot_bytes, static_cast<unsigned long long>(spin_cycles));
  CUDA_CHECK(cudaGetLastError());
}

void launch_flat_v8(at::Tensor inp, at::Tensor out,
                    int64_t local_ipc, int64_t peer_ipc,
                    int64_t host0_dev, int64_t host1_dev,
                    at::Tensor seq_flat_v8, int64_t rank,
                    int64_t ipc_flat_base, int64_t host_flat_base,
                    int64_t flat_slot_bytes, int64_t spin_cycles) {
  const int64_t nbytes = inp.numel() * inp.element_size();
  const int rows = static_cast<int>(nbytes / 10240);
  TORCH_CHECK(rows >= 1 && rows <= 16 && nbytes <= flat_slot_bytes,
              "launch_flat_v8 rows/size out of range: ", rows);
  auto stream = c10::cuda::getCurrentCUDAStream();
  hiernv12::flat_oneshot_4_v8<<<rows, 640, 0, stream>>>(
      reinterpret_cast<const hiernv12::BF16x8*>(inp.data_ptr()),
      reinterpret_cast<hiernv12::BF16x8*>(out.data_ptr()),
      reinterpret_cast<uint8_t*>(local_ipc),
      reinterpret_cast<uint8_t*>(peer_ipc),
      reinterpret_cast<uint8_t*>(host0_dev),
      reinterpret_cast<uint8_t*>(host1_dev),
      reinterpret_cast<uint32_t*>(seq_flat_v8.data_ptr()),
      static_cast<int>(rank), ipc_flat_base, host_flat_base,
      flat_slot_bytes, static_cast<unsigned long long>(spin_cycles));
  CUDA_CHECK(cudaGetLastError());
}

void launch_h1_int8_v7(at::Tensor inp, at::Tensor out, at::Tensor q_scratch,
                       int64_t local_ipc, int64_t peer_ipc,
                       int64_t my_host_dev, int64_t peer_host_dev,
                       at::Tensor seq_h1_i8, int64_t rank,
                       int64_t split_pct, int64_t ipc_h1_base,
                       int64_t ipc_slot_bytes,
                       int64_t h1_base_off, int64_t h1_slot_bytes,
                       int64_t blocks, int64_t spin_cycles) {
  const int64_t nunits = (inp.numel() * inp.element_size()) / 16;
  int64_t split_u = ((nunits * split_pct) / 100) & ~int64_t(31);
  if (split_u < 32) split_u = 32;
  if (split_u > nunits - 32) split_u = nunits - 32;
  int64_t nb = blocks > hiernv12::MAX_BLOCKS ? hiernv12::MAX_BLOCKS : (blocks < 1 ? 1 : blocks);
  auto stream = c10::cuda::getCurrentCUDAStream();
  hiernv12::hier_striped_int8_v7<<<nb, 1024, 0, stream>>>(
      reinterpret_cast<const hiernv12::BF16x8*>(inp.data_ptr()),
      reinterpret_cast<hiernv12::BF16x8*>(out.data_ptr()),
      reinterpret_cast<uint8_t*>(q_scratch.data_ptr()),
      reinterpret_cast<uint8_t*>(local_ipc),
      reinterpret_cast<uint8_t*>(peer_ipc),
      reinterpret_cast<uint8_t*>(my_host_dev),
      reinterpret_cast<uint8_t*>(peer_host_dev),
      reinterpret_cast<uint32_t*>(seq_h1_i8.data_ptr()),
      static_cast<int>(rank), nunits, split_u, ipc_h1_base, ipc_slot_bytes,
      h1_base_off, h1_slot_bytes, static_cast<unsigned long long>(spin_cycles));
  CUDA_CHECK(cudaGetLastError());
}

void launch_h1_int8_fd_v7(at::Tensor inp, at::Tensor out, at::Tensor q_scratch,
                          int64_t local_ipc, int64_t peer_ipc,
                          int64_t my_host_dev, int64_t peer_host_dev,
                          at::Tensor seq_h1_fd, int64_t rank,
                          int64_t split_pct, int64_t ipc_h1_base,
                          int64_t ipc_slot_bytes,
                          int64_t h1_base_off, int64_t h1_slot_bytes,
                          int64_t blocks, int64_t ntiles, int64_t spin_cycles) {
  const int64_t nunits = (inp.numel() * inp.element_size()) / 16;
  int64_t split_u = ((nunits * split_pct) / 100) & ~int64_t(31);
  if (split_u < 32) split_u = 32;
  if (split_u > nunits - 32) split_u = nunits - 32;
  int T = static_cast<int>(ntiles);
  if (T < 1) T = 1;
  if (T > hiernv12::MAX_FD_TILES) T = hiernv12::MAX_FD_TILES;
  int64_t nb = blocks > hiernv12::MAX_BLOCKS ? hiernv12::MAX_BLOCKS : (blocks < 1 ? 1 : blocks);
  auto stream = c10::cuda::getCurrentCUDAStream();
  hiernv12::hier_striped_int8_fd_v7<<<nb, 1024, 0, stream>>>(
      reinterpret_cast<const hiernv12::BF16x8*>(inp.data_ptr()),
      reinterpret_cast<hiernv12::BF16x8*>(out.data_ptr()),
      reinterpret_cast<uint8_t*>(q_scratch.data_ptr()),
      reinterpret_cast<uint8_t*>(local_ipc),
      reinterpret_cast<uint8_t*>(peer_ipc),
      reinterpret_cast<uint8_t*>(my_host_dev),
      reinterpret_cast<uint8_t*>(peer_host_dev),
      reinterpret_cast<uint32_t*>(seq_h1_fd.data_ptr()),
      static_cast<int>(rank), nunits, split_u, ipc_h1_base, ipc_slot_bytes,
      h1_base_off, h1_slot_bytes, T, static_cast<unsigned long long>(spin_cycles));
  CUDA_CHECK(cudaGetLastError());
}

void launch_h1_bf16_fd_v7(at::Tensor inp, at::Tensor out, at::Tensor scratch,
                          int64_t local_ipc, int64_t peer_ipc,
                          int64_t my_host_dev, int64_t peer_host_dev,
                          at::Tensor seq_h1_fd, int64_t rank,
                          int64_t split_pct, int64_t ipc_h1_base,
                          int64_t ipc_slot_bytes,
                          int64_t h1_base_off, int64_t h1_slot_bytes,
                          int64_t blocks, int64_t ntiles, int64_t spin_cycles) {
  const int64_t nunits = (inp.numel() * inp.element_size()) / 16;
  int64_t split_u = (nunits * split_pct) / 100;
  if (split_u < 1) split_u = 1;
  if (split_u >= nunits) split_u = nunits - 1;
  int T = static_cast<int>(ntiles);
  if (T < 1) T = 1;
  if (T > hiernv12::MAX_FD_TILES) T = hiernv12::MAX_FD_TILES;
  int64_t nb = blocks > 16 ? 16 : (blocks < 1 ? 1 : blocks);
  auto stream = c10::cuda::getCurrentCUDAStream();
  hiernv12::hier_striped_bf16_fd_v7<<<nb, 1024, 0, stream>>>(
      reinterpret_cast<const hiernv12::BF16x8*>(inp.data_ptr()),
      reinterpret_cast<hiernv12::BF16x8*>(out.data_ptr()),
      reinterpret_cast<hiernv12::BF16x8*>(scratch.data_ptr()),
      reinterpret_cast<uint8_t*>(local_ipc),
      reinterpret_cast<uint8_t*>(peer_ipc),
      reinterpret_cast<uint8_t*>(my_host_dev),
      reinterpret_cast<uint8_t*>(peer_host_dev),
      reinterpret_cast<uint32_t*>(seq_h1_fd.data_ptr()),
      static_cast<int>(rank), nunits, split_u, ipc_h1_base, ipc_slot_bytes,
      h1_base_off, h1_slot_bytes, T, static_cast<unsigned long long>(spin_cycles));
  CUDA_CHECK(cudaGetLastError());
}

void launch_h1_striped_zc(at::Tensor inp, at::Tensor out,
                          int64_t local_ipc, int64_t peer_ipc,
                          int64_t my_host_dev, int64_t peer_host_dev,
                          at::Tensor seq_h1, int64_t rank,
                          int64_t split_pct, int64_t ipc_h1_base,
                          int64_t ipc_slot_bytes,
                          int64_t h1_base_off, int64_t h1_slot_bytes,
                          int64_t blocks, int64_t spin_cycles) {
  const int64_t nunits = (inp.numel() * inp.element_size()) / 16;
  int64_t split_u = (nunits * split_pct) / 100;
  if (split_u < 1) split_u = 1;
  if (split_u >= nunits) split_u = nunits - 1;
  auto stream = c10::cuda::getCurrentCUDAStream();
  if (inp.scalar_type() == at::kBFloat16) {
    hiernv12::hier_striped_zc<__nv_bfloat16, 8><<<blocks, 1024, 0, stream>>>(
        reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(inp.data_ptr()),
        reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(out.data_ptr()),
        reinterpret_cast<uint8_t*>(local_ipc),
        reinterpret_cast<uint8_t*>(peer_ipc),
        reinterpret_cast<uint8_t*>(my_host_dev),
        reinterpret_cast<uint8_t*>(peer_host_dev),
        reinterpret_cast<uint32_t*>(seq_h1.data_ptr()),
        static_cast<int>(rank), nunits, split_u, ipc_h1_base, ipc_slot_bytes,
        h1_base_off, h1_slot_bytes,
        static_cast<unsigned long long>(spin_cycles));
  } else {
    hiernv12::hier_striped_zc<float, 4><<<blocks, 1024, 0, stream>>>(
        reinterpret_cast<const hiernv12::Vec<float, 4>*>(inp.data_ptr()),
        reinterpret_cast<hiernv12::Vec<float, 4>*>(out.data_ptr()),
        reinterpret_cast<uint8_t*>(local_ipc),
        reinterpret_cast<uint8_t*>(peer_ipc),
        reinterpret_cast<uint8_t*>(my_host_dev),
        reinterpret_cast<uint8_t*>(peer_host_dev),
        reinterpret_cast<uint32_t*>(seq_h1.data_ptr()),
        static_cast<int>(rank), nunits, split_u, ipc_h1_base, ipc_slot_bytes,
        h1_base_off, h1_slot_bytes,
        static_cast<unsigned long long>(spin_cycles));
  }
  CUDA_CHECK(cudaGetLastError());
}

// >>> H2_INT6_PATCH:launch_h2 BEGIN
void launch_h2_pipelined(at::Tensor inp, at::Tensor out,
                         at::Tensor my_slice_buf, at::Tensor peer_slice_buf,
                         int64_t local_ipc, int64_t peer_ipc,
                         int64_t my_host_ptr, int64_t peer_host_ptr,
                         int64_t my_host_dev, int64_t peer_host_dev,
                         at::Tensor seq_h2, int64_t rank,
                         int64_t host_gen, int64_t split_pct, int64_t nchunks,
                         int64_t ipc_h1_base, int64_t ipc_slot_bytes,
                         int64_t dma_base_off, int64_t dma_slot_bytes,
                         int64_t blocks, int64_t spin_cycles,
                         int64_t h2d_stream_raw, int64_t ev_rs_raw, int64_t ev_h2d_raw,
                         int64_t use_int8) {
  const int64_t nbytes = inp.numel() * inp.element_size();
  const int64_t nunits = nbytes / 16;
  int64_t split_u = (nunits * split_pct) / 100;
  if ((use_int8 == 1 || use_int8 == 2) && inp.scalar_type() == at::kBFloat16 && (nunits & 31) == 0) {
    split_u &= ~int64_t(31);
  }
  if (split_u < 1) split_u = 1;
  if (split_u >= nunits) split_u = nunits - 1;
  const int is_ch0 = static_cast<int>(rank & 1);
  const int64_t my_len_u = is_ch0 ? split_u : (nunits - split_u);
  const int64_t my_len_bytes = my_len_u * 16;
  const int64_t send_len_bytes = (nunits - my_len_u) * 16;
  const int64_t q_len_bytes = (my_len_u >> 5) * 272;
  const int64_t q6_len_bytes = (my_len_u >> 5) * 208;
  const int64_t max_len_u = (split_u > (nunits - split_u)) ? split_u : (nunits - split_u);
  const int64_t max_len_bytes = max_len_u * 16;
  const int64_t max_q6_bytes = (max_len_u >> 5) * 208;
  const int64_t max_q8_bytes = (max_len_u >> 5) * 272;
  const int64_t my_slice_cap = static_cast<int64_t>(my_slice_buf.numel()) * my_slice_buf.element_size();
  const int64_t peer_slice_cap = static_cast<int64_t>(peer_slice_buf.numel()) * peer_slice_buf.element_size();
  TORCH_CHECK(my_len_bytes <= ipc_slot_bytes && send_len_bytes <= ipc_slot_bytes,
              "HierNv12 H2 slice exceeds ipc_slot_bytes: ", my_len_bytes, "/", send_len_bytes, " vs ", ipc_slot_bytes);
  TORCH_CHECK(my_len_bytes <= my_slice_cap && my_len_bytes <= peer_slice_cap && my_len_bytes <= dma_slot_bytes,
              "HierNv12 H2 slice exceeds slice/dma cap: ", my_len_bytes);
  const bool int6_active = (use_int8 == 2) && (inp.scalar_type() == at::kBFloat16) &&
      ((nunits & 31) == 0) && (split_u >= 32) && ((nunits - split_u) >= 32) &&
      ((max_len_bytes + max_q6_bytes) <= my_slice_cap) && (max_q6_bytes <= dma_slot_bytes);
  const bool int8_active = (use_int8 == 1) && (inp.scalar_type() == at::kBFloat16) &&
      ((nunits & 31) == 0) && (split_u >= 32) && ((nunits - split_u) >= 32) &&
      ((max_len_bytes + max_q8_bytes) <= my_slice_cap) && (max_q8_bytes <= dma_slot_bytes);
  const int64_t xfer_bytes = int6_active ? q6_len_bytes : (int8_active ? q_len_bytes : my_len_bytes);
  const int64_t dma_off = dma_base_off + (is_ch0 ? 0 : dma_slot_bytes);

  int K = static_cast<int>(nchunks);
  if (K < 1) K = 1;
  if (K > hiernv12::MAX_CHUNKS) K = hiernv12::MAX_CHUNKS;

  cudaStream_t stream_d2h = c10::cuda::getCurrentCUDAStream().stream();
  cudaStream_t stream_h2d = reinterpret_cast<cudaStream_t>(h2d_stream_raw);
  cudaEvent_t ev_rs = reinterpret_cast<cudaEvent_t>(ev_rs_raw);
  cudaEvent_t ev_h2d = reinterpret_cast<cudaEvent_t>(ev_h2d_raw);

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  CUDA_CHECK(cudaStreamIsCapturing(stream_d2h, &cap_status));
  const bool use_memop = (cap_status == cudaStreamCaptureStatusNone) && (host_gen > 0);

  if (int6_active) {
    hiernv12::hier_nv12_rs_int6<<<blocks, 1024, 0, stream_d2h>>>(
        reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(inp.data_ptr()),
        reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(my_slice_buf.data_ptr()),
        reinterpret_cast<uint8_t*>(local_ipc),
        reinterpret_cast<uint8_t*>(peer_ipc),
        reinterpret_cast<uint8_t*>(my_host_dev),
        reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
        static_cast<int>(rank), nunits, split_u, ipc_h1_base, ipc_slot_bytes,
        static_cast<unsigned long long>(spin_cycles));
  } else if (int8_active) {
    hiernv12::hier_nv12_rs_int8<<<blocks, 1024, 0, stream_d2h>>>(
        reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(inp.data_ptr()),
        reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(my_slice_buf.data_ptr()),
        reinterpret_cast<uint8_t*>(local_ipc),
        reinterpret_cast<uint8_t*>(peer_ipc),
        reinterpret_cast<uint8_t*>(my_host_dev),
        reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
        static_cast<int>(rank), nunits, split_u, ipc_h1_base, ipc_slot_bytes,
        static_cast<unsigned long long>(spin_cycles));
  } else if (inp.scalar_type() == at::kBFloat16) {
    hiernv12::hier_nv12_rs<__nv_bfloat16, 8><<<blocks, 1024, 0, stream_d2h>>>(
        reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(inp.data_ptr()),
        reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(my_slice_buf.data_ptr()),
        reinterpret_cast<uint8_t*>(local_ipc),
        reinterpret_cast<uint8_t*>(peer_ipc),
        reinterpret_cast<uint8_t*>(my_host_dev),
        reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
        static_cast<int>(rank), nunits, split_u, ipc_h1_base, ipc_slot_bytes,
        static_cast<unsigned long long>(spin_cycles));
  } else {
    hiernv12::hier_nv12_rs<float, 4><<<blocks, 1024, 0, stream_d2h>>>(
        reinterpret_cast<const hiernv12::Vec<float, 4>*>(inp.data_ptr()),
        reinterpret_cast<hiernv12::Vec<float, 4>*>(my_slice_buf.data_ptr()),
        reinterpret_cast<uint8_t*>(local_ipc),
        reinterpret_cast<uint8_t*>(peer_ipc),
        reinterpret_cast<uint8_t*>(my_host_dev),
        reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
        static_cast<int>(rank), nunits, split_u, ipc_h1_base, ipc_slot_bytes,
        static_cast<unsigned long long>(spin_cycles));
  }

  CUDA_CHECK(cudaEventRecord(ev_rs, stream_d2h));
  CUDA_CHECK(cudaStreamWaitEvent(stream_h2d, ev_rs, 0));

  uint8_t* my_h = reinterpret_cast<uint8_t*>(my_host_ptr) + dma_off;
  const uint8_t* peer_h = reinterpret_cast<const uint8_t*>(peer_host_ptr) + dma_off;
  const uint8_t* my_d = reinterpret_cast<const uint8_t*>(my_slice_buf.data_ptr()) + ((int6_active || int8_active) ? my_len_bytes : 0);
  uint8_t* peer_d = reinterpret_cast<uint8_t*>(peer_slice_buf.data_ptr());

  if (use_memop) {
    const uint32_t mgen = static_cast<uint32_t>(host_gen);
    const int mp = static_cast<int>(mgen & 1u);
    auto* mhh = reinterpret_cast<hiernv12::HostHeader*>(my_host_dev);
    auto* phh = reinterpret_cast<hiernv12::HostHeader*>(peer_host_dev);
    for (int c = 0; c < K; ++c) {
      int64_t off_b = (c == 0) ? 0 : (((xfer_bytes * c) / K + 127) & ~int64_t(127));
      int64_t end_b = (c == K - 1) ? xfer_bytes : (((xfer_bytes * (c + 1)) / K + 127) & ~int64_t(127));
      if (off_b > xfer_bytes) off_b = xfer_bytes;
      if (end_b > xfer_bytes) end_b = xfer_bytes;
      const size_t len_b = (end_b > off_b) ? static_cast<size_t>(end_b - off_b) : 0;

      CUdeviceptr my_arr = reinterpret_cast<CUdeviceptr>(
          is_ch0 ? &mhh->memop_arr_ch0[mp][c].v : &mhh->memop_arr_ch1[mp][c].v);
      CUdeviceptr peer_arr = reinterpret_cast<CUdeviceptr>(
          is_ch0 ? &phh->memop_arr_ch0[mp][c].v : &phh->memop_arr_ch1[mp][c].v);

      if (len_b > 0) {
        CUDA_CHECK(cudaMemcpyAsync(my_h + off_b, my_d + off_b, len_b,
                                   cudaMemcpyDeviceToHost, stream_d2h));
      }
      CU_CHECK(cuStreamWriteValue32((CUstream)stream_d2h, my_arr, mgen, CU_STREAM_WRITE_VALUE_DEFAULT));

      CU_CHECK(cuStreamWaitValue32((CUstream)stream_h2d, peer_arr, mgen, CU_STREAM_WAIT_VALUE_EQ));
      if (len_b > 0) {
        CUDA_CHECK(cudaMemcpyAsync(peer_d + off_b, peer_h + off_b, len_b,
                                   cudaMemcpyHostToDevice, stream_h2d));
      }
      if (c == K - 1) {
        CUdeviceptr my_done = reinterpret_cast<CUdeviceptr>(
            is_ch0 ? &mhh->memop_done_ch0[mp][c].v : &mhh->memop_done_ch1[mp][c].v);
        CU_CHECK(cuStreamWriteValue32((CUstream)stream_h2d, my_done, mgen, CU_STREAM_WRITE_VALUE_DEFAULT));
      }
    }
    CUdeviceptr peer_done = reinterpret_cast<CUdeviceptr>(
        is_ch0 ? &phh->memop_done_ch0[mp][K - 1].v : &phh->memop_done_ch1[mp][K - 1].v);
    CU_CHECK(cuStreamWaitValue32((CUstream)stream_d2h, peer_done, mgen, CU_STREAM_WAIT_VALUE_EQ));
  } else {
    for (int c = 0; c < K; ++c) {
      int64_t off_b = (c == 0) ? 0 : (((xfer_bytes * c) / K + 127) & ~int64_t(127));
      int64_t end_b = (c == K - 1) ? xfer_bytes : (((xfer_bytes * (c + 1)) / K + 127) & ~int64_t(127));
      if (off_b > xfer_bytes) off_b = xfer_bytes;
      if (end_b > xfer_bytes) end_b = xfer_bytes;
      const size_t len_b = (end_b > off_b) ? static_cast<size_t>(end_b - off_b) : 0;

      if (len_b > 0) {
        CUDA_CHECK(cudaMemcpyAsync(my_h + off_b, my_d + off_b, len_b,
                                   cudaMemcpyDeviceToHost, stream_d2h));
      }
      hiernv12::pipe_signal_arr<<<1, 32, 0, stream_d2h>>>(
          reinterpret_cast<uint8_t*>(my_host_dev),
          reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
          static_cast<int>(rank), c);

      hiernv12::pipe_wait_arr<<<1, 32, 0, stream_h2d>>>(
          reinterpret_cast<uint8_t*>(my_host_dev),
          reinterpret_cast<uint8_t*>(peer_host_dev),
          reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
          static_cast<int>(rank), c, static_cast<unsigned long long>(spin_cycles));
      if (len_b > 0) {
        CUDA_CHECK(cudaMemcpyAsync(peer_d + off_b, peer_h + off_b, len_b,
                                   cudaMemcpyHostToDevice, stream_h2d));
      }
      if (c == K - 1) {
        hiernv12::pipe_signal_done<<<1, 32, 0, stream_h2d>>>(
            reinterpret_cast<uint8_t*>(my_host_dev),
            reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
            static_cast<int>(rank), c);
      }
    }

    hiernv12::pipe_wait_done<<<1, 32, 0, stream_d2h>>>(
        reinterpret_cast<uint8_t*>(my_host_dev),
        reinterpret_cast<uint8_t*>(peer_host_dev),
        reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
        static_cast<int>(rank), K - 1, static_cast<unsigned long long>(spin_cycles));
  }

  CUDA_CHECK(cudaEventRecord(ev_h2d, stream_h2d));
  CUDA_CHECK(cudaStreamWaitEvent(stream_d2h, ev_h2d, 0));

  if (int6_active) {
    hiernv12::hier_nv12_add_ag_int6<<<blocks, 1024, 0, stream_d2h>>>(
        reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(my_slice_buf.data_ptr()),
        reinterpret_cast<const uint8_t*>(peer_slice_buf.data_ptr()),
        reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(out.data_ptr()),
        reinterpret_cast<uint8_t*>(local_ipc),
        reinterpret_cast<uint8_t*>(peer_ipc),
        reinterpret_cast<uint8_t*>(my_host_dev),
        reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
        static_cast<int>(rank), nunits, split_u, ipc_h1_base, ipc_slot_bytes,
        static_cast<unsigned long long>(spin_cycles));
  } else if (int8_active) {
    hiernv12::hier_nv12_add_ag_int8<<<blocks, 1024, 0, stream_d2h>>>(
        reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(my_slice_buf.data_ptr()),
        reinterpret_cast<const uint8_t*>(peer_slice_buf.data_ptr()),
        reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(out.data_ptr()),
        reinterpret_cast<uint8_t*>(local_ipc),
        reinterpret_cast<uint8_t*>(peer_ipc),
        reinterpret_cast<uint8_t*>(my_host_dev),
        reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
        static_cast<int>(rank), nunits, split_u, ipc_h1_base, ipc_slot_bytes,
        static_cast<unsigned long long>(spin_cycles));
  } else if (inp.scalar_type() == at::kBFloat16) {
    hiernv12::hier_nv12_add_ag<__nv_bfloat16, 8><<<blocks, 1024, 0, stream_d2h>>>(
        reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(my_slice_buf.data_ptr()),
        reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(peer_slice_buf.data_ptr()),
        reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(out.data_ptr()),
        reinterpret_cast<uint8_t*>(local_ipc),
        reinterpret_cast<uint8_t*>(peer_ipc),
        reinterpret_cast<uint8_t*>(my_host_dev),
        reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
        static_cast<int>(rank), nunits, split_u, ipc_h1_base, ipc_slot_bytes,
        static_cast<unsigned long long>(spin_cycles));
  } else {
    hiernv12::hier_nv12_add_ag<float, 4><<<blocks, 1024, 0, stream_d2h>>>(
        reinterpret_cast<const hiernv12::Vec<float, 4>*>(my_slice_buf.data_ptr()),
        reinterpret_cast<const hiernv12::Vec<float, 4>*>(peer_slice_buf.data_ptr()),
        reinterpret_cast<hiernv12::Vec<float, 4>*>(out.data_ptr()),
        reinterpret_cast<uint8_t*>(local_ipc),
        reinterpret_cast<uint8_t*>(peer_ipc),
        reinterpret_cast<uint8_t*>(my_host_dev),
        reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
        static_cast<int>(rank), nunits, split_u, ipc_h1_base, ipc_slot_bytes,
        static_cast<unsigned long long>(spin_cycles));
  }
  CUDA_CHECK(cudaGetLastError());
}
// <<< H2_INT6_PATCH:launch_h2 END
// >>> V090_H2_ENGRAM_BCAST:launch v1 BEGIN
// =========================================================================
// Track W4: H2_INT6 fast launcher (no BF16 roundtrip) + unidirectional
// Engram 1-to-3 HierNv12 BF16 broadcast launcher.  0 B extra VRAM.
// =========================================================================
void launch_h2_int6_fast_pipelined(
    at::Tensor inp, at::Tensor out,
    at::Tensor my_slice_buf, at::Tensor peer_slice_buf,
    int64_t local_ipc, int64_t peer_ipc,
    int64_t my_host_ptr, int64_t peer_host_ptr,
    int64_t my_host_dev, int64_t peer_host_dev,
    at::Tensor seq_h2, int64_t rank,
    int64_t host_gen, int64_t split_pct, int64_t nchunks,
    int64_t ipc_h1_base, int64_t ipc_slot_bytes,
    int64_t dma_base_off, int64_t dma_slot_bytes,
    int64_t blocks, int64_t spin_cycles,
    int64_t h2d_stream_raw, int64_t ev_rs_raw, int64_t ev_h2d_raw,
    int64_t use_int8, int64_t use_fast) {
  const int64_t nbytes = inp.numel() * inp.element_size();
  const int64_t nunits = nbytes / 16;
  int64_t split_u = (nunits * split_pct) / 100;
  if ((use_int8 == 1 || use_int8 == 2) && inp.scalar_type() == at::kBFloat16 && (nunits & 31) == 0) {
    split_u &= ~int64_t(31);
  }
  if (split_u < 1) split_u = 1;
  if (split_u >= nunits) split_u = nunits - 1;
  const int is_ch0 = static_cast<int>(rank & 1);
  const int64_t my_len_u = is_ch0 ? split_u : (nunits - split_u);
  const int64_t my_len_bytes = my_len_u * 16;
  const int64_t send_len_bytes = (nunits - my_len_u) * 16;
  const int64_t q6_len_bytes = (my_len_u >> 5) * 208;
  const int64_t max_len_u = (split_u > (nunits - split_u)) ? split_u : (nunits - split_u);
  const int64_t max_len_bytes = max_len_u * 16;
  const int64_t max_q6_bytes = (max_len_u >> 5) * 208;
  const int64_t my_slice_cap = static_cast<int64_t>(my_slice_buf.numel()) * my_slice_buf.element_size();
  const int64_t peer_slice_cap = static_cast<int64_t>(peer_slice_buf.numel()) * peer_slice_buf.element_size();
  const bool int6_active = (use_int8 == 2) && (use_fast != 0) &&
      (inp.scalar_type() == at::kBFloat16) &&
      ((nunits & 31) == 0) && (split_u >= 32) && ((nunits - split_u) >= 32) &&
      ((max_len_bytes + max_q6_bytes) <= my_slice_cap) &&
      (max_q6_bytes <= dma_slot_bytes);
  if (!int6_active) {
    launch_h2_pipelined(
        inp, out, my_slice_buf, peer_slice_buf,
        local_ipc, peer_ipc, my_host_ptr, peer_host_ptr,
        my_host_dev, peer_host_dev, seq_h2, rank,
        host_gen, split_pct, nchunks, ipc_h1_base, ipc_slot_bytes,
        dma_base_off, dma_slot_bytes, blocks, spin_cycles,
        h2d_stream_raw, ev_rs_raw, ev_h2d_raw, use_int8);
    return;
  }
  TORCH_CHECK(my_len_bytes <= ipc_slot_bytes && send_len_bytes <= ipc_slot_bytes,
              "HierNv12 H2_INT6 fast slice exceeds ipc_slot_bytes: ",
              my_len_bytes, "/", send_len_bytes, " vs ", ipc_slot_bytes);
  TORCH_CHECK(my_len_bytes <= my_slice_cap && my_len_bytes <= peer_slice_cap &&
              my_len_bytes <= dma_slot_bytes,
              "HierNv12 H2_INT6 fast slice exceeds slice/dma cap: ", my_len_bytes);
  const int64_t xfer_bytes = q6_len_bytes;
  const int64_t dma_off = dma_base_off + (is_ch0 ? 0 : dma_slot_bytes);
  int K = static_cast<int>(nchunks);
  if (K < 1) K = 1;
  if (K > hiernv12::MAX_CHUNKS) K = hiernv12::MAX_CHUNKS;
  int nb = static_cast<int>(blocks);
  if (nb < 1) nb = 1;
  if (nb > hiernv12::MAX_BLOCKS) nb = hiernv12::MAX_BLOCKS;

  cudaStream_t stream_d2h = c10::cuda::getCurrentCUDAStream().stream();
  cudaStream_t stream_h2d = reinterpret_cast<cudaStream_t>(h2d_stream_raw);
  cudaEvent_t ev_rs = reinterpret_cast<cudaEvent_t>(ev_rs_raw);
  cudaEvent_t ev_h2d = reinterpret_cast<cudaEvent_t>(ev_h2d_raw);

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  CUDA_CHECK(cudaStreamIsCapturing(stream_d2h, &cap_status));
  const bool use_memop = (cap_status == cudaStreamCaptureStatusNone) && (host_gen > 0);

  hiernv12::hier_nv12_rs_int6_fast<<<nb, 1024, 0, stream_d2h>>>(
      reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(inp.data_ptr()),
      reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(my_slice_buf.data_ptr()),
      reinterpret_cast<uint8_t*>(local_ipc),
      reinterpret_cast<uint8_t*>(peer_ipc),
      reinterpret_cast<uint8_t*>(my_host_dev),
      reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
      static_cast<int>(rank), nunits, split_u, ipc_h1_base, ipc_slot_bytes,
      static_cast<unsigned long long>(spin_cycles));
  CUDA_CHECK(cudaEventRecord(ev_rs, stream_d2h));
  CUDA_CHECK(cudaStreamWaitEvent(stream_h2d, ev_rs, 0));

  uint8_t* my_h = reinterpret_cast<uint8_t*>(my_host_ptr) + dma_off;
  const uint8_t* peer_h = reinterpret_cast<const uint8_t*>(peer_host_ptr) + dma_off;
  const uint8_t* my_d = reinterpret_cast<const uint8_t*>(my_slice_buf.data_ptr()) + my_len_bytes;
  uint8_t* peer_d = reinterpret_cast<uint8_t*>(peer_slice_buf.data_ptr());

  if (use_memop) {
    const uint32_t mgen = static_cast<uint32_t>(host_gen);
    const int mp = static_cast<int>(mgen & 1u);
    auto* mhh = reinterpret_cast<hiernv12::HostHeader*>(my_host_dev);
    auto* phh = reinterpret_cast<hiernv12::HostHeader*>(peer_host_dev);
    for (int c = 0; c < K; ++c) {
      int64_t off_b = (c == 0) ? 0 : (((xfer_bytes * c) / K + 127) & ~int64_t(127));
      int64_t end_b = (c == K - 1) ? xfer_bytes : (((xfer_bytes * (c + 1)) / K + 127) & ~int64_t(127));
      if (off_b > xfer_bytes) off_b = xfer_bytes;
      if (end_b > xfer_bytes) end_b = xfer_bytes;
      const size_t len_b = (end_b > off_b) ? static_cast<size_t>(end_b - off_b) : 0;
      CUdeviceptr my_arr = reinterpret_cast<CUdeviceptr>(
          is_ch0 ? &mhh->memop_arr_ch0[mp][c].v : &mhh->memop_arr_ch1[mp][c].v);
      CUdeviceptr peer_arr = reinterpret_cast<CUdeviceptr>(
          is_ch0 ? &phh->memop_arr_ch0[mp][c].v : &phh->memop_arr_ch1[mp][c].v);
      if (len_b > 0) {
        CUDA_CHECK(cudaMemcpyAsync(my_h + off_b, my_d + off_b, len_b,
                                   cudaMemcpyDeviceToHost, stream_d2h));
      }
      CU_CHECK(cuStreamWriteValue32((CUstream)stream_d2h, my_arr, mgen, CU_STREAM_WRITE_VALUE_DEFAULT));
      CU_CHECK(cuStreamWaitValue32((CUstream)stream_h2d, peer_arr, mgen, CU_STREAM_WAIT_VALUE_EQ));
      if (len_b > 0) {
        CUDA_CHECK(cudaMemcpyAsync(peer_d + off_b, peer_h + off_b, len_b,
                                   cudaMemcpyHostToDevice, stream_h2d));
      }
      if (c == K - 1) {
        CUdeviceptr my_done = reinterpret_cast<CUdeviceptr>(
            is_ch0 ? &mhh->memop_done_ch0[mp][c].v : &mhh->memop_done_ch1[mp][c].v);
        CU_CHECK(cuStreamWriteValue32((CUstream)stream_h2d, my_done, mgen, CU_STREAM_WRITE_VALUE_DEFAULT));
      }
    }
    CUdeviceptr peer_done = reinterpret_cast<CUdeviceptr>(
        is_ch0 ? &phh->memop_done_ch0[mp][K - 1].v : &phh->memop_done_ch1[mp][K - 1].v);
    CU_CHECK(cuStreamWaitValue32((CUstream)stream_d2h, peer_done, mgen, CU_STREAM_WAIT_VALUE_EQ));
  } else {
    for (int c = 0; c < K; ++c) {
      int64_t off_b = (c == 0) ? 0 : (((xfer_bytes * c) / K + 127) & ~int64_t(127));
      int64_t end_b = (c == K - 1) ? xfer_bytes : (((xfer_bytes * (c + 1)) / K + 127) & ~int64_t(127));
      if (off_b > xfer_bytes) off_b = xfer_bytes;
      if (end_b > xfer_bytes) end_b = xfer_bytes;
      const size_t len_b = (end_b > off_b) ? static_cast<size_t>(end_b - off_b) : 0;
      if (len_b > 0) {
        CUDA_CHECK(cudaMemcpyAsync(my_h + off_b, my_d + off_b, len_b,
                                   cudaMemcpyDeviceToHost, stream_d2h));
      }
      hiernv12::pipe_signal_arr<<<1, 32, 0, stream_d2h>>>(
          reinterpret_cast<uint8_t*>(my_host_dev),
          reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
          static_cast<int>(rank), c);
      hiernv12::pipe_wait_arr<<<1, 32, 0, stream_h2d>>>(
          reinterpret_cast<uint8_t*>(my_host_dev),
          reinterpret_cast<uint8_t*>(peer_host_dev),
          reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
          static_cast<int>(rank), c, static_cast<unsigned long long>(spin_cycles));
      if (len_b > 0) {
        CUDA_CHECK(cudaMemcpyAsync(peer_d + off_b, peer_h + off_b, len_b,
                                   cudaMemcpyHostToDevice, stream_h2d));
      }
      if (c == K - 1) {
        hiernv12::pipe_signal_done<<<1, 32, 0, stream_h2d>>>(
            reinterpret_cast<uint8_t*>(my_host_dev),
            reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
            static_cast<int>(rank), c);
      }
    }
    hiernv12::pipe_wait_done<<<1, 32, 0, stream_d2h>>>(
        reinterpret_cast<uint8_t*>(my_host_dev),
        reinterpret_cast<uint8_t*>(peer_host_dev),
        reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
        static_cast<int>(rank), K - 1,
        static_cast<unsigned long long>(spin_cycles));
  }
  CUDA_CHECK(cudaEventRecord(ev_h2d, stream_h2d));
  CUDA_CHECK(cudaStreamWaitEvent(stream_d2h, ev_h2d, 0));

  hiernv12::hier_nv12_add_ag_int6_fast<<<nb, 1024, 0, stream_d2h>>>(
      reinterpret_cast<const uint8_t*>(my_slice_buf.data_ptr()),
      reinterpret_cast<const uint8_t*>(peer_slice_buf.data_ptr()),
      reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(out.data_ptr()),
      reinterpret_cast<uint8_t*>(local_ipc),
      reinterpret_cast<uint8_t*>(peer_ipc),
      reinterpret_cast<uint8_t*>(my_host_dev),
      reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
      static_cast<int>(rank), nunits, split_u, ipc_h1_base, ipc_slot_bytes,
      static_cast<unsigned long long>(spin_cycles));
  CUDA_CHECK(cudaGetLastError());
}

void launch_hier_bcast_bf16(
    at::Tensor inp, at::Tensor out,
    int64_t local_ipc, int64_t peer_ipc,
    int64_t my_host_ptr, int64_t peer_host_ptr,
    int64_t my_host_dev, int64_t peer_host_dev,
    at::Tensor seq_h2, int64_t rank, int64_t src_rank,
    int64_t host_gen, int64_t split_pct, int64_t nchunks,
    int64_t ipc_h1_base, int64_t ipc_slot_bytes,
    int64_t dma_base_off, int64_t dma_slot_bytes,
    int64_t blocks, int64_t spin_cycles,
    int64_t h2d_stream_raw, int64_t ev_rs_raw, int64_t ev_h2d_raw) {
  TORCH_CHECK(inp.is_cuda() && out.is_cuda(), "launch_hier_bcast_bf16 needs CUDA tensors");
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous(),
              "launch_hier_bcast_bf16 needs contiguous tensors");
  TORCH_CHECK(inp.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16,
              "launch_hier_bcast_bf16 is BF16 only");
  TORCH_CHECK(inp.numel() == out.numel(), "launch_hier_bcast_bf16 shape mismatch");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(inp.data_ptr()) & 15) == 0 &&
              (reinterpret_cast<uintptr_t>(out.data_ptr()) & 15) == 0,
              "launch_hier_bcast_bf16 needs 16-byte aligned tensors");
  TORCH_CHECK(rank >= 0 && rank < 4 && src_rank >= 0 && src_rank < 4,
              "launch_hier_bcast_bf16 rank out of range");
  TORCH_CHECK(seq_h2.numel() >= hiernv12::MAX_BLOCKS,
              "launch_hier_bcast_bf16 seq_h2 too small");
  const int64_t nbytes = inp.numel() * inp.element_size();
  TORCH_CHECK(nbytes >= 1024 && (nbytes % 16) == 0,
              "launch_hier_bcast_bf16 needs nbytes >= 1024 and 16 B aligned, got ", nbytes);
  const int64_t nunits = nbytes / 16;
  int64_t split_u = (nunits * split_pct) / 100;
  split_u &= ~int64_t(31);
  TORCH_CHECK(split_u >= 32 && (nunits - split_u) >= 32,
              "launch_hier_bcast_bf16 split too small: ", split_u, "/", nunits);
  const int is_ch0 = static_cast<int>(rank & 1);
  const int64_t my_off = is_ch0 ? 0 : split_u;
  const int64_t my_len_u = is_ch0 ? split_u : (nunits - split_u);
  const int64_t max_len_u = (split_u > (nunits - split_u)) ? split_u : (nunits - split_u);
  const int64_t max_len_bytes = max_len_u * 16;
  TORCH_CHECK(max_len_bytes <= ipc_slot_bytes,
              "launch_hier_bcast_bf16 half exceeds ipc_slot_bytes: ", max_len_bytes);
  TORCH_CHECK(max_len_bytes <= dma_slot_bytes,
              "launch_hier_bcast_bf16 half exceeds dma_slot_bytes: ", max_len_bytes);
  const int64_t xfer_bytes = my_len_u * 16;
  const int64_t dma_off = dma_base_off + (is_ch0 ? 0 : dma_slot_bytes);
  int K = static_cast<int>(nchunks);
  if (K < 1) K = 1;
  if (K > hiernv12::MAX_CHUNKS) K = hiernv12::MAX_CHUNKS;
  int nb = static_cast<int>(blocks);
  if (nb < 1) nb = 1;
  if (nb > hiernv12::MAX_BLOCKS) nb = hiernv12::MAX_BLOCKS;

  cudaStream_t stream_d2h = c10::cuda::getCurrentCUDAStream().stream();
  cudaStream_t stream_h2d = reinterpret_cast<cudaStream_t>(h2d_stream_raw);
  cudaEvent_t ev_rs = reinterpret_cast<cudaEvent_t>(ev_rs_raw);
  cudaEvent_t ev_h2d = reinterpret_cast<cudaEvent_t>(ev_h2d_raw);
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  CUDA_CHECK(cudaStreamIsCapturing(stream_d2h, &cap_status));
  const bool use_memop = (cap_status == cudaStreamCaptureStatusNone) && (host_gen > 0);

  hiernv12::hier_nv12_bcast_stage1<<<nb, 1024, 0, stream_d2h>>>(
      reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(inp.data_ptr()),
      reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(out.data_ptr()),
      reinterpret_cast<uint8_t*>(local_ipc),
      reinterpret_cast<uint8_t*>(peer_ipc),
      reinterpret_cast<uint8_t*>(my_host_dev),
      reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
      static_cast<int>(rank), static_cast<int>(src_rank),
      nunits, split_u, ipc_h1_base, ipc_slot_bytes,
      static_cast<unsigned long long>(spin_cycles));
  CUDA_CHECK(cudaEventRecord(ev_rs, stream_d2h));
  CUDA_CHECK(cudaStreamWaitEvent(stream_h2d, ev_rs, 0));

  uint8_t* my_h = reinterpret_cast<uint8_t*>(my_host_ptr) + dma_off;
  const uint8_t* peer_h = reinterpret_cast<const uint8_t*>(peer_host_ptr) + dma_off;
  const int island = static_cast<int>(rank >> 1);
  const int src_island = static_cast<int>(src_rank >> 1);
  const bool is_src_island = (island == src_island);

  if (is_src_island) {
    // Source island: push its owned half to host (D2H only, ZERO H2D).
    const at::Tensor& src_t = (rank == src_rank) ? inp : out;
    const uint8_t* my_src_d = reinterpret_cast<const uint8_t*>(src_t.data_ptr()) + my_off * 16;
    if (use_memop) {
      const uint32_t mgen = static_cast<uint32_t>(host_gen);
      const int mp = static_cast<int>(mgen & 1u);
      auto* mhh = reinterpret_cast<hiernv12::HostHeader*>(my_host_dev);
      auto* phh = reinterpret_cast<hiernv12::HostHeader*>(peer_host_dev);
      for (int c = 0; c < K; ++c) {
        int64_t off_b = (c == 0) ? 0 : (((xfer_bytes * c) / K + 127) & ~int64_t(127));
        int64_t end_b = (c == K - 1) ? xfer_bytes : (((xfer_bytes * (c + 1)) / K + 127) & ~int64_t(127));
        if (off_b > xfer_bytes) off_b = xfer_bytes;
        if (end_b > xfer_bytes) end_b = xfer_bytes;
        const size_t len_b = (end_b > off_b) ? static_cast<size_t>(end_b - off_b) : 0;
        CUdeviceptr my_arr = reinterpret_cast<CUdeviceptr>(
            is_ch0 ? &mhh->memop_arr_ch0[mp][c].v : &mhh->memop_arr_ch1[mp][c].v);
        if (len_b > 0) {
          CUDA_CHECK(cudaMemcpyAsync(my_h + off_b, my_src_d + off_b, len_b,
                                     cudaMemcpyDeviceToHost, stream_d2h));
        }
        CU_CHECK(cuStreamWriteValue32((CUstream)stream_d2h, my_arr, mgen, CU_STREAM_WRITE_VALUE_DEFAULT));
      }
      CUdeviceptr peer_done = reinterpret_cast<CUdeviceptr>(
          is_ch0 ? &phh->memop_done_ch0[mp][K - 1].v : &phh->memop_done_ch1[mp][K - 1].v);
      CU_CHECK(cuStreamWaitValue32((CUstream)stream_d2h, peer_done, mgen, CU_STREAM_WAIT_VALUE_EQ));
    } else {
      for (int c = 0; c < K; ++c) {
        int64_t off_b = (c == 0) ? 0 : (((xfer_bytes * c) / K + 127) & ~int64_t(127));
        int64_t end_b = (c == K - 1) ? xfer_bytes : (((xfer_bytes * (c + 1)) / K + 127) & ~int64_t(127));
        if (off_b > xfer_bytes) off_b = xfer_bytes;
        if (end_b > xfer_bytes) end_b = xfer_bytes;
        const size_t len_b = (end_b > off_b) ? static_cast<size_t>(end_b - off_b) : 0;
        if (len_b > 0) {
          CUDA_CHECK(cudaMemcpyAsync(my_h + off_b, my_src_d + off_b, len_b,
                                     cudaMemcpyDeviceToHost, stream_d2h));
        }
        hiernv12::pipe_signal_arr<<<1, 32, 0, stream_d2h>>>(
            reinterpret_cast<uint8_t*>(my_host_dev),
            reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
            static_cast<int>(rank), c);
      }
      hiernv12::pipe_wait_done<<<1, 32, 0, stream_d2h>>>(
          reinterpret_cast<uint8_t*>(my_host_dev),
          reinterpret_cast<uint8_t*>(peer_host_dev),
          reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
          static_cast<int>(rank), K - 1,
          static_cast<unsigned long long>(spin_cycles));
    }
  } else {
    // Receiver island: pull-only H2D (ZERO D2H from this island!).
    uint8_t* out_my_d = reinterpret_cast<uint8_t*>(out.data_ptr()) + my_off * 16;
    if (use_memop) {
      const uint32_t mgen = static_cast<uint32_t>(host_gen);
      const int mp = static_cast<int>(mgen & 1u);
      auto* mhh = reinterpret_cast<hiernv12::HostHeader*>(my_host_dev);
      auto* phh = reinterpret_cast<hiernv12::HostHeader*>(peer_host_dev);
      for (int c = 0; c < K; ++c) {
        int64_t off_b = (c == 0) ? 0 : (((xfer_bytes * c) / K + 127) & ~int64_t(127));
        int64_t end_b = (c == K - 1) ? xfer_bytes : (((xfer_bytes * (c + 1)) / K + 127) & ~int64_t(127));
        if (off_b > xfer_bytes) off_b = xfer_bytes;
        if (end_b > xfer_bytes) end_b = xfer_bytes;
        const size_t len_b = (end_b > off_b) ? static_cast<size_t>(end_b - off_b) : 0;
        CUdeviceptr peer_arr = reinterpret_cast<CUdeviceptr>(
            is_ch0 ? &phh->memop_arr_ch0[mp][c].v : &phh->memop_arr_ch1[mp][c].v);
        CU_CHECK(cuStreamWaitValue32((CUstream)stream_h2d, peer_arr, mgen, CU_STREAM_WAIT_VALUE_EQ));
        if (len_b > 0) {
          CUDA_CHECK(cudaMemcpyAsync(out_my_d + off_b, peer_h + off_b, len_b,
                                     cudaMemcpyHostToDevice, stream_h2d));
        }
        if (c == K - 1) {
          CUdeviceptr my_done = reinterpret_cast<CUdeviceptr>(
              is_ch0 ? &mhh->memop_done_ch0[mp][c].v : &mhh->memop_done_ch1[mp][c].v);
          CU_CHECK(cuStreamWriteValue32((CUstream)stream_h2d, my_done, mgen, CU_STREAM_WRITE_VALUE_DEFAULT));
        }
      }
    } else {
      for (int c = 0; c < K; ++c) {
        int64_t off_b = (c == 0) ? 0 : (((xfer_bytes * c) / K + 127) & ~int64_t(127));
        int64_t end_b = (c == K - 1) ? xfer_bytes : (((xfer_bytes * (c + 1)) / K + 127) & ~int64_t(127));
        if (off_b > xfer_bytes) off_b = xfer_bytes;
        if (end_b > xfer_bytes) end_b = xfer_bytes;
        const size_t len_b = (end_b > off_b) ? static_cast<size_t>(end_b - off_b) : 0;
        hiernv12::pipe_wait_arr<<<1, 32, 0, stream_h2d>>>(
            reinterpret_cast<uint8_t*>(my_host_dev),
            reinterpret_cast<uint8_t*>(peer_host_dev),
            reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
            static_cast<int>(rank), c,
            static_cast<unsigned long long>(spin_cycles));
        if (len_b > 0) {
          CUDA_CHECK(cudaMemcpyAsync(out_my_d + off_b, peer_h + off_b, len_b,
                                     cudaMemcpyHostToDevice, stream_h2d));
        }
        if (c == K - 1) {
          hiernv12::pipe_signal_done<<<1, 32, 0, stream_h2d>>>(
              reinterpret_cast<uint8_t*>(my_host_dev),
              reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
              static_cast<int>(rank), c);
        }
      }
    }
  }
  CUDA_CHECK(cudaEventRecord(ev_h2d, stream_h2d));
  CUDA_CHECK(cudaStreamWaitEvent(stream_d2h, ev_h2d, 0));

  hiernv12::hier_nv12_bcast_stage3<<<nb, 1024, 0, stream_d2h>>>(
      reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(inp.data_ptr()),
      reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(out.data_ptr()),
      reinterpret_cast<uint8_t*>(local_ipc),
      reinterpret_cast<uint8_t*>(peer_ipc),
      reinterpret_cast<uint8_t*>(my_host_dev),
      reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
      static_cast<int>(rank), static_cast<int>(src_rank),
      nunits, split_u, ipc_h1_base, ipc_slot_bytes,
      static_cast<unsigned long long>(spin_cycles));
  CUDA_CHECK(cudaGetLastError());
}

// <<< V090_H2_ENGRAM_BCAST:launch v1 END

// -------------------------------------------------------------------------
// Track A launchers: HierNv12-RS + HierNv12-AG-INT8 (see the kernels above).
// Stage 2 is the same eager `cuStreamWriteValue32/WaitValue32` memop pipeline
// as launch_h2_pipelined, with the same pipe_* kernel fallback under capture.
// -------------------------------------------------------------------------
static void hier_check_pipe_tensor(const at::Tensor& t, const char* what) {
  TORCH_CHECK(t.is_cuda(), what, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), what, " must be contiguous");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15) == 0,
              what, " must be 16-byte aligned");
}

static void hier_pipe_xfer(int64_t my_host_ptr, int64_t peer_host_ptr,
                           int64_t my_host_dev, int64_t peer_host_dev,
                           at::Tensor seq_h2, int64_t rank, int64_t host_gen,
                           int64_t nchunks, const uint8_t* my_d, uint8_t* peer_d,
                           int64_t xfer_bytes, int64_t dma_base_off,
                           int64_t dma_slot_bytes,
                           cudaStream_t stream_d2h, cudaStream_t stream_h2d,
                           int64_t spin_cycles) {
  const int is_ch0 = static_cast<int>(rank & 1);
  const int64_t dma_off = dma_base_off + (is_ch0 ? 0 : dma_slot_bytes);
  int K = static_cast<int>(nchunks);
  if (K < 1) K = 1;
  if (K > hiernv12::MAX_CHUNKS) K = hiernv12::MAX_CHUNKS;

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  CUDA_CHECK(cudaStreamIsCapturing(stream_d2h, &cap_status));
  const bool use_memop = (cap_status == cudaStreamCaptureStatusNone) && (host_gen > 0);

  uint8_t* my_h = reinterpret_cast<uint8_t*>(my_host_ptr) + dma_off;
  const uint8_t* peer_h = reinterpret_cast<const uint8_t*>(peer_host_ptr) + dma_off;

  if (use_memop) {
    const uint32_t mgen = static_cast<uint32_t>(host_gen);
    const int mp = static_cast<int>(mgen & 1u);
    auto* mhh = reinterpret_cast<hiernv12::HostHeader*>(my_host_dev);
    auto* phh = reinterpret_cast<hiernv12::HostHeader*>(peer_host_dev);
    for (int c = 0; c < K; ++c) {
      int64_t off_b = (c == 0) ? 0 : (((xfer_bytes * c) / K + 127) & ~int64_t(127));
      int64_t end_b = (c == K - 1) ? xfer_bytes : (((xfer_bytes * (c + 1)) / K + 127) & ~int64_t(127));
      if (off_b > xfer_bytes) off_b = xfer_bytes;
      if (end_b > xfer_bytes) end_b = xfer_bytes;
      const size_t len_b = (end_b > off_b) ? static_cast<size_t>(end_b - off_b) : 0;

      CUdeviceptr my_arr = reinterpret_cast<CUdeviceptr>(
          is_ch0 ? &mhh->memop_arr_ch0[mp][c].v : &mhh->memop_arr_ch1[mp][c].v);
      CUdeviceptr peer_arr = reinterpret_cast<CUdeviceptr>(
          is_ch0 ? &phh->memop_arr_ch0[mp][c].v : &phh->memop_arr_ch1[mp][c].v);

      if (len_b > 0) {
        CUDA_CHECK(cudaMemcpyAsync(my_h + off_b, my_d + off_b, len_b,
                                   cudaMemcpyDeviceToHost, stream_d2h));
      }
      CU_CHECK(cuStreamWriteValue32((CUstream)stream_d2h, my_arr, mgen, CU_STREAM_WRITE_VALUE_DEFAULT));
      CU_CHECK(cuStreamWaitValue32((CUstream)stream_h2d, peer_arr, mgen, CU_STREAM_WAIT_VALUE_EQ));
      if (len_b > 0) {
        CUDA_CHECK(cudaMemcpyAsync(peer_d + off_b, peer_h + off_b, len_b,
                                   cudaMemcpyHostToDevice, stream_h2d));
      }
      if (c == K - 1) {
        CUdeviceptr my_done = reinterpret_cast<CUdeviceptr>(
            is_ch0 ? &mhh->memop_done_ch0[mp][c].v : &mhh->memop_done_ch1[mp][c].v);
        CU_CHECK(cuStreamWriteValue32((CUstream)stream_h2d, my_done, mgen, CU_STREAM_WRITE_VALUE_DEFAULT));
      }
    }
    CUdeviceptr peer_done = reinterpret_cast<CUdeviceptr>(
        is_ch0 ? &phh->memop_done_ch0[mp][K - 1].v : &phh->memop_done_ch1[mp][K - 1].v);
    CU_CHECK(cuStreamWaitValue32((CUstream)stream_d2h, peer_done, mgen, CU_STREAM_WAIT_VALUE_EQ));
  } else {
    for (int c = 0; c < K; ++c) {
      int64_t off_b = (c == 0) ? 0 : (((xfer_bytes * c) / K + 127) & ~int64_t(127));
      int64_t end_b = (c == K - 1) ? xfer_bytes : (((xfer_bytes * (c + 1)) / K + 127) & ~int64_t(127));
      if (off_b > xfer_bytes) off_b = xfer_bytes;
      if (end_b > xfer_bytes) end_b = xfer_bytes;
      const size_t len_b = (end_b > off_b) ? static_cast<size_t>(end_b - off_b) : 0;

      if (len_b > 0) {
        CUDA_CHECK(cudaMemcpyAsync(my_h + off_b, my_d + off_b, len_b,
                                   cudaMemcpyDeviceToHost, stream_d2h));
      }
      hiernv12::pipe_signal_arr<<<1, 32, 0, stream_d2h>>>(
          reinterpret_cast<uint8_t*>(my_host_dev),
          reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
          static_cast<int>(rank), c);

      hiernv12::pipe_wait_arr<<<1, 32, 0, stream_h2d>>>(
          reinterpret_cast<uint8_t*>(my_host_dev),
          reinterpret_cast<uint8_t*>(peer_host_dev),
          reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
          static_cast<int>(rank), c, static_cast<unsigned long long>(spin_cycles));
      if (len_b > 0) {
        CUDA_CHECK(cudaMemcpyAsync(peer_d + off_b, peer_h + off_b, len_b,
                                   cudaMemcpyHostToDevice, stream_h2d));
      }
      if (c == K - 1) {
        hiernv12::pipe_signal_done<<<1, 32, 0, stream_h2d>>>(
            reinterpret_cast<uint8_t*>(my_host_dev),
            reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
            static_cast<int>(rank), c);
      }
    }

    hiernv12::pipe_wait_done<<<1, 32, 0, stream_d2h>>>(
        reinterpret_cast<uint8_t*>(my_host_dev),
        reinterpret_cast<uint8_t*>(peer_host_dev),
        reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
        static_cast<int>(rank), K - 1, static_cast<unsigned long long>(spin_cycles));
  }
}

void launch_hier_rs_pipelined(at::Tensor inp, at::Tensor out_shard,
                              at::Tensor my_slice_buf, at::Tensor peer_slice_buf,
                              int64_t local_ipc, int64_t peer_ipc,
                              int64_t my_host_ptr, int64_t peer_host_ptr,
                              int64_t my_host_dev, int64_t peer_host_dev,
                              at::Tensor seq_h2, int64_t rank, int64_t host_gen,
                              int64_t nchunks, int64_t ipc_h1_base,
                              int64_t ipc_slot_bytes, int64_t dma_base_off,
                              int64_t dma_slot_bytes, int64_t blocks,
                              int64_t spin_cycles, int64_t h2d_stream_raw,
                              int64_t ev_rs_raw, int64_t ev_h2d_raw,
                              int64_t use_int8) {
  TORCH_CHECK(inp.scalar_type() == at::kBFloat16 && out_shard.scalar_type() == at::kBFloat16,
              "HierNv12-RS is BF16 only");
  hier_check_pipe_tensor(inp, "HierNv12-RS inp");
  hier_check_pipe_tensor(out_shard, "HierNv12-RS out_shard");
  hier_check_pipe_tensor(my_slice_buf, "HierNv12-RS my_slice_buf");
  hier_check_pipe_tensor(peer_slice_buf, "HierNv12-RS peer_slice_buf");
  hier_check_pipe_tensor(seq_h2, "HierNv12-RS seq_h2");
  TORCH_CHECK(seq_h2.numel() >= hiernv12::MAX_BLOCKS,
              "HierNv12-RS seq_h2 must hold MAX_BLOCKS counters, got ",
              seq_h2.numel());
  const int64_t nbytes = inp.numel() * inp.element_size();
  TORCH_CHECK(nbytes > 0 && (nbytes % 64) == 0,
              "HierNv12-RS nbytes must be a positive multiple of 64, got ", nbytes);
  const int64_t q_bytes = nbytes / 4;
  const int64_t q_units = q_bytes / 16;
  // The INT8 superblock is 32 uint4, i.e. 512 B: every quarter that passes the
  // 512 B check below has q_units % 32 == 0, asserted so a future slackening
  // of that check can never silently drop a tail superblock.
  TORCH_CHECK((q_units & 31) == 0,
              "HierNv12-RS needs q_units % 32 == 0, got ", q_units);
  const int64_t out_bytes = out_shard.numel() * out_shard.element_size();
  TORCH_CHECK(out_bytes == q_bytes,
              "HierNv12-RS out_shard must hold exactly one quarter: ", out_bytes, " vs ", q_bytes);
  TORCH_CHECK((q_bytes % 512) == 0,
              "HierNv12-RS quarter must be a multiple of 512 B, got ", q_bytes);
  TORCH_CHECK(2 * q_bytes <= ipc_slot_bytes,
              "HierNv12-RS island exchange exceeds ipc_slot_bytes: ", 2 * q_bytes, " > ", ipc_slot_bytes);
  TORCH_CHECK(q_bytes <= dma_slot_bytes,
              "HierNv12-RS quarter exceeds dma_slot_bytes: ", q_bytes, " > ", dma_slot_bytes);
  const int64_t my_slice_cap = static_cast<int64_t>(my_slice_buf.numel()) * my_slice_buf.element_size();
  const int64_t peer_slice_cap = static_cast<int64_t>(peer_slice_buf.numel()) * peer_slice_buf.element_size();
  const bool int8_active = (use_int8 != 0) && ((q_units & 31) == 0) && (q_units >= 32);
  const int64_t q_pack_bytes = (q_units >> 5) * 272;
  const int64_t xfer_bytes = int8_active ? q_pack_bytes : q_bytes;
  TORCH_CHECK(q_bytes + xfer_bytes <= my_slice_cap,
              "HierNv12-RS my_slice scratch too small: ", q_bytes + xfer_bytes, " > ", my_slice_cap);
  TORCH_CHECK(xfer_bytes <= peer_slice_cap,
              "HierNv12-RS peer_slice scratch too small: ", xfer_bytes, " > ", peer_slice_cap);
  TORCH_CHECK(xfer_bytes <= dma_slot_bytes,
              "HierNv12-RS cross-island payload exceeds dma_slot_bytes: ", xfer_bytes);

  int nb = static_cast<int>(blocks);
  if (nb < 1) nb = 1;
  if (nb > hiernv12::MAX_BLOCKS) nb = hiernv12::MAX_BLOCKS;

  cudaStream_t stream_d2h = c10::cuda::getCurrentCUDAStream().stream();
  cudaStream_t stream_h2d = reinterpret_cast<cudaStream_t>(h2d_stream_raw);
  cudaEvent_t ev_rs = reinterpret_cast<cudaEvent_t>(ev_rs_raw);
  cudaEvent_t ev_h2d = reinterpret_cast<cudaEvent_t>(ev_h2d_raw);

  if (int8_active) {
    hiernv12::hier_nv12_rs_quarter_int8<<<nb, 1024, 0, stream_d2h>>>(
        reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(inp.data_ptr()),
        reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(my_slice_buf.data_ptr()),
        reinterpret_cast<uint8_t*>(local_ipc),
        reinterpret_cast<uint8_t*>(peer_ipc),
        reinterpret_cast<uint8_t*>(my_host_dev),
        reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
        static_cast<int>(rank), q_units, ipc_h1_base, ipc_slot_bytes,
        static_cast<unsigned long long>(spin_cycles));
  } else {
    hiernv12::hier_nv12_rs_quarter_bf16<<<nb, 1024, 0, stream_d2h>>>(
        reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(inp.data_ptr()),
        reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(my_slice_buf.data_ptr()),
        reinterpret_cast<uint8_t*>(local_ipc),
        reinterpret_cast<uint8_t*>(peer_ipc),
        reinterpret_cast<uint8_t*>(my_host_dev),
        reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
        static_cast<int>(rank), q_units, ipc_h1_base, ipc_slot_bytes,
        static_cast<unsigned long long>(spin_cycles));
  }
  CUDA_CHECK(cudaEventRecord(ev_rs, stream_d2h));
  CUDA_CHECK(cudaStreamWaitEvent(stream_h2d, ev_rs, 0));

  const uint8_t* my_d = reinterpret_cast<const uint8_t*>(my_slice_buf.data_ptr()) + q_units * 16;
  uint8_t* peer_d = reinterpret_cast<uint8_t*>(peer_slice_buf.data_ptr());
  hier_pipe_xfer(my_host_ptr, peer_host_ptr, my_host_dev, peer_host_dev,
                 seq_h2, rank, host_gen, nchunks, my_d, peer_d, xfer_bytes,
                 dma_base_off, dma_slot_bytes, stream_d2h, stream_h2d, spin_cycles);

  CUDA_CHECK(cudaEventRecord(ev_h2d, stream_h2d));
  CUDA_CHECK(cudaStreamWaitEvent(stream_d2h, ev_h2d, 0));

  if (int8_active) {
    hiernv12::hier_nv12_rs_add_local_int8<<<nb, 1024, 0, stream_d2h>>>(
        reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(my_slice_buf.data_ptr()),
        reinterpret_cast<const uint8_t*>(peer_slice_buf.data_ptr()),
        reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(out_shard.data_ptr()),
        reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
        static_cast<int>(rank), q_units);
  } else {
    hiernv12::hier_nv12_rs_add_local_bf16<<<nb, 1024, 0, stream_d2h>>>(
        reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(my_slice_buf.data_ptr()),
        reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(peer_slice_buf.data_ptr()),
        reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(out_shard.data_ptr()),
        reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
        static_cast<int>(rank), q_units);
  }
  CUDA_CHECK(cudaGetLastError());
}

void launch_hier_ag_int8_pipelined(at::Tensor shard, at::Tensor out_full,
                                   at::Tensor my_slice_buf, at::Tensor peer_slice_buf,
                                   int64_t local_ipc, int64_t peer_ipc,
                                   int64_t my_host_ptr, int64_t peer_host_ptr,
                                   int64_t my_host_dev, int64_t peer_host_dev,
                                   at::Tensor seq_h2, int64_t rank, int64_t host_gen,
                                   int64_t nchunks, int64_t ipc_h1_base,
                                   int64_t ipc_slot_bytes, int64_t dma_base_off,
                                   int64_t dma_slot_bytes, int64_t blocks,
                                   int64_t spin_cycles, int64_t h2d_stream_raw,
                                   int64_t ev_rs_raw, int64_t ev_h2d_raw) {
  TORCH_CHECK(shard.scalar_type() == at::kBFloat16 && out_full.scalar_type() == at::kBFloat16,
              "HierNv12-AG-INT8 is BF16 only");
  hier_check_pipe_tensor(shard, "HierNv12-AG-INT8 shard");
  hier_check_pipe_tensor(out_full, "HierNv12-AG-INT8 out_full");
  hier_check_pipe_tensor(my_slice_buf, "HierNv12-AG-INT8 my_slice_buf");
  hier_check_pipe_tensor(peer_slice_buf, "HierNv12-AG-INT8 peer_slice_buf");
  hier_check_pipe_tensor(seq_h2, "HierNv12-AG-INT8 seq_h2");
  TORCH_CHECK(seq_h2.numel() >= hiernv12::MAX_BLOCKS,
              "HierNv12-AG-INT8 seq_h2 must hold MAX_BLOCKS counters, got ",
              seq_h2.numel());
  const int64_t nbytes = shard.numel() * shard.element_size();
  TORCH_CHECK(nbytes > 0 && (nbytes % 512) == 0,
              "HierNv12-AG-INT8 shard nbytes must be a positive multiple of 512, got ", nbytes);
  const int64_t q_units = nbytes / 16;
  TORCH_CHECK((q_units & 31) == 0,
              "HierNv12-AG-INT8 needs q_units % 32 == 0, got ", q_units);
  const int64_t q_bytes = (q_units >> 5) * 272;
  const int64_t out_bytes = out_full.numel() * out_full.element_size();
  TORCH_CHECK(out_bytes == 4 * nbytes,
              "HierNv12-AG-INT8 out_full must hold four shards: ", out_bytes, " vs ", 4 * nbytes);
  TORCH_CHECK(q_bytes <= ipc_slot_bytes,
              "HierNv12-AG-INT8 payload exceeds ipc_slot_bytes: ", q_bytes, " > ", ipc_slot_bytes);
  TORCH_CHECK(q_bytes <= dma_slot_bytes,
              "HierNv12-AG-INT8 payload exceeds dma_slot_bytes: ", q_bytes, " > ", dma_slot_bytes);
  const int64_t my_slice_cap = static_cast<int64_t>(my_slice_buf.numel()) * my_slice_buf.element_size();
  const int64_t peer_slice_cap = static_cast<int64_t>(peer_slice_buf.numel()) * peer_slice_buf.element_size();
  TORCH_CHECK(q_bytes <= my_slice_cap && q_bytes <= peer_slice_cap,
              "HierNv12-AG-INT8 payload exceeds slice scratch: ", q_bytes, " vs ",
              my_slice_cap, "/", peer_slice_cap);
  TORCH_CHECK((q_bytes % 16) == 0,
              "HierNv12-AG-INT8 superblocks must stay 16 B aligned: ", q_bytes);

  int nb = static_cast<int>(blocks);
  if (nb < 1) nb = 1;
  if (nb > hiernv12::MAX_BLOCKS) nb = hiernv12::MAX_BLOCKS;

  cudaStream_t stream_d2h = c10::cuda::getCurrentCUDAStream().stream();
  cudaStream_t stream_h2d = reinterpret_cast<cudaStream_t>(h2d_stream_raw);
  cudaEvent_t ev_rs = reinterpret_cast<cudaEvent_t>(ev_rs_raw);
  cudaEvent_t ev_h2d = reinterpret_cast<cudaEvent_t>(ev_h2d_raw);

  hiernv12::hier_nv12_ag_quant_push<<<nb, 1024, 0, stream_d2h>>>(
      reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(shard.data_ptr()),
      reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(out_full.data_ptr()),
      reinterpret_cast<uint8_t*>(my_slice_buf.data_ptr()),
      reinterpret_cast<uint8_t*>(local_ipc),
      reinterpret_cast<uint8_t*>(peer_ipc),
      reinterpret_cast<uint8_t*>(my_host_dev),
      reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
      static_cast<int>(rank), q_units, ipc_h1_base, ipc_slot_bytes,
      static_cast<unsigned long long>(spin_cycles));
  CUDA_CHECK(cudaEventRecord(ev_rs, stream_d2h));
  CUDA_CHECK(cudaStreamWaitEvent(stream_h2d, ev_rs, 0));

  const uint8_t* my_d = reinterpret_cast<const uint8_t*>(my_slice_buf.data_ptr());
  uint8_t* peer_d = reinterpret_cast<uint8_t*>(peer_slice_buf.data_ptr());
  hier_pipe_xfer(my_host_ptr, peer_host_ptr, my_host_dev, peer_host_dev,
                 seq_h2, rank, host_gen, nchunks, my_d, peer_d, q_bytes,
                 dma_base_off, dma_slot_bytes, stream_d2h, stream_h2d, spin_cycles);

  CUDA_CHECK(cudaEventRecord(ev_h2d, stream_h2d));
  CUDA_CHECK(cudaStreamWaitEvent(stream_d2h, ev_h2d, 0));

  hiernv12::hier_nv12_ag_dequant_cross<<<nb, 1024, 0, stream_d2h>>>(
      reinterpret_cast<const uint8_t*>(peer_slice_buf.data_ptr()),
      reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(out_full.data_ptr()),
      reinterpret_cast<uint8_t*>(local_ipc),
      reinterpret_cast<uint8_t*>(peer_ipc),
      reinterpret_cast<uint8_t*>(my_host_dev),
      reinterpret_cast<uint32_t*>(seq_h2.data_ptr()),
      static_cast<int>(rank), q_units, ipc_h1_base, ipc_slot_bytes,
      static_cast<unsigned long long>(spin_cycles));
  CUDA_CHECK(cudaGetLastError());
}

// ---- Track C: HierNv12 v9 launchers ------------------------------------
namespace {

// Validation lives here because `hier_v9_launch` itself only sees raw device
// pointers; the four public wrappers below check dtype/device/layout/shape
// (and the launcher then re-checks raw-pointer alignment and row bounds).
void hier_v9_check_tensor(const at::Tensor& t, const char* what) {
  TORCH_CHECK(t.is_cuda(), what, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), what, " must be contiguous");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15) == 0,
              what, " must be 16-byte aligned");
}

void hier_v9_check_bf16_hidden(const at::Tensor& t, const char* what) {
  hier_v9_check_tensor(t, what);
  TORCH_CHECK(t.scalar_type() == at::kBFloat16, what, " must be BF16");
  TORCH_CHECK(t.dim() >= 1 && t.size(-1) == hiernv12::V9_HIDDEN,
              what, " last dim must be ", hiernv12::V9_HIDDEN, ", got ",
              t.dim() >= 1 ? t.size(-1) : 0);
}

template <bool kFinalize, int kQMode>
void hier_v9_launch(const void* sublayer, const void* route_w,
                    const void* shared, int64_t rows, const void* residual,
                    const void* post_mix, const void* comb_mix,
                    int64_t pre_ptr, const void* norm_weight, void* streams,
                    void* layer_input, int64_t aux_ptr, int64_t local_ipc,
                    int64_t peer_ipc, int64_t my_host_dev,
                    int64_t peer_host_dev, const void* seq_h12, int rank,
                    int64_t ipc_h1_base, int64_t ipc_slot_bytes,
                    int64_t h1_base_off, int64_t h1_slot_bytes,
                    double norm_eps, int64_t spin_cycles,
                    int64_t seq_numel) {
  const int seq_len = hiernv12::hier_v9_cap_seq_len(seq_numel);
  TORCH_CHECK(rows >= 1 && rows <= hiernv12::V9_CAPACITY,
              "hier v9 rows out of range: ", rows);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(sublayer) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(route_w) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(shared) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(residual) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(post_mix) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(comb_mix) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(norm_weight) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(streams) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(layer_input) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(seq_h12) & 15) == 0,
              "hier v9 device pointers must be 16-byte aligned");
  TORCH_CHECK(rows * hiernv12::V9_ROW_BYTES <= ipc_slot_bytes,
              "hier v9 rows exceed ipc_slot_bytes: ", rows);
  TORCH_CHECK(rows * hiernv12::V9_ROW_BYTES <= h1_slot_bytes,
              "hier v9 rows exceed h1_slot_bytes: ", rows);
  const int m_ch0 = static_cast<int>((rows + 1) / 2);
  const int m_ch1 = static_cast<int>(rows) - m_ch0;
  const int half = (m_ch0 > m_ch1) ? m_ch0 : m_ch1;
  const int nb = (half < hiernv12::MAX_BLOCKS) ? half : hiernv12::MAX_BLOCKS;
  // >>> HIER_V9_COAL:launch_checks BEGIN
  if constexpr (kQMode == 4 || kQMode == 5) {
    TORCH_CHECK(rows <= hiernv12::V9_CAPACITY,
                "hier v9 int6 coal/t2 rows exceed V9_CAPACITY: ", rows);
    constexpr int64_t kRowQ =
        (kQMode == 4 || kQMode == 5) ? hiernv12::V9_Q6_COAL_ROW_BYTES :
        (kQMode == 1) ? hiernv12::V9_ROW_Q_BYTES :
        (kQMode == 2) ? hiernv12::V9_ROW_Q6_BYTES :
        (kQMode == 3) ? hiernv12::V9_ROW_Q4_BYTES :
                        hiernv12::V9_ROW_Q4_BYTES;
    TORCH_CHECK(rows * kRowQ <= h1_slot_bytes,
                "hier v9 int6 coal/t2 rows exceed h1_slot_bytes: ", rows,
                " (", rows * kRowQ, " > ", h1_slot_bytes, ")");
    TORCH_CHECK(rows * hiernv12::V9_Q6_COAL_ROW_BYTES <= h1_slot_bytes,
                "hier v9 int6 coal/t2 rows exceed h1_slot_bytes: ", rows);
    TORCH_CHECK(rows * hiernv12::V9_ROW_Q6_BYTES <= h1_slot_bytes,
                "hier v9 int6 coal/t2 rows exceed V9_ROW_Q6_BYTES h1 slot: ",
                rows);
    TORCH_CHECK(nb > 0 &&
                    ((half + nb - 1) / nb <= hiernv12::V9_MAX_PER_BLOCK),
                "hier v9 int6 coal/t2 rows per CTA exceed V9_MAX_PER_BLOCK: ",
                nb > 0 ? ((half + nb - 1) / nb) : 0);
  } else
  // <<< HIER_V9_COAL:launch_checks END
  if constexpr (kQMode > 0) {
    constexpr int64_t kRowQ =
        (kQMode == 1) ? hiernv12::V9_ROW_Q_BYTES :
        (kQMode == 2) ? hiernv12::V9_ROW_Q6_BYTES : hiernv12::V9_ROW_Q4_BYTES;
    TORCH_CHECK(rows * kRowQ <= h1_slot_bytes,
                "hier v9 quant rows exceed h1_slot_bytes: ", rows);
    TORCH_CHECK((half + nb - 1) / nb <= hiernv12::V9_MAX_PER_BLOCK,
                "hier v9 quant rows per CTA exceed V9_MAX_PER_BLOCK: ",
                (half + nb - 1) / nb);
  } else {
    TORCH_CHECK(rows <= hiernv12::MAX_BLOCKS,
                "hier v9 bf16 family takes at most ",
                hiernv12::MAX_BLOCKS, " rows, got ", rows);
  }
  auto stream = c10::cuda::getCurrentCUDAStream();
  const auto* sl = reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(sublayer);
  const auto* rw = reinterpret_cast<const float*>(route_w);
  const auto* sh = reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(shared);
  const auto* res = reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(residual);
  const auto* post = reinterpret_cast<const float*>(post_mix);
  const auto* comb = reinterpret_cast<const float*>(comb_mix);
  const auto* pre = reinterpret_cast<const float*>(pre_ptr);
  const auto* nw = reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(norm_weight);
  auto* strm = reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(streams);
  auto* lin = reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(layer_input);
  auto* ax = reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(aux_ptr);
  auto* lipc = reinterpret_cast<uint8_t*>(local_ipc);
  auto* pipc = reinterpret_cast<uint8_t*>(peer_ipc);
  auto* mh = reinterpret_cast<uint8_t*>(my_host_dev);
  auto* ph = reinterpret_cast<uint8_t*>(peer_host_dev);
  auto* seq = reinterpret_cast<uint32_t*>(const_cast<void*>(seq_h12));
  if constexpr (kQMode == 1) {
    hiernv12::hier_v9_h1_int8_post_collapse<kFinalize><<<nb, hiernv12::V9_UNITS, 0, stream>>>(
        sl, rw, sh, res, post, comb, pre, nw, strm, lin, ax, lipc, pipc, mh, ph,
        seq, rank, ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes,
        static_cast<float>(norm_eps),
        static_cast<unsigned long long>(spin_cycles), static_cast<int>(rows),
        seq_len);
  } else if constexpr (kQMode == 2) {
    hiernv12::hier_v9_h1_int6_post_collapse<kFinalize><<<nb, hiernv12::V9_UNITS, 0, stream>>>(
        sl, rw, sh, res, post, comb, pre, nw, strm, lin, ax, lipc, pipc, mh, ph,
        seq, rank, ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes,
        static_cast<float>(norm_eps),
        static_cast<unsigned long long>(spin_cycles), static_cast<int>(rows),
        seq_len);
  } else if constexpr (kQMode == 3) {
    hiernv12::hier_v9_h1_fp4_post_collapse<kFinalize><<<nb, hiernv12::V9_UNITS, 0, stream>>>(
        sl, rw, sh, res, post, comb, pre, nw, strm, lin, ax, lipc, pipc, mh, ph,
        seq, rank, ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes,
        static_cast<float>(norm_eps),
        static_cast<unsigned long long>(spin_cycles), static_cast<int>(rows),
        seq_len);
// >>> HIER_V9_COAL:launch_branches BEGIN
  } else if constexpr (kQMode == 4) {
    hiernv12::hier_v9_h1_int6_coal_post_collapse<kFinalize><<<nb, hiernv12::V9_UNITS, 0, stream>>>(
        sl, rw, sh, res, post, comb, pre, nw, strm, lin, ax, lipc, pipc, mh, ph,
        seq, rank, ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes,
        static_cast<float>(norm_eps),
        static_cast<unsigned long long>(spin_cycles), static_cast<int>(rows),
        seq_len);
  } else if constexpr (kQMode == 5) {
    hiernv12::hier_v9_h1_int6_t2_post_collapse<kFinalize><<<nb, hiernv12::V9_UNITS, 0, stream>>>(
        sl, rw, sh, res, post, comb, pre, nw, strm, lin, ax, lipc, pipc, mh, ph,
        seq, rank, ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes,
        static_cast<float>(norm_eps),
        static_cast<unsigned long long>(spin_cycles), static_cast<int>(rows),
        seq_len);
// <<< HIER_V9_COAL:launch_branches END
  } else {
    hiernv12::hier_v9_flat_post_collapse<kFinalize>
        <<<static_cast<int>(rows), hiernv12::V9_UNITS, 0, stream>>>(
        sl, rw, sh, res, post, comb, pre, nw, strm, lin, ax, lipc, pipc, mh, ph,
        seq, rank, ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes,
        static_cast<float>(norm_eps),
        static_cast<unsigned long long>(spin_cycles), seq_len);
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void launch_hier_v9_flat_post_collapse(
    at::Tensor x, at::Tensor residual, at::Tensor post_mix,
    at::Tensor comb_mix, int64_t pre_ptr, at::Tensor norm_weight,
    at::Tensor streams, at::Tensor layer_input, int64_t aux_ptr,
    int64_t local_ipc, int64_t peer_ipc, int64_t my_host_dev,
    int64_t peer_host_dev, at::Tensor seq_h12, int64_t rank,
    int64_t ipc_h1_base, int64_t ipc_slot_bytes, int64_t h1_base_off,
    int64_t h1_slot_bytes, double norm_eps, int64_t spin_cycles) {
  hier_v9_check_bf16_hidden(x, "hier v9 x");
  hier_v9_check_bf16_hidden(residual, "hier v9 residual");
  hier_v9_check_bf16_hidden(norm_weight, "hier v9 norm_weight");
  hier_v9_check_bf16_hidden(streams, "hier v9 streams");
  hier_v9_check_bf16_hidden(layer_input, "hier v9 layer_input");
  hier_v9_check_tensor(post_mix, "hier v9 post_mix");
  hier_v9_check_tensor(comb_mix, "hier v9 comb_mix");
  hier_v9_check_tensor(seq_h12, "hier v9 seq_h12");
  TORCH_CHECK(seq_h12.numel() >= hiernv12::MAX_BLOCKS,
              "hier v9 seq_h12 must hold MAX_BLOCKS counters, got ",
              seq_h12.numel());
  hier_v9_launch<false, 0>(
      x.data_ptr(), nullptr, nullptr, x.size(0), residual.data_ptr(),
      post_mix.data_ptr(), comb_mix.data_ptr(), pre_ptr, norm_weight.data_ptr(),
      streams.data_ptr(), layer_input.data_ptr(), aux_ptr, local_ipc, peer_ipc,
      my_host_dev, peer_host_dev, seq_h12.data_ptr(), static_cast<int>(rank),
      ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes, norm_eps,
      spin_cycles, seq_h12.numel());
}

void launch_hier_v9_flat_finalize(
    at::Tensor routes, at::Tensor route_weights, at::Tensor shared,
    at::Tensor residual, at::Tensor post_mix, at::Tensor comb_mix,
    int64_t pre_ptr, at::Tensor norm_weight, at::Tensor streams,
    at::Tensor layer_input, int64_t aux_ptr, int64_t local_ipc,
    int64_t peer_ipc, int64_t my_host_dev, int64_t peer_host_dev,
    at::Tensor seq_h12, int64_t rank, int64_t ipc_h1_base,
    int64_t ipc_slot_bytes, int64_t h1_base_off, int64_t h1_slot_bytes,
    double norm_eps, int64_t spin_cycles) {
  hier_v9_check_bf16_hidden(routes, "hier v9 routes");
  hier_v9_check_bf16_hidden(shared, "hier v9 shared");
  hier_v9_check_bf16_hidden(residual, "hier v9 residual");
  hier_v9_check_bf16_hidden(norm_weight, "hier v9 norm_weight");
  hier_v9_check_bf16_hidden(streams, "hier v9 streams");
  hier_v9_check_bf16_hidden(layer_input, "hier v9 layer_input");
  hier_v9_check_tensor(route_weights, "hier v9 route_weights");
  hier_v9_check_tensor(post_mix, "hier v9 post_mix");
  hier_v9_check_tensor(comb_mix, "hier v9 comb_mix");
  hier_v9_check_tensor(seq_h12, "hier v9 seq_h12");
  TORCH_CHECK(seq_h12.numel() >= hiernv12::MAX_BLOCKS,
              "hier v9 seq_h12 must hold MAX_BLOCKS counters, got ",
              seq_h12.numel());
  hier_v9_launch<true, 0>(
      routes.data_ptr(), route_weights.data_ptr(), shared.data_ptr(),
      shared.size(0), residual.data_ptr(), post_mix.data_ptr(),
      comb_mix.data_ptr(), pre_ptr, norm_weight.data_ptr(),
      streams.data_ptr(), layer_input.data_ptr(), aux_ptr, local_ipc, peer_ipc,
      my_host_dev, peer_host_dev, seq_h12.data_ptr(), static_cast<int>(rank),
      ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes, norm_eps,
      spin_cycles, seq_h12.numel());
}

void launch_hier_v9_int8_post_collapse(
    at::Tensor x, at::Tensor residual, at::Tensor post_mix,
    at::Tensor comb_mix, int64_t pre_ptr, at::Tensor norm_weight,
    at::Tensor streams, at::Tensor layer_input, int64_t aux_ptr,
    int64_t local_ipc, int64_t peer_ipc, int64_t my_host_dev,
    int64_t peer_host_dev, at::Tensor seq_h12, int64_t rank,
    int64_t ipc_h1_base, int64_t ipc_slot_bytes, int64_t h1_base_off,
    int64_t h1_slot_bytes, double norm_eps, int64_t spin_cycles) {
  hier_v9_check_bf16_hidden(x, "hier v9 x");
  hier_v9_check_bf16_hidden(residual, "hier v9 residual");
  hier_v9_check_bf16_hidden(norm_weight, "hier v9 norm_weight");
  hier_v9_check_bf16_hidden(streams, "hier v9 streams");
  hier_v9_check_bf16_hidden(layer_input, "hier v9 layer_input");
  hier_v9_check_tensor(post_mix, "hier v9 post_mix");
  hier_v9_check_tensor(comb_mix, "hier v9 comb_mix");
  hier_v9_check_tensor(seq_h12, "hier v9 seq_h12");
  TORCH_CHECK(seq_h12.numel() >= hiernv12::MAX_BLOCKS,
              "hier v9 seq_h12 must hold MAX_BLOCKS counters, got ",
              seq_h12.numel());
  hier_v9_launch<false, 1>(
      x.data_ptr(), nullptr, nullptr, x.size(0), residual.data_ptr(),
      post_mix.data_ptr(), comb_mix.data_ptr(), pre_ptr, norm_weight.data_ptr(),
      streams.data_ptr(), layer_input.data_ptr(), aux_ptr, local_ipc, peer_ipc,
      my_host_dev, peer_host_dev, seq_h12.data_ptr(), static_cast<int>(rank),
      ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes, norm_eps,
      spin_cycles, seq_h12.numel());
}

void launch_hier_v9_int8_finalize(
    at::Tensor routes, at::Tensor route_weights, at::Tensor shared,
    at::Tensor residual, at::Tensor post_mix, at::Tensor comb_mix,
    int64_t pre_ptr, at::Tensor norm_weight, at::Tensor streams,
    at::Tensor layer_input, int64_t aux_ptr, int64_t local_ipc,
    int64_t peer_ipc, int64_t my_host_dev, int64_t peer_host_dev,
    at::Tensor seq_h12, int64_t rank, int64_t ipc_h1_base,
    int64_t ipc_slot_bytes, int64_t h1_base_off, int64_t h1_slot_bytes,
    double norm_eps, int64_t spin_cycles) {
  hier_v9_check_bf16_hidden(routes, "hier v9 routes");
  hier_v9_check_bf16_hidden(shared, "hier v9 shared");
  hier_v9_check_bf16_hidden(residual, "hier v9 residual");
  hier_v9_check_bf16_hidden(norm_weight, "hier v9 norm_weight");
  hier_v9_check_bf16_hidden(streams, "hier v9 streams");
  hier_v9_check_bf16_hidden(layer_input, "hier v9 layer_input");
  hier_v9_check_tensor(route_weights, "hier v9 route_weights");
  hier_v9_check_tensor(post_mix, "hier v9 post_mix");
  hier_v9_check_tensor(comb_mix, "hier v9 comb_mix");
  hier_v9_check_tensor(seq_h12, "hier v9 seq_h12");
  TORCH_CHECK(seq_h12.numel() >= hiernv12::MAX_BLOCKS,
              "hier v9 seq_h12 must hold MAX_BLOCKS counters, got ",
              seq_h12.numel());
  hier_v9_launch<true, 1>(
      routes.data_ptr(), route_weights.data_ptr(), shared.data_ptr(),
      shared.size(0), residual.data_ptr(), post_mix.data_ptr(),
      comb_mix.data_ptr(), pre_ptr, norm_weight.data_ptr(),
      streams.data_ptr(), layer_input.data_ptr(), aux_ptr, local_ipc, peer_ipc,
      my_host_dev, peer_host_dev, seq_h12.data_ptr(), static_cast<int>(rank),
      ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes, norm_eps,
      spin_cycles, seq_h12.numel());
}

void launch_hier_v9_int6_post_collapse(
    at::Tensor x, at::Tensor residual, at::Tensor post_mix,
    at::Tensor comb_mix, int64_t pre_ptr, at::Tensor norm_weight,
    at::Tensor streams, at::Tensor layer_input, int64_t aux_ptr,
    int64_t local_ipc, int64_t peer_ipc, int64_t my_host_dev,
    int64_t peer_host_dev, at::Tensor seq_h12, int64_t rank,
    int64_t ipc_h1_base, int64_t ipc_slot_bytes, int64_t h1_base_off,
    int64_t h1_slot_bytes, double norm_eps, int64_t spin_cycles) {
  hier_v9_check_bf16_hidden(x, "hier v9 x");
  hier_v9_check_bf16_hidden(residual, "hier v9 residual");
  hier_v9_check_bf16_hidden(norm_weight, "hier v9 norm_weight");
  hier_v9_check_bf16_hidden(streams, "hier v9 streams");
  hier_v9_check_bf16_hidden(layer_input, "hier v9 layer_input");
  hier_v9_check_tensor(post_mix, "hier v9 post_mix");
  hier_v9_check_tensor(comb_mix, "hier v9 comb_mix");
  hier_v9_check_tensor(seq_h12, "hier v9 seq_h12");
  TORCH_CHECK(seq_h12.numel() >= hiernv12::MAX_BLOCKS, "hier v9 seq_h12 too small");
  hier_v9_launch<false, 2>(
      x.data_ptr(), nullptr, nullptr, x.size(0), residual.data_ptr(),
      post_mix.data_ptr(), comb_mix.data_ptr(), pre_ptr, norm_weight.data_ptr(),
      streams.data_ptr(), layer_input.data_ptr(), aux_ptr, local_ipc, peer_ipc,
      my_host_dev, peer_host_dev, seq_h12.data_ptr(), static_cast<int>(rank),
      ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes, norm_eps,
      spin_cycles, seq_h12.numel());
}

void launch_hier_v9_int6_finalize(
    at::Tensor routes, at::Tensor route_weights, at::Tensor shared,
    at::Tensor residual, at::Tensor post_mix, at::Tensor comb_mix,
    int64_t pre_ptr, at::Tensor norm_weight, at::Tensor streams,
    at::Tensor layer_input, int64_t aux_ptr, int64_t local_ipc,
    int64_t peer_ipc, int64_t my_host_dev, int64_t peer_host_dev,
    at::Tensor seq_h12, int64_t rank, int64_t ipc_h1_base,
    int64_t ipc_slot_bytes, int64_t h1_base_off, int64_t h1_slot_bytes,
    double norm_eps, int64_t spin_cycles) {
  hier_v9_check_bf16_hidden(routes, "hier v9 routes");
  hier_v9_check_bf16_hidden(shared, "hier v9 shared");
  hier_v9_check_bf16_hidden(residual, "hier v9 residual");
  hier_v9_check_bf16_hidden(norm_weight, "hier v9 norm_weight");
  hier_v9_check_bf16_hidden(streams, "hier v9 streams");
  hier_v9_check_bf16_hidden(layer_input, "hier v9 layer_input");
  hier_v9_check_tensor(route_weights, "hier v9 route_weights");
  hier_v9_check_tensor(post_mix, "hier v9 post_mix");
  hier_v9_check_tensor(comb_mix, "hier v9 comb_mix");
  hier_v9_check_tensor(seq_h12, "hier v9 seq_h12");
  TORCH_CHECK(seq_h12.numel() >= hiernv12::MAX_BLOCKS, "hier v9 seq_h12 too small");
  hier_v9_launch<true, 2>(
      routes.data_ptr(), route_weights.data_ptr(), shared.data_ptr(),
      shared.size(0), residual.data_ptr(), post_mix.data_ptr(),
      comb_mix.data_ptr(), pre_ptr, norm_weight.data_ptr(),
      streams.data_ptr(), layer_input.data_ptr(), aux_ptr, local_ipc, peer_ipc,
      my_host_dev, peer_host_dev, seq_h12.data_ptr(), static_cast<int>(rank),
      ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes, norm_eps,
      spin_cycles, seq_h12.numel());
}

void launch_hier_v9_fp4_post_collapse(
    at::Tensor x, at::Tensor residual, at::Tensor post_mix,
    at::Tensor comb_mix, int64_t pre_ptr, at::Tensor norm_weight,
    at::Tensor streams, at::Tensor layer_input, int64_t aux_ptr,
    int64_t local_ipc, int64_t peer_ipc, int64_t my_host_dev,
    int64_t peer_host_dev, at::Tensor seq_h12, int64_t rank,
    int64_t ipc_h1_base, int64_t ipc_slot_bytes, int64_t h1_base_off,
    int64_t h1_slot_bytes, double norm_eps, int64_t spin_cycles) {
  hier_v9_check_bf16_hidden(x, "hier v9 x");
  hier_v9_check_bf16_hidden(residual, "hier v9 residual");
  hier_v9_check_bf16_hidden(norm_weight, "hier v9 norm_weight");
  hier_v9_check_bf16_hidden(streams, "hier v9 streams");
  hier_v9_check_bf16_hidden(layer_input, "hier v9 layer_input");
  hier_v9_check_tensor(post_mix, "hier v9 post_mix");
  hier_v9_check_tensor(comb_mix, "hier v9 comb_mix");
  hier_v9_check_tensor(seq_h12, "hier v9 seq_h12");
  TORCH_CHECK(seq_h12.numel() >= hiernv12::MAX_BLOCKS, "hier v9 seq_h12 too small");
  hier_v9_launch<false, 3>(
      x.data_ptr(), nullptr, nullptr, x.size(0), residual.data_ptr(),
      post_mix.data_ptr(), comb_mix.data_ptr(), pre_ptr, norm_weight.data_ptr(),
      streams.data_ptr(), layer_input.data_ptr(), aux_ptr, local_ipc, peer_ipc,
      my_host_dev, peer_host_dev, seq_h12.data_ptr(), static_cast<int>(rank),
      ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes, norm_eps,
      spin_cycles, seq_h12.numel());
}

void launch_hier_v9_fp4_finalize(
    at::Tensor routes, at::Tensor route_weights, at::Tensor shared,
    at::Tensor residual, at::Tensor post_mix, at::Tensor comb_mix,
    int64_t pre_ptr, at::Tensor norm_weight, at::Tensor streams,
    at::Tensor layer_input, int64_t aux_ptr, int64_t local_ipc,
    int64_t peer_ipc, int64_t my_host_dev, int64_t peer_host_dev,
    at::Tensor seq_h12, int64_t rank, int64_t ipc_h1_base,
    int64_t ipc_slot_bytes, int64_t h1_base_off, int64_t h1_slot_bytes,
    double norm_eps, int64_t spin_cycles) {
  hier_v9_check_bf16_hidden(routes, "hier v9 routes");
  hier_v9_check_bf16_hidden(shared, "hier v9 shared");
  hier_v9_check_bf16_hidden(residual, "hier v9 residual");
  hier_v9_check_bf16_hidden(norm_weight, "hier v9 norm_weight");
  hier_v9_check_bf16_hidden(streams, "hier v9 streams");
  hier_v9_check_bf16_hidden(layer_input, "hier v9 layer_input");
  hier_v9_check_tensor(route_weights, "hier v9 route_weights");
  hier_v9_check_tensor(post_mix, "hier v9 post_mix");
  hier_v9_check_tensor(comb_mix, "hier v9 comb_mix");
  hier_v9_check_tensor(seq_h12, "hier v9 seq_h12");
  TORCH_CHECK(seq_h12.numel() >= hiernv12::MAX_BLOCKS, "hier v9 seq_h12 too small");
  hier_v9_launch<true, 3>(
      routes.data_ptr(), route_weights.data_ptr(), shared.data_ptr(),
      shared.size(0), residual.data_ptr(), post_mix.data_ptr(),
      comb_mix.data_ptr(), pre_ptr, norm_weight.data_ptr(),
      streams.data_ptr(), layer_input.data_ptr(), aux_ptr, local_ipc, peer_ipc,
      my_host_dev, peer_host_dev, seq_h12.data_ptr(), static_cast<int>(rank),
      ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes, norm_eps,
      spin_cycles, seq_h12.numel());
}

// >>> V090_TINY_AG:launch BEGIN
void launch_ag_flat(at::Tensor inp, at::Tensor out,
                    int64_t local_ipc, int64_t peer_ipc,
                    int64_t host0_dev, int64_t host1_dev,
                    at::Tensor seq_ag_flat, int64_t rank,
                    int64_t ipc_ag_flat_base, int64_t host_ag_flat_base,
                    int64_t ag_flat_slot, int64_t spin_cycles) {
  const int64_t nbytes = inp.numel() * inp.element_size();
  TORCH_CHECK(nbytes > 0 && nbytes <= ag_flat_slot,
              "launch_ag_flat: invalid nbytes ", nbytes,
              " (ag_flat_slot=", ag_flat_slot, ")");
  auto stream = c10::cuda::getCurrentCUDAStream();
  const bool aligned16 =
      (nbytes % 16 == 0) &&
      ((reinterpret_cast<uintptr_t>(inp.data_ptr()) % 16) == 0) &&
      ((reinterpret_cast<uintptr_t>(out.data_ptr()) % 16) == 0);
  if (aligned16) {
    const int64_t nunits = nbytes / 16;
    hiernv12::flat_ag_4<<<1, 512, 0, stream>>>(
        reinterpret_cast<const uint4*>(inp.data_ptr()),
        reinterpret_cast<uint4*>(out.data_ptr()),
        reinterpret_cast<uint8_t*>(local_ipc),
        reinterpret_cast<uint8_t*>(peer_ipc),
        reinterpret_cast<uint8_t*>(host0_dev),
        reinterpret_cast<uint8_t*>(host1_dev),
        reinterpret_cast<uint32_t*>(seq_ag_flat.data_ptr()),
        static_cast<int>(rank), nunits,
        ipc_ag_flat_base, host_ag_flat_base, ag_flat_slot,
        static_cast<unsigned long long>(spin_cycles));
  } else {
    hiernv12::flat_ag_4_bytes<<<1, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(inp.data_ptr()),
        reinterpret_cast<uint8_t*>(out.data_ptr()),
        reinterpret_cast<uint8_t*>(local_ipc),
        reinterpret_cast<uint8_t*>(peer_ipc),
        reinterpret_cast<uint8_t*>(host0_dev),
        reinterpret_cast<uint8_t*>(host1_dev),
        reinterpret_cast<uint32_t*>(seq_ag_flat.data_ptr()),
        static_cast<int>(rank), nbytes,
        ipc_ag_flat_base, host_ag_flat_base, ag_flat_slot,
        static_cast<unsigned long long>(spin_cycles));
  }
  CUDA_CHECK(cudaGetLastError());
}
// <<< V090_TINY_AG:launch END

void launch_ag_dma(at::Tensor inp, at::Tensor out,
                   int64_t local_ipc, int64_t peer_ipc,
                   int64_t my_host_ptr, int64_t peer_host_ptr,
                   int64_t my_host_dev, int64_t peer_host_dev,
                   at::Tensor seq_ag_dma, int64_t rank,
                   int64_t ipc_ag_dma_base, int64_t host_ag_dma_base,
                   int64_t ag_dma_slot, int64_t blocks, int64_t spin_cycles,
                   int64_t h2d_stream_raw, int64_t ev_start_raw, int64_t ev_h2d_raw) {
  const int64_t nb = inp.numel() * inp.element_size();
  const int64_t nu = nb / 16;
  const int is_ch0 = static_cast<int>(rank & 1);
  const int64_t dma_off = host_ag_dma_base + (is_ch0 ? 0 : ag_dma_slot);
  const int rem_same = static_cast<int>(rank ^ 2);
  cudaStream_t stream_d2h = c10::cuda::getCurrentCUDAStream().stream();
  cudaStream_t stream_h2d = reinterpret_cast<cudaStream_t>(h2d_stream_raw);
  cudaEvent_t ev_start = reinterpret_cast<cudaEvent_t>(ev_start_raw);
  cudaEvent_t ev_h2d = reinterpret_cast<cudaEvent_t>(ev_h2d_raw);

  // Fork stream_h2d at start so H2D overlaps with our own D2H & NV12 push (graph-safe!)
  CUDA_CHECK(cudaEventRecord(ev_start, stream_d2h));
  CUDA_CHECK(cudaStreamWaitEvent(stream_h2d, ev_start, 0));

  CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(my_host_ptr) + dma_off,
                             inp.data_ptr(), static_cast<size_t>(nb),
                             cudaMemcpyDeviceToHost, stream_d2h));
  hiernv12::ag_stage1_nv12<<<blocks, 1024, 0, stream_d2h>>>(
      reinterpret_cast<const uint4*>(inp.data_ptr()),
      reinterpret_cast<uint4*>(out.data_ptr()),
      reinterpret_cast<uint8_t*>(peer_ipc),
      reinterpret_cast<uint8_t*>(my_host_dev),
      reinterpret_cast<uint32_t*>(seq_ag_dma.data_ptr()),
      static_cast<int>(rank), nu, ipc_ag_dma_base, ag_dma_slot);

  hiernv12::ag_wait_peer<<<1, 32, 0, stream_h2d>>>(
      reinterpret_cast<uint8_t*>(my_host_dev),
      reinterpret_cast<uint8_t*>(peer_host_dev),
      reinterpret_cast<uint32_t*>(seq_ag_dma.data_ptr()),
      static_cast<int>(rank), static_cast<unsigned long long>(spin_cycles));
  CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(out.data_ptr()) + static_cast<int64_t>(rem_same) * nb,
                             reinterpret_cast<const uint8_t*>(peer_host_ptr) + dma_off,
                             static_cast<size_t>(nb),
                             cudaMemcpyHostToDevice, stream_h2d));
  hiernv12::ag_sig_done<<<1, 32, 0, stream_h2d>>>(
      reinterpret_cast<uint8_t*>(my_host_dev),
      reinterpret_cast<uint32_t*>(seq_ag_dma.data_ptr()),
      static_cast<int>(rank));
  CUDA_CHECK(cudaEventRecord(ev_h2d, stream_h2d));

  hiernv12::ag_wait_done<<<1, 32, 0, stream_d2h>>>(
      reinterpret_cast<uint8_t*>(my_host_dev),
      reinterpret_cast<uint8_t*>(peer_host_dev),
      reinterpret_cast<uint32_t*>(seq_ag_dma.data_ptr()),
      static_cast<int>(rank), static_cast<unsigned long long>(spin_cycles));
  CUDA_CHECK(cudaStreamWaitEvent(stream_d2h, ev_h2d, 0));

  hiernv12::ag_stage3_nv12<<<blocks, 1024, 0, stream_d2h>>>(
      reinterpret_cast<uint4*>(out.data_ptr()),
      reinterpret_cast<uint8_t*>(local_ipc),
      reinterpret_cast<uint8_t*>(peer_ipc),
      reinterpret_cast<uint8_t*>(my_host_dev),
      reinterpret_cast<uint32_t*>(seq_ag_dma.data_ptr()),
      static_cast<int>(rank), nu, ipc_ag_dma_base, ag_dma_slot,
      static_cast<unsigned long long>(spin_cycles));
  CUDA_CHECK(cudaGetLastError());
}

// >>> HIER_V9_EXT:launchers BEGIN
void launch_ag_h1(at::Tensor inp, at::Tensor out,
                  int64_t local_ipc, int64_t peer_ipc,
                  int64_t my_host_dev, int64_t peer_host_dev,
                  at::Tensor seq_ag_h1, int64_t rank,
                  int64_t ipc_ag_h1_base, int64_t host_ag_h1_base,
                  int64_t blocks, int64_t spin_cycles,
                  int64_t in_place, int64_t side_by_side,
                  int64_t row_bytes) {
  const int64_t nbytes = inp.numel() * inp.element_size();
  TORCH_CHECK(inp.is_cuda() && out.is_cuda(),
              "launch_ag_h1 requires CUDA tensors");
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous(),
              "launch_ag_h1 requires contiguous tensors");
  TORCH_CHECK(rank >= 0 && rank < 4, "launch_ag_h1 rank out of range: ", rank);
  TORCH_CHECK(local_ipc != 0 && peer_ipc != 0 && my_host_dev != 0 &&
                  peer_host_dev != 0,
              "launch_ag_h1 requires non-null ipc and host segment pointers");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(inp.data_ptr()) % 16) == 0 &&
                  (reinterpret_cast<uintptr_t>(out.data_ptr()) % 16) == 0,
              "launch_ag_h1 requires 16-byte aligned inp/out pointers");
  TORCH_CHECK(nbytes > 0 && (nbytes % 16) == 0,
              "launch_ag_h1 payload must be a positive multiple of 16 B, got ",
              nbytes);
  TORCH_CHECK(nbytes <= hiernv12::AG_H1_SLOT_BYTES,
              "launch_ag_h1 payload exceeds 128 KiB slot: ", nbytes);
  TORCH_CHECK(out.numel() * out.element_size() == 4 * nbytes,
              "launch_ag_h1 out must hold 4 ranks' payloads");
  if (in_place && !side_by_side) {
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(inp.data_ptr()) ==
            reinterpret_cast<uintptr_t>(out.data_ptr()) +
                static_cast<uintptr_t>(rank) * static_cast<uintptr_t>(nbytes),
        "launch_ag_h1 in-place local must be out[rank] slice");
  }
  TORCH_CHECK(seq_ag_h1.numel() >= hiernv12::MAX_BLOCKS,
              "launch_ag_h1 seq_ag_h1 too small");
  const int64_t nunits = nbytes / 16;
  int64_t nb = (nunits + 63) / 64;
  if (nb < 1) nb = 1;
  if (nb > 16) nb = 16;
  if (blocks > 0 && blocks < nb) nb = blocks;
  int64_t row_u = 1;
  if (side_by_side) {
    TORCH_CHECK(!in_place,
                "launch_ag_h1 side_by_side cannot be in-place");
    TORCH_CHECK(inp.dim() == 2 && inp.size(0) > 0 && inp.size(1) > 0,
                "launch_ag_h1 side_by_side requires a non-empty 2-D input");
    TORCH_CHECK(row_bytes > 0 && (row_bytes % 16) == 0,
                "launch_ag_h1 row_bytes must be a positive multiple of 16");
    TORCH_CHECK(row_bytes == inp.size(1) * inp.element_size(),
                "launch_ag_h1 row_bytes mismatch");
    row_u = row_bytes / 16;
    TORCH_CHECK((nunits % row_u) == 0,
                "launch_ag_h1 payload is not a whole number of rows");
  }
  auto stream = c10::cuda::getCurrentCUDAStream();
  const uint4* src = reinterpret_cast<const uint4*>(inp.data_ptr());
  uint4* dst = reinterpret_cast<uint4*>(out.data_ptr());
  uint8_t* lipc = reinterpret_cast<uint8_t*>(local_ipc);
  uint8_t* pipc = reinterpret_cast<uint8_t*>(peer_ipc);
  uint8_t* mh = reinterpret_cast<uint8_t*>(my_host_dev);
  uint8_t* ph = reinterpret_cast<uint8_t*>(peer_host_dev);
  uint32_t* seq = reinterpret_cast<uint32_t*>(seq_ag_h1.data_ptr());
  const unsigned long long spin = static_cast<unsigned long long>(spin_cycles);
  if (side_by_side) {
    hiernv12::hier_ag_h1_4<false, true><<<nb, 256, 0, stream>>>(
        src, dst, lipc, pipc, mh, ph, seq, static_cast<int>(rank), nunits,
        row_u, ipc_ag_h1_base, host_ag_h1_base, spin);
  } else if (in_place) {
    hiernv12::hier_ag_h1_4<true, false><<<nb, 256, 0, stream>>>(
        src, dst, lipc, pipc, mh, ph, seq, static_cast<int>(rank), nunits,
        row_u, ipc_ag_h1_base, host_ag_h1_base, spin);
  } else {
    hiernv12::hier_ag_h1_4<false, false><<<nb, 256, 0, stream>>>(
        src, dst, lipc, pipc, mh, ph, seq, static_cast<int>(rank), nunits,
        row_u, ipc_ag_h1_base, host_ag_h1_base, spin);
  }
  CUDA_CHECK(cudaGetLastError());
}

void launch_hier_v9_flat_int6_post_collapse(
    at::Tensor x, at::Tensor residual, at::Tensor post_mix,
    at::Tensor comb_mix, int64_t pre_ptr, at::Tensor norm_weight,
    at::Tensor streams, at::Tensor layer_input, int64_t aux_ptr,
    int64_t local_ipc, int64_t peer_ipc, int64_t my_host_dev,
    int64_t peer_host_dev, at::Tensor seq_h12, int64_t rank,
    int64_t ipc_h1_base, int64_t ipc_slot_bytes, int64_t h1_base_off,
    int64_t h1_slot_bytes, double norm_eps, int64_t spin_cycles) {
  hier_v9_check_bf16_hidden(x, "hier v9 flat int6 x");
  hier_v9_check_bf16_hidden(residual, "hier v9 flat int6 residual");
  hier_v9_check_bf16_hidden(norm_weight, "hier v9 flat int6 norm_weight");
  hier_v9_check_bf16_hidden(streams, "hier v9 flat int6 streams");
  hier_v9_check_bf16_hidden(layer_input, "hier v9 flat int6 layer_input");
  hier_v9_check_tensor(post_mix, "hier v9 flat int6 post_mix");
  hier_v9_check_tensor(comb_mix, "hier v9 flat int6 comb_mix");
  hier_v9_check_tensor(seq_h12, "hier v9 flat int6 seq_h12");
  const int64_t rows = x.size(0);
  TORCH_CHECK(rows >= 2 && rows <= hiernv12::V9_CAPACITY,
              "hier v9 flat int6 rows out of range: ", rows);
  TORCH_CHECK(rows <= hiernv12::MAX_BLOCKS,
              "hier v9 flat int6 rows must fit seq_h12: ", rows);
  TORCH_CHECK(rows * hiernv12::V9_ROW_Q6_BYTES <= h1_slot_bytes,
              "hier v9 flat int6 rows exceed h1 slot");
  TORCH_CHECK(rows * hiernv12::V9_ROW_BYTES <= ipc_slot_bytes,
              "hier v9 flat int6 rows exceed ipc slot");
  auto stream = c10::cuda::getCurrentCUDAStream();
  hiernv12::hier_v9_flat_int6_post_collapse<false><<<static_cast<int>(rows), hiernv12::V9_UNITS, 0, stream>>>(
      reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(x.data_ptr()),
      nullptr, nullptr,
      reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(residual.data_ptr()),
      reinterpret_cast<const float*>(post_mix.data_ptr()),
      reinterpret_cast<const float*>(comb_mix.data_ptr()),
      reinterpret_cast<const float*>(pre_ptr),
      reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(norm_weight.data_ptr()),
      reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(streams.data_ptr()),
      reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(layer_input.data_ptr()),
      reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(aux_ptr),
      reinterpret_cast<uint8_t*>(local_ipc), reinterpret_cast<uint8_t*>(peer_ipc),
      reinterpret_cast<uint8_t*>(my_host_dev), reinterpret_cast<uint8_t*>(peer_host_dev),
      reinterpret_cast<uint32_t*>(seq_h12.data_ptr()), static_cast<int>(rank),
      ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes,
      static_cast<float>(norm_eps), static_cast<unsigned long long>(spin_cycles),
      hiernv12::hier_v9_cap_seq_len(seq_h12.numel()));
  CUDA_CHECK(cudaGetLastError());
}

void launch_hier_v9_flat_int6_finalize(
    at::Tensor routes, at::Tensor route_weights, at::Tensor shared,
    at::Tensor residual, at::Tensor post_mix, at::Tensor comb_mix,
    int64_t pre_ptr, at::Tensor norm_weight, at::Tensor streams,
    at::Tensor layer_input, int64_t aux_ptr, int64_t local_ipc,
    int64_t peer_ipc, int64_t my_host_dev, int64_t peer_host_dev,
    at::Tensor seq_h12, int64_t rank, int64_t ipc_h1_base,
    int64_t ipc_slot_bytes, int64_t h1_base_off, int64_t h1_slot_bytes,
    double norm_eps, int64_t spin_cycles) {
  hier_v9_check_bf16_hidden(routes, "hier v9 flat int6 routes");
  hier_v9_check_tensor(route_weights, "hier v9 flat int6 route_weights");
  hier_v9_check_bf16_hidden(shared, "hier v9 flat int6 shared");
  hier_v9_check_bf16_hidden(residual, "hier v9 flat int6 residual");
  hier_v9_check_bf16_hidden(norm_weight, "hier v9 flat int6 norm_weight");
  hier_v9_check_bf16_hidden(streams, "hier v9 flat int6 streams");
  hier_v9_check_bf16_hidden(layer_input, "hier v9 flat int6 layer_input");
  hier_v9_check_tensor(post_mix, "hier v9 flat int6 post_mix");
  hier_v9_check_tensor(comb_mix, "hier v9 flat int6 comb_mix");
  hier_v9_check_tensor(seq_h12, "hier v9 flat int6 seq_h12");
  const int64_t rows = shared.size(0);
  TORCH_CHECK(rows >= 2 && rows <= hiernv12::V9_CAPACITY,
              "hier v9 flat int6 rows out of range: ", rows);
  TORCH_CHECK(rows <= hiernv12::MAX_BLOCKS,
              "hier v9 flat int6 rows must fit seq_h12: ", rows);
  TORCH_CHECK(rows * hiernv12::V9_ROW_Q6_BYTES <= h1_slot_bytes,
              "hier v9 flat int6 rows exceed h1 slot");
  TORCH_CHECK(rows * hiernv12::V9_ROW_BYTES <= ipc_slot_bytes,
              "hier v9 flat int6 rows exceed ipc slot");
  auto stream = c10::cuda::getCurrentCUDAStream();
  hiernv12::hier_v9_flat_int6_post_collapse<true><<<static_cast<int>(rows), hiernv12::V9_UNITS, 0, stream>>>(
      reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(routes.data_ptr()),
      reinterpret_cast<const float*>(route_weights.data_ptr()),
      reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(shared.data_ptr()),
      reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(residual.data_ptr()),
      reinterpret_cast<const float*>(post_mix.data_ptr()),
      reinterpret_cast<const float*>(comb_mix.data_ptr()),
      reinterpret_cast<const float*>(pre_ptr),
      reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(norm_weight.data_ptr()),
      reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(streams.data_ptr()),
      reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(layer_input.data_ptr()),
      reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(aux_ptr),
      reinterpret_cast<uint8_t*>(local_ipc), reinterpret_cast<uint8_t*>(peer_ipc),
      reinterpret_cast<uint8_t*>(my_host_dev), reinterpret_cast<uint8_t*>(peer_host_dev),
      reinterpret_cast<uint32_t*>(seq_h12.data_ptr()), static_cast<int>(rank),
      ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes,
      static_cast<float>(norm_eps), static_cast<unsigned long long>(spin_cycles),
      hiernv12::hier_v9_cap_seq_len(seq_h12.numel()));
  CUDA_CHECK(cudaGetLastError());
}

// <<< HIER_V9_EXT:launchers END
// >>> HIER_V9_COAL:launchers BEGIN
void launch_v9_h1_int6_coal_post_collapse(
    at::Tensor x, at::Tensor residual, at::Tensor post_mix,
    at::Tensor comb_mix, int64_t pre_ptr, at::Tensor norm_weight,
    at::Tensor streams, at::Tensor layer_input, int64_t aux_ptr,
    int64_t local_ipc, int64_t peer_ipc, int64_t my_host_dev,
    int64_t peer_host_dev, at::Tensor seq_h12, int64_t rank,
    int64_t ipc_h1_base, int64_t ipc_slot_bytes, int64_t h1_base_off,
    int64_t h1_slot_bytes, double norm_eps, int64_t spin_cycles) {
  hier_v9_check_bf16_hidden(x, "hier v9 coal int6 x");
  hier_v9_check_bf16_hidden(residual, "hier v9 coal int6 residual");
  hier_v9_check_bf16_hidden(norm_weight, "hier v9 coal int6 norm_weight");
  hier_v9_check_bf16_hidden(streams, "hier v9 coal int6 streams");
  hier_v9_check_bf16_hidden(layer_input, "hier v9 coal int6 layer_input");
  hier_v9_check_tensor(post_mix, "hier v9 coal int6 post_mix");
  hier_v9_check_tensor(comb_mix, "hier v9 coal int6 comb_mix");
  hier_v9_check_tensor(seq_h12, "hier v9 coal int6 seq_h12");
  TORCH_CHECK(seq_h12.numel() >= hiernv12::MAX_BLOCKS,
              "hier v9 coal int6 seq_h12 too small");
  hier_v9_launch<false, 4>(
      x.data_ptr(), nullptr, nullptr, x.size(0), residual.data_ptr(),
      post_mix.data_ptr(), comb_mix.data_ptr(), pre_ptr, norm_weight.data_ptr(),
      streams.data_ptr(), layer_input.data_ptr(), aux_ptr, local_ipc, peer_ipc,
      my_host_dev, peer_host_dev, seq_h12.data_ptr(), static_cast<int>(rank),
      ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes, norm_eps,
      spin_cycles, seq_h12.numel());
}

void launch_v9_h1_int6_coal_finalize_post_collapse(
    at::Tensor routes, at::Tensor route_weights, at::Tensor shared,
    at::Tensor residual, at::Tensor post_mix, at::Tensor comb_mix,
    int64_t pre_ptr, at::Tensor norm_weight, at::Tensor streams,
    at::Tensor layer_input, int64_t aux_ptr, int64_t local_ipc,
    int64_t peer_ipc, int64_t my_host_dev, int64_t peer_host_dev,
    at::Tensor seq_h12, int64_t rank, int64_t ipc_h1_base,
    int64_t ipc_slot_bytes, int64_t h1_base_off, int64_t h1_slot_bytes,
    double norm_eps, int64_t spin_cycles) {
  hier_v9_check_bf16_hidden(routes, "hier v9 coal int6 routes");
  hier_v9_check_tensor(route_weights, "hier v9 coal int6 route_weights");
  hier_v9_check_bf16_hidden(shared, "hier v9 coal int6 shared");
  hier_v9_check_bf16_hidden(residual, "hier v9 coal int6 residual");
  hier_v9_check_bf16_hidden(norm_weight, "hier v9 coal int6 norm_weight");
  hier_v9_check_bf16_hidden(streams, "hier v9 coal int6 streams");
  hier_v9_check_bf16_hidden(layer_input, "hier v9 coal int6 layer_input");
  hier_v9_check_tensor(post_mix, "hier v9 coal int6 post_mix");
  hier_v9_check_tensor(comb_mix, "hier v9 coal int6 comb_mix");
  hier_v9_check_tensor(seq_h12, "hier v9 coal int6 seq_h12");
  TORCH_CHECK(seq_h12.numel() >= hiernv12::MAX_BLOCKS,
              "hier v9 coal int6 seq_h12 too small");
  hier_v9_launch<true, 4>(
      routes.data_ptr(), route_weights.data_ptr(), shared.data_ptr(),
      shared.size(0), residual.data_ptr(), post_mix.data_ptr(),
      comb_mix.data_ptr(), pre_ptr, norm_weight.data_ptr(),
      streams.data_ptr(), layer_input.data_ptr(), aux_ptr, local_ipc, peer_ipc,
      my_host_dev, peer_host_dev, seq_h12.data_ptr(), static_cast<int>(rank),
      ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes, norm_eps,
      spin_cycles, seq_h12.numel());
}

void launch_v9_h1_int6_t2_post_collapse(
    at::Tensor x, at::Tensor residual, at::Tensor post_mix,
    at::Tensor comb_mix, int64_t pre_ptr, at::Tensor norm_weight,
    at::Tensor streams, at::Tensor layer_input, int64_t aux_ptr,
    int64_t local_ipc, int64_t peer_ipc, int64_t my_host_dev,
    int64_t peer_host_dev, at::Tensor seq_h12, int64_t rank,
    int64_t ipc_h1_base, int64_t ipc_slot_bytes, int64_t h1_base_off,
    int64_t h1_slot_bytes, double norm_eps, int64_t spin_cycles) {
  hier_v9_check_bf16_hidden(x, "hier v9 t2 int6 x");
  hier_v9_check_bf16_hidden(residual, "hier v9 t2 int6 residual");
  hier_v9_check_bf16_hidden(norm_weight, "hier v9 t2 int6 norm_weight");
  hier_v9_check_bf16_hidden(streams, "hier v9 t2 int6 streams");
  hier_v9_check_bf16_hidden(layer_input, "hier v9 t2 int6 layer_input");
  hier_v9_check_tensor(post_mix, "hier v9 t2 int6 post_mix");
  hier_v9_check_tensor(comb_mix, "hier v9 t2 int6 comb_mix");
  hier_v9_check_tensor(seq_h12, "hier v9 t2 int6 seq_h12");
  TORCH_CHECK(seq_h12.numel() >= hiernv12::MAX_BLOCKS,
              "hier v9 t2 int6 seq_h12 too small");
  hier_v9_launch<false, 5>(
      x.data_ptr(), nullptr, nullptr, x.size(0), residual.data_ptr(),
      post_mix.data_ptr(), comb_mix.data_ptr(), pre_ptr, norm_weight.data_ptr(),
      streams.data_ptr(), layer_input.data_ptr(), aux_ptr, local_ipc, peer_ipc,
      my_host_dev, peer_host_dev, seq_h12.data_ptr(), static_cast<int>(rank),
      ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes, norm_eps,
      spin_cycles, seq_h12.numel());
}

void launch_v9_h1_int6_t2_finalize_post_collapse(
    at::Tensor routes, at::Tensor route_weights, at::Tensor shared,
    at::Tensor residual, at::Tensor post_mix, at::Tensor comb_mix,
    int64_t pre_ptr, at::Tensor norm_weight, at::Tensor streams,
    at::Tensor layer_input, int64_t aux_ptr, int64_t local_ipc,
    int64_t peer_ipc, int64_t my_host_dev, int64_t peer_host_dev,
    at::Tensor seq_h12, int64_t rank, int64_t ipc_h1_base,
    int64_t ipc_slot_bytes, int64_t h1_base_off, int64_t h1_slot_bytes,
    double norm_eps, int64_t spin_cycles) {
  hier_v9_check_bf16_hidden(routes, "hier v9 t2 int6 routes");
  hier_v9_check_tensor(route_weights, "hier v9 t2 int6 route_weights");
  hier_v9_check_bf16_hidden(shared, "hier v9 t2 int6 shared");
  hier_v9_check_bf16_hidden(residual, "hier v9 t2 int6 residual");
  hier_v9_check_bf16_hidden(norm_weight, "hier v9 t2 int6 norm_weight");
  hier_v9_check_bf16_hidden(streams, "hier v9 t2 int6 streams");
  hier_v9_check_bf16_hidden(layer_input, "hier v9 t2 int6 layer_input");
  hier_v9_check_tensor(post_mix, "hier v9 t2 int6 post_mix");
  hier_v9_check_tensor(comb_mix, "hier v9 t2 int6 comb_mix");
  hier_v9_check_tensor(seq_h12, "hier v9 t2 int6 seq_h12");
  TORCH_CHECK(seq_h12.numel() >= hiernv12::MAX_BLOCKS,
              "hier v9 t2 int6 seq_h12 too small");
  hier_v9_launch<true, 5>(
      routes.data_ptr(), route_weights.data_ptr(), shared.data_ptr(),
      shared.size(0), residual.data_ptr(), post_mix.data_ptr(),
      comb_mix.data_ptr(), pre_ptr, norm_weight.data_ptr(),
      streams.data_ptr(), layer_input.data_ptr(), aux_ptr, local_ipc, peer_ipc,
      my_host_dev, peer_host_dev, seq_h12.data_ptr(), static_cast<int>(rank),
      ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes, norm_eps,
      spin_cycles, seq_h12.numel());
}
// <<< HIER_V9_COAL:launchers END
// >>> HIER_V9_COAL_V2:launchers BEGIN
template <bool kFinalize>
void hier_v9_coal_v2_launch(
    const void* sublayer, const void* route_w, const void* shared,
    int64_t rows, const void* residual, const void* post_mix,
    const void* comb_mix, int64_t pre_ptr, const void* norm_weight,
    void* streams, void* layer_input, int64_t aux_ptr, int64_t local_ipc,
    int64_t peer_ipc, int64_t my_host_dev, int64_t peer_host_dev,
    const void* seq_h12, int64_t seq_numel, int rank,
    int64_t ipc_h1_base, int64_t ipc_slot_bytes, int64_t h1_base_off,
    int64_t h1_slot_bytes, double norm_eps, int64_t spin_cycles,
    int64_t qpi_push, int64_t max_blocks) {
  TORCH_CHECK(rows >= 1 && rows <= hiernv12::V9_CAPACITY,
              "hier v9 coal v2 rows out of range: ", rows);
  TORCH_CHECK(max_blocks >= 1 && max_blocks <= hiernv12::V9_COAL_MAX_BLOCKS,
              "hier v9 coal v2 max_blocks out of range: ", max_blocks);
  TORCH_CHECK(seq_numel >= max_blocks,
              "hier v9 coal v2 seq_h12 too small: ", seq_numel,
              " < max_blocks=", max_blocks);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(sublayer) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(route_w) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(shared) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(residual) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(post_mix) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(comb_mix) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(norm_weight) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(streams) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(layer_input) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(seq_h12) & 15) == 0,
              "hier v9 coal v2 device pointers must be 16-byte aligned");
  TORCH_CHECK(rows * hiernv12::V9_ROW_Q6_BYTES <= h1_slot_bytes,
              "hier v9 coal v2 rows exceed h1_slot_bytes: ", rows);
  TORCH_CHECK(rows * hiernv12::V9_ROW_BYTES <= ipc_slot_bytes,
              "hier v9 coal v2 rows exceed ipc_slot_bytes: ", rows);
  const int m_ch0 = static_cast<int>((rows + 1) / 2);
  const int m_ch1 = static_cast<int>(rows) - m_ch0;
  const int half = (m_ch0 > m_ch1) ? m_ch0 : m_ch1;
  const int mb = static_cast<int>(max_blocks);
  const int nb = (half < mb) ? half : mb;
  TORCH_CHECK(nb > 0 &&
                  ((half + nb - 1) / nb <= hiernv12::V9_MAX_PER_BLOCK),
              "hier v9 coal v2 rows per CTA exceed V9_MAX_PER_BLOCK: ",
              nb > 0 ? ((half + nb - 1) / nb) : 0);
  const int seq_len = hiernv12::hier_v9_cap_seq_len(seq_numel);
  auto stream = c10::cuda::getCurrentCUDAStream();
  const auto* sl =
      reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(sublayer);
  const auto* rw = reinterpret_cast<const float*>(route_w);
  const auto* sh =
      reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(shared);
  const auto* res =
      reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(residual);
  const auto* post = reinterpret_cast<const float*>(post_mix);
  const auto* comb = reinterpret_cast<const float*>(comb_mix);
  const auto* pre = reinterpret_cast<const float*>(pre_ptr);
  const auto* nw =
      reinterpret_cast<const hiernv12::Vec<__nv_bfloat16, 8>*>(norm_weight);
  auto* strm = reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(streams);
  auto* lin =
      reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(layer_input);
  auto* ax = reinterpret_cast<hiernv12::Vec<__nv_bfloat16, 8>*>(aux_ptr);
  auto* lipc = reinterpret_cast<uint8_t*>(local_ipc);
  auto* pipc = reinterpret_cast<uint8_t*>(peer_ipc);
  auto* mh = reinterpret_cast<uint8_t*>(my_host_dev);
  auto* ph = reinterpret_cast<uint8_t*>(peer_host_dev);
  auto* seq = reinterpret_cast<uint32_t*>(const_cast<void*>(seq_h12));
  if (qpi_push != 0) {
    hiernv12::hier_v9_h1_int6_coal_v2_post_collapse<kFinalize, true>
        <<<nb, hiernv12::V9_UNITS, 0, stream>>>(
            sl, rw, sh, res, post, comb, pre, nw, strm, lin, ax, lipc, pipc,
            mh, ph, seq, rank, ipc_h1_base, ipc_slot_bytes, h1_base_off,
            h1_slot_bytes, static_cast<float>(norm_eps),
            static_cast<unsigned long long>(spin_cycles),
            static_cast<int>(rows), seq_len);
  } else {
    hiernv12::hier_v9_h1_int6_coal_v2_post_collapse<kFinalize, false>
        <<<nb, hiernv12::V9_UNITS, 0, stream>>>(
            sl, rw, sh, res, post, comb, pre, nw, strm, lin, ax, lipc, pipc,
            mh, ph, seq, rank, ipc_h1_base, ipc_slot_bytes, h1_base_off,
            h1_slot_bytes, static_cast<float>(norm_eps),
            static_cast<unsigned long long>(spin_cycles),
            static_cast<int>(rows), seq_len);
  }
  CUDA_CHECK(cudaGetLastError());
}

void launch_hier_v9_h1_int6_coal_v2_post_collapse(
    at::Tensor x, at::Tensor residual, at::Tensor post_mix,
    at::Tensor comb_mix, int64_t pre_ptr, at::Tensor norm_weight,
    at::Tensor streams, at::Tensor layer_input, int64_t aux_ptr,
    int64_t local_ipc, int64_t peer_ipc, int64_t my_host_dev,
    int64_t peer_host_dev, at::Tensor seq_h12, int64_t rank,
    int64_t ipc_h1_base, int64_t ipc_slot_bytes, int64_t h1_base_off,
    int64_t h1_slot_bytes, double norm_eps, int64_t spin_cycles,
    int64_t qpi_push, int64_t max_blocks) {
  hier_v9_check_bf16_hidden(x, "hier v9 coal v2 x");
  hier_v9_check_bf16_hidden(residual, "hier v9 coal v2 residual");
  hier_v9_check_bf16_hidden(norm_weight, "hier v9 coal v2 norm_weight");
  hier_v9_check_bf16_hidden(streams, "hier v9 coal v2 streams");
  hier_v9_check_bf16_hidden(layer_input, "hier v9 coal v2 layer_input");
  hier_v9_check_tensor(post_mix, "hier v9 coal v2 post_mix");
  hier_v9_check_tensor(comb_mix, "hier v9 coal v2 comb_mix");
  hier_v9_check_tensor(seq_h12, "hier v9 coal v2 seq_h12");
  hier_v9_coal_v2_launch<false>(
      x.data_ptr(), nullptr, nullptr, x.size(0), residual.data_ptr(),
      post_mix.data_ptr(), comb_mix.data_ptr(), pre_ptr, norm_weight.data_ptr(),
      streams.data_ptr(), layer_input.data_ptr(), aux_ptr, local_ipc, peer_ipc,
      my_host_dev, peer_host_dev, seq_h12.data_ptr(), seq_h12.numel(),
      static_cast<int>(rank), ipc_h1_base, ipc_slot_bytes, h1_base_off,
      h1_slot_bytes, norm_eps, spin_cycles, qpi_push, max_blocks);
}

void launch_hier_v9_h1_int6_coal_v2_finalize(
    at::Tensor routes, at::Tensor route_weights, at::Tensor shared,
    at::Tensor residual, at::Tensor post_mix, at::Tensor comb_mix,
    int64_t pre_ptr, at::Tensor norm_weight, at::Tensor streams,
    at::Tensor layer_input, int64_t aux_ptr, int64_t local_ipc,
    int64_t peer_ipc, int64_t my_host_dev, int64_t peer_host_dev,
    at::Tensor seq_h12, int64_t rank, int64_t ipc_h1_base,
    int64_t ipc_slot_bytes, int64_t h1_base_off, int64_t h1_slot_bytes,
    double norm_eps, int64_t spin_cycles, int64_t qpi_push,
    int64_t max_blocks) {
  hier_v9_check_bf16_hidden(routes, "hier v9 coal v2 routes");
  hier_v9_check_tensor(route_weights, "hier v9 coal v2 route_weights");
  hier_v9_check_bf16_hidden(shared, "hier v9 coal v2 shared");
  hier_v9_check_bf16_hidden(residual, "hier v9 coal v2 residual");
  hier_v9_check_bf16_hidden(norm_weight, "hier v9 coal v2 norm_weight");
  hier_v9_check_bf16_hidden(streams, "hier v9 coal v2 streams");
  hier_v9_check_bf16_hidden(layer_input, "hier v9 coal v2 layer_input");
  hier_v9_check_tensor(post_mix, "hier v9 coal v2 post_mix");
  hier_v9_check_tensor(comb_mix, "hier v9 coal v2 comb_mix");
  hier_v9_check_tensor(seq_h12, "hier v9 coal v2 seq_h12");
  hier_v9_coal_v2_launch<true>(
      routes.data_ptr(), route_weights.data_ptr(), shared.data_ptr(),
      shared.size(0), residual.data_ptr(), post_mix.data_ptr(),
      comb_mix.data_ptr(), pre_ptr, norm_weight.data_ptr(),
      streams.data_ptr(), layer_input.data_ptr(), aux_ptr, local_ipc, peer_ipc,
      my_host_dev, peer_host_dev, seq_h12.data_ptr(), seq_h12.numel(),
      static_cast<int>(rank), ipc_h1_base, ipc_slot_bytes, h1_base_off,
      h1_slot_bytes, norm_eps, spin_cycles, qpi_push, max_blocks);
}
// <<< HIER_V9_COAL_V2:launchers END
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("err_offset", &err_offset);
  m.def("host_register", &host_register);
  m.def("host_unregister", &host_unregister);
  m.def("enable_peer_access", &enable_peer_access);
  m.def("get_ipc_handle", &get_ipc_handle);
  m.def("open_ipc_handle", &open_ipc_handle);
  m.def("close_ipc_handle", &close_ipc_handle);
  m.def("create_stream", &create_stream);
  m.def("destroy_stream", &destroy_stream);
  m.def("create_event", &create_event);
  m.def("destroy_event", &destroy_event);
  m.def("launch_flat", &launch_flat);
  m.def("launch_flat_v7", &launch_flat_v7);
  m.def("launch_flat_v8", &launch_flat_v8);
  m.def("launch_h1_striped_zc", &launch_h1_striped_zc);
  m.def("launch_h1_int8_v7", &launch_h1_int8_v7);
  m.def("launch_h1_int8_fd_v7", &launch_h1_int8_fd_v7);
  m.def("launch_h1_bf16_fd_v7", &launch_h1_bf16_fd_v7);
  m.def("launch_h2_pipelined", &launch_h2_pipelined);
  // >>> V090_H2_ENGRAM_BCAST:pybind v1 BEGIN
  m.def("launch_h2_int6_fast_pipelined", &launch_h2_int6_fast_pipelined);
  m.def("launch_hier_bcast_bf16", &launch_hier_bcast_bf16);
  // <<< V090_H2_ENGRAM_BCAST:pybind v1 END
  m.def("launch_hier_rs_pipelined", &launch_hier_rs_pipelined);
  m.def("launch_hier_ag_int8_pipelined", &launch_hier_ag_int8_pipelined);
  m.def("launch_ag_flat", &launch_ag_flat);
  m.def("launch_ag_dma", &launch_ag_dma);
  // >>> HIER_V9_EXT:pybind BEGIN
  m.def("launch_ag_h1", &launch_ag_h1);
  m.def("launch_hier_v9_flat_int6_post_collapse",
        &launch_hier_v9_flat_int6_post_collapse);
  m.def("launch_hier_v9_flat_int6_finalize",
        &launch_hier_v9_flat_int6_finalize);
  // <<< HIER_V9_EXT:pybind END
  m.def("launch_hier_v9_flat_post_collapse",
        &launch_hier_v9_flat_post_collapse);
  m.def("launch_hier_v9_flat_finalize", &launch_hier_v9_flat_finalize);
  m.def("launch_hier_v9_int8_post_collapse",
        &launch_hier_v9_int8_post_collapse);
  m.def("launch_hier_v9_int8_finalize", &launch_hier_v9_int8_finalize);
  m.def("launch_hier_v9_int6_post_collapse",
        &launch_hier_v9_int6_post_collapse);
  m.def("launch_hier_v9_int6_finalize", &launch_hier_v9_int6_finalize);
  m.def("launch_hier_v9_fp4_post_collapse",
        &launch_hier_v9_fp4_post_collapse);
  m.def("launch_hier_v9_fp4_finalize", &launch_hier_v9_fp4_finalize);
  // >>> HIER_V9_COAL:pybind BEGIN
  m.def("launch_v9_h1_int6_coal_post_collapse",
        &launch_v9_h1_int6_coal_post_collapse);
  m.def("launch_v9_h1_int6_coal_finalize_post_collapse",
        &launch_v9_h1_int6_coal_finalize_post_collapse);
  m.def("launch_v9_h1_int6_t2_post_collapse",
        &launch_v9_h1_int6_t2_post_collapse);
  m.def("launch_v9_h1_int6_t2_finalize_post_collapse",
        &launch_v9_h1_int6_t2_finalize_post_collapse);
  // <<< HIER_V9_COAL:pybind END
  // >>> HIER_V9_COAL_V2:pybind BEGIN
  m.def("launch_hier_v9_h1_int6_coal_v2_post_collapse",
        &launch_hier_v9_h1_int6_coal_v2_post_collapse);
  m.def("launch_hier_v9_h1_int6_coal_v2_finalize",
        &launch_hier_v9_h1_int6_coal_v2_finalize);
  // <<< HIER_V9_COAL_V2:pybind END
}
"""

_HIER_MODULE = None


def _load_hier_module():
    global _HIER_MODULE
    if _HIER_MODULE is not None:
        return _HIER_MODULE
    from torch.utils.cpp_extension import load

    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0")
    build = _build_dir()
    tag = hashlib.sha1(HIER_CUDA_SRC.encode()).hexdigest()[:10]
    name = f"hostshm_hier_nv12_{tag}"
    src = os.path.join(build, f"{name}.cu")
    if not os.path.exists(src):
        tmp = src + f".{os.getpid()}"
        with open(tmp, "w") as f:
            f.write(HIER_CUDA_SRC)
        os.replace(tmp, src)
    _HIER_MODULE = load(
        name=name,
        sources=[src],
        build_directory=build,
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3", "-std=c++20", "--expt-relaxed-constexpr",
            "-gencode", "arch=compute_80,code=sm_80",
        ],
        extra_ldflags=["-lcuda"],
        verbose=False,
    )
    return _HIER_MODULE


def _p2p_handover_requested() -> bool:
    """Whether the operator set VLLM_CUSTOM_ALLREDUCE_PCIE_P2P (see below)."""
    return os.environ.get("VLLM_CUSTOM_ALLREDUCE_PCIE_P2P", "0").strip() == "1"


def _stand_aside_for_custom_allreduce(world_size: int) -> bool:
    """True when the operator has handed the fast path to `CustomAllreduce`.

    `VLLM_CUSTOM_ALLREDUCE_PCIE_P2P` is that hand-over: it is the same
    env that lets `CustomAllreduce` count PCIe peer-to-peer as fully connected
    above two GPUs, so setting it means "use the device-memory path". Without
    it this communicator keeps serving even where peer access is advertised,
    because on a PCIe-only node above two GPUs upstream's `CustomAllreduce`
    disables itself anyway and standing aside would only hand the messages to
    NCCL. With it set, we stand aside only if peer access is genuinely there --
    if it is not, `CustomAllreduce` will refuse too and something has to serve.
    """
    if os.environ.get("VLLM_CUSTOM_ALLREDUCE_PCIE_P2P", "0").strip() != "1":
        return False
    return not _p2p_unavailable(world_size)


class HierNv12PrefillDmaAdapter:
    """`PcieDmaRing`-compatible facade over the HierNv12 host collectives.

    `_run_layers_prefill_row_shard` only needs `supports_full`,
    `supports_shard`, `supports_shard_int8`, `reduce_scatter`, `all_gather`,
    `all_gather_int8` and `all_reduce_inplace`; each maps onto one host-shm
    HierNv12 launch. The adapter owns no buffers -- every call reuses
    `_hier_my_slice` / `_hier_peer_slice` and the ipc/DMA slots, so switching
    a prefill from the copy-engine ring to this path costs 0 B of VRAM and 0 B
    of SHM. `q_scratch` from the ring interface is ignored for the same
    reason. All the `supports_*` predicates are pure functions of dtype and
    byte count, so every rank decides identically and no rank can enter a
    kernel its peers skip.
    """

    is_hier_prefill = True

    def __init__(self, comm: HostShmAllreduce) -> None:
        self._comm = comm

    def supports_full(self, buf: torch.Tensor) -> bool:
        # Called for reduce_scatter *and* all_reduce_inplace, so it may only
        # answer yes when both would be served: [4*S, H] RS *and* AR.
        return self._comm.should_host_rs(buf) and self._comm.should_host_ar(buf)

    def supports_shard(self, shard: torch.Tensor) -> bool:
        return self._comm.should_host_ag(shard)

    def supports_shard_int8(self, shard: torch.Tensor) -> bool:
        return self._comm.should_host_ag_int8(shard)

    def reduce_scatter(
        self,
        inp: torch.Tensor,
        out_shard: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        if stream is None:
            self._comm.host_reduce_scatter(inp, out_shard)
            return
        with torch.cuda.stream(stream):
            self._comm.host_reduce_scatter(inp, out_shard)

    def all_gather(
        self,
        shard: torch.Tensor,
        out_full: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        if stream is None:
            out_full.copy_(self._comm.host_all_gather(shard).reshape_as(out_full))
            return
        with torch.cuda.stream(stream):
            out_full.copy_(self._comm.host_all_gather(shard).reshape_as(out_full))

    def all_gather_int8(
        self,
        shard: torch.Tensor,
        out_full: torch.Tensor,
        q_scratch: torch.Tensor | None = None,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        # q_scratch is deliberately unused: the INT8 superblocks are staged in
        # _hier_my_slice, which already exists (0 extra VRAM).
        if stream is None:
            self._comm.host_all_gather_int8(shard, out_full)
            return
        with torch.cuda.stream(stream):
            self._comm.host_all_gather_int8(shard, out_full)

    def all_reduce_inplace(
        self, buf: torch.Tensor, stream: torch.cuda.Stream | None = None
    ) -> None:
        if stream is None:
            self._comm.host_all_reduce(buf, out=buf)
            return
        with torch.cuda.stream(stream):
            self._comm.host_all_reduce(buf, out=buf)

def _v9_comb16(comb_mix: torch.Tensor, rows: int) -> torch.Tensor:
    """`comb_mix` as `[rows, 4, 4]` FP32 contiguous.

    The mHC layer hands over the packed layout (16 floats a row), but the CuTe
    collapse kernels read it with a 4-float stride per entry
    (`comb + (row * HC + k) * (HC * 4)`), so accept that padded one too.
    """
    if comb_mix.numel() == rows * 64:
        return comb_mix.reshape(rows, 4, 4, 4)[..., 0].contiguous()
    return comb_mix.reshape(rows, 4, 4).contiguous()


class HierNv12AmpereAdapter:
    """The `AmpereAllReduce` decode contract on top of HierNv12 v9.

    `post_collapse` / `finalize_post_collapse` issue ONE kernel: the TP sum
    over the two NVLink islands and the shared host segment, the mHC post-mix,
    the collapse and the RMSNorm, with the reduced row staying in registers.
    `M = 1..192` rows of `H = 5120`, `HC = 4`, `top_k = 6`, 0 B extra VRAM,
    0 B extra shared memory, 0 B spill and fully CUDA-graph capturable.
    """

    is_hier_v9 = True
    # `mhc`'s fused-GEMM hand-off needs a split-k collapser; v9 has none, and
    # 0 means "not offered", so the caller takes `post_collapse`.
    w2_splitk_kernels = None
    ring_min_rows = 0
    hdb_min_rows = 0

    def __init__(
        self,
        comm: "HostShmAllreduce",
        hidden: int = 5120,
        capacity: int = 192,
        top_k: int = 6,
    ) -> None:
        self._comm = comm
        self.hidden = int(hidden)
        self.top_k = int(top_k) if top_k else None
        # The fused kernels are compiled for exactly this shape; a silent
        # fallback would be an out-of-bounds write, so reject early.
        assert self.hidden == 5120, (
            f"HierNv12 v9 is H=5120 only, got hidden={self.hidden}"
        )
        assert self.top_k in (None, 6), (
            f"HierNv12 v9 is top_k=6 only, got top_k={self.top_k}"
        )
        row_bytes = self.hidden * 2
        slot_rows = min(
            comm.hier_h1_slot_bytes // row_bytes,
            comm.hier_ipc_slot_bytes // row_bytes,
            comm.hier_h1_slot_bytes // (5 * 4 * 272),
        )
        # No `max(1, ...)`: a zero slot_rows means the segments cannot hold a
        # single v9 row at all, and advertising capacity 1 would run the
        # kernel past the end of every slot.
        self.capacity = int(min(int(capacity), slot_rows, 192))
        assert self.capacity >= 1, (
            f"HierNv12 v9 needs at least one row of slot space, got "
            f"slot_rows={slot_rows} (h1={comm.hier_h1_slot_bytes} B, "
            f"ipc={comm.hier_ipc_slot_bytes} B)"
        )
        # The fused kernel is the only path, so every row count it can take is
        # a "one-shot" row count.
        self.oneshot_capacity = self.capacity
        self.bf16_max_rows = min(int(comm.hier_v9_bf16_max_rows), MAX_BLOCKS)
        # >>> HIER_V9_COAL:adapter_env BEGIN
        def _v9_adapter_bool_env(name, default):
            raw = os.environ.get(name)
            if raw is None:
                return default
            val = raw.strip().lower()
            if val in ("1", "true", "yes", "on"):
                return True
            if val in ("0", "false", "no", "off"):
                return False
            return default


        self.v9_int6_coalesced = bool(
            getattr(
                comm,
                "hier_v9_int6_coalesced",
                _v9_adapter_bool_env("VLLM_HIER_V9_INT6_COALESCED", True),
            )
        )
        self.v9_int6_coalesced_t2 = bool(
            getattr(
                comm,
                "hier_v9_int6_coalesced_t2",
                _v9_adapter_bool_env("VLLM_HIER_V9_INT6_COALESCED_T2", False),
            )
        )
        try:
            _adapter_env_t2_min = int(
                os.environ.get("VLLM_HIER_V9_INT6_T2_MIN_ROWS", "128")
            )
        except (TypeError, ValueError):
            _adapter_env_t2_min = 128
        try:
            _adapter_t2_min = int(
                getattr(comm, "hier_v9_int6_t2_min_rows", _adapter_env_t2_min)
            )
        except (TypeError, ValueError):
            _adapter_t2_min = _adapter_env_t2_min
        self.v9_int6_t2_min_rows = max(1, min(192, _adapter_t2_min))
        # <<< HIER_V9_COAL:adapter_env END
        # >>> HIER_V9_COAL_V2:adapter_env BEGIN
        self.v9_int6_coal_v2 = bool(
            getattr(
                comm,
                "hier_v9_int6_coal_v2",
                _v9_adapter_bool_env("VLLM_HIER_V9_INT6_COAL_V2", True),
            )
        )
        self.v9_coal_qpi_push = bool(
            getattr(
                comm,
                "hier_v9_coal_qpi_push",
                _v9_adapter_bool_env("VLLM_HIER_V9_COAL_QPI_PUSH", False),
            )
        )
        try:
            _adapter_env_max_blocks = int(
                os.environ.get("VLLM_HIER_V9_COAL_MAX_BLOCKS", "32")
            )
        except (TypeError, ValueError):
            _adapter_env_max_blocks = 32
        try:
            _adapter_max_blocks = int(
                getattr(comm, "hier_v9_coal_max_blocks", _adapter_env_max_blocks)
            )
        except (TypeError, ValueError):
            _adapter_max_blocks = _adapter_env_max_blocks
        if _adapter_max_blocks not in (32, 64):
            _adapter_max_blocks = 64 if _adapter_max_blocks > 32 else 32
        self.v9_coal_max_blocks = _adapter_max_blocks
        # <<< HIER_V9_COAL_V2:adapter_env END

    # -- AmpereAllReduce's surface ----------------------------------------
    def supports(self, x: torch.Tensor) -> bool:
        """Whether a call takes `x`: up to `capacity` contiguous BF16 rows of
        `hidden` values, 16-byte aligned."""
        return (
            not self._comm.disabled
            and x.is_cuda
            and x.dim() == 2
            and 0 < x.shape[0] <= self.capacity
            and x.shape[1] == self.hidden
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and (x.data_ptr() % 16) == 0
        )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """The sum of `x` over the TP group, as a new tensor."""
        return self._comm.host_all_reduce(x)

    def post_collapse(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        comb_mix: torch.Tensor,
        pre_mix: torch.Tensor | None,
        norm_weight: torch.Tensor,
        norm_eps: float,
        write_aux: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """AR(x) + post-mix + collapse + RMSNorm in one kernel: the new
        streams, the layer input and the stream mean (empty without
        `write_aux`)."""
        assert self.supports(x)
        return self._comm.host_ar_post_collapse(
            x,
            residual,
            post_mix,
            comb_mix,
            pre_mix,
            norm_weight,
            norm_eps,
            write_aux,
        )

    def finalize_post_collapse(
        self,
        routes: torch.Tensor,
        route_weights: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        comb_mix: torch.Tensor,
        pre_mix: torch.Tensor | None,
        norm_weight: torch.Tensor,
        norm_eps: float,
        write_aux: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`post_collapse` of a MoE output with its top-k reduction open: the
        sublayer output of token `t` is `shared[t] + sum_k w[t, k] routes[t*top_k
        + k]`, formed in the same kernel."""
        top_k = self.top_k
        assert top_k is not None, "built without finalize kernels"
        rows = int(shared.shape[0])
        assert self.supports(shared)
        assert route_weights.shape == (rows, top_k)
        assert route_weights.dtype == torch.float32
        assert route_weights.is_contiguous()
        assert routes.dim() == 2 and routes.shape[0] >= rows * top_k
        assert routes.shape[1] == self.hidden
        assert routes.dtype == torch.bfloat16 and routes.is_contiguous()
        assert (routes.data_ptr() % 16) == 0
        return self._comm.host_ar_finalize_post_collapse(
            routes,
            route_weights,
            shared,
            residual,
            post_mix,
            comb_mix,
            pre_mix,
            norm_weight,
            norm_eps,
            write_aux,
        )


# >>> HIER_V9_EXT:ag_h1_class BEGIN
class HierNv12AmpereAllGather:
    """Zero-allocation `AmpereAllGather` stand-in backed by `hier_ag_h1_4`.

    `supports(local, out)` mirrors vLLM's Lamport all-gather contract:
    rank-major `local` must be this rank's slice of `out` (in-place), while
    `side_by_side=True` fills `[rows, world * cols]` via `gather_columns`.
    Every call launches one `hier_ag_h1_4` kernel on the current stream.
    """

    def __init__(self, comm, row_bytes: int, capacity: int, side_by_side: bool = False):
        self._comm = comm
        self.row_bytes = int(row_bytes)
        self.capacity = int(capacity)
        self.side_by_side = bool(side_by_side)
        self.world = int(getattr(comm, "world_size", 0))
        self.rank = int(getattr(comm, "rank", 0))
        self._max_bytes = int(getattr(comm, "hier_ag_h1_max", 0))
        self.enabled = bool(
            getattr(comm, "hier_ag_h1", False)
            and not getattr(comm, "disabled", True)
            and getattr(comm, "_hier_mode", False)
            and self.world == 4
            and self.row_bytes > 0
            and (self.row_bytes % 16) == 0
            and self.capacity > 0
            and self._max_bytes > 0
        )

    def supports(self, local: "torch.Tensor", out: "torch.Tensor") -> bool:
        if not self.enabled:
            return False
        if getattr(local, "dim", lambda: 0)() != 2 or getattr(out, "dim", lambda: 0)() != 2:
            return False
        rows = int(local.shape[0])
        if rows <= 0 or rows > self.capacity:
            return False
        if int(local.shape[1]) * int(local.element_size()) != self.row_bytes:
            return False
        if local.dtype != out.dtype:
            return False
        if not local.is_cuda or not out.is_cuda:
            return False
        if not local.is_contiguous() or not out.is_contiguous():
            return False
        if (int(local.data_ptr()) % 16) != 0 or (int(out.data_ptr()) % 16) != 0:
            return False
        nbytes = rows * self.row_bytes
        if nbytes <= 0 or nbytes > self._max_bytes:
            return False
        if self.side_by_side:
            return out.shape == (rows, self.world * int(local.shape[1]))
        return (
            out.shape == (self.world * rows, int(local.shape[1]))
            and int(local.data_ptr()) == int(out[self.rank * rows].data_ptr())
        )

    def __call__(self, local: "torch.Tensor", out: "torch.Tensor") -> None:
        assert self.supports(local, out), "HierNv12AmpereAllGather: unsupported call"
        self._comm.mod.launch_ag_h1(
            local, out,
            self._comm._hier_local_ipc, self._comm._hier_peer_ipc,
            self._comm._hier_my_host_dev, self._comm._hier_peer_host_dev,
            self._comm._hier_seq_ag_h1, self.rank,
            self._comm.hier_ipc_ag_h1_base, self._comm.hier_host_ag_h1_base,
            self._comm.hier_ag_h1_blocks, self._comm.spin_cycles,
            0 if self.side_by_side else 1, 1 if self.side_by_side else 0,
            self.row_bytes,
        )
        self._comm.calls += 1
        if self._comm.calls % self._comm.check_every == 0:
            self._comm._check_error_flags()

    def gather_columns(self, local: "torch.Tensor") -> "torch.Tensor | None":
        assert self.side_by_side, "gather_columns needs side_by_side=True"
        if getattr(local, "dim", lambda: 0)() != 2:
            return None
        rows = int(local.shape[0])
        out = local.new_empty((rows, self.world * int(local.shape[1])))
        if not self.supports(local, out):
            return None
        self(local, out)
        return out
# <<< HIER_V9_EXT:ag_h1_class END
class HostShmAllreduce:
    """No-P2P all-reduce over shared host memory, shaped like CustomAllreduce.

    Mirrors the contract the other backends in `CudaCommunicator.all_reduce`
    use: construct it, check `disabled`, ask `should_host_ar(tensor)`, and if it
    says yes call `host_all_reduce(tensor)`. Anything it declines stays with
    NCCL -- this class never calls a collective of its own on the fast path.

    `should_host_ar` is a pure function of `(dtype, nbytes, device)` and of
    nothing rank-local. That is load-bearing: the in-kernel barrier requires
    **every rank to take the same branch on every call**, and it would deadlock
    (until the spin bound fires) if one rank used the host path while another
    went to NCCL.
    """

    def __init__(
        self,
        group: ProcessGroup,
        device: int | str | torch.device,
        max_size: int = DEFAULT_HOST_CAP,
        spin_timeout_s: float = DEFAULT_SPIN_TIMEOUT_S,
        check_every: int = 512,
    ) -> None:
        self.disabled = True
        self._hier_mode = False
        self._registered = False
        self._mm = None
        self._cbuf = None
        self._hier_mms: list = []
        self._hier_cbufs: list = []
        self._hier_host_ptrs: list[int] = []
        self._hier_host_devs: list[int] = []
        self._hier_paths: list[str] = []
        self._hier_created = False
        self._hier_peer_ipc = 0
        self._hier_h2d_stream = 0
        self._hier_ev_rs = 0
        self._hier_ev_h2d = 0
        self._hier_registered_count = 0
        self.mod = None
        self.name: str | None = None
        self._created = False
        self._failed_ranks: list[int] = []
        self._local_error: str | None = None
        self._register_attempts = 0
        self.calls = 0
        self.check_every = max(1, int(check_every))

        if not current_platform.is_cuda():
            return

        self.group = group
        assert dist.get_backend(group) != dist.Backend.NCCL, (
            "HostShmAllreduce should be attached to a non-NCCL (CPU) group"
        )
        self.rank = dist.get_rank(group=group)
        self.world_size = dist.get_world_size(group=group)
        if self.world_size == 1:
            return
        if self.world_size not in SUPPORTED_WORLD_SIZES:
            logger.warning_once(
                "Host-shm all-reduce is disabled: unsupported world size %d "
                "(supported: %s).",
                self.world_size,
                str(SUPPORTED_WORLD_SIZES),
            )
            return

        # One node only: the segment is shared memory, which does not span hosts.
        from vllm.distributed.parallel_state import in_the_same_node_as

        if not all(in_the_same_node_as(group, source_rank=0)):
            logger.warning_once(
                "Host-shm all-reduce is disabled: the group spans more than one "
                "node, and a /dev/shm segment cannot."
            )
            return

        # Stand-aside is decided per rank from a peer-access probe, so a probe
        # that answers differently on one rank would split the group: that rank
        # returns here while the others go on into the setup collectives below
        # and wait for it forever. The probe only runs when the operator has
        # set the hand-over env, so only then is the answer agreed: any rank
        # standing aside makes every rank stand aside.
        if _p2p_handover_requested():
            stand_aside = _stand_aside_for_custom_allreduce(self.world_size)
            if not self._agree(not stand_aside):
                logger.info_once(
                    "Host-shm all-reduce stands aside: "
                    "VLLM_CUSTOM_ALLREDUCE_PCIE_P2P=1 and this platform has "
                    "working GPU peer-to-peer, so the device-memory custom "
                    "all-reduce owns the fast path."
                )
                return

        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        self.device = device

        self.threads = DEFAULT_THREADS
        self.block_cap = DEFAULT_BLOCK_CAP
        self.two_shot_min_bytes = TWO_SHOT_MIN_BYTES
        self.dma_min_bytes = DMA_MIN_BYTES
        self.host_cap = max(0, int(max_size))
        if self.host_cap < 16:
            logger.warning_once(
                "Host-shm all-reduce is disabled: max_size=%d leaves nothing to "
                "serve.",
                self.host_cap,
            )
            return
        self.slot_bytes = _round_up(max(self.host_cap, PAGE), PAGE)
        self.seg_bytes = HEADER_BYTES + (3 * self.world_size + 2) * self.slot_bytes
        self.spin_cycles = int(spin_timeout_s * SM_CLOCK_HZ)

        # Auto-enable hierarchical 2xNV12 + full-duplex dual-socket PCIe Gen3
        # backend when world_size==4 forms two P2P islands (0,1)+(2,3).
        if self._agree(_detect_dual_nv12_islands(self.world_size)):
            self._hier_mode = True
            self.spin_cycles = int(max(float(spin_timeout_s), 30.0) * SM_CLOCK_HZ)
            if "VLLM_HOST_ALLREDUCE_MAX_SIZE" not in os.environ:
                self.host_cap = max(self.host_cap, 40 * 1024 * 1024)
            self.hier_flat_max = int(os.environ.get("VLLM_HIER_AR_FLAT_MAX", str(32 * 1024)))
            self.hier_h1_max = int(os.environ.get("VLLM_HIER_AR_H1_MAX", str(2 * 1024 * 1024)))
            self.hier_split_pct = int(os.environ.get("VLLM_HIER_AR_SPLIT_PCT", "50"))
            self.hier_h1_blocks = int(os.environ.get("VLLM_HIER_AR_H1_BLOCKS", "16"))
            self.hier_h1_int8_min = int(os.environ.get("VLLM_HIER_AR_H1_INT8_MIN", str(240 * 1024)))
            self.hier_h1_int8_fd_min = int(os.environ.get("VLLM_HIER_AR_H1_INT8_FD_MIN", str(1536 * 1024)))
            self.hier_h1_int8_blocks = int(os.environ.get("VLLM_HIER_AR_H1_INT8_BLOCKS", "32"))
            self.hier_h1_fd_blocks = int(os.environ.get("VLLM_HIER_AR_H1_FD_BLOCKS", "24"))
            self.hier_h1_bf16_fd_blocks = int(os.environ.get("VLLM_HIER_AR_H1_BF16_FD_BLOCKS", "16"))
            self.hier_h1_fd_tiles = int(os.environ.get("VLLM_HIER_AR_H1_FD_TILES", "4"))
            self.hier_h2_blocks = int(os.environ.get("VLLM_HIER_AR_H2_BLOCKS", "24"))
            self.hier_h2_chunks = int(os.environ.get("VLLM_HIER_AR_H2_CHUNKS", "6"))
            self.hier_h2_int8 = int(os.environ.get("VLLM_HIER_AR_H2_INT8", "0"))
            # >>> H2_INT6_PATCH:init_env BEGIN
            self.hier_h2_int6 = 1 if os.environ.get("VLLM_HIER_AR_H2_INT6", "0").strip() == "1" else 0
            # <<< H2_INT6_PATCH:init_env END
            self.hier_ag_flat_max = int(os.environ.get("VLLM_HIER_AG_FLAT_MAX", str(48 * 1024)))
            self.hier_ag_max = int(os.environ.get("VLLM_HIER_AG_MAX_SIZE", str(4 * 1024 * 1024)))
            self.hier_ag_blocks = int(os.environ.get("VLLM_HIER_AG_BLOCKS", "8"))
            self.hier_partner = self.rank ^ 1
            # Track C: HierNv12 v9 row-aligned fused decode collectives.
            # Rows up to this bound take the one-launch BF16-exact family, the
            # rest the dual-channel INT8 family; 0 B extra VRAM either way.
            self.hier_v9_bf16_max_rows = int(
                os.environ.get("VLLM_HIER_V9_BF16_MAX_ROWS", "6")
            )
            self.hier_v9_bf16_max_rows = max(
                1, min(self.hier_v9_bf16_max_rows, MAX_BLOCKS)
            )
            # >>> HIER_V9_COAL:init_env BEGIN
            def _v9_coal_bool_env(name, default):
                raw = os.environ.get(name)
                if raw is None:
                    return default
                val = raw.strip().lower()
                if val in ("1", "true", "yes", "on"):
                    return True
                if val in ("0", "false", "no", "off"):
                    return False
                return default


            self.hier_v9_int6_coalesced = _v9_coal_bool_env(
                "VLLM_HIER_V9_INT6_COALESCED", True
            )
            self.hier_v9_int6_coalesced_t2 = _v9_coal_bool_env(
                "VLLM_HIER_V9_INT6_COALESCED_T2", False
            )
            try:
                _v9_coal_t2_min = int(
                    os.environ.get("VLLM_HIER_V9_INT6_T2_MIN_ROWS", "128")
                )
            except (TypeError, ValueError):
                _v9_coal_t2_min = 128
            self.hier_v9_int6_t2_min_rows = max(1, min(192, _v9_coal_t2_min))
            logger.info_once(
                "Host-shm all-reduce: HierNv12 v9 INT6 mode coalesced=%s t2=%s "
                "t2_min_rows=%d",
                self.hier_v9_int6_coalesced,
                self.hier_v9_int6_coalesced_t2,
                self.hier_v9_int6_t2_min_rows,
            )
            # <<< HIER_V9_COAL:init_env END
            # >>> HIER_V9_COAL_V2:init_env BEGIN
            self.hier_v9_int6_coal_v2 = _v9_coal_bool_env(
                "VLLM_HIER_V9_INT6_COAL_V2", True
            )
            self.hier_v9_coal_qpi_push = _v9_coal_bool_env(
                "VLLM_HIER_V9_COAL_QPI_PUSH", False
            )
            try:
                _v9_coal_max_blocks = int(
                    os.environ.get("VLLM_HIER_V9_COAL_MAX_BLOCKS", "32")
                )
            except (TypeError, ValueError):
                _v9_coal_max_blocks = 32
            if _v9_coal_max_blocks not in (32, 64):
                _v9_coal_max_blocks = 64 if _v9_coal_max_blocks > 32 else 32
            self.hier_v9_coal_max_blocks = _v9_coal_max_blocks
            try:
                _v9_coal_v2_min_rows = int(
                    os.environ.get("VLLM_HIER_V9_COAL_V2_MIN_ROWS", "1")
                )
            except (TypeError, ValueError):
                _v9_coal_v2_min_rows = 1
            self.hier_v9_coal_v2_min_rows = max(1, _v9_coal_v2_min_rows)
            logger.info_once(
                "Host-shm all-reduce: HierNv12 v9 INT6 coal v2=%s qpi_push=%s "
                "max_blocks=%d min_rows=%d",
                self.hier_v9_int6_coal_v2,
                self.hier_v9_coal_qpi_push,
                self.hier_v9_coal_max_blocks,
                self.hier_v9_coal_v2_min_rows,
            )
            # <<< HIER_V9_COAL_V2:init_env END
            # Track A: HierNv12-RS / HierNv12-AG-INT8 (prefill row shard).
            self.hier_rs_int8 = os.environ.get("VLLM_HIER_RS_INT8", "1") == "1"
            self.hier_rs_blocks = int(os.environ.get("VLLM_HIER_RS_BLOCKS", "32"))
            self.hier_rs_chunks = int(os.environ.get("VLLM_HIER_RS_CHUNKS", "6"))
            self.hier_ag_int8_blocks = int(os.environ.get("VLLM_HIER_AG_INT8_BLOCKS", "32"))
            self.hier_ag_int8_chunks = int(os.environ.get("VLLM_HIER_AG_INT8_CHUNKS", "6"))
            self.hier_island = self.rank >> 1
            self._hier_h2_host_gen = 0
            self.hier_flat_slot_bytes = _round_up(max(self.hier_flat_max, 64 * 1024), PAGE)
            self.hier_flat_v7_slot_bytes = _round_up(16 * 1024, PAGE)
            self.hier_ag_flat_slot_bytes = _round_up(max(self.hier_ag_flat_max, 64 * 1024), PAGE)
            self.hier_ag_dma_slot_bytes = _round_up(max(self.hier_ag_max, 4 * 1024 * 1024), PAGE)
            # >>> HIER_V9_EXT:ag_h1_env BEGIN
            # Track #3: zero-fork <=128 KiB all-gather (reuses ag_dma slots).
            self.hier_ag_h1 = os.environ.get("VLLM_HIER_AG_H1", "1").strip() != "0"
            self.hier_ag_h1_max = min(
                131072,
                int(self.hier_ag_dma_slot_bytes),
                int(os.environ.get("VLLM_HIER_AG_H1_MAX", "131072")),
            )
            self.hier_ag_h1_blocks = max(
                1, min(16, int(os.environ.get("VLLM_HIER_AG_H1_BLOCKS", "16")))
            )
            # <<< HIER_V9_EXT:ag_h1_env END
            # Each rank in HierNv12 owns at most max(split_pct, 100-split_pct)% of host_cap
            # (+alignment slack). Sizing IPC/peer/DMA slots to max_half_bytes reclaims
            # ~109 MiB/GPU VRAM & ~80 MiB pinned RAM at 40 MiB host_cap with zero perf loss.
            max_split_pct = max(self.hier_split_pct, 100 - self.hier_split_pct)
            max_half_bytes = _round_up(
                (self.host_cap * max_split_pct + 99) // 100 + 64 * 1024, PAGE
            )
            max_q_bytes = ((max_half_bytes // 512) + 2) * 272
            self.hier_ipc_slot_bytes = max_half_bytes
            self.hier_dma_slot_bytes = max_half_bytes
            self.hier_peer_slice_bytes = max_half_bytes
            self.hier_my_slice_bytes = _round_up(max_half_bytes + max_q_bytes + 64 * 1024, PAGE)
            # IPC layout: [header][2x flat][2x flat_v7][2x flat_v8][2x ag_flat][4x h1/h2][4x ag_dma]
            self.hier_ipc_flat_v7_base = HIER_IPC_HEADER_BYTES + 2 * self.hier_flat_slot_bytes
            self.hier_ipc_flat_v8_base = self.hier_ipc_flat_v7_base + 2 * self.hier_flat_v7_slot_bytes
            self.hier_ipc_ag_flat_base = self.hier_ipc_flat_v8_base + 2 * self.hier_flat_slot_bytes
            self.hier_ipc_h1_base = self.hier_ipc_ag_flat_base + 2 * self.hier_ag_flat_slot_bytes
            self.hier_ipc_ag_dma_base = self.hier_ipc_h1_base + 4 * self.hier_ipc_slot_bytes
            # >>> HIER_V9_EXT:ipc_h1_layout BEGIN
            self.hier_ipc_ag_h1_base = self.hier_ipc_ag_dma_base + 4 * self.hier_ag_dma_slot_bytes
            self.hier_ipc_total = self.hier_ipc_ag_h1_base + 4 * 131072
            # <<< HIER_V9_EXT:ipc_h1_layout END
            # Host layout: [header][4x flat][4x flat_v7][4x flat_v8][4x ag_flat][4x h1][2x dma][2x ag_dma]
            self.hier_h1_slot_bytes = _round_up(max(self.hier_h1_max, 1024 * 1024), PAGE)
            self.hier_host_flat_v7_base = HEADER_BYTES + 4 * self.hier_flat_slot_bytes
            self.hier_host_flat_v8_base = self.hier_host_flat_v7_base + 4 * self.hier_flat_v7_slot_bytes
            self.hier_host_ag_flat_base = self.hier_host_flat_v8_base + 4 * self.hier_flat_slot_bytes
            self.hier_h1_base_off = self.hier_host_ag_flat_base + 4 * self.hier_ag_flat_slot_bytes
            self.hier_dma_base_off = self.hier_h1_base_off + 4 * self.hier_h1_slot_bytes
            self.hier_host_ag_dma_base = self.hier_dma_base_off + 2 * self.hier_dma_slot_bytes
            # >>> HIER_V9_EXT:host_h1_layout BEGIN
            self.hier_host_ag_h1_base = self.hier_host_ag_dma_base + 2 * self.hier_ag_dma_slot_bytes
            self.hier_host_total = self.hier_host_ag_h1_base + 4 * 131072
            # <<< HIER_V9_EXT:host_h1_layout END

            if not self._setup_hier():
                where = (
                    "rank(s) " + ", ".join(str(r) for r in self._failed_ranks)
                    if self._failed_ranks
                    else "a rank (the agreement collective itself failed)"
                )
                logger.warning(
                    "Host-shm HierNv12 all-reduce failed on %s%s. Every rank "
                    "falls back to NCCL.",
                    where,
                    f" -- here: {self._local_error}" if self._local_error else "",
                )
                self.close()
                return

            self.disabled = False
            vram_mib = (
                self.hier_ipc_total + self.hier_my_slice_bytes + self.hier_peer_slice_bytes
            ) / (1 << 20)
            shm_mib = (2 * self.hier_host_total) / (1 << 20)
            # >>> H2_INT6_PATCH:log_h2 BEGIN
            logger.info_once(
                "Host-shm all-reduce enabled in HierNv12 v8.1 mode for messages <= %d B "
                "(world=4, islands=(0,1)+(2,3), split=%d/%d, flat<=%d B [v8<=40K], "
                "h1<=%d B [bf16:%d blk, int8>=%d B:%d blk, fd>=%d B:%d blk/%dt], "
                "h2 chunks=%d [%d blk, quant=%s], ag<=%d B/rank, shm=%.1f MiB, "
                "vram=%.1f MiB per GPU).",
                self.host_cap,
                self.hier_split_pct,
                100 - self.hier_split_pct,
                self.hier_flat_max,
                self.hier_h1_max,
                self.hier_h1_blocks,
                self.hier_h1_int8_min,
                self.hier_h1_int8_blocks,
                self.hier_h1_int8_fd_min,
                self.hier_h1_fd_blocks,
                self.hier_h1_fd_tiles,
                self.hier_h2_chunks,
                self.hier_h2_blocks,
                "int6" if self.hier_h2_int6 else ("int8" if self.hier_h2_int8 else "bf16"),
                self.hier_ag_max,
                shm_mib,
                vram_mib,
            )
            # <<< H2_INT6_PATCH:log_h2 END
            return

        if not self._setup():
            where = (
                "rank(s) " + ", ".join(str(r) for r in self._failed_ranks)
                if self._failed_ranks
                else "a rank (the agreement collective itself failed)"
            )
            logger.warning(
                "Host-shm all-reduce is disabled: setup failed on %s%s. Every "
                "rank of the group falls back to NCCL for every message.",
                where,
                f" -- here: {self._local_error}" if self._local_error else "",
            )
            self.close()
            return

        self.disabled = False
        retried = (
            f", registration retried {self._register_attempts - 1}x on this rank"
            if self._register_attempts > 1
            else ""
        )
        logger.info_once(
            "Host-shm all-reduce enabled for messages <= %d B "
            "(world=%d, threads=%d, blocks=%d, two-shot >= %d B, DMA publish "
            ">= %d B, segment %.1f MiB; setup agreed by all %d ranks, "
            "registration one rank at a time%s).",
            self.host_cap,
            self.world_size,
            self.threads,
            self.block_cap,
            self.two_shot_min_bytes,
            self.dma_min_bytes,
            self.seg_bytes / (1 << 20),
            self.world_size,
            retried,
        )

    # -- setup ------------------------------------------------------------
    #
    # Setup is a fixed sequence of steps, and every rank runs every step's
    # collective whatever happened locally. Each step does its local work with
    # errors caught, then all ranks agree on the outcome (an all-gather of a
    # per-rank ok flag over the CPU group). A failure anywhere is therefore
    # seen by every rank at the same step, all of them stop there, and all of
    # them fall back to NCCL together. The earlier version let a rank whose
    # setup raised disable itself alone: it went on to the next collective
    # while its peers still waited in the setup barrier, and the boot hung.

    def _agree(self, ok: bool) -> bool:
        """All-gather `ok` over the group; True only if every rank is ok.

        Records which ranks failed. A failure of the collective itself (a peer
        died, a bogus group) counts as not ok -- it can never raise out of
        setup and can never wait forever, because gloo collectives fail when a
        peer's connection closes.
        """
        try:
            mine = torch.tensor([1 if ok else 0], dtype=torch.int32)
            flags = [torch.zeros(1, dtype=torch.int32) for _ in range(self.world_size)]
            dist.all_gather(flags, mine, group=self.group)
        except Exception as exc:
            self._failed_ranks = []
            if self._local_error is None:
                self._local_error = f"agreement failed: {type(exc).__name__}: {exc}"
            return False
        bad = [r for r, f in enumerate(flags) if int(f.item()) == 0]
        if bad:
            self._failed_ranks = bad
            return False
        return True

    def _step(self, fn) -> bool:
        """Run `fn` on this rank (None: nothing to do here), then agree."""
        ok = True
        if fn is not None:
            try:
                fn()
            except Exception as exc:
                ok = False
                self._local_error = f"{type(exc).__name__}: {exc}"
        return self._agree(ok)

    def _setup(self) -> bool:
        first = self.rank == 0
        try:
            # Rank 0 compiles first; the others reuse the cache rather than
            # racing the same ninja build directory.
            if not self._step(self._load if first else None):
                return False
            if not self._step(None if first else self._load):
                return False
            # A collective on every rank; it cannot fail on one rank alone
            # without the group's connections failing on all of them.
            try:
                self.name = self._segment_name()
            except Exception as exc:
                self._local_error = f"{type(exc).__name__}: {exc}"
                self.name = None
            if not self._agree(self.name is not None):
                return False
            if not self._step(self._create_segment if first else None):
                return False
            if not self._step(self._map_segment):
                return False
            # Register one rank at a time, rank 0 first. See _register.
            for r in range(self.world_size):
                if not self._step(self._register if self.rank == r else None):
                    return False
            return self._step(self._alloc_seq)
        finally:
            # Every rank has mapped the segment or given up, so the name can
            # go: mappings stay valid and nothing is left in /dev/shm, on
            # success, on failure, or if we are killed later.
            self._unlink_segment()

    def _load(self) -> None:
        self.mod = _load_module()

    def _segment_name(self) -> str:
        """A name every rank of this group agrees on, unique per group.

        Derived on rank 0 and broadcast over the CPU group, rather than from
        environment variables: two TP groups in one job, or a restart that
        reuses the same ports, must not collide on one segment.
        """
        token = None
        if self.rank == 0:
            token = hashlib.sha1(os.urandom(32)).hexdigest()[:16]
        box = [token]
        dist.broadcast_object_list(box, src=dist.get_global_rank(self.group, 0),
                                   group=self.group)
        return f"vllm_hostshm_ar_{box[0]}"

    def _path(self) -> str:
        return f"/dev/shm/{self.name}"

    def _create_segment(self) -> None:
        fd = os.open(self._path(), os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        self._created = True
        try:
            os.ftruncate(fd, self.seg_bytes)
            # The flag words must start at zero, or the first generation
            # never matches.
            with mmap.mmap(fd, HEADER_BYTES) as hdr:
                hdr.write(b"\0" * HEADER_BYTES)
        finally:
            os.close(fd)

    def _map_segment(self) -> None:
        fd = os.open(self._path(), os.O_RDWR)
        try:
            self._mm = mmap.mmap(fd, self.seg_bytes)
        finally:
            os.close(fd)
        self._cbuf = ctypes.c_char.from_buffer(self._mm)
        self.host_ptr = ctypes.addressof(self._cbuf)
        assert self.host_ptr % PAGE == 0, "mmap base must be page aligned"

    def _register(self) -> None:
        """`cudaHostRegister` this rank's mapping of the shared segment.

        Called by one rank at a time, rank 0 first, never concurrently. The
        driver pins the pages with `pin_user_pages(FOLL_LONGTERM)`, and the
        kernel will not long-term pin a page that sits in a CMA pageblock (on
        Linux 6.16+ with Kexec HandOver on, its scratch areas are CMA
        pageblocks, tens of GiB of ordinary movable memory): it first migrates
        the page elsewhere. When several processes pin the same shared pages at
        once, each one's reference makes the others' migration fail, and the
        losers' `cudaHostRegister` returns `invalid argument` (the kernel log
        shows "Cannot map memory with base addr ... and size of ... pages").
        Registered alone, rank 0 migrates any such page once, and later ranks
        find every page already pinnable. A short retry covers any other
        transient refusal.
        """
        delays = REGISTER_RETRY_DELAYS_S
        for attempt, delay in enumerate((0.0,) + tuple(delays)):
            if delay:
                time.sleep(delay)
            self._register_attempts = attempt + 1
            try:
                self.dev_base = self.mod.host_register(self.host_ptr, self.seg_bytes)
            except Exception as exc:
                if attempt == len(delays):
                    raise
                logger.warning(
                    "Host-shm all-reduce: registering the segment failed on rank "
                    "%d (attempt %d, %s); retrying.",
                    self.rank,
                    attempt + 1,
                    exc,
                )
                continue
            self._registered = True
            return

    def _alloc_seq(self) -> None:
        self.seq = torch.zeros(MAX_BLOCKS, dtype=torch.int32, device=self.device)
        self._scratch: dict[tuple, torch.Tensor] = {}

    def _unlink_segment(self) -> None:
        if not self._created:
            return
        self._created = False
        try:
            os.unlink(self._path())
        except FileNotFoundError:
            pass

    # -- dispatch ---------------------------------------------------------
    def _blocks(self, nbytes: int) -> int:
        units = nbytes // 16
        return max(1, min(self.block_cap, (units + self.threads - 1) // self.threads))

    def should_host_ar(self, inp: torch.Tensor) -> bool:
        """Whether the host path serves this message.

        Depends only on dtype and byte count, both of which are identical on
        every rank of a TP group, so all ranks agree. See the class docstring
        for why that matters.
        """
        if self.disabled:
            return False
        if inp.dtype not in _SUPPORTED or not inp.is_cuda:
            return False
        nbytes = inp.numel() * inp.element_size()
        # A non-multiple of 16 would need a scalar tail path; NCCL can have it.
        return 0 < nbytes <= self.host_cap and nbytes % 16 == 0

    def _aligned(self, t: torch.Tensor) -> torch.Tensor:
        """The kernel needs a 16-byte-aligned source; stage if we were handed
        an odd offset into somebody's buffer."""
        if t.data_ptr() % 16 == 0:
            return t
        key = (t.dtype, t.numel())
        buf = self._scratch.get(key)
        if buf is None:
            buf = torch.empty(t.numel(), dtype=t.dtype, device=self.device)
            self._scratch[key] = buf
        buf.copy_(t.reshape(-1))
        return buf.view_as(t)

    # -- Track C: HierNv12 v9 row-aligned fused decode collectives ---------
    def hier_v9_family(self, rows: int) -> int:
        """1 for the BF16-exact one-launch family, 2 for the INT8 family."""
        return 1 if rows <= self.hier_v9_bf16_max_rows else 2

    def hier_v9_ready(self, rows: int) -> bool:
        """Whether the v9 fused collective serves `rows` rows of 5120 BF16:
        every rank must answer the same, and it does -- this is a function of
        `rows` and of the (agree-once) segment sizes only."""
        if self.disabled or not self._hier_mode:
            return False
        need = int(rows) * 10240
        return (
            0 < rows <= MAX_BLOCKS * 6
            and need <= self.hier_h1_slot_bytes
            and need <= self.hier_ipc_slot_bytes
        )

    def hier_v9_blocks(self, rows: int) -> int:
        """The CTA count of the v9 collective for `rows` rows (the kernel
        derives the same number, so it is only used for logging)."""
        rows = int(rows)
        if rows <= self.hier_v9_bf16_max_rows:
            # One CTA per row in the flat BF16 family (grid == rows).
            return rows
        m_ch0 = (rows + 1) // 2
        half = max(m_ch0, rows - m_ch0)
        return min(half, MAX_BLOCKS)

    def _v9_mixes(self, rows, post_mix, comb_mix, pre_mix):
        post = post_mix.reshape(rows, 4).contiguous()
        comb = _v9_comb16(comb_mix, rows)
        pre = None if pre_mix is None else pre_mix.reshape(rows, 4).contiguous()
        assert post.dtype == torch.float32 and comb.dtype == torch.float32
        if pre is not None:
            assert pre.dtype == torch.float32
            assert pre.is_contiguous()
        return post, comb, pre

    def _v9_outputs(self, rows, residual, write_aux):
        """The three epilogue outputs; the reduced row itself is never
        materialised, so this is one [rows, H] buffer less than the unfused
        path allocates."""
        device = residual.device
        hidden = residual.shape[-1]
        # `torch.empty_like` would inherit a non-contiguous `residual`'s
        # strides, but the kernel writes rows densely; allocate densely.
        streams = torch.empty(
            residual.shape, dtype=torch.bfloat16, device=device
        )
        layer_input = torch.empty(
            (rows, hidden), dtype=torch.bfloat16, device=device
        )
        aux = torch.empty(
            (rows if write_aux else 0, hidden),
            dtype=torch.bfloat16,
            device=device,
        )
        return streams, layer_input, aux

    def _v9_launch(
        self,
        rows,
        residual,
        post,
        comb,
        pre,
        norm_weight,
        streams,
        layer_input,
        aux,
        norm_eps,
        write_aux,
        x=None,
        routes=None,
        route_weights=None,
        shared=None,
    ):
        pre_ptr = 0 if pre is None else int(pre.data_ptr())
        aux_ptr = int(aux.data_ptr()) if write_aux else 0
        finalize = routes is not None
        family = self.hier_v9_family(rows)
        if family == 1:
            launch = (
                self.mod.launch_hier_v9_flat_finalize
                if finalize
                else self.mod.launch_hier_v9_flat_post_collapse
            )
        else:
            _ar_dt = getattr(self, "_hier_v9_ar_dtype", None)
            if _ar_dt is None:
                _ar_dt = os.environ.get("VLLM_HIER_V9_AR_DTYPE", "int8").strip().lower()
                self._hier_v9_ar_dtype = _ar_dt
            if _ar_dt == "fp4" or (_ar_dt == "fp4_moe" and finalize):
                launch = (
                    self.mod.launch_hier_v9_fp4_finalize
                    if finalize
                    else self.mod.launch_hier_v9_fp4_post_collapse
                )
            elif _ar_dt in ("int6", "fp4_moe"):
                launch = (
                    self.mod.launch_hier_v9_int6_finalize
                    if finalize
                    else self.mod.launch_hier_v9_int6_post_collapse
                )
            else:
                launch = (
                    self.mod.launch_hier_v9_int8_finalize
                    if finalize
                    else self.mod.launch_hier_v9_int8_post_collapse
                )
        # >>> HIER_V9_EXT:v9_flat_int6_gate BEGIN
        _ar_dt_flat = getattr(self, "_hier_v9_ar_dtype", None)
        if _ar_dt_flat is None:
            _ar_dt_flat = os.environ.get("VLLM_HIER_V9_AR_DTYPE", "int8").strip().lower()
            self._hier_v9_ar_dtype = _ar_dt_flat
        if (
            family == 1
            and 2 <= int(rows) <= int(self.hier_v9_bf16_max_rows)
            and _ar_dt_flat == "int6"
            and os.environ.get("VLLM_HIER_V9_FLAT_INT6", "1").strip() != "0"
        ):
            launch = (
                self.mod.launch_hier_v9_flat_int6_finalize
                if finalize
                else self.mod.launch_hier_v9_flat_int6_post_collapse
            )
        # <<< HIER_V9_EXT:v9_flat_int6_gate END
        # >>> HIER_V9_COAL:v9_coal_gate BEGIN
        _coal_ar_dt = getattr(self, "_hier_v9_ar_dtype", None)
        if _coal_ar_dt is None:
            _coal_ar_dt = os.environ.get(
                "VLLM_HIER_V9_AR_DTYPE", "int8"
            ).strip().lower()
            self._hier_v9_ar_dtype = _coal_ar_dt
        if (
            family != 1
            and not locals().get("_fd_active", False)
            and (_coal_ar_dt == "int6" or (_coal_ar_dt == "fp4_moe" and not finalize))
        ):
            _coal_t2 = bool(getattr(self, "hier_v9_int6_coalesced_t2", False))
            _coal_on = bool(getattr(self, "hier_v9_int6_coalesced", True))
            _coal_t2_min = int(getattr(self, "hier_v9_int6_t2_min_rows", 128))
            if _coal_t2 and int(rows) >= _coal_t2_min:
                launch = (
                    self.mod.launch_v9_h1_int6_t2_finalize_post_collapse
                    if finalize
                    else self.mod.launch_v9_h1_int6_t2_post_collapse
                )
            elif _coal_on:
                launch = (
                    self.mod.launch_v9_h1_int6_coal_finalize_post_collapse
                    if finalize
                    else self.mod.launch_v9_h1_int6_coal_post_collapse
                )
        # <<< HIER_V9_COAL:v9_coal_gate END
        # >>> HIER_V9_COAL_V2:v9_coal_gate BEGIN
        _coal_v2_active = False
        _coal_v2_env = getattr(self, "hier_v9_int6_coal_v2", None)
        if _coal_v2_env is None:
            _raw_v2 = os.environ.get("VLLM_HIER_V9_INT6_COAL_V2")
            _coal_v2_env = True if _raw_v2 is None else (
                _raw_v2.strip().lower() in ("1", "true", "yes", "on")
            )
        _coal_v2_on = bool(_coal_v2_env)
        _coal_v2_min_rows = getattr(self, "hier_v9_coal_v2_min_rows", None)
        if _coal_v2_min_rows is None:
            try:
                _coal_v2_min_rows = int(
                    os.environ.get("VLLM_HIER_V9_COAL_V2_MIN_ROWS", "1")
                )
            except (TypeError, ValueError):
                _coal_v2_min_rows = 1
        _coal_v2_min_rows = max(1, int(_coal_v2_min_rows))
        _coal_prev_on = bool(getattr(self, "hier_v9_int6_coalesced", True))
        _coal_prev_t2 = bool(getattr(self, "hier_v9_int6_coalesced_t2", False))
        _coal_prev_t2_min = int(getattr(self, "hier_v9_int6_t2_min_rows", 128))
        if (
            family != 1
            and not locals().get("_fd_active", False)
            and (_coal_ar_dt == "int6" or (_coal_ar_dt == "fp4_moe" and not finalize))
            and _coal_v2_on
            and int(rows) >= _coal_v2_min_rows
            and _coal_prev_on
            and not (_coal_prev_t2 and int(rows) >= _coal_prev_t2_min)
        ):
            _coal_v2_active = True
            launch = (
                self.mod.launch_hier_v9_h1_int6_coal_v2_finalize
                if finalize
                else self.mod.launch_hier_v9_h1_int6_coal_v2_post_collapse
            )
            if getattr(self, "hier_v9_coal_qpi_push", None) is None:
                _raw_push = os.environ.get("VLLM_HIER_V9_COAL_QPI_PUSH", "0")
                self.hier_v9_coal_qpi_push = (
                    _raw_push.strip().lower() in ("1", "true", "yes", "on")
                )
            if getattr(self, "hier_v9_coal_max_blocks", None) is None:
                try:
                    _mb_env = int(
                        os.environ.get("VLLM_HIER_V9_COAL_MAX_BLOCKS", "32")
                    )
                except (TypeError, ValueError):
                    _mb_env = 32
                if _mb_env not in (32, 64):
                    _mb_env = 64 if _mb_env > 32 else 32
                self.hier_v9_coal_max_blocks = _mb_env
        # <<< HIER_V9_COAL_V2:v9_coal_gate END
        tail = (
            residual,
            post,
            comb,
            pre_ptr,
            norm_weight,
            streams,
            layer_input,
            aux_ptr,
            self._hier_local_ipc,
            self._hier_peer_ipc,
            self._hier_my_host_dev,
            self._hier_peer_host_dev,
            self._hier_seq_h12,
            self.rank,
            self.hier_ipc_h1_base,
            self.hier_ipc_slot_bytes,
            self.hier_h1_base_off,
            self.hier_h1_slot_bytes,
            float(norm_eps),
            self.spin_cycles,
        )
        _coal_v2_extra = ()
        if locals().get("_coal_v2_active", False):
            _coal_v2_extra = (
                int(bool(getattr(self, "hier_v9_coal_qpi_push", False))),
                int(getattr(self, "hier_v9_coal_max_blocks", 32)),
            )
        if finalize:
            launch(routes, route_weights, shared, *tail, *_coal_v2_extra)
        else:
            launch(x, *tail, *_coal_v2_extra)
        self.calls += 1
        if self.calls % self.check_every == 0:
            self._check_error_flags()

    def host_ar_post_collapse(
        self,
        x,
        residual,
        post_mix,
        comb_mix,
        pre_mix,
        norm_weight,
        norm_eps,
        write_aux=False,
    ):
        """TP all-reduce of `x` fused with PostCollapse + RMSNorm of the
        result, over `M = x.shape[0] <= 192` rows."""
        if not x.is_contiguous():
            x = x.contiguous()
        rows = int(x.shape[0])
        # The kernel is compiled for H = 5120 BF16, a dense [rows, HC, H]
        # residual and a 5120-element BF16 norm weight; assert all of it so a
        # wrong call cannot write past the slots.
        assert x.is_cuda and x.dim() == 2 and x.dtype is torch.bfloat16, (
            f"HierNv12 v9 takes a CUDA BF16 2-D x, got {x.dtype}/{x.dim()}D"
        )
        assert x.shape[1] == 5120, (
            f"HierNv12 v9 is H=5120 only, got x.shape={tuple(x.shape)}"
        )
        assert (x.data_ptr() % 16) == 0, "HierNv12 v9 needs a 16-byte aligned x"
        assert self.hier_v9_ready(rows), (
            f"HierNv12 v9 cannot take {rows} rows "
            f"(h1 slot {self.hier_h1_slot_bytes} B, ipc slot "
            f"{self.hier_ipc_slot_bytes} B)"
        )
        assert residual.is_cuda and residual.dtype is torch.bfloat16, (
            f"HierNv12 v9 takes a CUDA BF16 residual, got {residual.dtype}"
        )
        assert residual.is_contiguous() and (residual.data_ptr() % 16) == 0, (
            "HierNv12 v9 needs a contiguous, 16-byte aligned residual"
        )
        assert residual.shape == (rows, 4, 5120), residual.shape
        assert norm_weight.is_cuda and norm_weight.dtype is torch.bfloat16, (
            f"HierNv12 v9 takes a CUDA BF16 norm weight, got {norm_weight.dtype}"
        )
        assert norm_weight.is_contiguous() and norm_weight.numel() == 5120, (
            f"HierNv12 v9 norm weight must hold 5120 BF16 values, got "
            f"{norm_weight.numel()}"
        )
        assert (norm_weight.data_ptr() % 16) == 0, (
            "HierNv12 v9 needs a 16-byte aligned norm weight"
        )
        post, comb, pre = self._v9_mixes(rows, post_mix, comb_mix, pre_mix)
        streams, layer_input, aux = self._v9_outputs(rows, residual, write_aux)
        self._v9_launch(
            rows,
            residual,
            post,
            comb,
            pre,
            norm_weight,
            streams,
            layer_input,
            aux,
            norm_eps,
            write_aux,
            x=x,
        )
        return streams, layer_input, aux

    def host_ar_finalize_post_collapse(
        self,
        routes,
        route_weights,
        shared,
        residual,
        post_mix,
        comb_mix,
        pre_mix,
        norm_weight,
        norm_eps,
        write_aux=False,
    ):
        """`host_ar_post_collapse` of a MoE output whose top-k sum is still
        open: `v = shared + sum_k w_k * routes[k]` is formed in registers."""
        if not routes.is_contiguous():
            routes = routes.contiguous()
        if not shared.is_contiguous():
            shared = shared.contiguous()
        if not route_weights.is_contiguous():
            route_weights = route_weights.contiguous()
        rows = int(shared.shape[0])
        assert shared.is_cuda and shared.dim() == 2, (
            f"HierNv12 v9 takes a CUDA 2-D shared, got {shared.dim()}D"
        )
        assert shared.dtype is torch.bfloat16, (
            f"HierNv12 v9 takes a BF16 shared, got {shared.dtype}"
        )
        assert shared.shape[1] == 5120, (
            f"HierNv12 v9 is H=5120 only, got shared.shape={tuple(shared.shape)}"
        )
        assert (shared.data_ptr() % 16) == 0, (
            "HierNv12 v9 needs a 16-byte aligned shared"
        )
        assert routes.is_cuda and routes.dim() == 2, "routes must be a CUDA 2-D tensor"
        assert routes.dtype is torch.bfloat16, (
            f"HierNv12 v9 takes BF16 routes, got {routes.dtype}"
        )
        assert routes.shape[1] == 5120, (
            f"HierNv12 v9 is H=5120 only, got routes.shape={tuple(routes.shape)}"
        )
        assert (routes.data_ptr() % 16) == 0, (
            "HierNv12 v9 needs 16-byte aligned routes"
        )
        assert route_weights.is_cuda and route_weights.dtype is torch.float32, (
            "HierNv12 v9 takes FP32 CUDA route weights"
        )
        assert self.hier_v9_ready(rows), (
            f"HierNv12 v9 cannot take {rows} rows "
            f"(h1 slot {self.hier_h1_slot_bytes} B, ipc slot "
            f"{self.hier_ipc_slot_bytes} B)"
        )
        assert residual.is_cuda and residual.dtype is torch.bfloat16, (
            f"HierNv12 v9 takes a CUDA BF16 residual, got {residual.dtype}"
        )
        assert residual.is_contiguous() and (residual.data_ptr() % 16) == 0, (
            "HierNv12 v9 needs a contiguous, 16-byte aligned residual"
        )
        assert residual.shape == (rows, 4, 5120), residual.shape
        assert norm_weight.is_cuda and norm_weight.dtype is torch.bfloat16, (
            f"HierNv12 v9 takes a CUDA BF16 norm weight, got {norm_weight.dtype}"
        )
        assert norm_weight.is_contiguous() and norm_weight.numel() == 5120, (
            f"HierNv12 v9 norm weight must hold 5120 BF16 values, got "
            f"{norm_weight.numel()}"
        )
        assert (norm_weight.data_ptr() % 16) == 0, (
            "HierNv12 v9 needs a 16-byte aligned norm weight"
        )
        assert route_weights.shape == (rows, 6), route_weights.shape
        assert routes.numel() >= rows * 6 * 5120
        post, comb, pre = self._v9_mixes(rows, post_mix, comb_mix, pre_mix)
        streams, layer_input, aux = self._v9_outputs(rows, residual, write_aux)
        self._v9_launch(
            rows,
            residual,
            post,
            comb,
            pre,
            norm_weight,
            streams,
            layer_input,
            aux,
            norm_eps,
            write_aux,
            routes=routes,
            route_weights=route_weights,
            shared=shared,
        )
        return streams, layer_input, aux

    def as_ampere_all_reduce(
        self, hidden: int = 5120, capacity: int = 192, top_k: int = 6
    ) -> "HierNv12AmpereAdapter":
        """The fused decode collective as an `AmpereAllReduce` stand-in
        (VLLM_HIER_V9_MHC_FUSE=1, TP 4 on two NVLink islands)."""
        assert self._hier_mode and not self.disabled, (
            "HierNv12 v9 needs the hierarchical host-shm backend"
        )
        adapter = HierNv12AmpereAdapter(
            self, hidden=hidden, capacity=capacity, top_k=top_k
        )
        _ar_dt = os.environ.get("VLLM_HIER_V9_AR_DTYPE", "int8").strip().lower()
        logger.info_once(
            "Host-shm all-reduce: HierNv12 v9 fused decode collectives armed "
            "(%d rows <= %d B, bf16<=%d rows, H=%d, ar_dtype=%s, 0 B extra VRAM).",
            adapter.capacity,
            adapter.capacity * 10240,
            adapter.bf16_max_rows,
            adapter.hidden,
            _ar_dt,
        )
        return adapter


    # >>> HIER_V9_EXT:as_ampere_all_gather BEGIN
    def as_ampere_all_gather(
        self, row_bytes: int, capacity: int, side_by_side: bool = False
    ) -> "HierNv12AmpereAllGather":
        """Zero-allocation in-place decode all-gather for payloads <= 128 KiB."""
        assert self._hier_mode and not self.disabled, (
            "HierNv12AmpereAllGather requires the hierarchical host-shm backend"
        )
        return HierNv12AmpereAllGather(
            self, row_bytes=row_bytes, capacity=capacity, side_by_side=side_by_side
        )
    # <<< HIER_V9_EXT:as_ampere_all_gather END
    def host_all_reduce(
        self,
        inp: torch.Tensor,
        out: torch.Tensor | None = None,
        use_int8: bool | None = None,
    ) -> torch.Tensor:
        """Sum `inp` across the group. Input untouched; result is a new tensor
        (or written directly into `out` when provided, aligned, and contiguous).

        Only call this when `should_host_ar(inp)` is true. Safe to capture in a
        CUDA graph; issues on the current stream and performs no host sync.
        """
        if not inp.is_contiguous():
            inp = inp.contiguous()
        src = self._aligned(inp)
        if out is None:
            out = torch.empty_like(inp)
        else:
            assert (
                out.is_contiguous()
                and out.shape == inp.shape
                and out.dtype == inp.dtype
                and (out.data_ptr() % 16 == 0)
            )
        nbytes = inp.numel() * inp.element_size()
        if not self._hier_mode:
            blocks = self._blocks(nbytes)
            # Dispatch on nbytes only, so every rank picks the same kernel.
            if nbytes >= self.dma_min_bytes and blocks == 1:
                algo = 2
            elif nbytes >= self.two_shot_min_bytes:
                algo = 1
            else:
                algo = 0
            self.mod.all_reduce(
                src,
                out,
                self.dev_base,
                self.host_ptr,
                self.seq,
                self.rank,
                self.world_size,
                self.slot_bytes,
                blocks,
                self.threads,
                self.spin_cycles,
                algo,
            )
        elif nbytes <= self.hier_flat_max or nbytes < 32:
            if (
                src.dtype == torch.bfloat16
                and nbytes >= 10240
                and (nbytes % 10240) == 0
                and (nbytes // 10240) <= 16
            ):
                self.mod.launch_flat_v8(
                    src,
                    out,
                    self._hier_local_ipc,
                    self._hier_peer_ipc,
                    self._hier_host_devs[0],
                    self._hier_host_devs[1],
                    self._hier_seq_flat_v8,
                    self.rank,
                    self.hier_ipc_flat_v8_base,
                    self.hier_host_flat_v8_base,
                    self.hier_flat_slot_bytes,
                    self.spin_cycles,
                )
            elif nbytes <= 16384 and src.dtype == torch.bfloat16:
                self.mod.launch_flat_v7(
                    src,
                    out,
                    self._hier_local_ipc,
                    self._hier_peer_ipc,
                    self._hier_host_devs[0],
                    self._hier_host_devs[1],
                    self._hier_seq_flat_v7,
                    self.rank,
                    self.hier_ipc_flat_v7_base,
                    self.hier_host_flat_v7_base,
                    self.hier_flat_v7_slot_bytes,
                    self.spin_cycles,
                )
            else:
                self.mod.launch_flat(
                    src,
                    out,
                    self._hier_local_ipc,
                    self._hier_peer_ipc,
                    self._hier_host_devs[0],
                    self._hier_host_devs[1],
                    self._hier_seq_flat,
                    self.rank,
                    self.hier_flat_slot_bytes,
                    self.spin_cycles,
                )
        elif nbytes <= self.hier_h1_max:
            nunits = nbytes // 16
            allow_i8 = (use_int8 is None or bool(use_int8))
            can_i8 = (
                allow_i8
                and src.dtype == torch.bfloat16
                and self.hier_h1_int8_min > 0
                and nbytes >= self.hier_h1_int8_min
                and (nunits % 32 == 0)
                and nunits >= 64
            )
            if can_i8 and self.hier_h1_int8_fd_min > 0 and nbytes >= self.hier_h1_int8_fd_min:
                self.mod.launch_h1_int8_fd_v7(
                    src,
                    out,
                    self._hier_my_slice,
                    self._hier_local_ipc,
                    self._hier_peer_ipc,
                    self._hier_my_host_dev,
                    self._hier_peer_host_dev,
                    self._hier_seq_h12,
                    self.rank,
                    self.hier_split_pct,
                    self.hier_ipc_h1_base,
                    self.hier_ipc_slot_bytes,
                    self.hier_h1_base_off,
                    self.hier_h1_slot_bytes,
                    self.hier_h1_fd_blocks,
                    self.hier_h1_fd_tiles,
                    self.spin_cycles,
                )
            elif can_i8:
                self.mod.launch_h1_int8_v7(
                    src,
                    out,
                    self._hier_my_slice,
                    self._hier_local_ipc,
                    self._hier_peer_ipc,
                    self._hier_my_host_dev,
                    self._hier_peer_host_dev,
                    self._hier_seq_h12,
                    self.rank,
                    self.hier_split_pct,
                    self.hier_ipc_h1_base,
                    self.hier_ipc_slot_bytes,
                    self.hier_h1_base_off,
                    self.hier_h1_slot_bytes,
                    self.hier_h1_int8_blocks,
                    self.spin_cycles,
                )
            elif src.dtype == torch.bfloat16 and nbytes >= 786432:
                self.mod.launch_h1_bf16_fd_v7(
                    src,
                    out,
                    self._hier_my_slice,
                    self._hier_local_ipc,
                    self._hier_peer_ipc,
                    self._hier_my_host_dev,
                    self._hier_peer_host_dev,
                    self._hier_seq_h12,
                    self.rank,
                    self.hier_split_pct,
                    self.hier_ipc_h1_base,
                    self.hier_ipc_slot_bytes,
                    self.hier_h1_base_off,
                    self.hier_h1_slot_bytes,
                    self.hier_h1_bf16_fd_blocks,
                    self.hier_h1_fd_tiles,
                    self.spin_cycles,
                )
            else:
                self.mod.launch_h1_striped_zc(
                    src,
                    out,
                    self._hier_local_ipc,
                    self._hier_peer_ipc,
                    self._hier_my_host_dev,
                    self._hier_peer_host_dev,
                    self._hier_seq_h12,
                    self.rank,
                    self.hier_split_pct,
                    self.hier_ipc_h1_base,
                    self.hier_ipc_slot_bytes,
                    self.hier_h1_base_off,
                    self.hier_h1_slot_bytes,
                    self.hier_h1_blocks,
                    self.spin_cycles,
                )
        else:
            chunks = 4 if nbytes < 2 * 1024 * 1024 else self.hier_h2_chunks
            self._hier_h2_host_gen += 1
            # >>> H2_INT6_PATCH:call_h2 BEGIN
            if use_int8 is None:
                h2_int8 = 2 if self.hier_h2_int6 == 1 else (1 if self.hier_h2_int8 else 0)
            elif use_int8 is False or use_int8 == 0:
                h2_int8 = 0
            elif isinstance(use_int8, bool):
                h2_int8 = 2 if self.hier_h2_int6 == 1 else 1
            elif int(use_int8) in (1, 2):
                h2_int8 = int(use_int8)
            else:
                h2_int8 = 0
            # <<< H2_INT6_PATCH:call_h2 END
            # >>> V090_H2_ENGRAM_BCAST:call_h2_fast v1 BEGIN
            _h2_no_bf16_buf = (
                os.environ.get("VLLM_HIER_AR_H2_INT6_NO_BF16_BUF", "0").strip()
                == "1"
            )
            if h2_int8 == 2 and _h2_no_bf16_buf:
                self.mod.launch_h2_int6_fast_pipelined(
                    src,
                    out,
                    self._hier_my_slice,
                    self._hier_peer_slice,
                    self._hier_local_ipc,
                    self._hier_peer_ipc,
                    self._hier_my_host_ptr,
                    self._hier_peer_host_ptr,
                    self._hier_my_host_dev,
                    self._hier_peer_host_dev,
                    self._hier_seq_h12,
                    self.rank,
                    self._hier_h2_host_gen,
                    self.hier_split_pct,
                    chunks,
                    self.hier_ipc_h1_base,
                    self.hier_ipc_slot_bytes,
                    self.hier_dma_base_off,
                    self.hier_dma_slot_bytes,
                    self.hier_h2_blocks,
                    self.spin_cycles,
                    self._hier_h2d_stream,
                    self._hier_ev_rs,
                    self._hier_ev_h2d,
                    h2_int8,
                    1,
                )
            else:
                self.mod.launch_h2_pipelined(
                    src,
                    out,
                    self._hier_my_slice,
                    self._hier_peer_slice,
                    self._hier_local_ipc,
                    self._hier_peer_ipc,
                    self._hier_my_host_ptr,
                    self._hier_peer_host_ptr,
                    self._hier_my_host_dev,
                    self._hier_peer_host_dev,
                    self._hier_seq_h12,
                    self.rank,
                    self._hier_h2_host_gen,
                    self.hier_split_pct,
                    chunks,
                    self.hier_ipc_h1_base,
                    self.hier_ipc_slot_bytes,
                    self.hier_dma_base_off,
                    self.hier_dma_slot_bytes,
                    self.hier_h2_blocks,
                    self.spin_cycles,
                    self._hier_h2d_stream,
                    self._hier_ev_rs,
                    self._hier_ev_h2d,
                    h2_int8,
                )
            # <<< V090_H2_ENGRAM_BCAST:call_h2_fast v1 END
        self.calls += 1
        if self.calls % self.check_every == 0:
            self._check_error_flags()
        return out

    # >>> V090_H2_ENGRAM_BCAST:bcast_methods v1 BEGIN
    def should_host_bcast(self, inp: torch.Tensor, src_rank: int = 3) -> bool:
        """Whether a BF16 1-to-3 broadcast rides HierNv12 host DMA.

        Pure function of dtype/bytes/split/src_rank, so all four ranks agree
        on the branch and the in-kernel handshakes can never split.
        """
        if self.disabled or not self._hier_mode or not inp.is_cuda:
            return False
        if inp.dtype != torch.bfloat16:
            return False
        if not (0 <= src_rank < 4):
            return False
        nbytes = inp.numel() * inp.element_size()
        if nbytes <= self.hier_h1_max or nbytes < 1024:
            return False
        if nbytes > self.host_cap or (nbytes % 16) != 0:
            return False
        nunits = nbytes // 16
        split_u = (nunits * int(self.hier_split_pct)) // 100
        split_u &= ~31
        if split_u < 32 or (nunits - split_u) < 32:
            return False
        max_half_bytes = max(split_u, nunits - split_u) * 16
        if max_half_bytes > min(
            self.hier_ipc_slot_bytes, self.hier_dma_slot_bytes
        ):
            return False
        return True

    def host_broadcast(
        self,
        inp: torch.Tensor,
        src_rank: int,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Bit-exact 1-to-3 BF16 broadcast through HierNv12 host DMA.

        Source island: NVLink split then unidirectional D2H chunks; receiver
        island: unidirectional H2D chunks (zero bytes sent by receivers); then
        dual-island NVLink finalize.  Reuses seq_h2, ipc slots 0..3, DMA slot p
        and rs_ready/ag_ready: 0 B extra VRAM, CUDA-graph capturable.
        """
        if not inp.is_contiguous():
            inp = inp.contiguous()
        src = self._aligned(inp)
        if out is None:
            out = src
        else:
            assert (
                out.is_cuda
                and out.device == src.device
                and out.is_contiguous()
                and out.dtype is inp.dtype
                and out.numel() == inp.numel()
                and (out.data_ptr() % 16) == 0
            ), "HostShmAllreduce.host_broadcast needs a CUDA contiguous same-shape out"
        assert src.is_cuda and (src.data_ptr() % 16) == 0
        assert 0 <= src_rank < 4
        self._hier_h2_host_gen += 1
        self.mod.launch_hier_bcast_bf16(
            src,
            out,
            self._hier_local_ipc,
            self._hier_peer_ipc,
            self._hier_my_host_ptr,
            self._hier_peer_host_ptr,
            self._hier_my_host_dev,
            self._hier_peer_host_dev,
            self._hier_seq_h12,
            self.rank,
            int(src_rank),
            self._hier_h2_host_gen,
            self.hier_split_pct,
            self.hier_h2_chunks,
            self.hier_ipc_h1_base,
            self.hier_ipc_slot_bytes,
            self.hier_dma_base_off,
            self.hier_dma_slot_bytes,
            self.hier_h2_blocks,
            self.spin_cycles,
            self._hier_h2d_stream,
            self._hier_ev_rs,
            self._hier_ev_h2d,
        )
        self.calls += 1
        if self.calls % self.check_every == 0:
            self._check_error_flags()
        return out

    # <<< V090_H2_ENGRAM_BCAST:bcast_methods v1 END
    def should_host_rs(self, inp: torch.Tensor) -> bool:
        """Whether HierNv12-RS serves this `[4*S, H]` prefill activation.

        Depends only on dtype and byte count, both identical on every rank, so
        the NVLink pair handshake can never split (see `should_host_ar`).
        """
        if self.disabled or not self._hier_mode or not inp.is_cuda:
            return False
        if os.environ.get("VLLM_HIER_RS_DISABLE", "0") == "1":
            return False
        if inp.dtype is not torch.bfloat16:
            return False
        nbytes = inp.numel() * inp.element_size()
        return (
            nbytes > 0
            and nbytes % 64 == 0
            and (nbytes // 4) % 512 == 0
            and nbytes // 2 <= self.hier_ipc_slot_bytes
            and nbytes // 2 <= self.hier_my_slice_bytes
            and nbytes // 4 <= self.hier_dma_slot_bytes
            and nbytes // 4 <= self.hier_peer_slice_bytes
        )

    def host_reduce_scatter(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
        use_int8: bool | None = None,
    ) -> torch.Tensor:
        """Quarter-sharded reduce-scatter: `[4*S, H]` -> `[S, H]`.

        Island-local NVLink pair sum, one cross-island PCIe DMA, then a pure
        local HBM add (`out`) -- 0 B extra VRAM, 0 B extra SHM, slot reuse of
        `_hier_my_slice` / `_hier_peer_slice` / ipc slots 0..1 / DMA slot p.

        Only call this when `should_host_rs(inp)` is true. Issues on the
        current stream, performs no host sync, CUDA-graph capturable.
        """
        if not inp.is_contiguous():
            inp = inp.contiguous()
        src = self._aligned(inp)
        q_bytes = (inp.numel() * inp.element_size()) // 4
        assert (
            src.is_cuda
            and out.is_cuda
            and out.device == src.device
            and out.is_contiguous()
            and out.dtype is inp.dtype
            and out.numel() * out.element_size() == q_bytes
            and (out.data_ptr() % 16) == 0
        ), "HostShmAllreduce.host_reduce_scatter needs a CUDA contiguous quarter out"
        if use_int8 is None:
            use_i8 = 1 if self.hier_rs_int8 else 0
        else:
            use_i8 = 1 if use_int8 else 0
        self._hier_h2_host_gen += 1
        self.mod.launch_hier_rs_pipelined(
            src,
            out,
            self._hier_my_slice,
            self._hier_peer_slice,
            self._hier_local_ipc,
            self._hier_peer_ipc,
            self._hier_my_host_ptr,
            self._hier_peer_host_ptr,
            self._hier_my_host_dev,
            self._hier_peer_host_dev,
            self._hier_seq_h12,
            self.rank,
            self._hier_h2_host_gen,
            self.hier_rs_chunks,
            self.hier_ipc_h1_base,
            self.hier_ipc_slot_bytes,
            self.hier_dma_base_off,
            self.hier_dma_slot_bytes,
            self.hier_rs_blocks,
            self.spin_cycles,
            self._hier_h2d_stream,
            self._hier_ev_rs,
            self._hier_ev_h2d,
            use_i8,
        )
        self.calls += 1
        if self.calls % self.check_every == 0:
            self._check_error_flags()
        return out

    def should_host_ag_int8(self, shard: torch.Tensor) -> bool:
        """Whether HierNv12-AG-INT8 serves this rank-local `[S, H]` shard."""
        if self.disabled or not self._hier_mode or not shard.is_cuda:
            return False
        if os.environ.get("VLLM_HIER_AG_INT8_DISABLE", "0") == "1":
            return False
        if shard.dtype is not torch.bfloat16:
            return False
        nbytes = shard.numel() * shard.element_size()
        if nbytes <= 0 or nbytes % 512 != 0:
            return False
        q_bytes = (nbytes // 512) * 272
        return q_bytes <= min(
            self.hier_ipc_slot_bytes,
            self.hier_dma_slot_bytes,
            self.hier_my_slice_bytes,
            self.hier_peer_slice_bytes,
        )

    def host_all_gather_int8(self, shard: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """All-gather `[S, H]` -> `[4*S, H]` through block-32 INT8 superblocks.

        Every rank dequantizes bit-identical superblock bytes for each quarter
        (its own from `sq`, its NVLink partner's from the pair exchange, the
        other island's from the PCIe DMA), so the four ranks agree bit for bit.
        Only call this when `should_host_ag_int8(shard)` is true.
        """
        if not shard.is_contiguous():
            shard = shard.contiguous()
        src = self._aligned(shard)
        nbytes = src.numel() * src.element_size()
        assert (
            src.is_cuda
            and out.is_cuda
            and out.device == src.device
            and out.is_contiguous()
            and out.dtype is src.dtype
            and out.numel() * out.element_size() == self.world_size * nbytes
            and (out.data_ptr() % 16) == 0
        ), "HostShmAllreduce.host_all_gather_int8 needs a CUDA contiguous 4-shard out"
        self._hier_h2_host_gen += 1
        self.mod.launch_hier_ag_int8_pipelined(
            src,
            out,
            self._hier_my_slice,
            self._hier_peer_slice,
            self._hier_local_ipc,
            self._hier_peer_ipc,
            self._hier_my_host_ptr,
            self._hier_peer_host_ptr,
            self._hier_my_host_dev,
            self._hier_peer_host_dev,
            self._hier_seq_h12,
            self.rank,
            self._hier_h2_host_gen,
            self.hier_ag_int8_chunks,
            self.hier_ipc_h1_base,
            self.hier_ipc_slot_bytes,
            self.hier_dma_base_off,
            self.hier_dma_slot_bytes,
            self.hier_ag_int8_blocks,
            self.spin_cycles,
            self._hier_h2d_stream,
            self._hier_ev_rs,
            self._hier_ev_h2d,
        )
        self.calls += 1
        if self.calls % self.check_every == 0:
            self._check_error_flags()
        return out

    def as_prefill_dma(self) -> "HierNv12PrefillDmaAdapter":
        """A `PcieDmaRing`-shaped view of these collectives for prefill.

        Lets `_run_layers_prefill_row_shard` keep its copy-engine ring code
        path while the shards ride HierNv12-RS / AG-INT8 host staging, with no
        extra VRAM: the adapter allocates nothing at all.
        """
        return HierNv12PrefillDmaAdapter(self)

    # >>> V090_TINY_AG:py_route BEGIN
    def should_host_ag(self, inp: torch.Tensor) -> bool:
        """Whether HierNv12 AllGather serves this rank-local shard."""
        if self.disabled or not self._hier_mode or not inp.is_cuda:
            return False
        if os.environ.get("VLLM_HIER_AG_DISABLE", "0") == "1":
            return False
        nbytes = inp.numel() * inp.element_size()
        if (
            0 < nbytes <= self.hier_ag_flat_max
            and os.environ.get("VLLM_HIER_AG_TINY_BYTES", "1").strip() != "0"
        ):
            return True
        return 0 < nbytes <= self.hier_ag_max and (nbytes % 16 == 0)

    def host_all_gather(self, inp: torch.Tensor) -> torch.Tensor:
        """All-gather contiguous `inp` across world=4 into flat shape (4, *inp.shape).
        Bit-exact byte copy, CUDA-graph capturable, zero host sync."""
        if not inp.is_contiguous():
            inp = inp.contiguous()
        nbytes = inp.numel() * inp.element_size()
        if nbytes > self.hier_ag_flat_max or (nbytes % 16) == 0:
            src = self._aligned(inp)
        else:
            src = inp
        out = torch.empty((self.world_size,) + tuple(inp.shape),
                          dtype=inp.dtype, device=inp.device)
        if nbytes <= self.hier_ag_flat_max:
            self.mod.launch_ag_flat(
                src, out,
                self._hier_local_ipc, self._hier_peer_ipc,
                self._hier_host_devs[0], self._hier_host_devs[1],
                self._hier_seq_ag_flat, self.rank,
                self.hier_ipc_ag_flat_base, self.hier_host_ag_flat_base,
                self.hier_ag_flat_slot_bytes, self.spin_cycles,
            )
        # >>> HIER_V9_EXT:ag_h1_route BEGIN
        elif (
            self.hier_ag_h1
            and 0 < nbytes <= self.hier_ag_h1_max
            and (nbytes % 16) == 0
        ):
            self.mod.launch_ag_h1(
                src, out,
                self._hier_local_ipc, self._hier_peer_ipc,
                self._hier_my_host_dev, self._hier_peer_host_dev,
                self._hier_seq_ag_h1, self.rank,
                self.hier_ipc_ag_h1_base, self.hier_host_ag_h1_base,
                self.hier_ag_h1_blocks, self.spin_cycles,
                0, 0,
                int(src.shape[-1]) * int(src.element_size()) if src.dim() >= 1 else 0,
            )
        # <<< HIER_V9_EXT:ag_h1_route END
        else:
            self.mod.launch_ag_dma(
                src, out,
                self._hier_local_ipc, self._hier_peer_ipc,
                self._hier_my_host_ptr, self._hier_peer_host_ptr,
                self._hier_my_host_dev, self._hier_peer_host_dev,
                self._hier_seq_ag_dma, self.rank,
                self.hier_ipc_ag_dma_base, self.hier_host_ag_dma_base,
                self.hier_ag_dma_slot_bytes, self.hier_ag_blocks,
                self.spin_cycles, self._hier_h2d_stream,
                self._hier_ev_rs, self._hier_ev_h2d,
            )
        self.calls += 1
        if self.calls % self.check_every == 0:
            self._check_error_flags()
        return out
    # <<< V090_TINY_AG:py_route END

    # -- HierNv12 collective setup ----------------------------------------
    def _setup_hier(self) -> bool:
        first = self.rank == 0
        try:
            if not self._step(self._hier_load if first else None):
                return False
            if not self._step(None if first else self._hier_load):
                return False
            try:
                prefix = self._segment_name()
                self._hier_paths = [f"/dev/shm/{prefix}_i0", f"/dev/shm/{prefix}_i1"]
            except Exception as exc:
                self._local_error = f"{type(exc).__name__}: {exc}"
                self._hier_paths = []
            if not self._agree(bool(self._hier_paths)):
                return False
            if not self._step(self._hier_create_segment if self.rank in (1, 3) else None):
                return False
            if not self._step(self._hier_map_segments):
                return False
            # Pin one rank at a time (rank 0 first) to avoid CMA page migration races.
            for r in range(self.world_size):
                if not self._step(self._hier_register_segments if self.rank == r else None):
                    return False
            if not self._step(self._hier_setup_ipc_local):
                return False
            if not self._step(self._hier_exchange_ipc):
                return False
            return self._step(self._hier_alloc_state)
        finally:
            self._hier_unlink_segments()

    def _hier_load(self) -> None:
        self.mod = _load_hier_module()
        self._hier_err_off = int(self.mod.err_offset())

    def _hier_create_segment(self) -> None:
        path = self._hier_paths[self.hier_island]
        old_aff = os.sched_getaffinity(0)
        target_cpu = 0 if self.hier_island == 0 else 12
        try:
            if target_cpu in old_aff:
                os.sched_setaffinity(0, {target_cpu})
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            self._hier_created = True
            try:
                os.ftruncate(fd, self.hier_host_total)
                with mmap.mmap(fd, self.hier_host_total, mmap.MAP_SHARED,
                               mmap.PROT_READ | mmap.PROT_WRITE) as mm:
                    try:
                        mm.madvise(23, 0, self.hier_host_total)  # MADV_POPULATE_WRITE
                    except Exception:
                        mm[:HEADER_BYTES] = b"\0" * HEADER_BYTES
                        for off in range(HEADER_BYTES, self.hier_host_total, PAGE):
                            mm[off] = 0
            finally:
                os.close(fd)
        finally:
            try:
                os.sched_setaffinity(0, old_aff)
            except Exception:
                pass

    def _hier_map_segments(self) -> None:
        for idx in (0, 1):
            fd = os.open(self._hier_paths[idx], os.O_RDWR)
            try:
                mm = mmap.mmap(fd, self.hier_host_total, mmap.MAP_SHARED,
                               mmap.PROT_READ | mmap.PROT_WRITE)
            finally:
                os.close(fd)
            cbuf = (ctypes.c_char * self.hier_host_total).from_buffer(mm)
            hptr = ctypes.addressof(cbuf)
            assert hptr % PAGE == 0, "mmap base must be page aligned"
            self._hier_mms.append(mm)
            self._hier_cbufs.append(cbuf)
            self._hier_host_ptrs.append(hptr)

    def _hier_register_segments(self) -> None:
        delays = REGISTER_RETRY_DELAYS_S
        with torch.cuda.device(self.device):
            for idx in (0, 1):
                hptr = self._hier_host_ptrs[idx]
                dptr = None
                for attempt, delay in enumerate((0.0,) + tuple(delays)):
                    if delay:
                        time.sleep(delay)
                    try:
                        dptr = self.mod.host_register(hptr, self.hier_host_total)
                        break
                    except Exception as exc:
                        if attempt == len(delays):
                            raise
                        logger.warning(
                            "Host-shm HierNv12: host_register seg %d failed on rank "
                            "%d (attempt %d, %s); retrying.",
                            idx, self.rank, attempt + 1, exc,
                        )
                self._hier_host_devs.append(int(dptr))
                self._hier_registered_count += 1

    def _hier_setup_ipc_local(self) -> None:
        with torch.cuda.device(self.device):
            partner_dev = current_platform.logical_device_id_to_visible_device_id(self.hier_partner)
            self.mod.enable_peer_access(partner_dev)
            self._hier_ipc_buf = torch.zeros(self.hier_ipc_total, dtype=torch.uint8,
                                             device=self.device)
            self._hier_local_ipc = self._hier_ipc_buf.data_ptr()
            self._hier_my_handle = self.mod.get_ipc_handle(self._hier_ipc_buf)

    def _hier_exchange_ipc(self) -> None:
        all_handles = [None] * self.world_size
        dist.all_gather_object(all_handles, self._hier_my_handle, group=self.group)
        with torch.cuda.device(self.device):
            self._hier_peer_ipc = int(self.mod.open_ipc_handle(all_handles[self.hier_partner]))

    def _hier_alloc_state(self) -> None:
        with torch.cuda.device(self.device):
            self._hier_my_host_ptr = self._hier_host_ptrs[self.hier_island]
            self._hier_peer_host_ptr = self._hier_host_ptrs[1 - self.hier_island]
            self._hier_my_host_dev = self._hier_host_devs[self.hier_island]
            self._hier_peer_host_dev = self._hier_host_devs[1 - self.hier_island]
            self._hier_my_slice = torch.empty(self.hier_my_slice_bytes // 2,
                                              dtype=torch.bfloat16, device=self.device)
            self._hier_peer_slice = torch.empty(self.hier_peer_slice_bytes // 2,
                                                dtype=torch.bfloat16, device=self.device)
            self._hier_h2d_stream = int(self.mod.create_stream())
            self._hier_ev_rs = int(self.mod.create_event())
            self._hier_ev_h2d = int(self.mod.create_event())
            self._hier_seq_flat = torch.zeros(4, dtype=torch.int32, device=self.device)
            self._hier_seq_flat_v7 = torch.zeros(4, dtype=torch.int32, device=self.device)
            self._hier_seq_flat_v8 = torch.zeros(16, dtype=torch.int32, device=self.device)
            self._hier_seq_h12 = torch.zeros(HIER_V9_COAL_MAX_BLOCKS, dtype=torch.int32, device=self.device)
            self._hier_seq_ag_flat = torch.zeros(4, dtype=torch.int32, device=self.device)
            self._hier_seq_ag_dma = torch.zeros(HIER_V9_COAL_MAX_BLOCKS, dtype=torch.int32, device=self.device)
            # >>> HIER_V9_EXT:ag_h1_seq BEGIN
            self._hier_seq_ag_h1 = torch.zeros(
                HIER_V9_COAL_MAX_BLOCKS, dtype=torch.int32, device=self.device
            )
            # <<< HIER_V9_EXT:ag_h1_seq END
            self._scratch: dict[tuple, torch.Tensor] = {}

    def _hier_unlink_segments(self) -> None:
        if not self._hier_created:
            return
        self._hier_created = False
        try:
            os.unlink(self._hier_paths[self.hier_island])
        except FileNotFoundError:
            pass

    # -- diagnostics / teardown -------------------------------------------
    def error_flags(self) -> list[int]:
        """The per-rank error words from the shared header.

        Read straight from host memory with no synchronisation, so the value may
        lag the GPU by a few calls; a set flag is sticky, so it is still seen.
        """
        if self._hier_mode:
            if len(self._hier_mms) < 2:
                return []
            off = self._hier_err_off
            out = [0] * self.world_size
            for mm in self._hier_mms:
                for r in range(self.world_size):
                    v = int.from_bytes(mm[off + r * FLAG_STRIDE : off + r * FLAG_STRIDE + 4], "little")
                    if v:
                        out[r] = v
            return out
        if self._mm is None:
            return []
        off = N_BARRIERS * 2 * MAX_BLOCKS * MAX_RANKS * FLAG_STRIDE
        return [
            int.from_bytes(self._mm[off + r * FLAG_STRIDE : off + r * FLAG_STRIDE + 4],
                           "little")
            for r in range(self.world_size)
        ]

    def _check_error_flags(self) -> None:
        flags = self.error_flags()
        if any(flags):
            self.disabled = True
            raise RuntimeError(
                "host-shm all-reduce: an in-kernel spin hit its "
                f"{self.spin_cycles} cycle bound (per-rank error flags {flags}). "
                "A peer rank stopped issuing collectives, or the ranks fell out "
                "of step. Results from the affected calls are invalid. Restart "
                "with VLLM_HOST_ALLREDUCE=0 to use NCCL only."
            )

    def close(self) -> None:
        self.disabled = True
        if self._hier_mode:
            try:
                if self.mod is not None:
                    torch.cuda.synchronize()
            except Exception:
                pass
            if self.mod is not None:
                for attr, fn in (
                    ("_hier_h2d_stream", "destroy_stream"),
                    ("_hier_ev_rs", "destroy_event"),
                    ("_hier_ev_h2d", "destroy_event"),
                    ("_hier_peer_ipc", "close_ipc_handle"),
                ):
                    val = getattr(self, attr, 0)
                    if val:
                        try:
                            getattr(self.mod, fn)(val)
                        except Exception:
                            pass
                        setattr(self, attr, 0)
                for idx in range(self._hier_registered_count):
                    try:
                        self.mod.host_unregister(self._hier_host_ptrs[idx])
                    except Exception:
                        pass
                self._hier_registered_count = 0
            self._hier_cbufs.clear()
            for mm in self._hier_mms:
                try:
                    mm.close()
                except BufferError:
                    pass
            self._hier_mms.clear()
            return
        if self._registered:
            try:
                torch.cuda.synchronize()
                self.mod.host_unregister(self.host_ptr)
            except Exception as exc:
                logger.debug("host-shm all-reduce: unregister failed (%s)", exc)
            self._registered = False
        self._cbuf = None
        if self._mm is not None:
            try:
                self._mm.close()
            except BufferError:
                pass  # a view is still alive; the process is going away anyway
            self._mm = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
