// SPDX-License-Identifier: Apache-2.0
//
// opt20pct/hostkv_sm80_kernels.cu
//
// Zero-spill SM80 acceleration kernels for Host-RAM Sparse KV Offload on
// 4x CMP 170HX Dual-NV12 islands (GPU 0<->1 on NUMA 0, GPU 2<->3 on NUMA 1).
//
// NVFP4 record layout: 18 x uint4 = 288 bytes per sparse KV row.
//
// Exported C ABI:
//   * sm80_ipc_get_handle / sm80_ipc_open_handle / sm80_ipc_close_handle
//   * sm80_hisparse_gather_nv12_split  (full CUDA-Graph safe decode gather)
//   * sm80_prefill_gather_nv12_split   (intra-island 1/2-split prefill gather)
//   * sm80_prefill_gather_nv12_split_dev (device-driven zero-sync prefill gather)
//   * sm80_prefill_dedup_remap         (O(N) zero-sort prefill dedup + remap)
//   * sm80_prefill_dedup_nv12_split    (dual-NV12 prefill dedup exchange)
//
// The two gather kernels use a 64-byte (16 x uint32) per-rank sync buffer:
//   [0] entry_flag    (peer st.release.sys -> local ld.acquire.sys)
//   [1] exit_flag     (peer st.release.sys -> local ld.acquire.sys)
//   [2] entry_ready   (CTA 0 st.release.gpu -> CTA 1..G-1 ld.acquire.gpu)
//   [3] done_cnt      (CTA arrival counter, re-armed by last CTA)
//   [4] seq           (GPU-side monotonic generation, graph-replay safe)
//   [5] err_flag      (sticky spin-timeout / abort flag)
//   [6] abort_cnt     (internal: re-arms done_cnt after an entry abort)
//   [7..15] reserved
//
// No host-side device/stream synchronization calls appear in this file.

#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

namespace opt_hostkv {

constexpr int64_t kRecordBytes = 288;
constexpr int kUint4PerRow = 18;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;  // 8
constexpr int kMaxGrid = 96;

constexpr int kSyncWords = 16;
constexpr int kSyncEntryFlag = 0;
constexpr int kSyncExitFlag = 1;
constexpr int kSyncEntryReady = 2;
constexpr int kSyncDoneCnt = 3;
constexpr int kSyncSeq = 4;
constexpr int kSyncErrFlag = 5;
constexpr int kSyncAbortCnt = 6;
constexpr int kSyncDedupCnt = 7;
constexpr int kSyncDedupOv = 8;

static_assert(sizeof(cudaIpcMemHandle_t) == 64, "cudaIpcMemHandle_t must be 64 bytes");
static_assert(kRecordBytes == int64_t(kUint4PerRow) * 16, "288 B record = 18 x 16 B");

// ---------------------------------------------------------------------------
// SM80 PTX memory primitives
// ---------------------------------------------------------------------------

__device__ __forceinline__ void st_rel_sys(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;\n"
               :
               : "l"(p), "r"(v)
               : "memory");
}

__device__ __forceinline__ uint32_t ld_acq_sys(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n"
               : "=r"(v)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void st_rel_gpu(uint32_t* p, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;\n"
               :
               : "l"(p), "r"(v)
               : "memory");
}

__device__ __forceinline__ uint32_t ld_acq_gpu(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n"
               : "=r"(v)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void st_cg_16(uint4* dst, uint4 v) {
  asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};\n"
               :
               : "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 ld_cg_16(const uint4* src) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(src)
               : "memory");
  return v;
}

#ifndef HOSTKV_HOST_LD_CG
#define HOSTKV_HOST_LD_CG 1
#endif

__device__ __forceinline__ uint4 ld_host_16(const uint4* src) {
#if HOSTKV_HOST_LD_CG
  return ld_cg_16(src);
#else
  return *src;
#endif
}

// Returns true on timeout. spin_cycles == 0 selects the 5 s default at 1.5 GHz.
__device__ __forceinline__ bool spin_eq_sys(const uint32_t* p, uint32_t target,
                                            uint64_t spin_cycles) {
  if (spin_cycles == 0) spin_cycles = 5ULL * 1500000000ULL;
  const uint64_t start = clock64();
  while (ld_acq_sys(p) != target) {
    if (clock64() - start > spin_cycles) return true;
  }
  return false;
}

__device__ __forceinline__ bool spin_eq_gpu(const uint32_t* p, uint32_t target,
                                            uint64_t spin_cycles) {
  if (spin_cycles == 0) spin_cycles = 5ULL * 1500000000ULL;
  const uint64_t start = clock64();
  while (ld_acq_gpu(p) != target) {
    if (clock64() - start > spin_cycles) return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// Per-launch NVLink entry / exit barrier
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool entry_barrier(uint32_t* local_sync, uint32_t* peer_sync,
                                              uint32_t* s_err, uint32_t gen,
                                              uint64_t spin_cycles) {
  const uint32_t tid = threadIdx.x;
  if (tid == 0) *s_err = ld_acq_gpu(&local_sync[kSyncErrFlag]);
  __syncthreads();
  if (*s_err != 0u) return true;
  if (blockIdx.x == 0 && tid == 0) {
    __threadfence_system();
    st_rel_sys(&peer_sync[kSyncEntryFlag], gen);
    if (spin_eq_sys(&local_sync[kSyncEntryFlag], gen, spin_cycles))
      atomicAdd(&local_sync[kSyncErrFlag], 1u);
    st_rel_gpu(&local_sync[kSyncEntryReady], gen);
  } else if (tid == 0) {
    if (spin_eq_gpu(&local_sync[kSyncEntryReady], gen, spin_cycles))
      atomicAdd(&local_sync[kSyncErrFlag], 1u);
  }
  if (tid == 0) *s_err = ld_acq_gpu(&local_sync[kSyncErrFlag]);
  __syncthreads();
  if (*s_err != 0u) {
    // All CTAs abort cleanly: re-arm done_cnt only once every CTA has arrived.
    if (tid == 0) {
      const uint32_t arrived = atomicAdd(&local_sync[kSyncAbortCnt], 1u) + 1u;
      if (arrived == static_cast<uint32_t>(gridDim.x)) {
        local_sync[kSyncDoneCnt] = 0u;
        local_sync[kSyncAbortCnt] = 0u;
      }
    }
    return true;
  }
  return false;
}

__device__ __forceinline__ bool exit_barrier(uint32_t* local_sync, uint32_t* peer_sync,
                                             uint32_t gen, uint64_t spin_cycles) {
  bool is_last_cta = false;
  if (threadIdx.x == 0) {
    __threadfence_system();
    const uint32_t done = atomicAdd(&local_sync[kSyncDoneCnt], 1u) + 1u;
    if (done == static_cast<uint32_t>(gridDim.x)) {
      local_sync[kSyncDoneCnt] = 0u;
      local_sync[kSyncSeq] = gen;
      st_rel_sys(&peer_sync[kSyncExitFlag], gen);
      if (spin_eq_sys(&local_sync[kSyncExitFlag], gen, spin_cycles))
        atomicAdd(&local_sync[kSyncErrFlag], 1u);
      is_last_cta = true;
    }
  }
  return is_last_cta;
}

// ---------------------------------------------------------------------------
// Kernel 1: decode sparse gather, 1/2 split across NV12 partners
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(kThreads, 2) hisparse_gather_nv12_split_kernel(
    const void* __restrict__ host_cache, int64_t host_num_rows,
    void* __restrict__ local_gpu_slab, void* __restrict__ peer_gpu_slab,
    int64_t slab_num_slots, const int32_t* __restrict__ swap_h,
    const int32_t* __restrict__ swap_d, const int32_t* __restrict__ swap_c, int T, int topk,
    uint32_t* local_sync, uint32_t* peer_sync, int local_idx, uint64_t spin_cycles) {
  __shared__ uint32_t s_err;
  __shared__ uint32_t s_any;
  if (threadIdx.x < 32) {
    int local_any = 0;
    for (int t = int(threadIdx.x); t < T; t += 32) {
      if (swap_c[t] > 0) {
        local_any = 1;
        break;
      }
    }
    const unsigned mask = __ballot_sync(0xffffffffu, local_any != 0);
    if (threadIdx.x == 0) s_any = (mask != 0u) ? 1u : 0u;
  }
  __syncthreads();
  if (s_any == 0u) return;

  const uint32_t gen = ld_acq_gpu(&local_sync[kSyncSeq]) + 1u;
  if (entry_barrier(local_sync, peer_sync, &s_err, gen, spin_cycles)) return;

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  uint8_t* const local_base = static_cast<uint8_t*>(local_gpu_slab);
  uint8_t* const peer_base = static_cast<uint8_t*>(peer_gpu_slab);
  const uint8_t* const host_base = static_cast<const uint8_t*>(host_cache);

  for (int t = blockIdx.x; t < T; t += gridDim.x) {
    int cnt = swap_c[t];
    if (cnt < 0) cnt = 0;
    if (cnt > topk) cnt = topk;
    for (int k = local_idx + 2 * wid; k < cnt; k += 16) {
      const int32_t h_slot = swap_h[int64_t(t) * topk + k];
      const int32_t d_slot = swap_d[int64_t(t) * topk + k];
      if (h_slot >= 0 && int64_t(h_slot) < host_num_rows && d_slot >= 0 &&
          int64_t(d_slot) < slab_num_slots && lane < kUint4PerRow) {
        const uint4* src =
            reinterpret_cast<const uint4*>(host_base + int64_t(h_slot) * kRecordBytes) + lane;
        const uint4 v = ld_host_16(src);
        reinterpret_cast<uint4*>(local_base + int64_t(d_slot) * kRecordBytes)[lane] = v;
        st_cg_16(reinterpret_cast<uint4*>(peer_base + int64_t(d_slot) * kRecordBytes) + lane,
                 v);
      }
    }
  }

  __syncthreads();
  exit_barrier(local_sync, peer_sync, gen, spin_cycles);
}

// ---------------------------------------------------------------------------
// Kernel 2: prefill gather, 1/2 split across NV12 partners
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(kThreads, 2) prefill_gather_nv12_split_kernel(
    const void* __restrict__ host_cache, int64_t host_num_rows,
    void* __restrict__ local_staging, void* __restrict__ peer_staging,
    int64_t staging_cap_rows, const int32_t* __restrict__ unique_rows, int num_unique,
    uint32_t* local_sync, uint32_t* peer_sync, int local_idx, uint64_t spin_cycles) {
  __shared__ uint32_t s_err;
  const uint32_t gen = ld_acq_gpu(&local_sync[kSyncSeq]) + 1u;
  if (entry_barrier(local_sync, peer_sync, &s_err, gen, spin_cycles)) return;

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  uint8_t* const local_base = static_cast<uint8_t*>(local_staging);
  uint8_t* const peer_base = static_cast<uint8_t*>(peer_staging);
  const uint8_t* const host_base = static_cast<const uint8_t*>(host_cache);

  const int stride = 2 * int(gridDim.x) * kWarps;
  for (int idx = local_idx + 2 * (int(blockIdx.x) * kWarps + wid); idx < num_unique;
       idx += stride) {
    const int32_t h_slot = unique_rows[idx];
    if (h_slot >= 0 && int64_t(h_slot) < host_num_rows && int64_t(idx) < staging_cap_rows &&
        lane < kUint4PerRow) {
      const uint4* src =
          reinterpret_cast<const uint4*>(host_base + int64_t(h_slot) * kRecordBytes) + lane;
      const uint4 v = ld_host_16(src);
      reinterpret_cast<uint4*>(local_base + int64_t(idx) * kRecordBytes)[lane] = v;
      st_cg_16(reinterpret_cast<uint4*>(peer_base + int64_t(idx) * kRecordBytes) + lane, v);
    }
  }

  __syncthreads();
  exit_barrier(local_sync, peer_sync, gen, spin_cycles);
}

// Device-driven zero-sync prefill gather: reads the shared dedup counters
// directly on the GPU and early-exits without touching the NV12 barrier when
// the dedup produced zero rows or overflowed.
__global__ void __launch_bounds__(kThreads, 2) prefill_gather_nv12_split_dev_kernel(
    const void* __restrict__ host_cache, int64_t host_num_rows,
    void* __restrict__ local_staging, void* __restrict__ peer_staging,
    int64_t staging_cap_rows, const int32_t* __restrict__ unique_rows,
    const int32_t* __restrict__ num_unique_ptr,
    const int32_t* __restrict__ overflow_ptr, uint32_t* local_sync,
    uint32_t* peer_sync, int local_idx, uint64_t spin_cycles) {
  __shared__ uint32_t s_err;
  const int32_t raw_nu = *num_unique_ptr;
  const int32_t ov = *overflow_ptr;
  if (ov != 0 || raw_nu <= 0) return;

  const uint32_t gen = ld_acq_gpu(&local_sync[kSyncSeq]) + 1u;
  if (entry_barrier(local_sync, peer_sync, &s_err, gen, spin_cycles)) return;

  const int64_t num_unique =
      (int64_t(raw_nu) < staging_cap_rows) ? int64_t(raw_nu) : staging_cap_rows;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  uint8_t* const local_base = static_cast<uint8_t*>(local_staging);
  uint8_t* const peer_base = static_cast<uint8_t*>(peer_staging);
  const uint8_t* const host_base = static_cast<const uint8_t*>(host_cache);

  const int stride = 2 * int(gridDim.x) * kWarps;
  for (int64_t idx = int64_t(local_idx + 2 * (int(blockIdx.x) * kWarps + wid));
       idx < num_unique; idx += stride) {
    const int32_t h_slot = unique_rows[idx];
    if (h_slot >= 0 && int64_t(h_slot) < host_num_rows && idx < staging_cap_rows &&
        lane < kUint4PerRow) {
      const uint4* src =
          reinterpret_cast<const uint4*>(host_base + int64_t(h_slot) * kRecordBytes) + lane;
      const uint4 v = ld_host_16(src);
      reinterpret_cast<uint4*>(local_base + idx * kRecordBytes)[lane] = v;
      st_cg_16(reinterpret_cast<uint4*>(peer_base + idx * kRecordBytes) + lane, v);
    }
  }

  __syncthreads();
  exit_barrier(local_sync, peer_sync, gen, spin_cycles);
}

// ---------------------------------------------------------------------------
// Kernel 3: O(N) zero-sort prefill dedup + remap (4 async launches, graph safe)
// ---------------------------------------------------------------------------

__global__ void dedup_reset_kernel(int32_t* num_unique_out, int32_t* overflow_out) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *num_unique_out = 0;
    *overflow_out = 0;
  }
}

template <bool oob_is_overflow>
__global__ void __launch_bounds__(kThreads, 2) dedup_claim_kernel(
    const int32_t* __restrict__ flat_indices, int64_t N, int32_t* __restrict__ row_to_slot,
    int64_t host_num_rows, int32_t* __restrict__ unique_out,
    int32_t* __restrict__ num_unique_out, int32_t* __restrict__ overflow_out,
    int max_unique) {
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < N; i += stride) {
    const int32_t r = flat_indices[i];
    if (r < 0) continue;
    if (int64_t(r) >= host_num_rows) {
      if (oob_is_overflow) atomicExch(overflow_out, 1);
      continue;
    }
    if (atomicCAS(&row_to_slot[r], -1, -2) == -1) {
      const int32_t slot = atomicAdd(num_unique_out, 1);
      if (slot < max_unique) {
        unique_out[slot] = r;
        row_to_slot[r] = slot;
      } else {
        atomicExch(overflow_out, 1);
        row_to_slot[r] = -3;  // sentinel: claimed but not stored; cleaned in pass 3
      }
    }
  }
}

__global__ void __launch_bounds__(kThreads, 2) dedup_remap_kernel(
    const int32_t* __restrict__ flat_indices, int64_t N,
    const int32_t* __restrict__ row_to_slot, int64_t host_num_rows,
    const int32_t* __restrict__ overflow_ptr,
    int32_t* __restrict__ remapped_out) {
  const bool force_overflow =
      (overflow_ptr != nullptr) &&
      ((*reinterpret_cast<const volatile int32_t*>(overflow_ptr)) != 0);
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < N; i += stride) {
    if (force_overflow) {
      remapped_out[i] = -1;
      continue;
    }
    const int32_t r = flat_indices[i];
    if (r >= 0 && int64_t(r) < host_num_rows) {
      const int32_t s = row_to_slot[r];
      remapped_out[i] = (s >= 0) ? s : -1;
    } else {
      remapped_out[i] = -1;
    }
  }
}

__global__ void __launch_bounds__(kThreads, 2) dedup_cleanup_kernel(
    const int32_t* __restrict__ flat_indices, int64_t N, int32_t* __restrict__ row_to_slot,
    int64_t host_num_rows, const int32_t* __restrict__ unique_out,
    const int32_t* __restrict__ num_unique_out, const int32_t* __restrict__ overflow_out,
    int max_unique) {
  const int32_t raw_cnt = *num_unique_out;
  const int32_t cnt = (raw_cnt < max_unique) ? raw_cnt : max_unique;
  const int32_t of = *overflow_out;
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < N; i += stride) {
    if (i < int64_t(cnt)) row_to_slot[unique_out[i]] = -1;
    if (of != 0) {
      const int32_t r = flat_indices[i];
      if (r >= 0 && int64_t(r) < host_num_rows) row_to_slot[r] = -1;
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 3b/3c: Dual-NV12 deterministic prefill dedup exchange + scatter
// Partner 0 pushes unique_out[0..cnt) into peer_staging (as int32) and
// publishes (cnt, ov) into peer_sync[7..8] inside the NV12 entry/exit barrier.
// Partner 1 then scatters local_staging -> unique_out + row_to_slot locally.
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(kThreads, 2) dedup_nv12_xfer_kernel(
    const int32_t* __restrict__ unique_out,
    int32_t* __restrict__ num_unique_out,
    int32_t* __restrict__ overflow_out,
    int max_unique,
    int32_t* __restrict__ peer_staging_i32,
    uint32_t* local_sync,
    uint32_t* peer_sync,
    int local_idx,
    uint64_t spin_cycles) {
  __shared__ uint32_t s_err;
  const uint32_t gen = ld_acq_gpu(&local_sync[kSyncSeq]) + 1u;
  if (entry_barrier(local_sync, peer_sync, &s_err, gen, spin_cycles)) {
    if (local_idx == 0 && blockIdx.x == 0 && threadIdx.x == 0) {
      *num_unique_out = 0;
      *overflow_out = 1;
    }
    return;
  }

  int32_t ov = 0;
  if (local_idx == 0) {
    const int32_t raw_cnt = *num_unique_out;
    const int32_t raw_ov = *overflow_out;
    ov = (raw_ov != 0 || raw_cnt < 0 || raw_cnt > max_unique) ? 1 : 0;
    const int32_t cnt = (ov == 0) ? raw_cnt : 0;
    const int stride = int(gridDim.x) * blockDim.x;
    for (int i = int(blockIdx.x) * blockDim.x + threadIdx.x; i < cnt; i += stride) {
      peer_staging_i32[i] = unique_out[i];
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      peer_sync[kSyncDedupCnt] = static_cast<uint32_t>(cnt);
      peer_sync[kSyncDedupOv] = static_cast<uint32_t>(ov);
    }
  }

  __syncthreads();
  const bool is_last_cta = exit_barrier(local_sync, peer_sync, gen, spin_cycles);
  if (local_idx == 0 && is_last_cta) {
    if (ld_acq_gpu(&local_sync[kSyncErrFlag]) != 0u || ov != 0) {
      *num_unique_out = 0;
      *overflow_out = 1;
    }
  }
}

__global__ void __launch_bounds__(kThreads, 2) dedup_nv12_scatter_kernel(
    const int32_t* __restrict__ local_staging_i32,
    int32_t* __restrict__ unique_out,
    int32_t* __restrict__ row_to_slot,
    int64_t host_num_rows,
    int32_t* __restrict__ num_unique_out,
    int32_t* __restrict__ overflow_out,
    const uint32_t* local_sync,
    int max_unique) {
  const uint32_t err = ld_acq_gpu(&local_sync[kSyncErrFlag]);
  const int32_t raw_cnt = static_cast<int32_t>(local_sync[kSyncDedupCnt]);
  const int32_t raw_ov = static_cast<int32_t>(local_sync[kSyncDedupOv]);
  const int32_t ov = (err != 0u || raw_ov != 0 || raw_cnt < 0 || raw_cnt > max_unique) ? 1 : 0;
  const int32_t cnt = (ov == 0) ? raw_cnt : 0;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *num_unique_out = cnt;
    *overflow_out = ov;
  }
  if (ov != 0 || cnt <= 0) return;
  const int stride = int(gridDim.x) * blockDim.x;
  for (int i = int(blockIdx.x) * blockDim.x + threadIdx.x; i < cnt; i += stride) {
    const int32_t u = local_staging_i32[i];
    unique_out[i] = u;
    if (u >= 0 && int64_t(u) < host_num_rows) {
      row_to_slot[u] = i;
    }
  }
}

// ---------------------------------------------------------------------------
// Track #1c: 2-rank intra-island NV12 publish barrier (single CTA)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(32) nv12_island_barrier_kernel(
    uint32_t* local_sync, uint32_t* peer_sync, uint64_t spin_cycles) {
  __shared__ uint32_t s_err;
  __threadfence_system();
  __syncthreads();
  const uint32_t gen = ld_acq_gpu(&local_sync[kSyncSeq]) + 1u;
  if (entry_barrier(local_sync, peer_sync, &s_err, gen, spin_cycles)) return;
  __syncthreads();
  exit_barrier(local_sync, peer_sync, gen, spin_cycles);
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

inline bool is_16b_aligned(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

inline bool is_4b_aligned(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 3u) == 0;
}

inline int cuda_result(cudaError_t err) {
  return (err == cudaSuccess) ? 0 : (-100 - static_cast<int>(err));
}

inline cudaStream_t as_stream(void* stream_ptr) {
  return reinterpret_cast<cudaStream_t>(stream_ptr);
}

}  // namespace opt_hostkv

// ===========================================================================
// extern "C" ABI
// ===========================================================================

extern "C" {

int sm80_ipc_get_handle(void* dev_ptr, void* out_handle_64b) {
  if (dev_ptr == nullptr || out_handle_64b == nullptr) return -1;
  cudaIpcMemHandle_t handle;
  const cudaError_t err = cudaIpcGetMemHandle(&handle, dev_ptr);
  if (err != cudaSuccess) return -100 - static_cast<int>(err);
  memcpy(out_handle_64b, &handle, sizeof(handle));
  return 0;
}

int sm80_ipc_open_handle(const void* in_handle_64b, uint64_t* out_dev_ptr) {
  if (in_handle_64b == nullptr || out_dev_ptr == nullptr) return -1;
  if ((reinterpret_cast<uintptr_t>(out_dev_ptr) & 7u) != 0) return -1;
  *out_dev_ptr = 0;
  cudaIpcMemHandle_t handle;
  memcpy(&handle, in_handle_64b, sizeof(handle));
  void* ptr = nullptr;
  const cudaError_t err =
      cudaIpcOpenMemHandle(&ptr, handle, cudaIpcMemLazyEnablePeerAccess);
  if (err != cudaSuccess) return -100 - static_cast<int>(err);
  *out_dev_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
  return 0;
}

int sm80_ipc_close_handle(uint64_t dev_ptr) {
  if (dev_ptr == 0) return 0;
  const cudaError_t err =
      cudaIpcCloseMemHandle(reinterpret_cast<void*>(static_cast<uintptr_t>(dev_ptr)));
  return (err == cudaSuccess) ? 0 : (-100 - static_cast<int>(err));
}

int sm80_hisparse_gather_nv12_split(const void* host_cache, int64_t host_num_rows,
                                    void* local_gpu_slab, void* peer_gpu_slab,
                                    int64_t slab_num_slots, const int32_t* swap_h,
                                    const int32_t* swap_d, const int32_t* swap_c, int T,
                                    int topk, uint32_t* local_sync, uint32_t* peer_sync,
                                    int local_idx, uint64_t spin_cycles, void* stream_ptr) {
  using namespace opt_hostkv;
  if (host_cache == nullptr || local_gpu_slab == nullptr || peer_gpu_slab == nullptr ||
      local_sync == nullptr || peer_sync == nullptr)
    return -1;
  if (!is_16b_aligned(host_cache) || !is_16b_aligned(local_gpu_slab) ||
      !is_16b_aligned(peer_gpu_slab))
    return -1;
  if (!is_4b_aligned(local_sync) || !is_4b_aligned(peer_sync)) return -1;
  if (host_num_rows <= 0 || slab_num_slots <= 0 || T < 0 || topk <= 0) return -1;
  if (local_idx != 0 && local_idx != 1) return -1;
  if (T == 0) return 0;
  if (swap_h == nullptr || swap_d == nullptr || swap_c == nullptr) return -1;
  if (!is_4b_aligned(swap_h) || !is_4b_aligned(swap_d) || !is_4b_aligned(swap_c)) return -1;

  int grid = (T < 1) ? 1 : T;
  if (grid > kMaxGrid) grid = kMaxGrid;
  hisparse_gather_nv12_split_kernel<<<grid, kThreads, 0, as_stream(stream_ptr)>>>(
      host_cache, host_num_rows, local_gpu_slab, peer_gpu_slab, slab_num_slots, swap_h,
      swap_d, swap_c, T, topk, local_sync, peer_sync, local_idx, spin_cycles);
  return cuda_result(cudaGetLastError());
}

int sm80_prefill_gather_nv12_split(const void* host_cache, int64_t host_num_rows,
                                   void* local_staging, void* peer_staging,
                                   int64_t staging_cap_rows, const int32_t* unique_rows,
                                   int num_unique, uint32_t* local_sync,
                                   uint32_t* peer_sync, int local_idx, uint64_t spin_cycles,
                                   void* stream_ptr) {
  using namespace opt_hostkv;
  if (host_cache == nullptr || local_staging == nullptr || peer_staging == nullptr ||
      local_sync == nullptr || peer_sync == nullptr)
    return -1;
  if (!is_16b_aligned(host_cache) || !is_16b_aligned(local_staging) ||
      !is_16b_aligned(peer_staging))
    return -1;
  if (!is_4b_aligned(local_sync) || !is_4b_aligned(peer_sync)) return -1;
  if (host_num_rows <= 0 || staging_cap_rows <= 0 || num_unique < 0) return -1;
  if (local_idx != 0 && local_idx != 1) return -1;
  if (num_unique == 0) return 0;
  if (unique_rows == nullptr || !is_4b_aligned(unique_rows)) return -1;

  int64_t blocks_needed = (int64_t(num_unique) + kWarps - 1) / kWarps;
  if (blocks_needed < 1) blocks_needed = 1;
  if (blocks_needed > kMaxGrid) blocks_needed = kMaxGrid;
  const int grid = static_cast<int>(blocks_needed);
  prefill_gather_nv12_split_kernel<<<grid, kThreads, 0, as_stream(stream_ptr)>>>(
      host_cache, host_num_rows, local_staging, peer_staging, staging_cap_rows, unique_rows,
      num_unique, local_sync, peer_sync, local_idx, spin_cycles);
  return cuda_result(cudaGetLastError());
}

int sm80_prefill_gather_nv12_split_dev(
    const void* host_cache, int64_t host_num_rows,
    void* local_staging, void* peer_staging,
    int64_t staging_cap_rows, const int32_t* unique_rows,
    const int32_t* num_unique_ptr, const int32_t* overflow_ptr,
    int max_unique_bound, uint32_t* local_sync, uint32_t* peer_sync,
    int local_idx, uint64_t spin_cycles, void* stream_ptr) {
  using namespace opt_hostkv;
  if (host_cache == nullptr || local_staging == nullptr ||
      peer_staging == nullptr || unique_rows == nullptr ||
      num_unique_ptr == nullptr || overflow_ptr == nullptr ||
      local_sync == nullptr || peer_sync == nullptr) {
    return -1;
  }
  if (!is_16b_aligned(host_cache) || !is_16b_aligned(local_staging) ||
      !is_16b_aligned(peer_staging)) {
    return -1;
  }
  if (!is_4b_aligned(unique_rows) || !is_4b_aligned(num_unique_ptr) ||
      !is_4b_aligned(overflow_ptr) || !is_4b_aligned(local_sync) ||
      !is_4b_aligned(peer_sync)) {
    return -1;
  }
  if (host_num_rows <= 0 || staging_cap_rows <= 0) return -1;
  if (max_unique_bound < 0) return -1;
  if (local_idx != 0 && local_idx != 1) return -1;
  if (max_unique_bound == 0) return 0;

  int64_t blocks_needed = (int64_t(max_unique_bound) + kWarps - 1) / kWarps;
  if (blocks_needed < 1) blocks_needed = 1;
  if (blocks_needed > kMaxGrid) blocks_needed = kMaxGrid;
  const int grid = static_cast<int>(blocks_needed);
  prefill_gather_nv12_split_dev_kernel<<<grid, kThreads, 0, as_stream(stream_ptr)>>>(
      host_cache, host_num_rows, local_staging, peer_staging, staging_cap_rows,
      unique_rows, num_unique_ptr, overflow_ptr, local_sync, peer_sync,
      local_idx, spin_cycles);
  return cuda_result(cudaGetLastError());
}

int sm80_prefill_dedup_remap(const int32_t* flat_indices, int64_t N,
                             int32_t* row_to_slot, int64_t host_num_rows,
                             int32_t* unique_out, int32_t* remapped_out,
                             int32_t* num_unique_out, int32_t* overflow_out, int max_unique,
                             void* stream_ptr) {
  using namespace opt_hostkv;
  if (row_to_slot == nullptr || unique_out == nullptr || num_unique_out == nullptr ||
      overflow_out == nullptr)
    return -1;
  if (!is_4b_aligned(row_to_slot) || !is_4b_aligned(unique_out) ||
      !is_4b_aligned(num_unique_out) || !is_4b_aligned(overflow_out))
    return -1;
  if (N < 0 || host_num_rows <= 0 || max_unique <= 0) return -1;
  if (N > 0) {
    if (flat_indices == nullptr || remapped_out == nullptr) return -1;
    if (!is_4b_aligned(flat_indices) || !is_4b_aligned(remapped_out)) return -1;
  }
  const cudaStream_t stream = as_stream(stream_ptr);

  dedup_reset_kernel<<<1, 1, 0, stream>>>(num_unique_out, overflow_out);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return cuda_result(err);
  if (N == 0) return 0;

  const int64_t blocks_needed = (N - 1) / kThreads + 1;
  const int grid = (blocks_needed > 65535) ? 65535 : static_cast<int>(blocks_needed);

  dedup_claim_kernel<true><<<grid, kThreads, 0, stream>>>(
      flat_indices, N, row_to_slot, host_num_rows, unique_out, num_unique_out, overflow_out,
      max_unique);
  err = cudaGetLastError();
  if (err != cudaSuccess) return cuda_result(err);

  dedup_remap_kernel<<<grid, kThreads, 0, stream>>>(flat_indices, N, row_to_slot,
                                                    host_num_rows, overflow_out,
                                                    remapped_out);
  err = cudaGetLastError();
  if (err != cudaSuccess) return cuda_result(err);

  dedup_cleanup_kernel<<<grid, kThreads, 0, stream>>>(
      flat_indices, N, row_to_slot, host_num_rows, unique_out, num_unique_out, overflow_out,
      max_unique);
  return cuda_result(cudaGetLastError());
}

int sm80_prefill_dedup_nv12_split(const int32_t* flat_indices, int64_t N,
                                  int32_t* row_to_slot, int64_t host_num_rows,
                                  int32_t* unique_out, int32_t* remapped_out,
                                  int32_t* num_unique_out, int32_t* overflow_out,
                                  int max_unique, void* local_staging, void* peer_staging,
                                  int64_t staging_cap_bytes, uint32_t* local_sync,
                                  uint32_t* peer_sync, int local_idx, uint64_t spin_cycles,
                                  void* stream_ptr) {
  using namespace opt_hostkv;
  if (row_to_slot == nullptr || unique_out == nullptr || num_unique_out == nullptr ||
      overflow_out == nullptr || local_staging == nullptr || peer_staging == nullptr ||
      local_sync == nullptr || peer_sync == nullptr)
    return -1;
  if (!is_4b_aligned(row_to_slot) || !is_4b_aligned(unique_out) ||
      !is_4b_aligned(num_unique_out) || !is_4b_aligned(overflow_out) ||
      !is_16b_aligned(local_staging) || !is_16b_aligned(peer_staging) ||
      !is_4b_aligned(local_sync) || !is_4b_aligned(peer_sync))
    return -1;
  if (N < 0 || host_num_rows <= 0 || max_unique <= 0) return -1;
  if (int64_t(max_unique) * 4 > staging_cap_bytes) return -1;
  if (local_idx != 0 && local_idx != 1) return -1;
  if (N > 0) {
    if (flat_indices == nullptr || remapped_out == nullptr) return -1;
    if (!is_4b_aligned(flat_indices) || !is_4b_aligned(remapped_out)) return -1;
  }

  const cudaStream_t stream = as_stream(stream_ptr);
  const int xfer_grid = 32;
  const int64_t n_blocks = (N > 0) ? ((N - 1) / kThreads + 1) : 1;
  const int grid = (n_blocks > 65535) ? 65535 : static_cast<int>(n_blocks);

  if (local_idx == 0) {
    dedup_reset_kernel<<<1, 1, 0, stream>>>(num_unique_out, overflow_out);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return cuda_result(err);

    if (N > 0) {
      dedup_claim_kernel<false><<<grid, kThreads, 0, stream>>>(
          flat_indices, N, row_to_slot, host_num_rows, unique_out, num_unique_out,
          overflow_out, max_unique);
      err = cudaGetLastError();
      if (err != cudaSuccess) return cuda_result(err);
    }

    dedup_nv12_xfer_kernel<<<xfer_grid, kThreads, 0, stream>>>(
        unique_out, num_unique_out, overflow_out, max_unique,
        reinterpret_cast<int32_t*>(peer_staging), local_sync, peer_sync, 0, spin_cycles);
    err = cudaGetLastError();
    if (err != cudaSuccess) return cuda_result(err);

    if (N > 0) {
      dedup_remap_kernel<<<grid, kThreads, 0, stream>>>(
          flat_indices, N, row_to_slot, host_num_rows, overflow_out, remapped_out);
      err = cudaGetLastError();
      if (err != cudaSuccess) return cuda_result(err);

      dedup_cleanup_kernel<<<grid, kThreads, 0, stream>>>(
          flat_indices, N, row_to_slot, host_num_rows, unique_out, num_unique_out,
          overflow_out, max_unique);
      return cuda_result(cudaGetLastError());
    }
    return 0;
  } else {
    dedup_nv12_xfer_kernel<<<xfer_grid, kThreads, 0, stream>>>(
        unique_out, num_unique_out, overflow_out, max_unique,
        reinterpret_cast<int32_t*>(peer_staging), local_sync, peer_sync, 1, spin_cycles);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return cuda_result(err);

    dedup_nv12_scatter_kernel<<<xfer_grid, kThreads, 0, stream>>>(
        reinterpret_cast<const int32_t*>(local_staging), unique_out, row_to_slot,
        host_num_rows, num_unique_out, overflow_out, local_sync, max_unique);
    err = cudaGetLastError();
    if (err != cudaSuccess) return cuda_result(err);

    if (N > 0) {
      dedup_remap_kernel<<<grid, kThreads, 0, stream>>>(
          flat_indices, N, row_to_slot, host_num_rows, overflow_out, remapped_out);
      err = cudaGetLastError();
      if (err != cudaSuccess) return cuda_result(err);

      dedup_cleanup_kernel<<<grid, kThreads, 0, stream>>>(
          flat_indices, N, row_to_slot, host_num_rows, unique_out, num_unique_out,
          overflow_out, max_unique);
      return cuda_result(cudaGetLastError());
    }
    return 0;
  }
}

int sm80_nv12_island_barrier(uint32_t* local_sync, uint32_t* peer_sync,
                             uint64_t spin_cycles, void* stream_ptr) {
  using namespace opt_hostkv;
  if (local_sync == nullptr || peer_sync == nullptr) return -1;
  if (!is_4b_aligned(local_sync) || !is_4b_aligned(peer_sync)) return -1;
  nv12_island_barrier_kernel<<<1, 32, 0, as_stream(stream_ptr)>>>(
      local_sync, peer_sync, spin_cycles);
  return cuda_result(cudaGetLastError());
}

}  // extern "C"
