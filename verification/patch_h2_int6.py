#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent, fail-closed patcher adding HierNv12 H2_INT6.

Adds a 6-bit packed prefill all-reduce path to overlays-1214/host_shm_all_reduce.py:

  * `hier_nv12_rs_int6` / `hier_nv12_add_ag_int6` kernels using a 208-byte
    superblock (192 B packed 6-bit data + 16 B FP16 scales) instead of the
    272-byte INT8 superblock.
  * 4-lane-group shfl pack/unpack identical to the verified v9 6-bit layout.
  * Rank-symmetric mode gating in `launch_h2_pipelined` (use_int8:
    0 = BF16, 1 = INT8, 2 = INT6).
  * `VLLM_HIER_AR_H2_INT6` env parsing and dispatch. Explicit
    use_int8=False always selects exact BF16.

Usage:
    python3 opt20pct/patch_h2_int6.py overlays-1214/host_shm_all_reduce.py
    python3 opt20pct/patch_h2_int6.py overlays-1214/host_shm_all_reduce.py --check
    python3 opt20pct/patch_h2_int6.py overlays-1214/host_shm_all_reduce.py --dry-run
"""

from __future__ import annotations

import argparse
import os
import py_compile
import re
import shutil
import sys
import tempfile
from pathlib import Path

MARKER_TAG = "H2_INT6_PATCH"
REGION_NAMES = ("kernels", "launch_h2", "init_env", "call_h2", "log_h2")

_MARKER_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<prefix>#|//)[ \t]*"
    r"(?P<direction>>>>|<<<)[ \t]*H2_INT6_PATCH:(?P<name>[A-Za-z0-9_]+)[ \t]+"
    r"(?P<kind>BEGIN|END)[ \t]*$",
    re.MULTILINE,
)


def _marker(prefix: str, name: str, kind: str, indent: str = "") -> str:
    arrow = ">>>" if kind == "BEGIN" else "<<<"
    return f"{indent}{prefix} {arrow} {MARKER_TAG}:{name} {kind}"


KERNELS_BODY = r'''// =========================================================================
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
}'''

LAUNCH_H2_FUNC = r'''void launch_h2_pipelined(at::Tensor inp, at::Tensor out,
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
}'''

INIT_ENV_ANCHOR = 'self.hier_h2_int8 = int(os.environ.get("VLLM_HIER_AR_H2_INT8", "0"))'
INIT_ENV_BODY = 'self.hier_h2_int6 = 1 if os.environ.get("VLLM_HIER_AR_H2_INT6", "0").strip() == "1" else 0'

CALL_H2_ANCHOR = "h2_int8 = self.hier_h2_int8 if use_int8 is None else (1 if use_int8 else 0)"
CALL_H2_BODY_LINES = (
    "if use_int8 is None:",
    '    h2_int8 = 2 if self.hier_h2_int6 == 1 else (1 if self.hier_h2_int8 else 0)',
    "elif use_int8 is False or use_int8 == 0:",
    "    h2_int8 = 0",
    "elif isinstance(use_int8, bool):",
    '    h2_int8 = 2 if self.hier_h2_int6 == 1 else 1',
    "elif int(use_int8) in (1, 2):",
    "    h2_int8 = int(use_int8)",
    "else:",
    "    h2_int8 = 0",
)

LOG_H2_ANCHOR = """logger.info_once(
                "Host-shm all-reduce enabled in HierNv12 v8.1 mode for messages <= %d B "
                "(world=4, islands=(0,1)+(2,3), split=%d/%d, flat<=%d B [v8<=40K], "
                "h1<=%d B [bf16:%d blk, int8>=%d B:%d blk, fd>=%d B:%d blk/%dt], "
                "h2 chunks=%d [%d blk, int8=%s], ag<=%d B/rank, shm=%.1f MiB, "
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
                "on" if self.hier_h2_int8 else "off",
                self.hier_ag_max,
                shm_mib,
                vram_mib,
            )"""
LOG_H2_BODY = """logger.info_once(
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
)"""

KERNELS_ANCHOR = (
    "// =========================================================================\n"
    "// Track A: HierNv12-RS (quarter-sharded ReduceScatter) + HierNv12-AG-INT8."
)
LAUNCH_ANCHOR = "void launch_h2_pipelined(at::Tensor inp, at::Tensor out,"


class PatchError(RuntimeError):
    """Fail-closed patching error."""


def _find_markers(text: str):
    """Validate marker structure and return {name: (begin_span, end_span)}.

    Spans are (line_start, line_end_without_newline, indent) for each marker.
    """
    matches = list(_MARKER_RE.finditer(text))
    found: dict[str, dict[str, list]] = {}
    for m in matches:
        name = m.group("name")
        found.setdefault(name, {"BEGIN": [], "END": []})
        found[name][m.group("kind")].append(m)
    all_names = set(found)
    unknown = all_names - set(REGION_NAMES)
    if unknown:
        raise PatchError(f"unknown H2_INT6_PATCH marker region(s): {sorted(unknown)}")
    result = {}
    for name in REGION_NAMES:
        info = found.get(name)
        if not info or (not info["BEGIN"] and not info["END"]):
            continue
        if len(info["BEGIN"]) > 1 or len(info["END"]) > 1:
            raise PatchError(
                f"duplicate H2_INT6_PATCH markers for {name}: "
                f"{len(info['BEGIN'])} BEGIN / {len(info['END'])} END"
            )
        if len(info["BEGIN"]) != 1 or len(info["END"]) != 1:
            raise PatchError(
                f"half-present H2_INT6_PATCH markers for {name}: "
                f"{len(info['BEGIN'])} BEGIN / {len(info['END'])} END"
            )
        b = info["BEGIN"][0]
        e = info["END"][0]
        if b.start() > e.start():
            raise PatchError(f"reversed H2_INT6_PATCH markers for {name}")
        result[name] = (
            (b.start(), b.end(), b.group("indent")),
            (e.start(), e.end(), e.group("indent")),
        )
    return result


def _unique_anchor(text: str, anchor: str, what: str) -> int:
    count = text.count(anchor)
    if count == 0:
        raise PatchError(f"missing anchor for {what}: {anchor!r}")
    if count > 1:
        raise PatchError(f"duplicate anchor for {what}: {count} occurrences")
    return text.index(anchor)


def _find_matching_brace(text: str, open_idx: int) -> int:
    """Return index just past the matching `}` for the `{` at open_idx."""
    depth = 0
    i = open_idx
    n = len(text)
    state = "code"
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if state == "code":
            if c == "/" and nxt == "/":
                state = "line_comment"
                i += 2
                continue
            if c == "/" and nxt == "*":
                state = "block_comment"
                i += 2
                continue
            if c == '"':
                state = "string"
                i += 1
                continue
            if c == "'":
                state = "char"
                i += 1
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return i + 1
        elif state == "line_comment":
            if c == "\n":
                state = "code"
        elif state == "block_comment":
            if c == "*" and nxt == "/":
                state = "code"
                i += 2
                continue
        elif state == "string":
            if c == "\\":
                i += 2
                continue
            if c == '"':
                state = "code"
        elif state == "char":
            if c == "\\":
                i += 2
                continue
            if c == "'":
                state = "code"
        i += 1
    raise PatchError("unterminated brace while locating launch_h2_pipelined")


def _block(name: str, prefix: str, body: str, indent: str = "") -> str:
    if indent:
        body = "\n".join(indent + line if line else line for line in body.split("\n"))
    return "\n".join(
        [
            _marker(prefix, name, "BEGIN", indent),
            body,
            _marker(prefix, name, "END", indent),
        ]
    )


def _replace_marked(text: str, span, new_block: str, name: str) -> str:
    begin_span, end_span = span
    start = begin_span[0]
    end = end_span[1]
    old = text[start:end]
    if old == new_block:
        return text
    return text[:start] + new_block + text[end:]


def patch_text(text: str) -> str:
    """Return patched text. Raises PatchError on any malformed input."""
    markers = _find_markers(text)

    # ---- Region 1: kernels (insert before Track A block, C++ comments) ----
    kernels_block = _block("kernels", "//", KERNELS_BODY)
    if "kernels" in markers:
        text = _replace_marked(text, markers["kernels"], kernels_block, "kernels")
        # Re-scan markers after edit so subsequent region spans stay valid.
        markers = _find_markers(text)
    else:
        idx = _unique_anchor(text, KERNELS_ANCHOR, "kernels")
        text = text[:idx] + kernels_block + "\n\n" + text[idx:]
        markers = _find_markers(text)

    # ---- Region 2: launch_h2 (replace whole function, C++ comments) ----
    if "launch_h2" in markers:
        begin_indent = markers["launch_h2"][0][2]
        prefix = "//"
        launch_block = _block("launch_h2", prefix, LAUNCH_H2_FUNC, begin_indent)
        text = _replace_marked(text, markers["launch_h2"], launch_block, "launch_h2")
        markers = _find_markers(text)
    else:
        idx = _unique_anchor(text, LAUNCH_ANCHOR, "launch_h2")
        open_idx = text.find("{", idx)
        if open_idx < 0:
            raise PatchError("launch_h2_pipelined has no opening brace")
        end_idx = _find_matching_brace(text, open_idx)
        launch_block = _block("launch_h2", "//", LAUNCH_H2_FUNC)
        text = text[:idx] + launch_block + text[end_idx:]
        markers = _find_markers(text)

    # ---- Region 3: init_env (insert after env parse line, Python #) ----
    if "init_env" in markers:
        indent = markers["init_env"][0][2]
        init_block = _block("init_env", "#", INIT_ENV_BODY, indent or " " * 12)
        text = _replace_marked(text, markers["init_env"], init_block, "init_env")
        markers = _find_markers(text)
    else:
        idx = _unique_anchor(text, INIT_ENV_ANCHOR, "init_env")
        line_start = text.rfind("\n", 0, idx) + 1
        line_end = text.find("\n", idx)
        if line_end < 0:
            line_end = len(text)
        indent = text[line_start:idx]
        if indent.strip():
            raise PatchError("init_env anchor is not at line indentation start")
        if text[line_start:line_end].strip() != INIT_ENV_ANCHOR:
            raise PatchError("init_env anchor line contains unexpected extra text")
        init_block = _block("init_env", "#", INIT_ENV_BODY, indent)
        insert_at = line_end + 1 if line_end < len(text) else len(text)
        text = text[:insert_at] + init_block + ("\n" if line_end < len(text) else "") + text[insert_at:]
        markers = _find_markers(text)

    # ---- Region 4: call_h2 (replace assignment with mode selection, #) ----
    if "call_h2" in markers:
        indent = markers["call_h2"][0][2]
        call_block = _block("call_h2", "#", "\n".join(CALL_H2_BODY_LINES), indent or " " * 12)
        text = _replace_marked(text, markers["call_h2"], call_block, "call_h2")
        markers = _find_markers(text)
    else:
        idx = _unique_anchor(text, CALL_H2_ANCHOR, "call_h2")
        line_start = text.rfind("\n", 0, idx) + 1
        line_end = text.find("\n", idx)
        if line_end < 0:
            line_end = len(text)
        indent = text[line_start:idx]
        if indent.strip():
            raise PatchError("call_h2 anchor is not at line indentation start")
        if text[line_start:line_end].strip() != CALL_H2_ANCHOR:
            raise PatchError("call_h2 anchor line contains unexpected extra text")
        call_block = _block("call_h2", "#", "\n".join(CALL_H2_BODY_LINES), indent)
        text = text[:line_start] + call_block + text[line_end:]
        markers = _find_markers(text)

    # ---- Region 5: log_h2 (replace H2 startup log call, Python #) ----
    if "log_h2" in markers:
        indent = markers["log_h2"][0][2]
        log_block = _block("log_h2", "#", LOG_H2_BODY, indent or " " * 12)
        text = _replace_marked(text, markers["log_h2"], log_block, "log_h2")
        markers = _find_markers(text)
    else:
        idx = _unique_anchor(text, LOG_H2_ANCHOR, "log_h2")
        line_start = text.rfind("\n", 0, idx) + 1
        indent = text[line_start:idx]
        if indent.strip():
            raise PatchError("log_h2 anchor is not at line indentation start")
        end = idx + len(LOG_H2_ANCHOR)
        if end < len(text) and text[end] == "\n":
            end += 1
        log_block = _block("log_h2", "#", LOG_H2_BODY, indent)
        text = text[:line_start] + log_block + "\n" + text[end:]
        markers = _find_markers(text)

    return text


def _compile_check_text(text: str, filename: str) -> None:
    with tempfile.TemporaryDirectory() as td:
        py_path = Path(td) / "candidate.py"
        pyc_path = Path(td) / "candidate.pyc"
        py_path.write_text(text, encoding="utf-8")
        py_compile.compile(str(py_path), cfile=str(pyc_path), doraise=True)


def atomic_apply(src: Path, dst: Path, text: str) -> None:
    """Write `text` to `dst` atomically after py_compile validation."""
    dst_parent = dst.parent
    dst_parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst_parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        with tempfile.TemporaryDirectory() as td:
            py_compile.compile(
                str(tmp_path),
                cfile=str(Path(td) / "candidate.pyc"),
                doraise=True,
            )
        shutil.copymode(str(src), str(tmp_path))
        os.replace(str(tmp_path), str(dst))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def apply_patch(
    target: str | os.PathLike[str],
    output: str | os.PathLike[str] | None = None,
    *,
    dry_run: bool = False,
) -> bool:
    """Apply the H2_INT6 patch. Returns True iff the file content changed."""
    src = Path(target)
    if not src.is_file():
        raise FileNotFoundError(f"target not found: {src}")
    original = src.read_text(encoding="utf-8")
    patched = patch_text(original)
    changed = patched != original
    if dry_run:
        _compile_check_text(patched, str(src))
        return changed
    if changed:
        dst = Path(output) if output is not None else src
        atomic_apply(src, dst, patched)
    elif output is not None:
        dst = Path(output)
        if dst.resolve() != src.resolve():
            atomic_apply(src, dst, patched)
    return changed


def check_patched(target: str | os.PathLike[str]) -> tuple[bool, str]:
    """Return (is_identically_patched, reason)."""
    src = Path(target)
    if not src.is_file():
        return False, f"target not found: {src}"
    original = src.read_text(encoding="utf-8")
    try:
        patched = patch_text(original)
    except PatchError as exc:
        return False, str(exc)
    if patched != original:
        return False, "patch needed or markers differ from current version"
    return True, "identically patched"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Patch host_shm_all_reduce.py for HierNv12 H2_INT6 prefill AR"
    )
    parser.add_argument("target", help="path to host_shm_all_reduce.py")
    parser.add_argument("--output", default=None, help="write patched file here")
    parser.add_argument("--dry-run", action="store_true", help="validate only; write nothing")
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit 0 iff file is already identically patched",
    )
    args = parser.parse_args(argv)

    try:
        if args.check:
            ok, reason = check_patched(args.target)
            if not ok:
                print(f"H2_INT6 patch check failed: {reason}", file=sys.stderr)
                return 1
            print("H2_INT6 patch check: identically patched")
            return 0
        changed = apply_patch(
            args.target, args.output, dry_run=args.dry_run
        )
        if args.dry_run:
            print("H2_INT6 dry-run: candidate compiled successfully"
                  + (" (changes pending)" if changed else " (already up to date)"))
        else:
            print("H2_INT6 patch: " + ("updated" if changed else "already up to date"))
        return 0
    except Exception as exc:
        print(f"H2_INT6 patch failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    import sys

    raise SystemExit(main())
