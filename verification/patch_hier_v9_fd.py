#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent, fail-closed overlay patcher for the HierNv12 v9 full-duplex INT6
collective (`hier_v9_h1_int6_fd_post_collapse<kFinalize>`).

Adds a zero-extra-VRAM, zero-extra-SHM, zero-spill warp-specialized full-duplex
PCIe TX/RX INT6 variant of the v9 fused decode collective to
`overlays-1214/host_shm_all_reduce.py`:

  * 20 warps split into 10 TX warps (tid < 320) and 10 RX warps (tid >= 320),
    with `bar.sync 1, 320` / `bar.sync 2, 320` and the existing
    `HostHeader.h1_fd_ch0/ch1[p][b][t]` / `IpcHeader.v9_ag[p][b]` flag banks
    (zero header layout changes, zero extra SHM/VRAM).
  * 16-byte vectorized INT6 superblock format: 208 B per 256-element superblock
    (192 B packed as 12 x uint4 = 3 uint4 per 8-lane sub-group + 16 B of 8 FP16
    scales at offset 192), 4,160 B per 5120-element row (`V9_ROW_Q6_V4_BYTES`).
    Every quantized byte goes through `uint4` (`st_cg_16` / `ld.v4.u32`) stores
    and loads; `local_q_scratch` reuses the existing `_hier_my_slice` buffer.
  * Runtime gates `VLLM_HIER_V9_INT6_FD` (default "0", safe opt-in) and
    `VLLM_HIER_V9_INT6_FD_MIN_ROWS` (default "48", clamped to [1, 192]).

Usage:
    python3 opt20pct/patch_hier_v9_fd.py --overlays-dir overlays-1214
    python3 opt20pct/patch_hier_v9_fd.py --overlays-dir overlays-1214 --dry-run
    python3 opt20pct/patch_hier_v9_fd.py --overlays-dir overlays-1214 --check
    python3 opt20pct/patch_hier_v9_fd.py path/to/host_shm_all_reduce.py
"""

from __future__ import annotations

import argparse
import os
import py_compile
import re
import sys
import tempfile
from pathlib import Path

TAG = "HIER_V9_FD"
HOST_NAME = "host_shm_all_reduce.py"

HOST_REGIONS = (
    "kernels",
    "launchers",
    "pybind",
    "init_env",
    "v9_fd_gate",
    "v9_fd_tail",
)

_MARKER_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<prefix>#|//)[ \t]*"
    r"(?P<direction>>>>|<<<)[ \t]*HIER_V9_FD:(?P<name>[A-Za-z0-9_]+)[ \t]+"
    r"(?P<kind>BEGIN|END)[ \t]*$",
    re.MULTILINE,
)


class PatchError(RuntimeError):
    """Fail-closed patching error."""


def _marker(prefix: str, name: str, kind: str, indent: str = "") -> str:
    arrow = ">>>" if kind == "BEGIN" else "<<<"
    return f"{indent}{prefix} {arrow} {TAG}:{name} {kind}"


def _block(name: str, prefix: str, body: str, indent: str = "") -> str:
    lines = []
    for line in body.split("\n"):
        lines.append(indent + line if line else "")
    return "\n".join(
        [_marker(prefix, name, "BEGIN", indent), *lines,
         _marker(prefix, name, "END", indent)]
    )


def _find_markers(text: str, allowed: tuple[str, ...]):
    matches = list(_MARKER_RE.finditer(text))
    found: dict[str, dict[str, list]] = {}
    for m in matches:
        name = m.group("name")
        found.setdefault(name, {"BEGIN": [], "END": []})
        found[name][m.group("kind")].append(m)
    unknown = set(found) - set(allowed)
    if unknown:
        raise PatchError(f"unknown HIER_V9_FD marker region(s): {sorted(unknown)}")
    result = {}
    for name in allowed:
        info = found.get(name)
        if not info or (not info["BEGIN"] and not info["END"]):
            continue
        if len(info["BEGIN"]) > 1 or len(info["END"]) > 1:
            raise PatchError(
                f"duplicate HIER_V9_FD markers for {name}: "
                f"{len(info['BEGIN'])} BEGIN / {len(info['END'])} END"
            )
        if len(info["BEGIN"]) != 1 or len(info["END"]) != 1:
            raise PatchError(
                f"half-present HIER_V9_FD markers for {name}: "
                f"{len(info['BEGIN'])} BEGIN / {len(info['END'])} END"
            )
        b = info["BEGIN"][0]
        e = info["END"][0]
        if b.start() > e.start():
            raise PatchError(f"reversed HIER_V9_FD markers for {name}")
        result[name] = (
            (b.start(), b.end(), b.group("indent")),
            (e.start(), e.end(), e.group("indent")),
        )
    return result


def _replace_marked(text: str, new_block: str, span) -> str:
    (b_start, _b_end, _indent), (_e_start, e_end, _e_indent) = span
    old = text[b_start:e_end]
    if old == new_block:
        return text
    return text[:b_start] + new_block + text[e_end:]


def _unique_anchor(text: str, anchor: str, what: str) -> int:
    count = text.count(anchor)
    if count == 0:
        raise PatchError(f"anchor for {what} not found: {anchor[:80]!r}")
    if count > 1:
        raise PatchError(
            f"anchor for {what} is not unique ({count}x): {anchor[:80]!r}"
        )
    return text.index(anchor)


def _apply_insert(
    text: str,
    markers,
    name: str,
    prefix: str,
    anchor: str,
    body: str,
    indent: str,
    *,
    after: bool,
) -> str:
    block = _block(name, prefix, body, indent)
    if name in markers:
        return _replace_marked(text, block, markers[name])
    idx = _unique_anchor(text, anchor, name)
    if after:
        if not anchor.endswith("\n"):
            raise PatchError(f"after-anchor for {name} must end with newline")
        insert_at = idx + len(anchor)
        return text[:insert_at] + block + "\n" + text[insert_at:]
    return text[:idx] + block + "\n" + text[idx:]


HOST_KERNELS_BODY = r'''// =========================================================================
// HIER_V9_FD full-duplex warp-specialized 16-byte INT6 collective (v9)
//
// 20 warps: tid < 320 are 10 TX warps, tid >= 320 are 10 RX warps.  Each
// half processes every host tile `t` of 10 superblocks (one half of a row):
// TX quantizes the island half-sum into the 208 B 16-byte-aligned superblock
// format (192 B = 12 x uint4 packed data + 16 B = 1 x uint4 of 8 FP16 scales)
// into my_host AND local_q_scratch, then releases h1_fd_ch{0,1}[p][b][t] and
// local_tile_done[t].  RX waits on the peer island's h1_fd flag, decodes both
// copies with 16-byte loads, sums in deterministic island order and writes the
// BF16 total to both partner-IPC (st_cg_16) and own-IPC (regular store).
// Phase 4 signals v9_ag BEFORE running my rows' epilogue so the NVLink AG
// release overlaps the local epilogue, then waits on v9_ag and runs pt rows.
//
// Zero header layout changes: the existing HostHeader.h1_fd_ch0/ch1 banks
// (MAX_FD_TILES = 4) and IpcHeader.v9_ag[p][b] are reused.
// =========================================================================
constexpr int V9_SB_Q6_V4_BYTES = 208;  // 192 B data + 16 B FP16 scales
constexpr int V9_ROW_Q6_V4_BYTES =
    V9_SB_PER_ROW * V9_SB_Q6_V4_BYTES;   // 20 * 208 = 4160 B/row
constexpr int V9_Q6_FD_HALF_SBS = V9_SB_PER_ROW / 2;  // 10 superblocks/half
static_assert(V9_SB_Q6_V4_BYTES == 208, "v9 fd INT6 superblock must be 208 B");
static_assert(V9_ROW_Q6_V4_BYTES == 4160, "v9 fd INT6 row must be 4160 B");
static_assert(V9_SB_Q6_V4_BYTES % 16 == 0, "v9 fd INT6 sb must be 16 B aligned");
static_assert(V9_ROW_Q6_V4_BYTES % 16 == 0, "v9 fd INT6 row must be 16 B aligned");

// Decode one lane's (lo32, hi16) from a 208 B superblock.  Lanes s in {0, 3,
// 6} of each 8-lane sub-group load one uint4 each (3 x uint4 = 48 B = 64 x 6
// bits), and every lane reconstructs its own 48 bits via warp shuffles.
__device__ __forceinline__ void hier_v9_q6_v4_decode_lane(
    const uint8_t* __restrict__ sb, int lane, uint32_t& lo_out,
    uint16_t& hi_out) {
  const int g = lane >> 3;
  const int s = lane & 7;
  const int base = lane & ~7;
  const int ci = (s == 0) ? 0 : ((s == 3) ? 1 : ((s == 6) ? 2 : -1));
  uint4 c = make_uint4(0u, 0u, 0u, 0u);
  if (ci >= 0) {
    c = reinterpret_cast<const uint4*>(sb)[g * 3 + ci];
  }
  uint32_t lo = 0u;
  uint32_t hi = 0u;
  {
    const uint32_t w0 = __shfl_sync(0xffffffffu, c.x, base + 0);
    const uint32_t w1 = __shfl_sync(0xffffffffu, c.y, base + 0);
    const uint32_t w2 = __shfl_sync(0xffffffffu, c.z, base + 0);
    const uint32_t w3 = __shfl_sync(0xffffffffu, c.w, base + 0);
    if (s == 0) {
      lo = w0;
      hi = w1 & 0xffffu;
    } else if (s == 1) {
      lo = (w1 >> 16) | ((w2 & 0xffffu) << 16);
      hi = w2 >> 16;
    } else if (s == 2) {
      lo = w3;
    }
  }
  {
    const uint32_t w4 = __shfl_sync(0xffffffffu, c.x, base + 3);
    const uint32_t w5 = __shfl_sync(0xffffffffu, c.y, base + 3);
    const uint32_t w6 = __shfl_sync(0xffffffffu, c.z, base + 3);
    const uint32_t w7 = __shfl_sync(0xffffffffu, c.w, base + 3);
    if (s == 2) {
      hi = w4 & 0xffffu;
    } else if (s == 3) {
      lo = (w4 >> 16) | ((w5 & 0xffffu) << 16);
      hi = w5 >> 16;
    } else if (s == 4) {
      lo = w6;
      hi = w7 & 0xffffu;
    } else if (s == 5) {
      lo = w7 >> 16;
    }
  }
  {
    const uint32_t w8 = __shfl_sync(0xffffffffu, c.x, base + 6);
    const uint32_t w9 = __shfl_sync(0xffffffffu, c.y, base + 6);
    const uint32_t w10 = __shfl_sync(0xffffffffu, c.z, base + 6);
    const uint32_t w11 = __shfl_sync(0xffffffffu, c.w, base + 6);
    if (s == 5) {
      lo |= (w8 & 0xffffu) << 16;
      hi = w8 >> 16;
    } else if (s == 6) {
      lo = w9;
      hi = w10 & 0xffffu;
    } else if (s == 7) {
      lo = (w10 >> 16) | ((w11 & 0xffffu) << 16);
      hi = w11 >> 16;
    }
  }
  lo_out = lo;
  hi_out = static_cast<uint16_t>(hi);
}

// Load the FP16 scale shared by this lane's 4-lane group from the 16-byte
// scale block at sb + 192 (1 x uint4, broadcast to the warp).
__device__ __forceinline__ float hier_v9_q6_v4_scale(
    const uint8_t* __restrict__ sb, int lane) {
  const uint4 sc4 = *reinterpret_cast<const uint4*>(sb + 192);
  const int widx = lane >> 3;
  const uint32_t word = (widx == 0) ? sc4.x
                      : ((widx == 1) ? sc4.y
                      : ((widx == 2) ? sc4.z : sc4.w));
  const int hsel = (lane >> 2) & 1;
  const uint32_t bits = hsel ? (word >> 16) : (word & 0xffffu);
  return __half2float(__ushort_as_half(static_cast<uint16_t>(bits)));
}

// Sum v + vp in FP32, quantize per 4-lane group (1 FP16 scale / 32 elements)
// and stage the 8-lane 3 x uint4 packed data + 1 x uint4 of 8 scales (13
// contiguous uint4 = 208 B) in per-warp SMEM `s_pk`, then coalesce to both
// my_host (`h_sb`, one 13-lane st_cg_16 burst) and local_q_scratch (`l_sb`).
__device__ __forceinline__ void hier_v9_q6_v4_encode_store(
    const Vec<__nv_bfloat16, 8>& v, const Vec<__nv_bfloat16, 8>& vp,
    uint8_t* __restrict__ h_sb, uint8_t* __restrict__ l_sb, int lane,
    uint4* __restrict__ s_pk) {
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
  const float amax_c = fminf(amax, 65504.0f * 31.0f);
  const bool live = amax_c > 1e-12f;
  const float inv_sc = live ? (31.0f / amax_c) : 0.0f;
  const uint32_t sc_u = static_cast<uint32_t>(
      __half_as_ushort(__float2half(live ? (amax_c / 31.0f) : 0.0f)));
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
    lo = u0 | (u1 << 6) | (u2 << 12) | (u3 << 18) | (u4 << 24) |
         ((u5 & 3u) << 30);
    hi_u32 = (u5 >> 2) | (u6 << 4) | (u7 << 10);
  }
  const uint32_t hi16 = hi_u32 & 0xffffu;
  const int g = lane >> 3;
  const int s = lane & 7;
  const int base = lane & ~7;

  // Chunk 0 (uint4 #0, bytes 0..15): packed by lane s == 0.
  {
    const uint32_t lo1 = __shfl_sync(0xffffffffu, lo, base + 1);
    const uint32_t hi1 = __shfl_sync(0xffffffffu, hi16, base + 1);
    const uint32_t lo2 = __shfl_sync(0xffffffffu, lo, base + 2);
    if (s == 0) {
      const uint4 pk = make_uint4(lo, hi16 | (lo1 << 16),
                                  (lo1 >> 16) | (hi1 << 16), lo2);
      s_pk[g * 3 + 0] = pk;
    }
  }
  // Chunk 1 (uint4 #1, bytes 16..31): packed by lane s == 3.
  {
    const uint32_t hi2 = __shfl_sync(0xffffffffu, hi16, base + 2);
    const uint32_t lo4 = __shfl_sync(0xffffffffu, lo, base + 4);
    const uint32_t hi4 = __shfl_sync(0xffffffffu, hi16, base + 4);
    const uint32_t lo5 = __shfl_sync(0xffffffffu, lo, base + 5);
    if (s == 3) {
      const uint4 pk = make_uint4(
          hi2 | (lo << 16), (lo >> 16) | (hi16 << 16), lo4,
          hi4 | ((lo5 & 0xffffu) << 16));
      s_pk[g * 3 + 1] = pk;
    }
  }
  // Chunk 2 (uint4 #2, bytes 32..47): packed by lane s == 6.
  {
    const uint32_t lo5b = __shfl_sync(0xffffffffu, lo, base + 5);
    const uint32_t hi5b = __shfl_sync(0xffffffffu, hi16, base + 5);
    const uint32_t lo7 = __shfl_sync(0xffffffffu, lo, base + 7);
    const uint32_t hi7 = __shfl_sync(0xffffffffu, hi16, base + 7);
    if (s == 6) {
      const uint4 pk = make_uint4(
          (lo5b >> 16) | (hi5b << 16), lo, hi16 | (lo7 << 16),
          (lo7 >> 16) | (hi7 << 16));
      s_pk[g * 3 + 2] = pk;
    }
  }
  // Scales: 8 FP16 values at lane indices {0,4,8,...,28}, packed by lane 0 as
  // one uint4 at sb + 192.
  const uint32_t sc0 = __shfl_sync(0xffffffffu, sc_u, 0);
  const uint32_t sc1 = __shfl_sync(0xffffffffu, sc_u, 4);
  const uint32_t sc2 = __shfl_sync(0xffffffffu, sc_u, 8);
  const uint32_t sc3 = __shfl_sync(0xffffffffu, sc_u, 12);
  const uint32_t sc4 = __shfl_sync(0xffffffffu, sc_u, 16);
  const uint32_t sc5 = __shfl_sync(0xffffffffu, sc_u, 20);
  const uint32_t sc6 = __shfl_sync(0xffffffffu, sc_u, 24);
  const uint32_t sc7 = __shfl_sync(0xffffffffu, sc_u, 28);
  if (lane == 0) {
    const uint4 pk = make_uint4(sc0 | (sc1 << 16), sc2 | (sc3 << 16),
                                sc4 | (sc5 << 16), sc6 | (sc7 << 16));
    s_pk[12] = pk;
  }
  __syncwarp();
  if (lane < 13) {
    const uint4 pk = s_pk[lane];
    st_cg_16(reinterpret_cast<uint4*>(h_sb) + lane, pk);
    reinterpret_cast<uint4*>(l_sb)[lane] = pk;
  }
}

__device__ __forceinline__ void hier_v9_fd_tile_range(
    int T, int t, int& rr, int& h_lo, int& h_hi) {
  if (T == 2) {
    rr = 0;
    h_lo = t;
    h_hi = t + 1;
  } else if (T == 4) {
    rr = t >> 1;
    h_lo = t & 1;
    h_hi = h_lo + 1;
  } else {
    rr = t;
    h_lo = 0;
    h_hi = 2;
  }
}

template <bool kFinalize>
__global__ void __launch_bounds__(V9_UNITS, 1)
hier_v9_h1_int6_fd_post_collapse(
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
    uint8_t* __restrict__ local_q_scratch,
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
    int nrows) {
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int u = tid;

  const uint32_t gen = seq_h12[b] + 1u;
  // `seq_h1_fd` (hier_striped_int8_fd_v7) stays < 0x80000000u, so setting
  // bit 31 keeps our h1_fd_ch0/ch1 flags in a disjoint generation space.
  const uint32_t fd_gen = gen | 0x80000000u;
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
  Vec<__nv_bfloat16, 8>* dst_out =
      reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
          peer_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);
  Vec<__nv_bfloat16, 8>* src_out =
      reinterpret_cast<Vec<__nv_bfloat16, 8>*>(
          local_ipc + ipc_h1_base + static_cast<int64_t>(2 + p) * ipc_slot_bytes);

  __shared__ int aborted;
  __shared__ uint32_t local_tile_done[MAX_FD_TILES];
  __shared__ float s_sums[V9_WARPS];
  __shared__ uint4 s_tx_pk[10][13];
  if (tid == 0) aborted = 0;
  if (tid < MAX_FD_TILES) local_tile_done[tid] = 0;
  __syncthreads();

  // Phase 1: NVLink RS, all 20 warps push the partner channel's rows.
  for (int t = pt_lo; t < pt_hi; ++t) {
    const int64_t r = static_cast<int64_t>(pt_base + t);
    const Vec<__nv_bfloat16, 8> v =
        hier_v9_sublayer<kFinalize>(sublayer, route_w, shared, r, u);
    st_cg_16(&peer_slot[r * V9_UNITS + u], v);
  }
  __syncthreads();
  if (tid == 0) {
    st_rel(&ph->rs_ready[p][b].v, gen);
    if (spin_eq_tight(&lh->rs_ready[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_all(seq_h12, b, nb, tid, gen);
    return;
  }

  // Phase 2+3: warp-specialized full-duplex PCIe TX/RX.
  const int my_cnt_b = (my_hi > my_lo) ? (my_hi - my_lo) : 0;
  const int T = (my_cnt_b == 0) ? 0
              : ((my_cnt_b == 1) ? 2 : ((my_cnt_b == 2) ? 4 : 3));
  if (tid < 320) {
    const int pwarp = tid >> 5;
    const int tlane = tid & 31;
    for (int t = 0; t < T; ++t) {
      int rr, h_lo, h_hi;
      hier_v9_fd_tile_range(T, t, rr, h_lo, h_hi);
      const int64_t r = static_cast<int64_t>(my_base + my_lo + rr);
      for (int h = h_lo; h < h_hi; ++h) {
        const int sb = h * V9_Q6_FD_HALF_SBS + pwarp;
        const int unit_u = sb * 32 + tlane;
        const Vec<__nv_bfloat16, 8> v =
            hier_v9_sublayer<kFinalize>(sublayer, route_w, shared, r, unit_u);
        const Vec<__nv_bfloat16, 8> vp =
            local_slot[r * V9_UNITS + unit_u];
        const int64_t sb_off =
            r * V9_ROW_Q6_V4_BYTES +
            static_cast<int64_t>(sb) * V9_SB_Q6_V4_BYTES;
        hier_v9_q6_v4_encode_store(v, vp, my_qh + sb_off,
                                    local_q_scratch + sb_off, tlane,
                                    &s_tx_pk[pwarp][0]);
      }
      asm volatile("bar.sync 1, 320;" ::: "memory");
      if (tid == 0) {
        __threadfence_block();
        st_rel_cta_shared(&local_tile_done[t], 1u);
        Flag* mf = is_ch0 ? &mhh->h1_fd_ch0[p][b][t]
                          : &mhh->h1_fd_ch1[p][b][t];
        st_rel(&mf->v, fd_gen);
      }
    }
  } else {
    const int ctid = tid - 320;
    const int cwarp = ctid >> 5;
    const int clane = ctid & 31;
    for (int t = 0; t < T; ++t) {
      if (ctid == 0) {
        Flag* pf = is_ch0 ? &phh->h1_fd_ch0[p][b][t]
                          : &phh->h1_fd_ch1[p][b][t];
        if (spin_eq(&pf->v, fd_gen, spin_cycles)) aborted = 1;
        while (!aborted && ld_acq_cta_shared(&local_tile_done[t]) == 0u) {}
      }
      asm volatile("bar.sync 2, 320;" ::: "memory");
      if (aborted) break;
      int rr, h_lo, h_hi;
      hier_v9_fd_tile_range(T, t, rr, h_lo, h_hi);
      const int64_t r = static_cast<int64_t>(my_base + my_lo + rr);
      const int64_t row_off = r * V9_ROW_Q6_V4_BYTES;
      for (int h = h_lo; h < h_hi; ++h) {
        const int sb = h * V9_Q6_FD_HALF_SBS + cwarp;
        const int64_t sb_off =
            row_off + static_cast<int64_t>(sb) * V9_SB_Q6_V4_BYTES;
        const uint8_t* p_sb = peer_qh + sb_off;
        const uint8_t* l_sb = local_q_scratch + sb_off;
        uint32_t plo, llo;
        uint16_t phi, lhi;
        hier_v9_q6_v4_decode_lane(p_sb, clane, plo, phi);
        hier_v9_q6_v4_decode_lane(l_sb, clane, llo, lhi);
        const float psc = hier_v9_q6_v4_scale(p_sb, clane);
        const float lsc = hier_v9_q6_v4_scale(l_sb, clane);
        const Vec<__nv_bfloat16, 8> pv = hier_v9_q6_dequant(plo, phi, psc);
        const Vec<__nv_bfloat16, 8> sq = hier_v9_q6_dequant(llo, lhi, lsc);
        Vec<__nv_bfloat16, 8> tv;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float mine = up(sq.d[e]);
          const float peer = up(pv.d[e]);
          const float tot = (island == 0) ? (mine + peer) : (peer + mine);
          down(tot, &tv.d[e]);
        }
        const int64_t unit = r * V9_UNITS + sb * 32 + clane;
        st_cg_16(&dst_out[unit], tv);
        src_out[unit] = tv;
      }
    }
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_all(seq_h12, b, nb, tid, gen);
    return;
  }

  // Phase 4: signal v9_ag early, run my rows' epilogue while the peer reads
  // our dst_out, then wait on v9_ag and run pt rows from local IPC.
  if (tid == 0) st_rel(&ph->v9_ag[p][b].v, gen);

  for (int t = my_lo; t < my_hi; ++t) {
    const int64_t r = static_cast<int64_t>(my_base + t);
    const Vec<__nv_bfloat16, 8> tv = src_out[r * V9_UNITS + u];
    float xf[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) xf[e] = up(tv.d[e]);
    hier_v9_epilogue(post_mix, comb_mix, pre_mix, residual, norm_weight,
                     streams, layer_input, aux, r, u, norm_eps, xf, s_sums);
  }
  __syncthreads();
  if (tid == 0) {
    if (spin_eq_tight(&lh->v9_ag[p][b].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(mhh, rank, gen);
    advance_seq_all(seq_h12, b, nb, tid, gen);
    return;
  }
  for (int t = pt_lo; t < pt_hi; ++t) {
    const int64_t r = static_cast<int64_t>(pt_base + t);
    const Vec<__nv_bfloat16, 8> tv = src_out[r * V9_UNITS + u];
    float xf[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) xf[e] = up(tv.d[e]);
    hier_v9_epilogue(post_mix, comb_mix, pre_mix, residual, norm_weight,
                     streams, layer_input, aux, r, u, norm_eps, xf, s_sums);
  }
  advance_seq_all(seq_h12, b, nb, tid, gen);
}'''

HOST_LAUNCHERS_BODY = r'''void launch_hier_v9_int6_fd_post_collapse(
    at::Tensor x, at::Tensor residual, at::Tensor post_mix,
    at::Tensor comb_mix, int64_t pre_ptr, at::Tensor norm_weight,
    at::Tensor streams, at::Tensor layer_input, int64_t aux_ptr,
    int64_t local_ipc, int64_t peer_ipc, int64_t my_host_dev,
    int64_t peer_host_dev, at::Tensor seq_h12, int64_t rank,
    int64_t ipc_h1_base, int64_t ipc_slot_bytes, int64_t h1_base_off,
    int64_t h1_slot_bytes, double norm_eps, int64_t spin_cycles,
    at::Tensor local_q_scratch) {
  hier_v9_check_bf16_hidden(x, "hier v9 fd int6 x");
  hier_v9_check_bf16_hidden(residual, "hier v9 fd int6 residual");
  hier_v9_check_bf16_hidden(norm_weight, "hier v9 fd int6 norm_weight");
  hier_v9_check_bf16_hidden(streams, "hier v9 fd int6 streams");
  hier_v9_check_bf16_hidden(layer_input, "hier v9 fd int6 layer_input");
  hier_v9_check_tensor(post_mix, "hier v9 fd int6 post_mix");
  hier_v9_check_tensor(comb_mix, "hier v9 fd int6 comb_mix");
  hier_v9_check_tensor(seq_h12, "hier v9 fd int6 seq_h12");
  const int64_t rows = x.size(0);
  TORCH_CHECK(rows >= 1 && rows <= hiernv12::V9_CAPACITY,
              "hier v9 fd int6 rows out of range: ", rows);
  TORCH_CHECK(seq_h12.numel() >= hiernv12::MAX_BLOCKS,
              "hier v9 fd int6 seq_h12 too small");
  TORCH_CHECK(local_q_scratch.is_cuda() && local_q_scratch.is_contiguous(),
              "hier v9 fd int6 local_q_scratch must be CUDA contiguous");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(local_q_scratch.data_ptr()) & 15) == 0,
              "hier v9 fd int6 local_q_scratch must be 16-byte aligned");
  TORCH_CHECK(local_q_scratch.numel() * local_q_scratch.element_size() >=
                  rows * hiernv12::V9_ROW_Q6_V4_BYTES,
              "hier v9 fd int6 local_q_scratch too small: need ",
              rows * hiernv12::V9_ROW_Q6_V4_BYTES);
  TORCH_CHECK(rows * hiernv12::V9_ROW_Q6_V4_BYTES <= h1_slot_bytes,
              "hier v9 fd int6 rows exceed h1 slot");
  TORCH_CHECK(rows * hiernv12::V9_ROW_BYTES <= ipc_slot_bytes,
              "hier v9 fd int6 rows exceed ipc slot");
  const int m_ch0 = static_cast<int>((rows + 1) / 2);
  const int m_ch1 = static_cast<int>(rows) - m_ch0;
  const int half_max = (m_ch0 > m_ch1) ? m_ch0 : m_ch1;
  const int nb = (half_max < hiernv12::MAX_BLOCKS)
                     ? half_max : hiernv12::MAX_BLOCKS;
  TORCH_CHECK((half_max + nb - 1) / nb <= 3,
              "hier v9 fd int6 supports <= 3 rows per CTA");
  auto stream = c10::cuda::getCurrentCUDAStream();
  hiernv12::hier_v9_h1_int6_fd_post_collapse<false>
      <<<nb, hiernv12::V9_UNITS, 0, stream>>>(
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
      reinterpret_cast<uint8_t*>(local_q_scratch.data_ptr()),
      reinterpret_cast<uint8_t*>(local_ipc),
      reinterpret_cast<uint8_t*>(peer_ipc),
      reinterpret_cast<uint8_t*>(my_host_dev),
      reinterpret_cast<uint8_t*>(peer_host_dev),
      reinterpret_cast<uint32_t*>(seq_h12.data_ptr()),
      static_cast<int>(rank), ipc_h1_base, ipc_slot_bytes, h1_base_off,
      h1_slot_bytes, static_cast<float>(norm_eps),
      static_cast<unsigned long long>(spin_cycles), static_cast<int>(rows));
  CUDA_CHECK(cudaGetLastError());
}

void launch_hier_v9_int6_fd_finalize(
    at::Tensor routes, at::Tensor route_weights, at::Tensor shared,
    at::Tensor residual, at::Tensor post_mix, at::Tensor comb_mix,
    int64_t pre_ptr, at::Tensor norm_weight, at::Tensor streams,
    at::Tensor layer_input, int64_t aux_ptr, int64_t local_ipc,
    int64_t peer_ipc, int64_t my_host_dev, int64_t peer_host_dev,
    at::Tensor seq_h12, int64_t rank, int64_t ipc_h1_base,
    int64_t ipc_slot_bytes, int64_t h1_base_off, int64_t h1_slot_bytes,
    double norm_eps, int64_t spin_cycles, at::Tensor local_q_scratch) {
  hier_v9_check_bf16_hidden(routes, "hier v9 fd int6 routes");
  hier_v9_check_tensor(route_weights, "hier v9 fd int6 route_weights");
  hier_v9_check_bf16_hidden(shared, "hier v9 fd int6 shared");
  hier_v9_check_bf16_hidden(residual, "hier v9 fd int6 residual");
  hier_v9_check_bf16_hidden(norm_weight, "hier v9 fd int6 norm_weight");
  hier_v9_check_bf16_hidden(streams, "hier v9 fd int6 streams");
  hier_v9_check_bf16_hidden(layer_input, "hier v9 fd int6 layer_input");
  hier_v9_check_tensor(post_mix, "hier v9 fd int6 post_mix");
  hier_v9_check_tensor(comb_mix, "hier v9 fd int6 comb_mix");
  hier_v9_check_tensor(seq_h12, "hier v9 fd int6 seq_h12");
  const int64_t rows = shared.size(0);
  TORCH_CHECK(rows >= 1 && rows <= hiernv12::V9_CAPACITY,
              "hier v9 fd int6 rows out of range: ", rows);
  TORCH_CHECK(seq_h12.numel() >= hiernv12::MAX_BLOCKS,
              "hier v9 fd int6 seq_h12 too small");
  TORCH_CHECK(local_q_scratch.is_cuda() && local_q_scratch.is_contiguous(),
              "hier v9 fd int6 local_q_scratch must be CUDA contiguous");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(local_q_scratch.data_ptr()) & 15) == 0,
              "hier v9 fd int6 local_q_scratch must be 16-byte aligned");
  TORCH_CHECK(local_q_scratch.numel() * local_q_scratch.element_size() >=
                  rows * hiernv12::V9_ROW_Q6_V4_BYTES,
              "hier v9 fd int6 local_q_scratch too small: need ",
              rows * hiernv12::V9_ROW_Q6_V4_BYTES);
  TORCH_CHECK(rows * hiernv12::V9_ROW_Q6_V4_BYTES <= h1_slot_bytes,
              "hier v9 fd int6 rows exceed h1 slot");
  TORCH_CHECK(rows * hiernv12::V9_ROW_BYTES <= ipc_slot_bytes,
              "hier v9 fd int6 rows exceed ipc slot");
  const int m_ch0 = static_cast<int>((rows + 1) / 2);
  const int m_ch1 = static_cast<int>(rows) - m_ch0;
  const int half_max = (m_ch0 > m_ch1) ? m_ch0 : m_ch1;
  const int nb = (half_max < hiernv12::MAX_BLOCKS)
                     ? half_max : hiernv12::MAX_BLOCKS;
  TORCH_CHECK((half_max + nb - 1) / nb <= 3,
              "hier v9 fd int6 supports <= 3 rows per CTA");
  auto stream = c10::cuda::getCurrentCUDAStream();
  hiernv12::hier_v9_h1_int6_fd_post_collapse<true>
      <<<nb, hiernv12::V9_UNITS, 0, stream>>>(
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
      reinterpret_cast<uint8_t*>(local_q_scratch.data_ptr()),
      reinterpret_cast<uint8_t*>(local_ipc),
      reinterpret_cast<uint8_t*>(peer_ipc),
      reinterpret_cast<uint8_t*>(my_host_dev),
      reinterpret_cast<uint8_t*>(peer_host_dev),
      reinterpret_cast<uint32_t*>(seq_h12.data_ptr()),
      static_cast<int>(rank), ipc_h1_base, ipc_slot_bytes, h1_base_off,
      h1_slot_bytes, static_cast<float>(norm_eps),
      static_cast<unsigned long long>(spin_cycles), static_cast<int>(rows));
  CUDA_CHECK(cudaGetLastError());
}'''

HOST_PYBIND_BODY = r'''m.def("launch_hier_v9_int6_fd_post_collapse",
      &launch_hier_v9_int6_fd_post_collapse);
m.def("launch_hier_v9_int6_fd_finalize",
      &launch_hier_v9_int6_fd_finalize);'''

HOST_INIT_ENV_BODY = '''# HIER_V9_FD full-duplex 16-byte INT6 v9 collective (safe opt-in default 0).
# Runtime gate reads VLLM_HIER_V9_INT6_FD directly so env toggles stay live.
self.hier_v9_int6_fd_min_rows = max(
    1, min(192, int(os.environ.get("VLLM_HIER_V9_INT6_FD_MIN_ROWS", "48")))
)'''

HOST_V9_FD_GATE_BODY = '''_fd_active = False
if (
    family != 1
    and _ar_dt == "int6"
    and os.environ.get("VLLM_HIER_V9_INT6_FD", "0").strip() == "1"
    and int(rows) >= int(self.hier_v9_int6_fd_min_rows)
):
    local_q_scratch = self._hier_my_slice
    assert local_q_scratch.numel() * local_q_scratch.element_size() >= int(rows) * 4160, (
        f"HierNv12 v9 FD local_q_scratch "
        f"{int(local_q_scratch.numel() * local_q_scratch.element_size())} B < "
        f"{int(rows) * 4160} B"
    )
    assert (local_q_scratch.data_ptr() % 16) == 0, (
        "HierNv12 v9 FD local_q_scratch must be 16-byte aligned"
    )
    launch = (
        self.mod.launch_hier_v9_int6_fd_finalize
        if finalize
        else self.mod.launch_hier_v9_int6_fd_post_collapse
    )
    _fd_active = True'''

HOST_V9_FD_TAIL_BODY = '''if _fd_active:
    tail = tail + (self._hier_my_slice,)'''


def patch_host_text(text: str) -> str:
    """Patch host_shm_all_reduce.py; idempotent and marker-delimited."""
    markers = _find_markers(text, HOST_REGIONS)

    text = _apply_insert(
        text, markers, "kernels", "//",
        "}  // namespace hiernv12\n",
        HOST_KERNELS_BODY, "", after=False,
    )
    markers = _find_markers(text, HOST_REGIONS)
    text = _apply_insert(
        text, markers, "launchers", "//",
        'PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n'
        '  m.def("err_offset", &err_offset);\n',
        HOST_LAUNCHERS_BODY, "", after=False,
    )
    markers = _find_markers(text, HOST_REGIONS)
    text = _apply_insert(
        text, markers, "pybind", "//",
        '  m.def("launch_hier_v9_int6_finalize", '
        '&launch_hier_v9_int6_finalize);\n',
        HOST_PYBIND_BODY, "  ", after=True,
    )
    markers = _find_markers(text, HOST_REGIONS)
    text = _apply_insert(
        text, markers, "init_env", "#",
        "            self.hier_v9_bf16_max_rows = max(\n"
        "                1, min(self.hier_v9_bf16_max_rows, MAX_BLOCKS)\n"
        "            )\n",
        HOST_INIT_ENV_BODY, "            ", after=True,
    )
    markers = _find_markers(text, HOST_REGIONS)
    text = _apply_insert(
        text, markers, "v9_fd_gate", "#",
        "        tail = (\n            residual,\n            post,\n",
        HOST_V9_FD_GATE_BODY, "        ", after=False,
    )
    markers = _find_markers(text, HOST_REGIONS)
    _tail_anchor = (
        "        if finalize:\n"
        "            launch(routes, route_weights, shared, *tail, *_coal_v2_extra)\n"
        if "            launch(routes, route_weights, shared, *tail, *_coal_v2_extra)\n" in text
        else "        if finalize:\n"
        "            launch(routes, route_weights, shared, *tail)\n"
    )
    text = _apply_insert(
        text, markers, "v9_fd_tail", "#",
        _tail_anchor,
        HOST_V9_FD_TAIL_BODY, "        ", after=False,
    )
    return text


def _compile_check_text(text: str, path_name: str) -> None:
    with tempfile.TemporaryDirectory() as td:
        py_path = Path(td) / "candidate.py"
        py_path.write_text(text, encoding="utf-8")
        py_compile.compile(str(py_path), doraise=True)


def apply_text_to_file(path: Path, text: str, dry_run: bool) -> bool:
    if dry_run:
        _compile_check_text(text, path.name)
        return False
    old_mode = path.stat().st_mode & 0o777
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        tmp.write_text(text, encoding="utf-8")
        os.chmod(tmp, old_mode)
        _compile_check_text(text, path.name)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return True


def process_file(
    path: Path,
    *,
    check: bool = False,
    dry_run: bool = False,
) -> bool:
    """Process one overlay file. Returns True iff it changed."""
    if not path.is_file():
        raise PatchError(f"missing overlay file: {path}")
    original = path.read_text(encoding="utf-8")
    patched = patch_host_text(original)
    if check:
        if patched != original:
            raise PatchError(f"{path} is not up to date with {TAG}")
        return False
    if patched == original:
        return False
    apply_text_to_file(path, patched, dry_run)
    return True


def resolve_targets(overlays_dir: str | None) -> list[Path]:
    base = (
        Path(overlays_dir)
        if overlays_dir
        else (
            Path(__file__).resolve().parent.parent / "overlays-1214"
            if (Path(__file__).resolve().parent.parent / "overlays-1214").is_dir()
            else Path(__file__).resolve().parent.parent / "overlays"
        )
    )
    return [base / HOST_NAME]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Apply {TAG} overlay patch")
    parser.add_argument("targets", nargs="*", help="override target file paths")
    parser.add_argument("--overlays-dir", default=None)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    try:
        if args.targets:
            paths = [Path(raw) for raw in args.targets]
        else:
            paths = resolve_targets(args.overlays_dir)
        changed = 0
        for path in paths:
            if process_file(path, check=args.check, dry_run=args.dry_run):
                changed += 1
        if args.check:
            print(f"{TAG}: check passed ({len(paths)} file(s) up to date)")
        elif args.dry_run:
            print(f"{TAG}: dry-run compile passed ({len(paths)} file(s))")
        else:
            print(f"{TAG}: patched {changed}/{len(paths)} file(s) (idempotent)")
        return 0
    except (PatchError, py_compile.PyCompileError) as exc:
        print(f"{TAG}: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
