#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent, fail-closed overlay patcher for the HierNv12 v9 extensions.

Adds two zero-VRAM, zero-spill SM80 decode extensions to
`overlays-1214/host_shm_all_reduce.py` and wires the second into
`overlays-1214/ampere_indexer.py`:

  * Track #3: `hier_ag_h1_4<kInPlace, kSideBySide>` -- a single-kernel,
    zero-stream-fork AllGather for payloads <= 128 KiB/rank (ping-pong flags
    in the existing headers, 4 x 128 KiB sub-slots carved at the base of the
    existing ag_dma IPC/host regions, dedicated `_hier_seq_ag_h1` counters),
    plus `HierNv12AmpereAllGather` implementing the `supports(local, out)` /
    `__call__(local, out)` / `gather_columns(local)` surface used by
    `ampere_indexer.py`.
  * Track #5a: `hier_v9_flat_int6_post_collapse<kFinalize>` -- the 2-barrier
    6-bit packed AR + PostCollapse + RMSNorm kernel for M=2..6 rows (208 B
    superblock, 4,160 B/row vs 10,240 B/row, -59.4% cross-QPI bytes), gated
    by `VLLM_HIER_V9_FLAT_INT6` (default "1") when `ar_dtype == "int6"`.
    M=1 stays on the lossless BF16 `flat_post_collapse`.

Usage:
    python3 opt20pct/patch_hier_v9_ext.py --overlays-dir overlays-1214
    python3 opt20pct/patch_hier_v9_ext.py --overlays-dir overlays-1214 --dry-run
    python3 opt20pct/patch_hier_v9_ext.py --overlays-dir overlays-1214 --check
    python3 opt20pct/patch_hier_v9_ext.py --overlays-dir overlays-1214 --only host_shm
    python3 opt20pct/patch_hier_v9_ext.py path/to/host_shm_all_reduce.py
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

TAG = "HIER_V9_EXT"
HOST_NAME = "host_shm_all_reduce.py"
INDEXER_NAME = "ampere_indexer.py"

HOST_REGIONS = (
    "ipc_flags",
    "host_flags",
    "kernels",
    "launchers",
    "pybind",
    "ipc_h1_layout",
    "host_h1_layout",
    "ag_h1_env",
    "ag_h1_seq",
    "ag_h1_route",
    "ag_h1_class",
    "as_ampere_all_gather",
    "v9_flat_int6_gate",
)
INDEXER_REGIONS = ("ampere_helper", "ampere_init", "ampere_lazy")

_MARKER_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<prefix>#|//)[ \t]*"
    r"(?P<direction>>>>|<<<)[ \t]*HIER_V9_EXT:(?P<name>[A-Za-z0-9_]+)[ \t]+"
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
        if line:
            lines.append(indent + line)
        else:
            lines.append("")
    return "\n".join(
        [_marker(prefix, name, "BEGIN", indent), *lines, _marker(prefix, name, "END", indent)]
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
        raise PatchError(f"unknown HIER_V9_EXT marker region(s): {sorted(unknown)}")
    result = {}
    for name in allowed:
        info = found.get(name)
        if not info or (not info["BEGIN"] and not info["END"]):
            continue
        if len(info["BEGIN"]) > 1 or len(info["END"]) > 1:
            raise PatchError(
                f"duplicate HIER_V9_EXT markers for {name}: "
                f"{len(info['BEGIN'])} BEGIN / {len(info['END'])} END"
            )
        if len(info["BEGIN"]) != 1 or len(info["END"]) != 1:
            raise PatchError(
                f"half-present HIER_V9_EXT markers for {name}: "
                f"{len(info['BEGIN'])} BEGIN / {len(info['END'])} END"
            )
        b = info["BEGIN"][0]
        e = info["END"][0]
        if b.start() > e.start():
            raise PatchError(f"reversed HIER_V9_EXT markers for {name}")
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
        raise PatchError(f"anchor for {what} not found: {anchor[:60]!r}")
    if count > 1:
        raise PatchError(f"anchor for {what} is not unique ({count}x): {anchor[:60]!r}")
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


def _apply_replace_line(
    text: str,
    markers,
    name: str,
    prefix: str,
    anchor_line: str,
    body: str,
    indent: str,
) -> str:
    """Replace one unique anchor line with a marked block (idempotent)."""
    block = _block(name, prefix, body, indent)
    if name in markers:
        return _replace_marked(text, block, markers[name])
    idx = _unique_anchor(text, anchor_line, name)
    return text[:idx] + block + "\n" + text[idx + len(anchor_line):]


def _apply_replace_function(
    text: str,
    markers,
    name: str,
    prefix: str,
    start_anchor: str,
    end_anchor: str,
    body: str,
    indent: str = "",
) -> str:
    block = _block(name, prefix, body, indent)
    if name in markers:
        return _replace_marked(text, block, markers[name])
    start = _unique_anchor(text, start_anchor, name)
    end = _unique_anchor(text, end_anchor, name + "_end")
    if end <= start:
        raise PatchError(f"reversed anchors for {name}")
    return text[:start] + block + "\n\n" + text[end:]


# ---------------------------------------------------------------------------
# HostShmAllreduce CUDA patches
# ---------------------------------------------------------------------------
HOST_IPC_FLAGS_BODY = """// Track #3: zero-VRAM ag_h1 ping-pong interval banks (added after v9_ag).
Flag ag_h1_nv12[2][MAX_BLOCKS];
Flag ag_h1_done[2][MAX_BLOCKS];"""

HOST_HOST_FLAGS_BODY = """// Track #3: ag_h1 cross-island same-channel host barrier banks.
// Placed after all existing fields so err[4] and other offsets are unchanged.
Flag ag_h1_ch0[2][MAX_BLOCKS];
Flag ag_h1_ch1[2][MAX_BLOCKS];"""

HOST_KERNELS_BODY = r'''// =========================================================================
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
    unsigned long long spin_cycles) {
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
    advance_seq_all(seq_h12, b, nb, tid, gen);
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
    advance_seq_all(seq_h12, b, nb, tid, gen);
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
  advance_seq_all(seq_h12, b, nb, tid, gen);
}
'''

HOST_LAUNCHERS_BODY = '''void launch_ag_h1(at::Tensor inp, at::Tensor out,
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
      static_cast<float>(norm_eps), static_cast<unsigned long long>(spin_cycles));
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
      static_cast<float>(norm_eps), static_cast<unsigned long long>(spin_cycles));
  CUDA_CHECK(cudaGetLastError());
}
'''

HOST_PYBIND_BODY = '''m.def("launch_ag_h1", &launch_ag_h1);
m.def("launch_hier_v9_flat_int6_post_collapse",
      &launch_hier_v9_flat_int6_post_collapse);
m.def("launch_hier_v9_flat_int6_finalize",
      &launch_hier_v9_flat_int6_finalize);'''

HOST_IPC_H1_LAYOUT_BODY = """self.hier_ipc_ag_h1_base = self.hier_ipc_ag_dma_base + 4 * self.hier_ag_dma_slot_bytes
self.hier_ipc_total = self.hier_ipc_ag_h1_base + 4 * 131072"""

HOST_HOST_H1_LAYOUT_BODY = """self.hier_host_ag_h1_base = self.hier_host_ag_dma_base + 2 * self.hier_ag_dma_slot_bytes
self.hier_host_total = self.hier_host_ag_h1_base + 4 * 131072"""

HOST_AG_H1_ENV_BODY = '''# Track #3: zero-fork <=128 KiB all-gather (reuses ag_dma slots).
self.hier_ag_h1 = os.environ.get("VLLM_HIER_AG_H1", "1").strip() != "0"
self.hier_ag_h1_max = min(
    131072,
    int(self.hier_ag_dma_slot_bytes),
    int(os.environ.get("VLLM_HIER_AG_H1_MAX", "131072")),
)
self.hier_ag_h1_blocks = max(
    1, min(16, int(os.environ.get("VLLM_HIER_AG_H1_BLOCKS", "16")))
)'''

HOST_AG_H1_SEQ_BODY = '''self._hier_seq_ag_h1 = torch.zeros(
    MAX_BLOCKS, dtype=torch.int32, device=self.device
)'''

HOST_AG_H1_ROUTE_BODY = '''elif (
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
    )'''

HOST_AG_CLASS_BODY = '''class HierNv12AmpereAllGather:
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
        return out'''

HOST_AS_AMPERE_BODY = '''def as_ampere_all_gather(
    self, row_bytes: int, capacity: int, side_by_side: bool = False
) -> "HierNv12AmpereAllGather":
    """Zero-allocation in-place decode all-gather for payloads <= 128 KiB."""
    assert self._hier_mode and not self.disabled, (
        "HierNv12AmpereAllGather requires the hierarchical host-shm backend"
    )
    return HierNv12AmpereAllGather(
        self, row_bytes=row_bytes, capacity=capacity, side_by_side=side_by_side
    )'''

HOST_V9_FLAT_INT6_BODY = '''_ar_dt_flat = getattr(self, "_hier_v9_ar_dtype", None)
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
    )'''

AMPERE_HELPER_BODY = '''def _ensure_hier_ampere_all_gather(row_bytes: int, capacity: int) -> bool:
    """Lazily bind `HierNv12AmpereAllGather` when the host-shm backend is up.

    `model.py` skips `init_ampere_all_gather` when the HierNv12 v9 adapter is
    active, so the first `_gather_topk_shares` call opportunistically binds
    the zero-allocation adapter. Construction does no device allocation, so
    this stays CUDA-graph safe. Returns True iff a usable adapter is bound.
    """
    global _ampere_all_gather
    if _ampere_all_gather is not None:
        return True
    if os.environ.get("VLLM_HIER_AG_H1", "1").strip() == "0":
        return False
    try:
        group = get_tp_group()
        comm = getattr(group, "device_communicator", None)
        hostshm = getattr(comm, "hostshm_comm", None)
        if hostshm is None or getattr(hostshm, "disabled", True):
            return False
        if not getattr(hostshm, "_hier_mode", False):
            return False
        if not hasattr(hostshm, "as_ampere_all_gather"):
            return False
        adapter = hostshm.as_ampere_all_gather(
            row_bytes=int(row_bytes),
            capacity=int(capacity),
            side_by_side=False,
        )
    except Exception:
        return False
    if adapter is None or not getattr(adapter, "enabled", False):
        return False
    _ampere_all_gather = adapter
    return True'''

AMPERE_INIT_BODY = '''def init_ampere_all_gather(vllm_config: VllmConfig) -> None:
    """Build the row-sharded decode top-k all-gather.

    Prefer the zero-allocation HierNv12 `hier_ag_h1_4` adapter when the
    host-shm backend is available (the Dual-NV12 path where full-mesh
    `AmpereAllGather` is unavailable); otherwise use the stock Lamport
    `AmpereAllGather`.
    """
    global _ampere_all_gather
    from .all_gather import AmpereAllGather
    from .all_reduce import (
        MAX_ROWS,
        ampere_peer_topology,
        default_ampere_ag_capacity,
    )
    from .columns import _column_gather_max_row_bytes

    group = get_tp_group()
    row_bytes = int(vllm_config.model_config.hf_config.index_topk) * 4
    max_cg_rows = max(
        MAX_ROWS,
        int(vllm_config.compilation_config.max_cudagraph_capture_size or MAX_ROWS),
    )
    if _ensure_hier_ampere_all_gather(
        row_bytes,
        max(max_cg_rows, 131072 // max(row_bytes, 1)),
    ):
        return
    topo = ampere_peer_topology() or "pcie"
    max_row_bytes = _column_gather_max_row_bytes(topo)
    if max_row_bytes is not None and row_bytes > max_row_bytes:
        return
    share_cap = default_ampere_ag_capacity(
        topo, row_bytes, max_cg_rows // group.world_size
    )
    _ampere_all_gather = AmpereAllGather(
        group.device_group,
        row_bytes,
        share_cap,
        group.device,
    )'''

AMPERE_LAZY_BODY = '''if allow_inplace and _ampere_all_gather is None:
    _rb = int(topk_indices_buffer.shape[-1]) * int(topk_indices_buffer.element_size())
    _ensure_hier_ampere_all_gather(
        _rb,
        max(int(share_rows), 131072 // max(_rb, 1)),
    )'''


def patch_host_text(text: str) -> str:
    """Patch host_shm_all_reduce.py; idempotent and marker-delimited."""
    markers = _find_markers(text, HOST_REGIONS)

    text = _apply_insert(
        text, markers, "ipc_flags", "//",
        "  Flag v9_ag[2][MAX_BLOCKS];\n",
        HOST_IPC_FLAGS_BODY, "  ", after=True,
    )
    markers = _find_markers(text, HOST_REGIONS)
    text = _apply_insert(
        text, markers, "host_flags", "//",
        "  Flag flat_v8_arrive[2][16][4];\n",
        HOST_HOST_FLAGS_BODY, "  ", after=True,
    )
    markers = _find_markers(text, HOST_REGIONS)
    text = _apply_insert(
        text, markers, "kernels", "//",
        "}  // namespace hiernv12\n",
        HOST_KERNELS_BODY, "", after=False,
    )
    markers = _find_markers(text, HOST_REGIONS)
    text = _apply_insert(
        text, markers, "launchers", "//",
        'PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n  m.def("err_offset", &err_offset);\n',
        HOST_LAUNCHERS_BODY, "", after=False,
    )
    markers = _find_markers(text, HOST_REGIONS)
    text = _apply_insert(
        text, markers, "pybind", "//",
        '  m.def("launch_ag_dma", &launch_ag_dma);\n',
        HOST_PYBIND_BODY, "  ", after=True,
    )
    markers = _find_markers(text, HOST_REGIONS)
    text = _apply_replace_line(
        text, markers, "ipc_h1_layout", "#",
        "            self.hier_ipc_total = self.hier_ipc_ag_dma_base + 4 * self.hier_ag_dma_slot_bytes\n",
        HOST_IPC_H1_LAYOUT_BODY, "            ",
    )
    markers = _find_markers(text, HOST_REGIONS)
    text = _apply_replace_line(
        text, markers, "host_h1_layout", "#",
        "            self.hier_host_total = self.hier_host_ag_dma_base + 2 * self.hier_ag_dma_slot_bytes\n",
        HOST_HOST_H1_LAYOUT_BODY, "            ",
    )
    markers = _find_markers(text, HOST_REGIONS)
    text = _apply_insert(
        text, markers, "ag_h1_env", "#",
        "            self.hier_ag_dma_slot_bytes = _round_up(max(self.hier_ag_max, 4 * 1024 * 1024), PAGE)\n",
        HOST_AG_H1_ENV_BODY, "            ", after=True,
    )
    markers = _find_markers(text, HOST_REGIONS)
    text = _apply_insert(
        text, markers, "ag_h1_seq", "#",
        "            self._hier_seq_ag_dma = torch.zeros(MAX_BLOCKS, dtype=torch.int32, device=self.device)\n",
        HOST_AG_H1_SEQ_BODY, "            ", after=True,
    )
    markers = _find_markers(text, HOST_REGIONS)
    text = _apply_insert(
        text, markers, "ag_h1_route", "#",
        "        else:\n            self.mod.launch_ag_dma(\n",
        HOST_AG_H1_ROUTE_BODY, "        ", after=False,
    )
    markers = _find_markers(text, HOST_REGIONS)
    text = _apply_insert(
        text, markers, "ag_h1_class", "#",
        "class HostShmAllreduce:\n",
        HOST_AG_CLASS_BODY, "", after=False,
    )
    markers = _find_markers(text, HOST_REGIONS)
    text = _apply_insert(
        text, markers, "as_ampere_all_gather", "#",
        "    def host_all_reduce(\n        self,\n        inp: torch.Tensor,\n",
        HOST_AS_AMPERE_BODY, "    ", after=False,
    )
    markers = _find_markers(text, HOST_REGIONS)
    text = _apply_insert(
        text, markers, "v9_flat_int6_gate", "#",
        "        tail = (\n            residual,\n            post,\n",
        HOST_V9_FLAT_INT6_BODY, "        ", after=False,
    )
    return text


def patch_indexer_text(text: str) -> str:
    """Patch ampere_indexer.py; idempotent and marker-delimited."""
    markers = _find_markers(text, INDEXER_REGIONS)

    text = _apply_insert(
        text, markers, "ampere_helper", "#",
        '_ampere_all_gather: "AmpereAllGather | None" = None\n',
        AMPERE_HELPER_BODY, "", after=True,
    )
    markers = _find_markers(text, INDEXER_REGIONS)
    text = _apply_replace_function(
        text, markers, "ampere_init", "#",
        "def init_ampere_all_gather(vllm_config: VllmConfig) -> None:\n",
        "def _scale_bytes(scales: torch.Tensor) -> torch.Tensor:\n",
        AMPERE_INIT_BODY,
    )
    markers = _find_markers(text, INDEXER_REGIONS)
    text = _apply_insert(
        text, markers, "ampere_lazy", "#",
        "    tp_group = get_tp_group()\n"
        "    if allow_inplace and _ampere_all_gather is not None:\n",
        AMPERE_LAZY_BODY, "    ", after=False,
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
    kind: str,
    *,
    check: bool = False,
    dry_run: bool = False,
) -> bool:
    """Process one overlay file. Returns True iff it changed."""
    if not path.is_file():
        raise PatchError(f"missing overlay file: {path}")
    original = path.read_text(encoding="utf-8")
    patched = patch_host_text(original) if kind == "host" else patch_indexer_text(original)
    if check:
        if patched != original:
            raise PatchError(f"{path} is not up to date with {TAG}")
        return False
    if patched == original:
        return False
    apply_text_to_file(path, patched, dry_run)
    return True


def resolve_targets(overlays_dir: str | None, only: str) -> list[tuple[Path, str]]:
    _repo = Path(__file__).resolve().parent.parent
    _def_ovr = _repo / "overlays" if (_repo / "overlays").is_dir() else _repo / "overlays-1214"
    base = Path(overlays_dir) if overlays_dir else _def_ovr
    targets = []
    if only in ("all", "host_shm"):
        targets.append((base / "host_shm_all_reduce.py", "host"))
    if only in ("all", "indexer"):
        targets.append((base / "ampere_indexer.py", "indexer"))
    return targets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Apply {TAG} overlay patch")
    parser.add_argument("targets", nargs="*", help="override target file paths")
    parser.add_argument("--overlays-dir", default=None)
    parser.add_argument("--only", choices=("all", "host_shm", "indexer"), default="all")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    try:
        if args.targets:
            pairs = []
            for raw in args.targets:
                p = Path(raw)
                pairs.append((p, "indexer" if p.name == "ampere_indexer.py" else "host"))
        else:
            pairs = resolve_targets(args.overlays_dir, args.only)
        changed = 0
        for path, kind in pairs:
            if process_file(path, kind, check=args.check, dry_run=args.dry_run):
                changed += 1
        if args.check:
            print(f"{TAG}: check passed ({len(pairs)} file(s) up to date)")
        elif args.dry_run:
            print(f"{TAG}: dry-run compile passed ({len(pairs)} file(s))")
        else:
            print(f"{TAG}: patched {changed}/{len(pairs)} file(s) (idempotent)")
        return 0
    except (PatchError, py_compile.PyCompileError) as exc:
        print(f"{TAG}: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
