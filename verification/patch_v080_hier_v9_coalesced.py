#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent, fail-closed patcher for HierNv12 v9 INT6 coalesced host wire
layout (`kQMode == 4`) and register-resident T=2 pipelined variant (`kQMode == 5`).

It adds two production decode collectives to `<overlays-dir>/host_shm_all_reduce.py`
(auto-resolves `overlays-1214/` then `overlays/`):

  * `hier_v9_h1_int6_coal_post_collapse<kFinalize>`:
    replaces the fragmented 4-byte scale stores + non-contiguous 8-byte data
    stores with a 13-lane coalesced `st_cg_16` burst per warp.  Each warp owns
    one 208 B (13 x uint4) host row slice: 12 uint4 = 24 packed uint2 data
    words followed by 1 uint4 = 4 uint32 scale pairs (8 FP16 scales).  RX uses
    a regular L1-cached `uint4` load (no `ld.global.cg`) and stages through
    per-warp SMEM `s_q6_pk[V9_WARPS][13]` (4,160 B static SMEM, 0 B spill).
    Wire math is bit-identical to `hier_v9_h1_int6_post_collapse`.

  * `hier_v9_h1_int6_t2_post_collapse<kFinalize>`:
    all-20-warp register-resident T=2 pipeline (0 B HBM scratch).  The CTA's
    owned rows are split into Tile 0 and Tile 1; Tile 0 TX releases
    `h1_fd_ch*[p][b][0]` non-blocking, Tile 1 TX overlaps it and releases
    `[p][b][1]`, Tile 0 RX overlaps Tile 1 TX, then Tile 1 RX completes.
    Flags use plain `gen` in the existing
    `HostHeader::h1_fd_ch0/ch1[p][b][0..1]` banks (zero header changes),
    sharing the full 2^32 monotonic sequence space with the legacy kernel
    (Python passes the same `self._hier_seq_h12` tensor to both kernels).

CLI:
    python3 opt20pct/patch_v080_hier_v9_coalesced.py \
        --src <overlays-dir>/host_shm_all_reduce.py --dst /path/to/patched.py
    python3 opt20pct/patch_v080_hier_v9_coalesced.py --src COPY --check
    python3 opt20pct/patch_v080_hier_v9_coalesced.py --src COPY --revert
    python3 opt20pct/patch_v080_hier_v9_coalesced.py --cpu-selftest

The patcher NEVER writes into repository overlay directories in place.
"""

from __future__ import annotations

import argparse
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

TAG = "HIER_V9_COAL"
HOST_NAME = "host_shm_all_reduce.py"

REGIONS = (
    "kernels",
    "launch_checks",
    "launch_branches",
    "launchers",
    "pybind",
    "init_env",
    "adapter_env",
    "v9_coal_gate",
)

_MARKER_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<prefix>#|//)[ \t]*"
    r"(?P<direction>>>>|<<<)[ \t]*" + TAG + r":(?P<name>[A-Za-z0-9_]+)[ \t]+"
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


def _find_markers(text: str, allowed: tuple[str, ...] = REGIONS):
    found: dict[str, dict[str, list]] = {}
    pos = 0
    tag_pat = re.compile(rf"\b{re.escape(TAG)}(?::|\s|$)")
    for line_no, raw in enumerate(text.splitlines(keepends=True), 1):
        line = raw.rstrip("\r\n")
        if tag_pat.search(line) and (
            ">>>" in line
            or "<<<" in line
            or "BEGIN" in line
            or "END" in line
        ):
            m = _MARKER_RE.match(line)
            if m is None:
                raise PatchError(
                    f"malformed {TAG} marker on line {line_no}: {line!r}"
                )
            direction = m.group("direction")
            kind = m.group("kind")
            if (kind == "BEGIN" and direction != ">>>") or (
                kind == "END" and direction != "<<<"
            ):
                raise PatchError(
                    f"mismatched {TAG} arrow/kind on line {line_no}: {line!r}"
                )
            name = m.group("name")
            found.setdefault(name, {"BEGIN": [], "END": []})
            found[name][kind].append((pos, pos + len(line), m.group("indent")))
        pos += len(raw)
    unknown = set(found) - set(allowed)
    if unknown:
        raise PatchError(f"unknown {TAG} marker region(s): {sorted(unknown)}")
    result = {}
    for name in allowed:
        info = found.get(name)
        if not info or (not info["BEGIN"] and not info["END"]):
            continue
        if len(info["BEGIN"]) > 1 or len(info["END"]) > 1:
            raise PatchError(
                f"duplicate {TAG} markers for {name}: "
                f"{len(info['BEGIN'])} BEGIN / {len(info['END'])} END"
            )
        if len(info["BEGIN"]) != 1 or len(info["END"]) != 1:
            raise PatchError(
                f"half-present {TAG} markers for {name}: "
                f"{len(info['BEGIN'])} BEGIN / {len(info['END'])} END"
            )
        b = info["BEGIN"][0]
        e = info["END"][0]
        if b[0] > e[0]:
            raise PatchError(f"reversed {TAG} markers for {name}")
        result[name] = (b, e)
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
        raise PatchError(f"anchor for {what} not found: {anchor[:100]!r}")
    if count > 1:
        raise PatchError(
            f"anchor for {what} is not unique ({count}x): {anchor[:100]!r}"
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


# ---------------------------------------------------------------------------
# CUDA kernels
# ---------------------------------------------------------------------------
HOST_KERNELS_BODY = r'''// =========================================================================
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
    int nrows) {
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
    advance_seq_all(seq_h12, b, nb, tid, gen);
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
    advance_seq_all(seq_h12, b, nb, tid, gen);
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
    advance_seq_all(seq_h12, b, nb, tid, gen);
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
  advance_seq_all(seq_h12, b, nb, tid, gen);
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
    int nrows) {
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
    advance_seq_all(seq_h12, b, nb, tid, gen);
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
    advance_seq_all(seq_h12, b, nb, tid, gen);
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
    advance_seq_all(seq_h12, b, nb, tid, gen);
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
    advance_seq_all(seq_h12, b, nb, tid, gen);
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
  advance_seq_all(seq_h12, b, nb, tid, gen);
}
'''

HOST_LAUNCH_CHECKS_BODY = r'''if constexpr (kQMode == 4 || kQMode == 5) {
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
} else'''

HOST_LAUNCH_BRANCHES_BODY = r'''  } else if constexpr (kQMode == 4) {
    hiernv12::hier_v9_h1_int6_coal_post_collapse<kFinalize><<<nb, hiernv12::V9_UNITS, 0, stream>>>(
        sl, rw, sh, res, post, comb, pre, nw, strm, lin, ax, lipc, pipc, mh, ph,
        seq, rank, ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes,
        static_cast<float>(norm_eps),
        static_cast<unsigned long long>(spin_cycles), static_cast<int>(rows));
  } else if constexpr (kQMode == 5) {
    hiernv12::hier_v9_h1_int6_t2_post_collapse<kFinalize><<<nb, hiernv12::V9_UNITS, 0, stream>>>(
        sl, rw, sh, res, post, comb, pre, nw, strm, lin, ax, lipc, pipc, mh, ph,
        seq, rank, ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes,
        static_cast<float>(norm_eps),
        static_cast<unsigned long long>(spin_cycles), static_cast<int>(rows));'''

HOST_LAUNCHERS_BODY = r'''void launch_v9_h1_int6_coal_post_collapse(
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
      spin_cycles);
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
      spin_cycles);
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
      spin_cycles);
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
      spin_cycles);
}'''

HOST_PYBIND_BODY = r'''m.def("launch_v9_h1_int6_coal_post_collapse",
      &launch_v9_h1_int6_coal_post_collapse);
m.def("launch_v9_h1_int6_coal_finalize_post_collapse",
      &launch_v9_h1_int6_coal_finalize_post_collapse);
m.def("launch_v9_h1_int6_t2_post_collapse",
      &launch_v9_h1_int6_t2_post_collapse);
m.def("launch_v9_h1_int6_t2_finalize_post_collapse",
      &launch_v9_h1_int6_t2_finalize_post_collapse);'''

HOST_INIT_ENV_BODY = '''def _v9_coal_bool_env(name, default):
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
)'''

HOST_ADAPTER_ENV_BODY = '''def _v9_adapter_bool_env(name, default):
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
self.v9_int6_t2_min_rows = max(1, min(192, _adapter_t2_min))'''

HOST_V9_COAL_GATE_BODY = '''_coal_ar_dt = getattr(self, "_hier_v9_ar_dtype", None)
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
        )'''


def patch_text(text: str) -> str:
    """Patch host_shm_all_reduce.py; idempotent and marker-delimited."""
    markers = _find_markers(text)

    text = _apply_insert(
        text, markers, "kernels", "//",
        "}  // namespace hiernv12\n",
        HOST_KERNELS_BODY, "", after=False,
    )
    markers = _find_markers(text)
    text = _apply_insert(
        text, markers, "launch_checks", "//",
        "  if constexpr (kQMode > 0) {\n"
        "    constexpr int64_t kRowQ =",
        HOST_LAUNCH_CHECKS_BODY, "  ", after=False,
    )
    markers = _find_markers(text)
    text = _apply_insert(
        text, markers, "launch_branches", "//",
        "  } else {\n    hiernv12::hier_v9_flat_post_collapse<kFinalize>\n",
        HOST_LAUNCH_BRANCHES_BODY, "", after=False,
    )
    markers = _find_markers(text)
    text = _apply_insert(
        text, markers, "launchers", "//",
        'PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n'
        '  m.def("err_offset", &err_offset);\n',
        HOST_LAUNCHERS_BODY, "", after=False,
    )
    markers = _find_markers(text)
    text = _apply_insert(
        text, markers, "pybind", "//",
        '  m.def("launch_hier_v9_fp4_finalize", '
        '&launch_hier_v9_fp4_finalize);\n',
        HOST_PYBIND_BODY, "  ", after=True,
    )
    markers = _find_markers(text)
    text = _apply_insert(
        text, markers, "init_env", "#",
        "            self.hier_v9_bf16_max_rows = max(\n"
        "                1, min(self.hier_v9_bf16_max_rows, MAX_BLOCKS)\n"
        "            )\n",
        HOST_INIT_ENV_BODY, "            ", after=True,
    )
    markers = _find_markers(text)
    text = _apply_insert(
        text, markers, "adapter_env", "#",
        "        self.bf16_max_rows = "
        "min(int(comm.hier_v9_bf16_max_rows), MAX_BLOCKS)\n",
        HOST_ADAPTER_ENV_BODY, "        ", after=True,
    )
    markers = _find_markers(text)
    text = _apply_insert(
        text, markers, "v9_coal_gate", "#",
        "        tail = (\n            residual,\n            post,\n",
        HOST_V9_COAL_GATE_BODY, "        ", after=False,
    )
    return text


def revert_text(text: str) -> str:
    """Remove every HIER_V9_COAL marker region, restoring the base text."""
    markers = _find_markers(text)
    if not markers:
        return text
    spans = []
    for (b_start, _b_end, _i), (_e_start, e_end, _j) in markers.values():
        spans.append((b_start, e_end))
    spans.sort(reverse=True)
    out = text
    for b_start, e_end in spans:
        end = e_end
        if end < len(out) and out[end] == "\n":
            end += 1
        out = out[:b_start] + out[end:]
    if _find_markers(out):
        raise PatchError(f"{TAG} markers remain after revert")
    return out


def _compile_check_text(text: str) -> None:
    with tempfile.TemporaryDirectory() as td:
        py_path = Path(td) / "candidate.py"
        py_path.write_text(text, encoding="utf-8")
        py_compile.compile(str(py_path), doraise=True)


def _atomic_write_text(target: Path, text: str, mode_src: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=str(target.parent), prefix=f".{target.name}."
    ) as td:
        tmp = Path(td) / target.name
        tmp.write_text(text, encoding="utf-8")
        shutil.copymode(str(mode_src), str(tmp))
        py_compile.compile(str(tmp), doraise=True)
        os.replace(tmp, target)


def _default_src() -> Path:
    repo = Path(__file__).resolve().parent.parent
    for name in ("overlays-1214", "overlays"):
        p = repo / name / HOST_NAME
        if p.is_file():
            return p
    return repo / "overlays-1214" / HOST_NAME


def _is_protected_repo_overlay(path: Path) -> bool:
    repo = Path(__file__).resolve().parent.parent
    try:
        rp = path.resolve()
    except OSError:
        return False
    for name in ("overlays-1214", "overlays"):
        protected = (repo / name / HOST_NAME).resolve()
        if rp == protected:
            return True
    return False


def process_file(
    src: Path,
    dst: Path | None,
    *,
    check: bool = False,
    dry_run: bool = False,
    revert: bool = False,
) -> bool:
    """Process one file. Returns True iff the target content changed."""
    if not src.is_file():
        raise PatchError(f"missing source file: {src}")
    target = dst if dst is not None else src
    source_text = src.read_text(encoding="utf-8")
    if revert:
        out = revert_text(source_text)
    else:
        out = patch_text(source_text)
    if check:
        if not target.is_file():
            raise PatchError(f"check target missing: {target}")
        if target.read_text(encoding="utf-8") != out:
            raise PatchError(f"{target} is not up to date with {TAG}")
        return False
    if target.exists() and target.read_text(encoding="utf-8") == out:
        return False
    if dry_run:
        _compile_check_text(out)
        return True
    if _is_protected_repo_overlay(target):
        raise PatchError(
            f"refusing to modify repository overlay in place: {target}; "
            f"pass --dst <copy> or patch a temporary copy"
        )
    mode_src = target if target.exists() else src
    _atomic_write_text(target, out, mode_src)
    return True


def _run_cli_self(argv: list[str]) -> subprocess.CompletedProcess:
    r = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), *argv],
        capture_output=True, text=True, timeout=60,
    )
    return r


def cpu_selftest() -> int:
    src = _default_src()
    if not src.is_file():
        raise SystemExit(f"overlay not found: {src}")
    current = src.read_text(encoding="utf-8")
    base = revert_text(current)
    patched = patch_text(base)
    checks = 0
    if current != base:
        if "HIER_V9_COAL_V2:" not in current:
            assert patch_text(current) == patched, (
                "upgrade of already-patched overlay copy is not byte-identical"
            )
        else:
            # v0.9.0 HIER_V9_COAL_V2 stacks adjacent blocks and upgrades
            # advance_seq_v9; verify in-place idempotence on both layouts.
            assert patch_text(patched) == patched
            assert patch_text(patch_text(current)) == patch_text(current)
        assert revert_text(patched) == base
        checks += 1
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        work = td_path / HOST_NAME
        work.write_text(base, encoding="utf-8")
        os.chmod(work, 0o640)

        # dry-run: no write, candidate compiles, mode preserved.
        r = _run_cli_self(["--src", str(work), "--dry-run"])
        assert r.returncode == 0, f"dry-run failed: {r.stderr or r.stdout}"
        assert work.read_text(encoding="utf-8") == base
        assert (work.stat().st_mode & 0o777) == 0o640
        assert sorted(p.name for p in td_path.iterdir()) == [HOST_NAME]
        checks += 1

        # check fails on unpatched first.
        r = _run_cli_self(["--src", str(work), "--check"])
        assert r.returncode != 0, "--check passed on unpatched copy"
        checks += 1

        # apply via --src/--dst (copy-to-copy) preserves mode + compiles.
        dst = td_path / "patched" / HOST_NAME
        dst.parent.mkdir()
        r = _run_cli_self(["--src", str(work), "--dst", str(dst)])
        assert r.returncode == 0, f"apply failed: {r.stderr or r.stdout}"
        assert dst.read_text(encoding="utf-8") == patched
        assert (dst.stat().st_mode & 0o777) == 0o640
        r = subprocess.run(
            [sys.executable, "-m", "py_compile", str(dst)],
            capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, f"py_compile failed: {r.stderr or r.stdout}"
        compile(dst.read_text(encoding="utf-8"), str(dst), "exec")
        checks += 1

        # --check on patched output, idempotent 2nd apply.
        r = _run_cli_self(["--src", str(work), "--dst", str(dst), "--check"])
        assert r.returncode == 0, f"--check failed: {r.stderr or r.stdout}"
        r = _run_cli_self(["--src", str(work), "--dst", str(dst)])
        assert r.returncode == 0
        assert "0 changed" in r.stdout, f"2nd apply changed: {r.stdout!r}"
        assert dst.read_text(encoding="utf-8") == patched
        assert (dst.stat().st_mode & 0o777) == 0o640
        checks += 1

        # in-place apply on non-protected copy is idempotent + mode preserved.
        inplace = td_path / "inplace.py"
        inplace.write_text(base, encoding="utf-8")
        os.chmod(inplace, 0o600)
        r = _run_cli_self(["--src", str(inplace)])
        assert r.returncode == 0, f"in-place apply failed: {r.stderr or r.stdout}"
        assert inplace.read_text(encoding="utf-8") == patched
        assert (inplace.stat().st_mode & 0o777) == 0o600
        r = _run_cli_self(["--src", str(inplace)])
        assert r.returncode == 0 and "0 changed" in r.stdout
        r = _run_cli_self(["--src", str(inplace), "--check"])
        assert r.returncode == 0
        checks += 1

        # stale-marker upgrade: corrupt constant + add drift inside block.
        stale = patched.replace(
            "constexpr int V9_Q6_COAL_ROW_BYTES = V9_WARPS * 13 * 16;",
            "constexpr int V9_Q6_COAL_ROW_BYTES = 999;",
            1,
        )
        assert stale != patched, "stale constant replace was a no-op"
        stale = stale.replace(
            "// >>> HIER_V9_COAL:kernels BEGIN\n",
            "// >>> HIER_V9_COAL:kernels BEGIN\n// stale drift\n",
            1,
        )
        assert stale != patched
        inplace.write_text(stale, encoding="utf-8")
        os.chmod(inplace, 0o600)
        r = _run_cli_self(["--src", str(inplace)])
        assert r.returncode == 0, f"stale upgrade failed: {r.stderr or r.stdout}"
        assert inplace.read_text(encoding="utf-8") == patched
        assert (inplace.stat().st_mode & 0o777) == 0o600
        checks += 1

        # malformed markers all rejected loudly (RuntimeError / nonzero CLI).
        bad_cases = [
            (
                "half-present",
                patched.replace(
                    "// <<< HIER_V9_COAL:kernels END\n", "", 1
                ),
            ),
            (
                "duplicate",
                patched.replace(
                    "// >>> HIER_V9_COAL:kernels BEGIN\n",
                    "// >>> HIER_V9_COAL:kernels BEGIN\n"
                    "// >>> HIER_V9_COAL:kernels BEGIN\n",
                    1,
                ),
            ),
            (
                "unknown-region",
                patched.replace(
                    "// >>> HIER_V9_COAL:kernels BEGIN\n",
                    "// >>> HIER_V9_COAL:kernels BEGIN\n"
                    "// >>> HIER_V9_COAL:bogus BEGIN\n"
                    "// <<< HIER_V9_COAL:bogus END\n",
                    1,
                ),
            ),
            (
                "reversed",
                patched.replace(
                    "// >>> HIER_V9_COAL:kernels BEGIN\n",
                    "@@TMP_COAL_BEGIN@@\n", 1,
                ).replace(
                    "// <<< HIER_V9_COAL:kernels END\n",
                    "// >>> HIER_V9_COAL:kernels BEGIN\n", 1,
                ).replace(
                    "@@TMP_COAL_BEGIN@@\n",
                    "// <<< HIER_V9_COAL:kernels END\n", 1,
                ),
            ),
        ]
        for label, bad in bad_cases:
            try:
                patch_text(bad)
            except RuntimeError:
                checks += 1
            else:
                raise AssertionError(f"malformed marker {label} did not raise")

        # missing anchor raises.
        missing = base.replace(
            "}  // namespace hiernv12\n",
            "}  // namespace hiernv12_MISSING\n", 1,
        )
        assert missing != base
        try:
            patch_text(missing)
        except RuntimeError:
            checks += 1
        else:
            raise AssertionError("missing kernel anchor did not raise")

        # protected repo overlay must never be written in place (use revert=True
        # when already patched so a real write attempt always exercises PatchError).
        if src.is_file():
            already_patched = src.read_text(encoding="utf-8") == patched
            try:
                process_file(
                    src, None, check=False, dry_run=False, revert=already_patched
                )
            except PatchError:
                checks += 1
            else:
                raise AssertionError(
                    "protected repo overlay was written in place"
                )

        # --revert restoration byte-exact + mode preserved + py_compile.
        rev = td_path / "revert.py"
        rev.write_text(patched, encoding="utf-8")
        os.chmod(rev, 0o640)
        r = _run_cli_self(["--src", str(rev), "--revert"])
        assert r.returncode == 0, f"revert failed: {r.stderr or r.stdout}"
        assert rev.read_text(encoding="utf-8") == base
        assert (rev.stat().st_mode & 0o777) == 0o640
        r = subprocess.run(
            [sys.executable, "-m", "py_compile", str(rev)],
            capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, f"reverted py_compile failed: {r.stderr}"
        r = _run_cli_self(["--src", str(rev), "--revert"])
        assert r.returncode == 0 and "reverted 0" in r.stdout
        checks += 1

        # re-apply after revert returns exact patched bytes.
        r = _run_cli_self(["--src", str(rev)])
        assert r.returncode == 0
        assert rev.read_text(encoding="utf-8") == patched
        checks += 1

    print(
        f"[PASS] {TAG} patcher CPU selftest: {checks} check groups "
        f"(lifecycle, idempotency, stale-upgrade, malformed, revert, "
        f"mode-preservation, py_compile, protected-overlay)"
    )
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=f"Apply/revert/check {TAG} overlay patch"
    )
    parser.add_argument("--src", default=None, help="input host_shm_all_reduce.py")
    parser.add_argument("--dst", default=None, help="output file (never overlay)")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--revert", action="store_true")
    parser.add_argument("--cpu-selftest", action="store_true")
    args = parser.parse_args(argv)

    try:
        if args.cpu_selftest:
            cpu_selftest()
            return 0
        src = Path(args.src) if args.src else _default_src()
        dst = Path(args.dst) if args.dst else None
        if args.check and args.revert:
            raise PatchError("--check and --revert are mutually exclusive")
        if args.dry_run and args.revert:
            # Dry-run revert: compile candidate, report changed, no write.
            changed = process_file(
                src, dst, dry_run=True, revert=True
            )
            print(f"{TAG}: dry-run revert compile passed ({1 if changed else 0})")
            return 0
        changed = process_file(
            src, dst, check=args.check, dry_run=args.dry_run,
            revert=args.revert,
        )
        if args.check:
            print(f"{TAG}: check passed ({src})")
        elif args.dry_run:
            print(f"{TAG}: dry-run compile passed ({src})")
        elif args.revert:
            print(f"{TAG}: reverted {1 if changed else 0} file(s)")
        else:
            print(f"{TAG}: patched {1 if changed else 0}/1 file(s) ({1 if changed else 0} changed)")
        return 0
    except (PatchError, py_compile.PyCompileError) as exc:
        print(f"{TAG}: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
