#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent fail-closed patcher for Track W4 (v0.9.0).

Applies two zero-VRAM, bit-exact prefill collective optimizations to
`overlays-1214/host_shm_all_reduce.py` and `overlays-1214/engram.py`:

  * H2_INT6 fast path: `hier_nv12_rs_int6_fast` drops the 20.97 MB dequantized
    BF16 write into `my_slice_buf[i]` and writes the exact 208-byte INT6
    superblocks through a coalesced 13 x uint4 shared-memory pack;
    `hier_nv12_add_ag_int6_fast` reads the already-quantized bytes from
    `my_q_buf = my_slice_buf + my_len * 16` and stages both sides through the
    same `s_pk[32][13]` shared-memory layout.  Gated at runtime by
    `VLLM_HIER_AR_H2_INT6_NO_BF16_BUF` (default "1"), original kernels stay
    intact for instant A/B and rollback.
  * Engram 1-to-3 BF16 broadcast: `launch_hier_bcast_bf16` performs a source
    island NV12 split, unidirectional K-chunk cross-island PCIe DMA (source
    island only D2H, receiver island only H2D), then a dual-island NVLink
    finalize.  `HostShmAllReduce.host_broadcast` reuses existing IPC, DMA,
    `seq_h2` and `ag_ready`/`rs_ready` state with 0 B extra VRAM and no
    `v_buf.zero_()` on the fast path in `engram.py`.

Usage:
    python3 opt20pct/patch_v090_h2_engram_bcast.py [--overlays-dir DIR]
    python3 opt20pct/patch_v090_h2_engram_bcast.py --check
    python3 opt20pct/patch_v090_h2_engram_bcast.py --dry-run
    python3 opt20pct/patch_v090_h2_engram_bcast.py --revert

All new content is delimited by `V090_H2_ENGRAM_BCAST:<name> v1 BEGIN/END`
markers.  Writes are atomic (temp file + py_compile + copymode + os.replace)
and fail closed on malformed/duplicate/unknown markers or missing anchors.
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

TAG = "V090_H2_ENGRAM_BCAST"
MARKER_VERSION = "v1"
_REPO = Path(__file__).resolve().parent.parent
DEFAULT_OVERLAYS = (
    _REPO / "overlays-1214"
    if (_REPO / "overlays-1214").is_dir()
    else _REPO / "overlays"
)

HOST_NAME = "host_shm_all_reduce.py"
ENGRAM_NAME = "engram.py"
HOST_REGIONS = ("kernels", "launch", "pybind", "call_h2_fast", "bcast_methods")
ENGRAM_REGIONS = ("engram_bcast_a", "engram_bcast_b")
HOST_REGION_PREFIX = {
    "kernels": "//",
    "launch": "//",
    "pybind": "//",
    "call_h2_fast": "#",
    "bcast_methods": "#",
}
ENGRAM_REGION_PREFIX = {"engram_bcast_a": "#", "engram_bcast_b": "#"}

_MARKER_LINE_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<prefix>//|#)[ \t]*(?P<direction>>>>|<<<)[ \t]*"
    + re.escape(TAG)
    + r":(?P<name>[A-Za-z0-9_]+)[ \t]+"
    r"(?P<version>v[0-9]+)[ \t]+(?P<kind>BEGIN|END)[ \t]*$"
)


class PatchError(RuntimeError):
    """Fail-closed patching error."""


def _marker(prefix: str, name: str, kind: str, indent: str = "") -> str:
    arrow = ">>>" if kind == "BEGIN" else "<<<"
    return f"{indent}{prefix} {arrow} {TAG}:{name} {MARKER_VERSION} {kind}"


def _block(
    name: str,
    prefix: str,
    body: str,
    indent: str = "",
    marker_indent: str | None = None,
) -> str:
    if marker_indent is None:
        marker_indent = indent
    lines = body.split("\n")
    if indent:
        lines = [indent + line if line else line for line in lines]
    return "\n".join(
        [
            _marker(prefix, name, "BEGIN", marker_indent),
            *lines,
            _marker(prefix, name, "END", marker_indent),
        ]
    )


def _find_markers(text: str, allowed: tuple[str, ...], prefix_map):
    """Validate every TAG line and return {name: (begin_rec, end_rec)}.

    Each record is (line_start, line_end_without_newline, indent, version).
    """
    expected_prefixes = set(prefix_map.values())
    records = []
    pos = 0
    for line_no, raw in enumerate(text.splitlines(keepends=True), 1):
        line = raw.rstrip("\r\n")
        if TAG in line:
            m = _MARKER_LINE_RE.match(line)
            if m is None:
                raise PatchError(
                    f"malformed {TAG} marker on line {line_no}: {line!r}"
                )
            if m.group("prefix") not in expected_prefixes:
                raise PatchError(
                    f"wrong comment prefix for {TAG} on line {line_no}: {line!r}"
                )
            direction = m.group("direction")
            kind = m.group("kind")
            if (kind == "BEGIN" and direction != ">>>") or (
                kind == "END" and direction != "<<<"
            ):
                raise PatchError(
                    f"mismatched {TAG} arrow/kind on line {line_no}: {line!r}"
                )
            if m.group("version") != MARKER_VERSION:
                raise PatchError(
                    f"unsupported {TAG} marker version on line {line_no}: "
                    f"{line!r}"
                )
            records.append(
                (
                    m.group("name"),
                    m.group("version"),
                    m.group("kind"),
                    pos,
                    pos + len(line),
                    m.group("indent"),
                )
            )
        pos += len(raw)
    found: dict[str, dict[str, list]] = {}
    for name, version, kind, start, end, indent in records:
        found.setdefault(name, {})
        found[name].setdefault(kind, [])
        found[name][kind].append((start, end, indent, version))
    unknown = set(found) - set(allowed)
    if unknown:
        raise PatchError(f"unknown {TAG} marker region(s): {sorted(unknown)}")
    for name in set(found) & set(allowed):
        for kind in ("BEGIN", "END"):
            for rec in found[name].get(kind, []):
                # indent is last field; recover prefix from source line.
                line_start, line_end = rec[0], rec[1]
                line = text[line_start:line_end]
                m2 = _MARKER_LINE_RE.match(line)
                if m2 is None or m2.group("prefix") != prefix_map[name]:
                    raise PatchError(
                        f"wrong comment prefix for {TAG}:{name}: {line!r}"
                    )
    result = {}
    for name in allowed:
        info = found.get(name)
        if not info:
            continue
        begins = info.get("BEGIN", [])
        ends = info.get("END", [])
        if len(begins) > 1 or len(ends) > 1:
            raise PatchError(
                f"duplicate {TAG} markers for {name}: "
                f"{len(begins)} BEGIN / {len(ends)} END"
            )
        if len(begins) != 1 or len(ends) != 1:
            raise PatchError(
                f"half-present {TAG} markers for {name}: "
                f"{len(begins)} BEGIN / {len(ends)} END"
            )
        b = begins[0]
        e = ends[0]
        if b[0] > e[0]:
            raise PatchError(f"reversed {TAG} markers for {name}")
        if b[2] != e[2]:
            raise PatchError(f"indent mismatch in {TAG} markers for {name}")
        result[name] = ((b[0], b[1], b[2], b[3]), (e[0], e[1], e[2], e[3]))
    return result


def _unique_anchor(text: str, anchor: str, what: str) -> int:
    count = text.count(anchor)
    if count == 0:
        raise PatchError(f"anchor for {what} not found")
    if count > 1:
        raise PatchError(f"anchor for {what} is not unique ({count}x)")
    return text.index(anchor)


def _replace_marked(text: str, span, block: str) -> str:
    (b_start, _b_end, _bi, _bv), (_e_start, e_end, _ei, _ev) = span
    old = text[b_start:e_end]
    if old == block:
        return text
    return text[:b_start] + block + text[e_end:]


def _insert_after_anchor(
    text: str, markers, name: str, prefix: str, anchor: str, body: str,
    marker_indent: str | None = None,
) -> str:
    block = _block(name, prefix, body, marker_indent=marker_indent)
    if name in markers:
        return _replace_marked(text, markers[name], block)
    idx = _unique_anchor(text, anchor, name)
    insert_at = idx + len(anchor)
    return text[:insert_at] + block + "\n" + text[insert_at:]


def _insert_before_anchor(
    text: str, markers, name: str, prefix: str, anchor: str, body: str,
    indent: str = "", marker_indent: str | None = None,
) -> str:
    block = _block(name, prefix, body, indent, marker_indent=marker_indent)
    if name in markers:
        return _replace_marked(text, markers[name], block)
    idx = _unique_anchor(text, anchor, name)
    return text[:idx] + block + "\n" + text[idx:]


def _replace_anchor_with_block(
    text: str, markers, name: str, prefix: str, anchor: str, body: str,
    marker_indent: str | None = None,
) -> str:
    block = _block(name, prefix, body, marker_indent=marker_indent)
    if name in markers:
        return _replace_marked(text, markers[name], block)
    idx = _unique_anchor(text, anchor, name)
    return text[:idx] + block + text[idx + len(anchor) :]


def _remove_inserted(text: str, span) -> str:
    (b_start, _b_end, _bi, _bv), (_e_start, e_end, _ei, _ev) = span
    # Inserted blocks are followed by exactly one newline gap.
    if e_end < len(text) and text[e_end] == "\n":
        e_end += 1
    return text[:b_start] + text[e_end:]


def _restore_replaced(text: str, span, original_snippet: str) -> str:
    (b_start, _b_end, _bi, _bv), (_e_start, e_end, _ei, _ev) = span
    return text[:b_start] + original_snippet + text[e_end:]


# ---------------------------------------------------------------------------
# CUDA/Python source blocks
# ---------------------------------------------------------------------------
HOST_KERNELS_BODY = r'''// =========================================================================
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
'''


HOST_LAUNCH_BODY = r'''// =========================================================================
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
'''


HOST_PYBIND_BODY = '''  m.def("launch_h2_int6_fast_pipelined", &launch_h2_int6_fast_pipelined);
  m.def("launch_hier_bcast_bf16", &launch_hier_bcast_bf16);'''


HOST_CALL_H2_ORIG = """            self.mod.launch_h2_pipelined(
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
            )"""

HOST_CALL_H2_BODY = '''            _h2_no_bf16_buf = (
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
                )'''


HOST_BCAST_METHODS_ANCHOR = "    def should_host_rs(self, inp: torch.Tensor) -> bool:\n"
HOST_BCAST_METHODS_BODY = '''    def should_host_bcast(self, inp: torch.Tensor, src_rank: int = 3) -> bool:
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
'''

# ---- engram.py exact replaced snippets -----------------------------------
ENGRAM_BCAST_A_ORIG = """            elif (
                getattr(_ampere_ar, "is_hier_v9", False)
                and getattr(_ampere_ar, "_comm", None) is not None
            ):
                if tp_rank != tp_size - 1:
                    v_buf.zero_()
                _exact_v = (
                    True
                    if _v_mode in ("hier_bf16", "nccl_bcast")
                    else False
                    if _v_mode == "hier_ar"
                    else (
                        os.environ.get("VLLM_DSV41_ENGRAM_V_EXACT_BF16", "1").strip()
                        != "0"
                    )
                )
                if _exact_v:
                    v_buf = _ampere_ar._comm.host_all_reduce(v_buf, use_int8=False)
                else:
                    v_buf = _ampere_ar(v_buf)"""

ENGRAM_BCAST_A_BODY = """            elif (
                getattr(_ampere_ar, "is_hier_v9", False)
                and getattr(_ampere_ar, "_comm", None) is not None
            ):
                _exact_v = (
                    True
                    if _v_mode in ("hier_bf16", "nccl_bcast")
                    else False
                    if _v_mode == "hier_ar"
                    else (
                        os.environ.get("VLLM_DSV41_ENGRAM_V_EXACT_BF16", "1").strip()
                        != "0"
                    )
                )
                _bcast_comm = _ampere_ar._comm
                if (
                    os.environ.get("VLLM_DSV41_ENGRAM_V_1TO3_BCAST", "1").strip()
                    != "0"
                    and _v_mode in ("auto", "hier_bf16", "hier_bcast")
                    and _exact_v
                    and callable(getattr(_bcast_comm, "should_host_bcast", None))
                    and callable(getattr(_bcast_comm, "host_broadcast", None))
                    and _bcast_comm.should_host_bcast(v_buf)
                ):
                    v_buf = _bcast_comm.host_broadcast(v_buf, src_rank=tp_size - 1)
                else:
                    if tp_rank != tp_size - 1:
                        v_buf.zero_()
                    if _exact_v:
                        v_buf = _bcast_comm.host_all_reduce(v_buf, use_int8=False)
                    else:
                        v_buf = _ampere_ar(v_buf)"""

ENGRAM_BCAST_B_ORIG = """            if (
                hostshm_comm is not None
                and not hostshm_comm.disabled
                and hostshm_comm.should_host_ar(v_buf)
            ):
                if tp_rank != tp_size - 1:
                    v_buf.zero_()
                v_buf = hostshm_comm.host_all_reduce(
                    v_buf,
                    use_int8=(False if _v_mode in ("hier_bf16", "nccl_bcast") else None),
                )
            else:
                dist.broadcast(
                    v_buf, src=tp_group.ranks[tp_size - 1], group=tp_group.device_group
                )"""

ENGRAM_BCAST_B_BODY = """            if hostshm_comm is not None and not hostshm_comm.disabled:
                _exact_v = (
                    True
                    if _v_mode in ("hier_bf16", "hier_bcast")
                    else False
                    if _v_mode == "hier_ar"
                    else (
                        os.environ.get("VLLM_DSV41_ENGRAM_V_EXACT_BF16", "1").strip()
                        != "0"
                    )
                )
                if (
                    os.environ.get("VLLM_DSV41_ENGRAM_V_1TO3_BCAST", "1").strip()
                    != "0"
                    and _v_mode in ("auto", "hier_bf16", "hier_bcast")
                    and _exact_v
                    and callable(getattr(hostshm_comm, "should_host_bcast", None))
                    and callable(getattr(hostshm_comm, "host_broadcast", None))
                    and hostshm_comm.should_host_bcast(v_buf)
                ):
                    v_buf = hostshm_comm.host_broadcast(v_buf, src_rank=tp_size - 1)
                elif hostshm_comm.should_host_ar(v_buf):
                    if tp_rank != tp_size - 1:
                        v_buf.zero_()
                    v_buf = hostshm_comm.host_all_reduce(
                        v_buf,
                        use_int8=(False if _v_mode in ("hier_bf16", "nccl_bcast") else None),
                    )
                else:
                    dist.broadcast(
                        v_buf, src=tp_group.ranks[tp_size - 1], group=tp_group.device_group
                    )
            else:
                dist.broadcast(
                    v_buf, src=tp_group.ranks[tp_size - 1], group=tp_group.device_group
                )"""


HOST_KERNELS_ANCHOR = "// <<< H2_INT6_PATCH:kernels END\n"
HOST_LAUNCH_ANCHOR = "// <<< H2_INT6_PATCH:launch_h2 END\n"
HOST_PYBIND_ANCHOR = '  m.def("launch_h2_pipelined", &launch_h2_pipelined);\n'


def patch_host_text(text: str) -> str:
    markers = _find_markers(text, HOST_REGIONS, HOST_REGION_PREFIX)
    text = _insert_after_anchor(
        text, markers, "kernels", "//", HOST_KERNELS_ANCHOR, HOST_KERNELS_BODY
    )
    markers = _find_markers(text, HOST_REGIONS, HOST_REGION_PREFIX)
    text = _insert_after_anchor(
        text, markers, "launch", "//", HOST_LAUNCH_ANCHOR, HOST_LAUNCH_BODY
    )
    markers = _find_markers(text, HOST_REGIONS, HOST_REGION_PREFIX)
    text = _insert_after_anchor(
        text, markers, "pybind", "//", HOST_PYBIND_ANCHOR, HOST_PYBIND_BODY,
        marker_indent="  ",
    )
    markers = _find_markers(text, HOST_REGIONS, HOST_REGION_PREFIX)
    text = _replace_anchor_with_block(
        text, markers, "call_h2_fast", "#", HOST_CALL_H2_ORIG, HOST_CALL_H2_BODY,
        marker_indent="            ",
    )
    markers = _find_markers(text, HOST_REGIONS, HOST_REGION_PREFIX)
    text = _insert_before_anchor(
        text,
        markers,
        "bcast_methods",
        "#",
        HOST_BCAST_METHODS_ANCHOR,
        HOST_BCAST_METHODS_BODY,
        marker_indent="    ",
    )
    return text


def revert_host_text(text: str) -> str:
    markers = _find_markers(text, HOST_REGIONS, HOST_REGION_PREFIX)
    if "call_h2_fast" in markers:
        text = _restore_replaced(text, markers["call_h2_fast"], HOST_CALL_H2_ORIG)
        markers = _find_markers(text, HOST_REGIONS, HOST_REGION_PREFIX)
    for name in ("bcast_methods", "pybind", "launch", "kernels"):
        markers = _find_markers(text, HOST_REGIONS, HOST_REGION_PREFIX)
        if name in markers:
            text = _remove_inserted(text, markers[name])
    return text


def patch_engram_text(text: str) -> str:
    markers = _find_markers(text, ENGRAM_REGIONS, ENGRAM_REGION_PREFIX)
    text = _replace_anchor_with_block(
        text, markers, "engram_bcast_a", "#", ENGRAM_BCAST_A_ORIG, ENGRAM_BCAST_A_BODY,
        marker_indent="            ",
    )
    markers = _find_markers(text, ENGRAM_REGIONS, ENGRAM_REGION_PREFIX)
    text = _replace_anchor_with_block(
        text, markers, "engram_bcast_b", "#", ENGRAM_BCAST_B_ORIG, ENGRAM_BCAST_B_BODY,
        marker_indent="            ",
    )
    return text


def revert_engram_text(text: str) -> str:
    markers = _find_markers(text, ENGRAM_REGIONS, ENGRAM_REGION_PREFIX)
    if "engram_bcast_b" in markers:
        text = _restore_replaced(text, markers["engram_bcast_b"], ENGRAM_BCAST_B_ORIG)
        markers = _find_markers(text, ENGRAM_REGIONS, ENGRAM_REGION_PREFIX)
    if "engram_bcast_a" in markers:
        text = _restore_replaced(text, markers["engram_bcast_a"], ENGRAM_BCAST_A_ORIG)
    return text


def _compile_check_text(text: str, filename: str) -> None:
    with tempfile.TemporaryDirectory() as td:
        py_path = Path(td) / "candidate.py"
        pyc_path = Path(td) / "candidate.pyc"
        py_path.write_text(text, encoding="utf-8")
        py_compile.compile(str(py_path), cfile=str(pyc_path), doraise=True)


def atomic_write_text(src: Path, dst: Path, text: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        _compile_check_text(text, str(dst))
        shutil.copymode(str(src), str(tmp_path))
        os.replace(str(tmp_path), str(dst))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _resolve_paths(overlays_dir: str | None, host=None, engram=None) -> tuple[Path, Path]:
    base = Path(overlays_dir) if overlays_dir else DEFAULT_OVERLAYS
    if base.is_file():
        base = base.parent
    host_path = Path(host) if host else base / HOST_NAME
    engram_path = Path(engram) if engram else base / ENGRAM_NAME
    return host_path, engram_path


def apply_patch(
    overlays_dir: str | None = None,
    *,
    host: str | None = None,
    engram: str | None = None,
    dry_run: bool = False,
) -> bool:
    host_path, engram_path = _resolve_paths(overlays_dir, host, engram)
    for p in (host_path, engram_path):
        if not p.is_file():
            raise FileNotFoundError(f"target not found: {p}")
    host_orig = host_path.read_text(encoding="utf-8")
    engram_orig = engram_path.read_text(encoding="utf-8")
    host_new = patch_host_text(host_orig)
    engram_new = patch_engram_text(engram_orig)
    _compile_check_text(host_new, str(host_path))
    _compile_check_text(engram_new, str(engram_path))
    changed = host_new != host_orig or engram_new != engram_orig
    if dry_run:
        return changed
    if host_new != host_orig:
        atomic_write_text(host_path, host_path, host_new)
    if engram_new != engram_orig:
        atomic_write_text(engram_path, engram_path, engram_new)
    return changed


def revert_patch(
    overlays_dir: str | None = None,
    *,
    host: str | None = None,
    engram: str | None = None,
    dry_run: bool = False,
) -> bool:
    host_path, engram_path = _resolve_paths(overlays_dir, host, engram)
    for p in (host_path, engram_path):
        if not p.is_file():
            raise FileNotFoundError(f"target not found: {p}")
    host_orig = host_path.read_text(encoding="utf-8")
    engram_orig = engram_path.read_text(encoding="utf-8")
    host_new = revert_host_text(host_orig)
    engram_new = revert_engram_text(engram_orig)
    _compile_check_text(host_new, str(host_path))
    _compile_check_text(engram_new, str(engram_path))
    changed = host_new != host_orig or engram_new != engram_orig
    if dry_run:
        return changed
    if host_new != host_orig:
        atomic_write_text(host_path, host_path, host_new)
    if engram_new != engram_orig:
        atomic_write_text(engram_path, engram_path, engram_new)
    return changed


def check_patched(
    overlays_dir: str | None = None,
    *,
    host: str | None = None,
    engram: str | None = None,
) -> tuple[bool, str]:
    host_path, engram_path = _resolve_paths(overlays_dir, host, engram)
    for p in (host_path, engram_path):
        if not p.is_file():
            return False, f"target not found: {p}"
    host_text = host_path.read_text(encoding="utf-8")
    engram_text = engram_path.read_text(encoding="utf-8")
    try:
        host_new = patch_host_text(host_text)
        engram_new = patch_engram_text(engram_text)
    except PatchError as exc:
        return False, str(exc)
    if host_new != host_text:
        return False, f"{HOST_NAME}: patch needed or markers differ"
    if engram_new != engram_text:
        return False, f"{ENGRAM_NAME}: patch needed or markers differ"
    return True, "identically patched"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Patch overlays-1214 host_shm_all_reduce.py + engram.py (v0.9.0 W4)"
    )
    parser.add_argument("overlays_pos", nargs="?", default=None, help="optional positional overlays directory")
    parser.add_argument("--overlays-dir", default=None, help="directory containing overlays files")
    parser.add_argument("--host", default=None, help="explicit host_shm_all_reduce.py path")
    parser.add_argument("--engram", default=None, help="explicit engram.py path")
    parser.add_argument("--dry-run", action="store_true", help="validate only; write nothing")
    parser.add_argument(
        "--revert", action="store_true", help="remove Track W4 patch and restore anchors"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit 0 iff both files are identically patched",
    )
    args = parser.parse_args(argv)
    overlays_dir = args.overlays_dir or args.overlays_pos
    try:
        if args.check:
            ok, reason = check_patched(
                overlays_dir, host=args.host, engram=args.engram
            )
            if not ok:
                print(f"Track W4 patch check failed: {reason}", file=sys.stderr)
                return 1
            print("Track W4 patch check: identically patched")
            return 0
        if args.revert:
            changed = revert_patch(
                overlays_dir,
                host=args.host,
                engram=args.engram,
                dry_run=args.dry_run,
            )
            if args.dry_run:
                print(
                    "Track W4 revert dry-run: candidate compiled successfully"
                    + (" (changes pending)" if changed else " (already baseline)")
                )
            else:
                print("Track W4 revert: " + ("updated" if changed else "already baseline"))
            return 0
        changed = apply_patch(
            overlays_dir,
            host=args.host,
            engram=args.engram,
            dry_run=args.dry_run,
        )
        if args.dry_run:
            print(
                "Track W4 dry-run: candidate compiled successfully"
                + (" (changes pending)" if changed else " (already up to date)")
            )
        else:
            print("Track W4 patch: " + ("updated" if changed else "already up to date"))
        return 0
    except Exception as exc:
        print(f"Track W4 patch failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
