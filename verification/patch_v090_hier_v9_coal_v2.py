#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent fail-closed patcher for v0.9.0 Track W3:

HierNv12 v9 INT6 Coal v2 hero decode collective on top of the v0.8.1
`overlays-1214/host_shm_all_reduce.py` (which already carries the v0.8.0
`HIER_V9_COAL` coalesced/T2 kernels).

Adds `hier_v9_h1_int6_coal_v2_post_collapse<kFinalize, kPushToPeer>` with four
bit-exact (`bd == 0`) improvements:

  1. 64 B-aligned `192 B + 16 B` wire layout (0 B VRAM, same 4,160 B/row):
     20 warps x 192 B data = 3,840 B (exactly 3 x 64 B cache lines per warp,
     all 64 B aligned) followed by 20 x 16 B scales in [3840..4159].
  2. Decoupled RX + NV12 `dst_out` + L2-hot local stash, then immediate
     `v9_coal_ag` signal (releasing the NV12 partner), with owned-row
     epilogues overlapped behind the NVLink flight / partner skew.
  3. `kPushToPeer` cross-QPI direction template (`VLLM_HIER_V9_COAL_QPI_PUSH`,
     default "0"): push mode writes `tx_qh` and the PCIe flag to the *same*
     remote host segment and reads RX + waits locally, with zero cross-QPI
     read traffic on the flag/data path.
  4. Dedicated `[2][64]` flag banks (`HostHeader::v9_coal_ch0/ch1`,
     `IpcHeader::v9_coal_rs/ag`), `V9_COAL_MAX_BLOCKS = 64`,
     `HIER_IPC_HEADER_BYTES = hiernv12::IPC_HEADER_BYTES = 192 * 1024`
     (+64 KiB = +0.06 MiB VRAM), and race-free `advance_seq_v9` across
     `nb = 1..64` on legacy 32-element and live 64-element `seq_h12`.

Env knobs in `HostShmAllReduce.__init__` and `_v9_launch`:
  * `VLLM_HIER_V9_INT6_COAL_V2` (default "1"; "0" rolls back to v0.8.1 coal)
  * `VLLM_HIER_V9_COAL_QPI_PUSH` (default "0")
  * `VLLM_HIER_V9_COAL_MAX_BLOCKS` (default "32"; supports 32 or 64)

CLI:
    python3 opt20pct/patch_v090_hier_v9_coal_v2.py --src COPY --dst OUT
    python3 opt20pct/patch_v090_hier_v9_coal_v2.py --src COPY --check
    python3 opt20pct/patch_v090_hier_v9_coal_v2.py --src COPY --revert
    python3 opt20pct/patch_v090_hier_v9_coal_v2.py --cpu-selftest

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

TAG = "HIER_V9_COAL_V2"
V08_TAG = "HIER_V9_COAL"
HOST_NAME = "host_shm_all_reduce.py"

REGIONS = (
    "py_consts",
    "consts",
    "host_flags",
    "ipc_flags",
    "advance_seq_v9",
    "kernels",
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

V9_KERNEL_NAMES = (
    "hier_v9_flat_post_collapse",
    "hier_v9_h1_int8_post_collapse",
    "hier_v9_h1_int6_post_collapse",
    "hier_v9_h1_fp4_post_collapse",
    "hier_v9_flat_int6_post_collapse",
    "hier_v9_h1_int6_coal_post_collapse",
    "hier_v9_h1_int6_t2_post_collapse",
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
    for line_no, raw in enumerate(text.splitlines(keepends=True), 1):
        line = raw.rstrip("\r\n")
        if TAG in line and (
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


def _strip_markers(text: str) -> str:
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
        raise PatchError(f"{TAG} markers remain after strip")
    return out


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
# Structural direct transforms (idempotent + exactly reversible)
# ---------------------------------------------------------------------------
def _sub_exact(text: str, old: str, new: str, what: str, count: int):
    co = text.count(old)
    cn = text.count(new)
    if co == 0 and cn == count:
        return text
    if co == count and cn == 0:
        return text.replace(old, new)
    raise PatchError(
        f"{what}: expected old x{count} or new x{count}, "
        f"got old={co} new={cn}"
    )


def _rev_exact(text: str, old: str, new: str, what: str, count: int):
    co = text.count(old)
    cn = text.count(new)
    if cn == count and co == 0:
        return text.replace(new, old)
    if co == count and cn == 0:
        return text
    raise PatchError(
        f"{what} revert: expected old x{count} or new x{count}, "
        f"got old={co} new={cn}"
    )


def _kernel_seq_params(text: str, add: bool) -> str:
    out = text
    for name in V9_KERNEL_NAMES:
        pat = re.compile(rf"({re.escape(name)}\((?:[^()]*))\)")

        def repl(m):
            args = m.group(1)
            if add:
                if "int seq_len" in args:
                    return m.group(0)
                return args + ",\n    int seq_len)"
            if "int seq_len" in args:
                return args.replace(",\n    int seq_len", "") + ")"
            return m.group(0)

        out_new, n = pat.subn(repl, out, count=1)
        if n != 1:
            raise PatchError(
                f"v9 kernel definition not uniquely found: {name} ({n})"
            )
        out = out_new
    return out


_PY_IPC_OLD = "HIER_IPC_HEADER_BYTES = 128 * 1024"
_PY_IPC_NEW = "HIER_IPC_HEADER_BYTES = 192 * 1024"
_CUDA_IPC_OLD = "constexpr int64_t IPC_HEADER_BYTES = 128 * 1024;"
_CUDA_IPC_NEW = "constexpr int64_t IPC_HEADER_BYTES = 192 * 1024;"
_SEQ_ALLOC_OLD = (
    "            self._hier_seq_h12 = torch.zeros(MAX_BLOCKS, "
    "dtype=torch.int32, device=self.device)"
)
_SEQ_ALLOC_NEW = (
    "            self._hier_seq_h12 = torch.zeros(HIER_V9_COAL_MAX_BLOCKS, "
    "dtype=torch.int32, device=self.device)"
)
_SEQ_DMA_OLD = (
    "            self._hier_seq_ag_dma = torch.zeros(MAX_BLOCKS, "
    "dtype=torch.int32, device=self.device)"
)
_SEQ_DMA_NEW = (
    "            self._hier_seq_ag_dma = torch.zeros(HIER_V9_COAL_MAX_BLOCKS, "
    "dtype=torch.int32, device=self.device)"
)
_SEQ_AGH1_OLD = (
    "            self._hier_seq_ag_h1 = torch.zeros(\n"
    "                MAX_BLOCKS, dtype=torch.int32, device=self.device\n"
    "            )"
)
_SEQ_AGH1_NEW = (
    "            self._hier_seq_ag_h1 = torch.zeros(\n"
    "                HIER_V9_COAL_MAX_BLOCKS, dtype=torch.int32, device=self.device\n"
    "            )"
)
_ADV_ALL_OLD = "  if (b == 0 && tid >= nb && tid < MAX_BLOCKS) seq[tid] = gen;"
_ADV_ALL_NEW = "  if (b == 0 && tid >= nb && tid < V9_COAL_MAX_BLOCKS) seq[tid] = gen;"
_ADV_SEQ_OLD = "advance_seq_all(seq_h12, b, nb, tid, gen);"
_ADV_SEQ_NEW = "advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);"

_LAUNCH_SIG_OLD = (
    "                    double norm_eps, int64_t spin_cycles) {\n"
    "  TORCH_CHECK(rows >= 1 && rows <= hiernv12::V9_CAPACITY,"
)
_LAUNCH_SIG_NEW = (
    "                    double norm_eps, int64_t spin_cycles,\n"
    "                    int64_t seq_numel) {\n"
    "  const int seq_len = hiernv12::hier_v9_cap_seq_len(seq_numel);\n"
    "  TORCH_CHECK(rows >= 1 && rows <= hiernv12::V9_CAPACITY,"
)

_Q6_LAUNCH_OLD = (
    "        static_cast<unsigned long long>(spin_cycles), "
    "static_cast<int>(rows));"
)
_Q6_LAUNCH_NEW = (
    "        static_cast<unsigned long long>(spin_cycles), "
    "static_cast<int>(rows),\n        seq_len);"
)
_FLAT_LAUNCH_OLD = (
    "        static_cast<float>(norm_eps),\n"
    "        static_cast<unsigned long long>(spin_cycles));"
)
_FLAT_LAUNCH_NEW = (
    "        static_cast<float>(norm_eps),\n"
    "        static_cast<unsigned long long>(spin_cycles), seq_len);"
)

_WRAPPER_TAIL_OLD = (
    "      ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes, norm_eps,\n"
    "      spin_cycles);"
)
_WRAPPER_TAIL_NEW = (
    "      ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes, norm_eps,\n"
    "      spin_cycles, seq_h12.numel());"
)
_FLAT_INT6_LAUNCH_OLD = (
    "      ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes,\n"
    "      static_cast<float>(norm_eps), "
    "static_cast<unsigned long long>(spin_cycles));"
)
_FLAT_INT6_LAUNCH_NEW = (
    "      ipc_h1_base, ipc_slot_bytes, h1_base_off, h1_slot_bytes,\n"
    "      static_cast<float>(norm_eps), "
    "static_cast<unsigned long long>(spin_cycles),\n"
    "      hiernv12::hier_v9_cap_seq_len(seq_h12.numel()));"
)

_V9_CALL_OLD = (
    "        if finalize:\n"
    "            launch(routes, route_weights, shared, *tail)\n"
    "        else:\n"
    "            launch(x, *tail)"
)
_V9_CALL_NEW = (
    "        _coal_v2_extra = ()\n"
    "        if locals().get(\"_coal_v2_active\", False):\n"
    "            _coal_v2_extra = (\n"
    "                int(bool(getattr(self, \"hier_v9_coal_qpi_push\", False))),\n"
    "                int(getattr(self, \"hier_v9_coal_max_blocks\", 32)),\n"
    "            )\n"
    "        if finalize:\n"
    "            launch(routes, route_weights, shared, *tail, *_coal_v2_extra)\n"
    "        else:\n"
    "            launch(x, *tail, *_coal_v2_extra)"
)


def _apply_direct(text: str) -> str:
    text = _sub_exact(text, _PY_IPC_OLD, _PY_IPC_NEW, "python IPC header", 1)
    text = _sub_exact(
        text, _CUDA_IPC_OLD, _CUDA_IPC_NEW, "cuda IPC header", 1
    )
    text = _sub_exact(
        text, _SEQ_ALLOC_OLD, _SEQ_ALLOC_NEW, "seq_h12 allocation", 1
    )
    text = _sub_exact(
        text, _SEQ_DMA_OLD, _SEQ_DMA_NEW, "seq_ag_dma allocation", 1
    )
    text = _sub_exact(
        text, _SEQ_AGH1_OLD, _SEQ_AGH1_NEW, "seq_ag_h1 allocation", 1
    )
    text = _sub_exact(
        text, _ADV_ALL_OLD, _ADV_ALL_NEW, "advance_seq_all 64-slot bound", 1
    )
    text = _kernel_seq_params(text, add=True)
    text = _sub_exact(text, _ADV_SEQ_OLD, _ADV_SEQ_NEW, "v9 advance seq", 27)
    text = _sub_exact(
        text, _LAUNCH_SIG_OLD, _LAUNCH_SIG_NEW, "v9 launch signature", 1
    )
    text = _sub_exact(
        text, _Q6_LAUNCH_OLD, _Q6_LAUNCH_NEW, "v9 q6 launch call", 5
    )
    text = _sub_exact(
        text, _FLAT_LAUNCH_OLD, _FLAT_LAUNCH_NEW, "v9 flat launch call", 1
    )
    text = _sub_exact(
        text, _WRAPPER_TAIL_OLD, _WRAPPER_TAIL_NEW, "v9 wrapper tail", 12
    )
    text = _sub_exact(
        text,
        _FLAT_INT6_LAUNCH_OLD,
        _FLAT_INT6_LAUNCH_NEW,
        "v9 flat_int6 launch call",
        2,
    )
    text = _sub_exact(text, _V9_CALL_OLD, _V9_CALL_NEW, "v9 tail call", 1)
    return text


def _undo_direct(text: str) -> str:
    text = _rev_exact(text, _V9_CALL_OLD, _V9_CALL_NEW, "v9 tail call", 1)
    text = _rev_exact(
        text,
        _FLAT_INT6_LAUNCH_OLD,
        _FLAT_INT6_LAUNCH_NEW,
        "v9 flat_int6 launch call",
        2,
    )
    text = _rev_exact(
        text, _WRAPPER_TAIL_OLD, _WRAPPER_TAIL_NEW, "v9 wrapper tail", 12
    )
    text = _rev_exact(
        text, _FLAT_LAUNCH_OLD, _FLAT_LAUNCH_NEW, "v9 flat launch call", 1
    )
    text = _rev_exact(
        text, _Q6_LAUNCH_OLD, _Q6_LAUNCH_NEW, "v9 q6 launch call", 5
    )
    text = _rev_exact(
        text, _LAUNCH_SIG_OLD, _LAUNCH_SIG_NEW, "v9 launch signature", 1
    )
    text = _rev_exact(text, _ADV_SEQ_OLD, _ADV_SEQ_NEW, "v9 advance seq", 27)
    text = _kernel_seq_params(text, add=False)
    text = _rev_exact(
        text, _ADV_ALL_OLD, _ADV_ALL_NEW, "advance_seq_all 64-slot bound", 1
    )
    text = _rev_exact(
        text, _SEQ_AGH1_OLD, _SEQ_AGH1_NEW, "seq_ag_h1 allocation", 1
    )
    text = _rev_exact(
        text, _SEQ_DMA_OLD, _SEQ_DMA_NEW, "seq_ag_dma allocation", 1
    )
    text = _rev_exact(
        text, _SEQ_ALLOC_OLD, _SEQ_ALLOC_NEW, "seq_h12 allocation", 1
    )
    text = _rev_exact(
        text, _CUDA_IPC_OLD, _CUDA_IPC_NEW, "cuda IPC header", 1
    )
    text = _rev_exact(text, _PY_IPC_OLD, _PY_IPC_NEW, "python IPC header", 1)
    return text


# ---------------------------------------------------------------------------
# New CUDA/Python blocks
# ---------------------------------------------------------------------------
PY_CONSTS_BODY = 'HIER_V9_COAL_MAX_BLOCKS = 64'

CONSTS_BODY = 'constexpr int V9_COAL_MAX_BLOCKS = 64;'

HOST_FLAGS_BODY = '''Flag v9_coal_ch0[2][V9_COAL_MAX_BLOCKS];
Flag v9_coal_ch1[2][V9_COAL_MAX_BLOCKS];'''

IPC_FLAGS_BODY = '''Flag v9_coal_rs[2][V9_COAL_MAX_BLOCKS];
Flag v9_coal_ag[2][V9_COAL_MAX_BLOCKS];'''

ADVANCE_SEQ_V9_BODY = r'''__device__ __forceinline__ void advance_seq_v9(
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
}'''

HOST_KERNELS_BODY = r'''// =========================================================================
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
}'''

HOST_LAUNCHERS_BODY = r'''template <bool kFinalize>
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
}'''

HOST_PYBIND_BODY = r'''m.def("launch_hier_v9_h1_int6_coal_v2_post_collapse",
      &launch_hier_v9_h1_int6_coal_v2_post_collapse);
m.def("launch_hier_v9_h1_int6_coal_v2_finalize",
      &launch_hier_v9_h1_int6_coal_v2_finalize);'''

HOST_INIT_ENV_BODY = '''self.hier_v9_int6_coal_v2 = _v9_coal_bool_env(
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
)'''

HOST_ADAPTER_ENV_BODY = '''self.v9_int6_coal_v2 = bool(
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
self.v9_coal_max_blocks = _adapter_max_blocks'''

HOST_V9_COAL_GATE_BODY = '''_coal_v2_active = False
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
        self.hier_v9_coal_max_blocks = _mb_env'''


def _require_v081_base(text: str) -> None:
    for needle in (
        f"// >>> {V08_TAG}:kernels BEGIN",
        f"// <<< {V08_TAG}:pybind END",
        f"# >>> {V08_TAG}:v9_coal_gate BEGIN",
    ):
        if needle not in text:
            raise PatchError(
                "HIER_V9_COAL_V2 requires the v0.8.1 overlay carrying the "
                f"v0.8.0 {V08_TAG} markers; missing: {needle!r}"
            )


def patch_text(text: str) -> str:
    """Patch host_shm_all_reduce.py; idempotent and marker-delimited."""
    # Fail loudly on malformed v2 markers, and normalize a re-patch by
    # stripping existing v2 marker blocks first (direct transforms stay).
    _find_markers(text)
    _require_v081_base(text)
    text = _strip_markers(text)
    text = _apply_direct(text)
    markers = _find_markers(text)

    text = _apply_insert(
        text, markers, "py_consts", "#",
        "HIER_MAX_CHUNKS = 16\n",
        PY_CONSTS_BODY, "", after=True,
    )
    markers = _find_markers(text)
    text = _apply_insert(
        text, markers, "consts", "//",
        "constexpr int MAX_BLOCKS = 32;\nconstexpr int MAX_CHUNKS = 16;\n",
        CONSTS_BODY, "", after=True,
    )
    markers = _find_markers(text)
    text = _apply_insert(
        text, markers, "host_flags", "//",
        "  // <<< HIER_V9_EXT:host_flags END\n",
        HOST_FLAGS_BODY, "  ", after=True,
    )
    markers = _find_markers(text)
    text = _apply_insert(
        text, markers, "ipc_flags", "//",
        "  // <<< HIER_V9_EXT:ipc_flags END\n",
        IPC_FLAGS_BODY, "  ", after=True,
    )
    markers = _find_markers(text)
    text = _apply_insert(
        text, markers, "advance_seq_v9", "//",
        "__device__ __forceinline__ void advance_seq_all(\n"
        "    uint32_t* __restrict__ seq, int b, int nb, int tid, uint32_t gen) {\n"
        "  if (tid == 0) seq[b] = gen;\n"
        "  if (b == 0 && tid >= nb && tid < V9_COAL_MAX_BLOCKS) seq[tid] = gen;\n"
        "}\n",
        ADVANCE_SEQ_V9_BODY, "", after=True,
    )
    markers = _find_markers(text)
    text = _apply_insert(
        text, markers, "kernels", "//",
        "}  // namespace hiernv12\n",
        HOST_KERNELS_BODY, "", after=False,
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
        f"  // <<< {V08_TAG}:pybind END\n",
        HOST_PYBIND_BODY, "  ", after=True,
    )
    markers = _find_markers(text)
    text = _apply_insert(
        text, markers, "init_env", "#",
        f"            # <<< {V08_TAG}:init_env END\n",
        HOST_INIT_ENV_BODY, "            ", after=True,
    )
    markers = _find_markers(text)
    text = _apply_insert(
        text, markers, "adapter_env", "#",
        f"        # <<< {V08_TAG}:adapter_env END\n",
        HOST_ADAPTER_ENV_BODY, "        ", after=True,
    )
    markers = _find_markers(text)
    text = _apply_insert(
        text, markers, "v9_coal_gate", "#",
        f"        # <<< {V08_TAG}:v9_coal_gate END\n",
        HOST_V9_COAL_GATE_BODY, "        ", after=True,
    )
    return text


def revert_text(text: str) -> str:
    """Remove every HIER_V9_COAL_V2 marker region and undo direct edits."""
    _find_markers(text)
    out = _strip_markers(text)
    out = _undo_direct(out)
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
    return subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), *argv],
        capture_output=True, text=True, timeout=60,
    )


def cpu_selftest() -> int:
    src = _default_src()
    if not src.is_file():
        raise SystemExit(f"overlay not found: {src}")
    current = src.read_text(encoding="utf-8")
    base = revert_text(current)
    patched = patch_text(base)
    checks = 0
    if current != base:
        assert patch_text(current) == patched, (
            "upgrade of already-patched overlay copy is not byte-identical"
        )
        assert revert_text(patched) == base
        checks += 1
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        work = td_path / HOST_NAME
        work.write_text(base, encoding="utf-8")
        os.chmod(work, 0o640)

        r = _run_cli_self(["--src", str(work), "--dry-run"])
        assert r.returncode == 0, f"dry-run failed: {r.stderr or r.stdout}"
        assert work.read_text(encoding="utf-8") == base
        assert (work.stat().st_mode & 0o777) == 0o640
        assert sorted(p.name for p in td_path.iterdir()) == [HOST_NAME]
        checks += 1

        r = _run_cli_self(["--src", str(work), "--check"])
        assert r.returncode != 0, "--check passed on unpatched copy"
        checks += 1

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

        r = _run_cli_self(["--src", str(work), "--dst", str(dst), "--check"])
        assert r.returncode == 0, f"--check failed: {r.stderr or r.stdout}"
        r = _run_cli_self(["--src", str(work), "--dst", str(dst)])
        assert r.returncode == 0
        assert "0 changed" in r.stdout, f"2nd apply changed: {r.stdout!r}"
        assert dst.read_text(encoding="utf-8") == patched
        assert (dst.stat().st_mode & 0o777) == 0o640
        checks += 1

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

        stale = patched.replace(
            "constexpr int V9_COAL_MAX_BLOCKS = 64;",
            "constexpr int V9_COAL_MAX_BLOCKS = 999;",
            1,
        )
        assert stale != patched, "stale constant replace was a no-op"
        stale = stale.replace(
            f"// >>> {TAG}:kernels BEGIN\n",
            f"// >>> {TAG}:kernels BEGIN\n// stale drift\n",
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

        bad_cases = [
            (
                "half-present",
                patched.replace(
                    f"// <<< {TAG}:kernels END\n", "", 1
                ),
            ),
            (
                "duplicate",
                patched.replace(
                    f"// >>> {TAG}:kernels BEGIN\n",
                    f"// >>> {TAG}:kernels BEGIN\n"
                    f"// >>> {TAG}:kernels BEGIN\n",
                    1,
                ),
            ),
            (
                "unknown-region",
                patched.replace(
                    f"// >>> {TAG}:kernels BEGIN\n",
                    f"// >>> {TAG}:kernels BEGIN\n"
                    f"// >>> {TAG}:bogus BEGIN\n"
                    f"// <<< {TAG}:bogus END\n",
                    1,
                ),
            ),
            (
                "reversed",
                patched.replace(
                    f"// >>> {TAG}:kernels BEGIN\n",
                    "@@TMP_V2_BEGIN@@\n", 1,
                ).replace(
                    f"// <<< {TAG}:kernels END\n",
                    f"// >>> {TAG}:kernels BEGIN\n", 1,
                ).replace(
                    "@@TMP_V2_BEGIN@@\n",
                    f"// <<< {TAG}:kernels END\n", 1,
                ),
            ),
            (
                "malformed-line",
                patched.replace(
                    f"// >>> {TAG}:kernels BEGIN\n",
                    f"// >>> {TAG}:kernels BEGIN extra\n", 1,
                ),
            ),
        ]
        for label, bad in bad_cases:
            try:
                patch_text(bad)
            except PatchError:
                checks += 1
            else:
                raise AssertionError(f"malformed marker {label} did not raise")

        missing = base.replace(
            f"// >>> {V08_TAG}:kernels BEGIN\n",
            f"// >>> {V08_TAG}:kernels_MISSING BEGIN\n",
            1,
        )
        assert missing != base
        try:
            patch_text(missing)
        except PatchError:
            checks += 1
        else:
            raise AssertionError("missing v0.8.1 base anchor did not raise")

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
        checks += 1

    print(
        f"[cpu] HIER_V9_COAL_V2 patcher lifecycle passed ({checks} groups: "
        f"apply, check, idempotent-0-diff, stale-upgrade, malformed, revert, "
        f"mode, py_compile)"
    )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Patch host_shm_all_reduce.py for HIER_V9_COAL_V2"
    )
    parser.add_argument("--src", default=None)
    parser.add_argument("--dst", default=None)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--revert", action="store_true")
    parser.add_argument("--cpu-selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.cpu_selftest:
        raise SystemExit(cpu_selftest())
    src = Path(args.src) if args.src else _default_src()
    dst = Path(args.dst) if args.dst else None
    try:
        changed = process_file(
            src, dst, check=args.check, dry_run=args.dry_run,
            revert=args.revert,
        )
    except PatchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"{src} -> {dst or src}: {'changed' if changed else '0 changed'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
