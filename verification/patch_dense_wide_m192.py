#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track 3 patcher: insert lock-free S=1 wide MXFP8 (M = 65..192) hooks into
`dsv41_dense_mxfp8.py`.

The patched overlay is strictly fail-closed:
  * VLLM_OPT_DENSE_WIDE_M192 defaults to "0" (stock splitk_wide remains active).
  * Only (bucket, (K, N)) entries embedded in OPT_DENSE_WIDE_TABLE are routed
    to the wide library.  VLLM_OPT_DENSE_WIDE_FORCE=1 (testing only) routes all
    supported TP=4 shapes with tile_cfg=0 (auto).
  * The library path is VLLM_OPT_DENSE_WIDE_LIB (default
    /opt/opt20pct/libdense_mxfp8_wide.so).  CDLL load + init() happen inside
    prepare(layer), i.e. outside CUDA graph capture.
  * Every precondition (bias is None, bf16 contiguous 16 B aligned activation,
    exact Marlin 8-bit weight + scale shapes/alignment) is checked before any
    dispatch; any failure falls through to stock splitk_wide.

`--table-json <path>` embeds GPU-0 swept winning (bucket, K, N) -> tile_cfg data
(accepts the JSON emitted by verify_dense_wide_m192.py --gpu-test).  All edits
use idempotent `# >>> OPT_DENSE_WIDE_M192:* BEGIN/END` markers.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import py_compile
import re
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OVERLAYS = (
    REPO / "overlays-1214"
    if (REPO / "overlays-1214").is_dir()
    else REPO / "overlays"
)

BEGIN_TABLES = "# >>> OPT_DENSE_WIDE_M192:TABLES BEGIN"
END_TABLES = "# >>> OPT_DENSE_WIDE_M192:TABLES END"
BEGIN_PREPARE = "# >>> OPT_DENSE_WIDE_M192:PREPARE BEGIN"
END_PREPARE = "# >>> OPT_DENSE_WIDE_M192:PREPARE END"
BEGIN_GEMM = "# >>> OPT_DENSE_WIDE_M192:GEMM BEGIN"
END_GEMM = "# >>> OPT_DENSE_WIDE_M192:GEMM END"
BEGIN_SWIGLU = "# >>> OPT_DENSE_WIDE_M192:SWIGLU BEGIN"
END_SWIGLU = "# >>> OPT_DENSE_WIDE_M192:SWIGLU END"
BEGIN_SPLIT = "# >>> OPT_DENSE_WIDE_M192:SPLIT BEGIN"
END_SPLIT = "# >>> OPT_DENSE_WIDE_M192:SPLIT END"


class PatchError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Embedded Python block (rendered with the table dict)
# ---------------------------------------------------------------------------
_TABLES_TEMPLATE = r'''# >>> OPT_DENSE_WIDE_M192:TABLES BEGIN
# Lock-free S=1 wide MXFP8 (M = 65..192), zero workspace, CUDA-Graph/aux_stream safe.
OPT_DENSE_WIDE_TABLE = @@TABLE@@
OPT_DENSE_WIDE_TP4_SHAPES = {
    (5120, 1792),   # qkv_a
    (5120, 1152),   # shared_w13 (SwiGLU)
    (2048, 5120),   # wo_b
    (1280, 8192),   # wq_b
    (1280, 12288),  # wq_b + idx (split)
    (15360, 5120),  # DSpark main_proj
    (5120, 1536),   # DSpark context_wkv_proj
    (6144, 6400),   # Engram wkv
    (576, 5120),    # shared_w2
}
_OPT_DENSE_WIDE_LIB = None
_OPT_DENSE_WIDE_INIT_DEVS: set[int] = set()


def _opt_dense_wide_enabled() -> bool:
    return os.environ.get("VLLM_OPT_DENSE_WIDE_M192", "0") == "1"


def _opt_dense_wide_force() -> bool:
    return os.environ.get("VLLM_OPT_DENSE_WIDE_FORCE", "0") == "1"


def _opt_dense_wide_active() -> bool:
    return _opt_dense_wide_enabled() or _opt_dense_wide_force()


def _opt_dense_wide_bucket(M: int) -> int:
    for _b in (66, 78, 90, 102, 114, 126, 138, 150, 162, 174, 186, 192):
        if M <= _b:
            return _b
    return 192


def _opt_dense_wide_lookup(M: int, K: int, N: int):
    if not _opt_dense_wide_active() or M < 65 or M > 192:
        return None
    _cfg = OPT_DENSE_WIDE_TABLE.get((_opt_dense_wide_bucket(M), (K, N)))
    if _cfg is not None:
        return int(_cfg)
    if _opt_dense_wide_force() and (K, N) in OPT_DENSE_WIDE_TP4_SHAPES:
        return 0
    return None


def _opt_dense_wide_get_lib():
    global _OPT_DENSE_WIDE_LIB
    if _OPT_DENSE_WIDE_LIB is not None:
        return _OPT_DENSE_WIDE_LIB
    import ctypes as _ct
    _so = os.environ.get(
        "VLLM_OPT_DENSE_WIDE_LIB", "/opt/opt20pct/libdense_mxfp8_wide.so"
    )
    if not _so or not os.path.isfile(_so):
        _OPT_DENSE_WIDE_LIB = False
        return False
    try:
        _lib = _ct.CDLL(_so)
        _lib.sm80_dense_mxfp8_wide_init.argtypes = []
        _lib.sm80_dense_mxfp8_wide_init.restype = _ct.c_int
        _lib.sm80_dense_mxfp8_wide_gemm.argtypes = [
            _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
            _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_void_p,
        ]
        _lib.sm80_dense_mxfp8_wide_gemm.restype = _ct.c_int
        _lib.sm80_dense_mxfp8_wide_swiglu.argtypes = [
            _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
            _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_float, _ct.c_int, _ct.c_void_p,
        ]
        _lib.sm80_dense_mxfp8_wide_swiglu.restype = _ct.c_int
        _lib.sm80_dense_mxfp8_wide_split.argtypes = [
            _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
            _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_void_p,
        ]
        _lib.sm80_dense_mxfp8_wide_split.restype = _ct.c_int
    except Exception:
        _OPT_DENSE_WIDE_LIB = False
        return False
    _OPT_DENSE_WIDE_LIB = _lib
    return _lib


def _opt_dense_wide_prepare(device) -> None:
    if not _opt_dense_wide_active():
        return
    try:
        _lib = _opt_dense_wide_get_lib()
        if not _lib:
            return
        if getattr(device, "type", None) == "cuda" and device.index is not None:
            _idx = int(device.index)
        else:
            _idx = int(torch.cuda.current_device())
        if _idx in _OPT_DENSE_WIDE_INIT_DEVS:
            return
        try:
            if torch.cuda.is_current_stream_capturing():
                return
        except Exception:
            pass
        with torch.cuda.device(_idx):
            _rc = int(_lib.sm80_dense_mxfp8_wide_init())
        if _rc == 0:
            _OPT_DENSE_WIDE_INIT_DEVS.add(_idx)
    except Exception:
        pass


def _opt_dense_wide_preconditions(x2, w, s, size_k: int, size_n: int) -> bool:
    return (
        x2.dtype == torch.bfloat16
        and x2.is_contiguous()
        and x2.ndim == 2
        and x2.size(1) == size_k
        and (x2.data_ptr() & 15) == 0
        and w.ndim == 2
        and w.dtype == torch.int32
        and w.is_contiguous()
        and w.size(0) * 16 == size_k
        and w.size(1) == size_n * 4
        and (w.data_ptr() & 15) == 0
        and s.ndim == 2
        and s.dtype == torch.uint8
        and s.is_contiguous()
        and s.size(0) * 32 == size_k
        and s.size(1) == size_n
        and (s.data_ptr() & 15) == 0
    )


def _opt_dense_wide_ready(x2) -> bool:
    if x2.device.index is not None:
        _idx = int(x2.device.index)
    else:
        _idx = int(torch.cuda.current_device())
    return _idx in _OPT_DENSE_WIDE_INIT_DEVS


def _opt_dense_wide_try_gemm(x2, layer, size_k: int, size_n: int, bias, M: int):
    if not _opt_dense_wide_active() or M < 65 or M > 192 or bias is not None:
        return None
    if not getattr(layer, "_dense_mxfp8_ok", False):
        return None
    _cfg = _opt_dense_wide_lookup(M, size_k, size_n)
    if _cfg is None:
        return None
    w = layer.weight
    s = layer.weight_scale.view(torch.uint8)
    if not _opt_dense_wide_preconditions(x2, w, s, size_k, size_n):
        return None
    _lib = _opt_dense_wide_get_lib()
    if not _lib or not _opt_dense_wide_ready(x2):
        return None
    out = torch.empty(M, size_n, dtype=torch.bfloat16, device=x2.device)
    _rc = _lib.sm80_dense_mxfp8_wide_gemm(
        x2.data_ptr(), w.data_ptr(), s.data_ptr(), out.data_ptr(),
        M, size_n, size_k, int(_cfg),
        torch.cuda.current_stream(x2.device).cuda_stream,
    )
    if _rc != 0:
        return None
    return out


def _opt_dense_wide_try_swiglu(x2, layer, size_k: int, size_n: int, limit: float, M: int):
    if not _opt_dense_wide_active() or M < 65 or M > 192:
        return None
    if getattr(layer, "bias", None) is not None or getattr(layer, "gather_output", False):
        return None
    if not getattr(layer, "_dense_mxfp8_ok", False) or size_n % 128 != 0:
        return None
    _cfg = _opt_dense_wide_lookup(M, size_k, size_n)
    if _cfg is None:
        return None
    w = layer.weight
    s = layer.weight_scale.view(torch.uint8)
    if not _opt_dense_wide_preconditions(x2, w, s, size_k, size_n):
        return None
    _lib = _opt_dense_wide_get_lib()
    if not _lib or not _opt_dense_wide_ready(x2):
        return None
    out = torch.empty(M, size_n // 2, dtype=torch.bfloat16, device=x2.device)
    _rc = _lib.sm80_dense_mxfp8_wide_swiglu(
        x2.data_ptr(), w.data_ptr(), s.data_ptr(), out.data_ptr(),
        M, size_n, size_k, float(limit), int(_cfg),
        torch.cuda.current_stream(x2.device).cuda_stream,
    )
    if _rc != 0:
        return None
    return out


def _opt_dense_wide_try_split(
    x2, weight, weight_scale, size_n0: int, size_n1: int, size_k: int, M: int
):
    if not _opt_dense_wide_active() or M < 65 or M > 192:
        return None
    if size_n0 % 64 != 0 or size_n1 % 64 != 0:
        return None
    size_n = size_n0 + size_n1
    _cfg = _opt_dense_wide_lookup(M, size_k, size_n)
    if _cfg is None:
        return None
    s = weight_scale.view(torch.uint8)
    if not _opt_dense_wide_preconditions(x2, weight, s, size_k, size_n):
        return None
    _lib = _opt_dense_wide_get_lib()
    if not _lib or not _opt_dense_wide_ready(x2):
        return None
    out0 = torch.empty(M, size_n0, dtype=torch.bfloat16, device=x2.device)
    out1 = torch.empty(M, size_n1, dtype=torch.bfloat16, device=x2.device)
    _rc = _lib.sm80_dense_mxfp8_wide_split(
        x2.data_ptr(), weight.data_ptr(), s.data_ptr(),
        out0.data_ptr(), out1.data_ptr(),
        M, size_n0, size_n1, size_k, int(_cfg),
        torch.cuda.current_stream(x2.device).cuda_stream,
    )
    if _rc != 0:
        return None
    return out0, out1
# >>> OPT_DENSE_WIDE_M192:TABLES END
'''

_PREPARE_BLOCK = "\n".join([
    "        # >>> OPT_DENSE_WIDE_M192:PREPARE BEGIN",
    "        _opt_dense_wide_prepare(dev)",
    "        # >>> OPT_DENSE_WIDE_M192:PREPARE END",
]) + "\n"

_GEMM_BLOCK = "\n".join([
    "    # >>> OPT_DENSE_WIDE_M192:GEMM BEGIN",
    "    _opt_dense_wide_gemm_out = _opt_dense_wide_try_gemm(",
    "        x2, layer, size_k, size_n, bias, M",
    "    )",
    "    if _opt_dense_wide_gemm_out is not None:",
    "        return _opt_dense_wide_gemm_out.reshape(*x.shape[:-1], size_n)",
    "    # >>> OPT_DENSE_WIDE_M192:GEMM END",
]) + "\n"

_SWIGLU_BLOCK = "\n".join([
    "    # >>> OPT_DENSE_WIDE_M192:SWIGLU BEGIN",
    "    _opt_dense_wide_swiglu_out = _opt_dense_wide_try_swiglu(",
    "        x2, layer, size_k, size_n, float(limit), M",
    "    )",
    "    if _opt_dense_wide_swiglu_out is not None:",
    "        return _opt_dense_wide_swiglu_out.reshape(*x.shape[:-1], size_n // 2)",
    "    # >>> OPT_DENSE_WIDE_M192:SWIGLU END",
]) + "\n"

_SPLIT_BLOCK = "\n".join([
    "    # >>> OPT_DENSE_WIDE_M192:SPLIT BEGIN",
    "    _opt_dense_wide_split_out = _opt_dense_wide_try_split(",
    "        x2, weight, weight_scale, size_n0, size_n1, size_k, M",
    "    )",
    "    if _opt_dense_wide_split_out is not None:",
    "        return (",
    "            _opt_dense_wide_split_out[0].reshape(*x.shape[:-1], size_n0),",
    "            _opt_dense_wide_split_out[1].reshape(*x.shape[:-1], size_n1),",
    "        )",
    "    # >>> OPT_DENSE_WIDE_M192:SPLIT END",
]) + "\n"

ANCHOR_TABLES = "def _sm_count(device: torch.device | None) -> int:"
ANCHOR_PREPARE = "        cur = torch.cuda.current_stream(dev)"
ANCHOR_GEMM = (
    '    sel = select(M, size_k, size_n, _sm_count(x2.device))\n'
    '    if sel is None:\n'
    '        return None\n'
    '    kind, cfg, arg = sel\n'
    '    scr = scratch(x2.device)\n'
    '    if scr is None:\n'
    '        return None\n'
    '    part, cnt, part4 = scr\n'
    '    if kind != "streamk" and arg > 1 and part4.numel() < arg * M * size_n:\n'
    '        return None\n'
    '    ops = _ops()\n'
    '    if not hasattr(ops, "streamk"):\n'
    '        return None\n'
    '    out = torch.empty(M, size_n, dtype=torch.bfloat16, device=x2.device)\n'
    '    w, s = layer.weight, layer.weight_scale.view(torch.uint8)\n'
)
ANCHOR_SWIGLU = (
    '    ops = _ops()\n'
    '    scr = scratch(x2.device)\n'
    '    if scr is None:\n'
    '        return None\n'
    '    part, _cnt, part4 = scr\n'
    '    w, s = layer.weight, layer.weight_scale.view(torch.uint8)\n'
)
ANCHOR_SPLIT = (
    '    sel = select(M, size_k, size_n, _sm_count(x2.device))\n'
    '    if sel is None:\n'
    '        return None\n'
    '    kind, cfg, arg = sel\n'
    '    scr = scratch(x2.device)\n'
    '    if scr is None:\n'
    '        return None\n'
    '    part, cnt, part4 = scr\n'
    '    if kind != "streamk" and arg > 1 and part4.numel() < arg * M * size_n:\n'
    '        return None\n'
    '    ops = _ops()\n'
    '    if not hasattr(ops, "streamk"):\n'
    '        return None\n'
    '    s = weight_scale.view(torch.uint8)\n'
)


def _fmt_table(table: dict) -> str:
    if not table:
        return "{}"
    items = []
    for (bucket, (k, n)), cfg in sorted(table.items()):
        items.append(f"({int(bucket)}, ({int(k)}, {int(n)})): {int(cfg)}")
    if len(items) <= 2:
        return "{" + ", ".join(items) + "}"
    return "{\n    " + ",\n    ".join(items) + ",\n}"


def render_tables(table: dict) -> str:
    return _TABLES_TEMPLATE.replace("@@TABLE@@", _fmt_table(table))


# ---------------------------------------------------------------------------
# Table JSON parsing / sanitizing
# ---------------------------------------------------------------------------
def _find_helper(d, names):
    for nm in names:
        if nm in d:
            return d[nm]
    return None


def _cfg_value(v):
    if isinstance(v, dict):
        v = _find_helper(v, ("cfg", "tile_cfg", "winner_cfg", "winner"))
    if isinstance(v, bool) or not isinstance(v, int):
        return None
    return int(v)


def parse_table_blob(blob) -> tuple[dict, list[str]]:
    """Parse swept JSON into {(bucket, (K, N)): cfg}."""
    warnings: list[str] = []
    rows = []
    if isinstance(blob, dict):
        if "table" in blob and blob["table"] is not None:
            blob = blob["table"]
        elif "entries" in blob and isinstance(blob["entries"], list):
            blob = blob["entries"]
    if isinstance(blob, list):
        for row in blob:
            if isinstance(row, dict):
                b = _find_helper(row, ("bucket", "bucket_m", "M_bucket"))
                k = _find_helper(row, ("K", "k", "size_k"))
                n = _find_helper(row, ("N", "n", "size_n"))
                shape = row.get("shape")
                if isinstance(shape, (list, tuple)) and len(shape) == 2:
                    k, n = shape
                cfg = _find_helper(
                    row, ("cfg", "tile_cfg", "winner_cfg", "winner", "best_cfg")
                )
                if cfg is None:
                    cfg = row.get("best")
                rows.append((b, k, n, cfg))
            elif isinstance(row, (list, tuple)) and len(row) >= 4:
                rows.append((row[0], row[1], row[2], row[3]))
    elif isinstance(blob, dict):
        for key, val in blob.items():
            if isinstance(val, dict) and not any(
                nm in val for nm in ("cfg", "tile_cfg", "winner_cfg", "winner")
            ):
                # nested {bucket: {"K,N": cfg}} or {bucket: {K: {N: cfg}}}
                nums = re.findall(r"-?\d+", str(key))
                if len(nums) == 1 and isinstance(val, dict):
                    b = int(nums[0])
                    for k2, v2 in val.items():
                        nums2 = re.findall(r"-?\d+", str(k2))
                        if len(nums2) >= 2:
                            rows.append((b, int(nums2[0]), int(nums2[1]), v2))
                        elif len(nums2) == 1 and isinstance(v2, dict):
                            for n2, v3 in v2.items():
                                nums3 = re.findall(r"-?\d+", str(n2))
                                if nums3:
                                    rows.append((b, int(nums2[0]), int(nums3[0]), v3))
                    continue
            nums = re.findall(r"-?\d+", str(key))
            if len(nums) >= 3:
                rows.append((int(nums[0]), int(nums[1]), int(nums[2]), val))

    out: dict = {}
    for b, k, n, cfg in rows:
        try:
            bi, ki, ni = int(b), int(k), int(n)
        except Exception:
            warnings.append(f"bad row shape/bucket: {b!r} {k!r} {n!r}")
            continue
        cv = _cfg_value(cfg)
        if cv is None:
            warnings.append(f"bad cfg for ({bi}, {ki}, {ni}): {cfg!r}")
            continue
        if not (1 <= bi <= 192):
            warnings.append(f"bucket out of range: {bi}")
            continue
        if ki <= 0 or ni <= 0 or (ki & 63) != 0 or (ni & 63) != 0:
            warnings.append(f"shape must be >=64 and %64==0: ({ki}, {ni})")
            continue
        if cv not in (0, 1, 2, 3):
            warnings.append(f"cfg out of range for ({bi}, {ki}, {ni}): {cv}")
            continue
        if bi in (66, 78, 90, 102, 114, 126, 138, 150, 162, 174, 186, 192):
            out[(bi, (ki, ni))] = cv
        else:
            warnings.append(f"bucket not a sweep bucket: {bi}")
    return out, warnings


def extract_embedded_table(text: str) -> dict:
    b = text.find(BEGIN_TABLES)
    e = text.find(END_TABLES, b) if b != -1 else -1
    if b == -1 or e == -1:
        return {}
    block = text[b:e]
    try:
        tree = ast.parse(block)
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "OPT_DENSE_WIDE_TABLE":
                        val = ast.literal_eval(node.value)
                        if isinstance(val, dict):
                            out = {}
                            for key, cfg in val.items():
                                if (
                                    isinstance(key, tuple)
                                    and len(key) == 2
                                    and isinstance(key[1], tuple)
                                    and len(key[1]) == 2
                                ):
                                    out[(int(key[0]), (int(key[1][0]), int(key[1][1])))] = int(cfg)
                            return out
    except Exception:
        return {}
    return {}


# ---------------------------------------------------------------------------
# Marker application / revert
# ---------------------------------------------------------------------------
def _replace_or_insert(
    text: str, begin: str, end: str, anchor: str, block: str
) -> tuple[str, bool]:
    cb = text.count(begin)
    ce = text.count(end)
    if cb > 1:
        raise PatchError(f"multiple BEGIN markers for {begin}")
    if ce > 1:
        raise PatchError(f"multiple END markers for {end}")
    if cb == 1 and ce == 0:
        raise PatchError(f"malformed markers: {begin} without END")
    if cb == 0 and ce == 1:
        raise PatchError(f"malformed markers: {end} without BEGIN")
    if cb == 1:
        b = text.find(begin)
        e = text.find(end, b)
        if e == -1:
            raise PatchError(f"malformed markers: {begin} without END")
        eol = text.find("\n", e)
        eol = len(text) if eol == -1 else eol + 1
        line_start = text.rfind("\n", 0, b) + 1
        new_text = text[:line_start] + block + text[eol:]
        return new_text, new_text != text
    if text.count(anchor) != 1:
        raise PatchError(
            f"anchor for {begin} found {text.count(anchor)}x (expected 1)"
        )
    idx = text.find(anchor)
    line_start = text.rfind("\n", 0, idx) + 1
    new_text = text[:line_start] + block + text[line_start:]
    return new_text, True


def apply_blocks(text: str, table: dict) -> tuple[str | None, str]:
    blocks = (
        ("tables", BEGIN_TABLES, END_TABLES, ANCHOR_TABLES, render_tables(table)),
        ("prepare", BEGIN_PREPARE, END_PREPARE, ANCHOR_PREPARE, _PREPARE_BLOCK),
        ("gemm", BEGIN_GEMM, END_GEMM, ANCHOR_GEMM, _GEMM_BLOCK),
        ("swiglu", BEGIN_SWIGLU, END_SWIGLU, ANCHOR_SWIGLU, _SWIGLU_BLOCK),
        ("split", BEGIN_SPLIT, END_SPLIT, ANCHOR_SPLIT, _SPLIT_BLOCK),
    )
    cur = text
    changed = []
    for name, begin, end, anchor, block in blocks:
        cur, ch = _replace_or_insert(cur, begin, end, anchor, block)
        if ch:
            changed.append(name)
    if not changed:
        return None, "up-to-date"
    return cur, "patched:" + ",".join(changed)


def revert_blocks(text: str) -> tuple[str | None, str]:
    cur = text
    removed = []
    for begin, end in (
        (BEGIN_TABLES, END_TABLES),
        (BEGIN_PREPARE, END_PREPARE),
        (BEGIN_GEMM, END_GEMM),
        (BEGIN_SWIGLU, END_SWIGLU),
        (BEGIN_SPLIT, END_SPLIT),
    ):
        cb = cur.count(begin)
        ce = cur.count(end)
        if cb == 0 and ce == 0:
            continue
        if cb != 1 or ce != 1:
            raise PatchError(f"malformed markers for {begin}")
        b = cur.find(begin)
        e = cur.find(end, b)
        if e == -1:
            raise PatchError(f"malformed markers: {begin} without END")
        eol = cur.find("\n", e)
        eol = len(cur) if eol == -1 else eol + 1
        line_start = cur.rfind("\n", 0, b) + 1
        cur = cur[:line_start] + cur[eol:]
        removed.append(begin)
    if not removed:
        return None, "absent"
    return cur, "reverted"


def _write_atomic(path: str, text: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    with tempfile.TemporaryDirectory(prefix=".dense_wide_", dir=parent) as td:
        tmp = os.path.join(td, "dsv41_dense_mxfp8.py")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        py_compile.compile(tmp, cfile=os.path.join(td, "m.pyc"), doraise=True)
        if os.path.exists(path):
            shutil.copymode(path, tmp)
        os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--overlays-dir", default=str(DEFAULT_OVERLAYS))
    ap.add_argument("--src", default=None, help="override target .py path")
    ap.add_argument("--table-json", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()

    src = args.src or os.path.join(args.overlays_dir, "dsv41_dense_mxfp8.py")
    if not os.path.isfile(src):
        print(f"[FAIL] source not found: {src}")
        return 2
    with open(src, "r", encoding="utf-8") as f:
        text = f.read()

    try:
        if args.revert:
            new_text, status = revert_blocks(text)
            if args.check:
                print("REVERTED" if new_text is None else f"STILL-PATCHED ({status})")
                return 0 if new_text is None else 1
            if new_text is None:
                print("   skip   (already unpatched)")
                return 0
            if args.dry_run:
                print(f"   {status} (dry-run)")
                return 0
            _write_atomic(src, new_text)
            print(f"   {status}")
            return 0

        if args.table_json is not None:
            with open(args.table_json, "r", encoding="utf-8") as f:
                blob = json.load(f)
            table, warnings = parse_table_blob(blob)
            for w in warnings:
                print("   warn  ", w)
        else:
            table = extract_embedded_table(text)

        new_text, status = apply_blocks(text, table)
        if args.check:
            print("OK" if new_text is None else f"NEEDS-PATCH ({status})")
            return 0 if new_text is None else 1
        if new_text is None:
            print("   skip   opt-dense-wide-m192 (already current)")
            return 0
        if args.dry_run:
            print(f"   {status} (dry-run)")
            return 0
        _write_atomic(src, new_text)
        print(f"   {status}")
        return 0
    except PatchError as exc:
        print(f"[FAIL] {exc}")
        return 2
    except Exception as exc:
        print(f"[FAIL] {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
