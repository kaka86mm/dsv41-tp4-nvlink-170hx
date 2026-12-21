#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track 4 harness for the SM80 BF16-TC MXFP4 MoE kernel.

Modes:
  --cpu-selftest (default): static source checks, ABI parity with
      patch_track_b_v2.py, SMEM/occupancy math, and a pure-torch Marlin
      MXFP4 pack/unpack roundtrip (no CUDA required).
  --gpu-test --lib-ctas3 <so3> --lib-ctas4 <so4>: accuracy vs FP32
      reference, bitwise ctas3==ctas4 parity, and latency sweeps on GPU 0.
  --bench-dense-sel [--overlays-dir <dir>]: optional dense MXFP8
      VLLM_OPT_DENSE_HDLAB_SEL=0/1 microbenchmark.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import os
import py_compile
import re
import shutil as _shutil
import struct
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
_LOCAL_CU = HERE / "mxfp4_bf16tc_sm80.cu"
CU_PATH = _LOCAL_CU if _LOCAL_CU.is_file() else HERE.parent / "kernels" / "mxfp4_bf16tc_sm80.cu"
PATCH_PATH = HERE / "patch_track_b_v2.py"


def _default_overlays_dir() -> Path:
    cand = HERE.parent / "overlays-1214"
    return cand if cand.is_dir() else HERE.parent / "overlays"

DENSE_SHAPES = (
    (5120, 1792),
    (1280, 8192),
    (1280, 12288),
    (2048, 5120),
    (5120, 1152),
    (576, 5120),
)


HYBRID_ARG_TYPES = [
    "c_void_p", "c_int", "c_int", "c_int", "c_int", "c_int",
    "c_void_p", "c_void_p", "c_void_p",
    "c_void_p", "c_void_p", "c_void_p", "c_int64",
]

# opt_mxfp4_bf16tc_w2_reduce: 9 data/scale/indices pointers, 10 ints, 1 stream ptr.
W2_REDUCE_ARG_TYPES = ["c_void_p"] * 9 + ["c_int"] * 10 + ["c_void_p"]


def _w2_reduce_argtypes():
    conv = {
        "c_void_p": ctypes.c_void_p,
        "c_int": ctypes.c_int,
        "c_int64": ctypes.c_int64,
        "c_float": ctypes.c_float,
    }
    return [conv[t] for t in W2_REDUCE_ARG_TYPES]


def _hybrid_argtypes():
    return [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
    ]


def simulate_align_hybrid(topk_ids, num_experts, thresh, sm_bs, lg_bs):
    """Pure-Python reference for sm80_align_hybrid_tp4."""
    slots = len(topk_ids)
    counts = [0] * num_experts
    for e in topk_ids:
        if 0 <= e < num_experts:
            counts[e] += 1
    sorted_sm, eids_sm, off_sm = [], [], [0] * num_experts
    sorted_lg, eids_lg, off_lg = [], [], [0] * num_experts
    cur_sm = 0
    cur_lg = 0
    for e, c in enumerate(counts):
        if 0 < c <= thresh:
            blks = (c + sm_bs - 1) // sm_bs
            off_sm[e] = cur_sm
            eids_sm.extend([e] * blks)
            sorted_sm.extend([slots] * (blks * sm_bs))
            cur_sm += blks * sm_bs
        elif c > thresh:
            blks = (c + lg_bs - 1) // lg_bs
            off_lg[e] = cur_lg
            eids_lg.extend([e] * blks)
            sorted_lg.extend([slots] * (blks * lg_bs))
            cur_lg += blks * lg_bs
    cur_sm_pos = off_sm[:]
    cur_lg_pos = off_lg[:]
    for i, e in enumerate(topk_ids):
        if 0 <= e < num_experts:
            if counts[e] <= thresh:
                sorted_sm[cur_sm_pos[e]] = i
                cur_sm_pos[e] += 1
            else:
                sorted_lg[cur_lg_pos[e]] = i
                cur_lg_pos[e] += 1
    return sorted_sm, eids_sm, cur_sm, sorted_lg, eids_lg, cur_lg


def verify_hybrid_layout(topk_ids, num_experts, thresh, sm_bs, lg_bs,
                         sorted_sm, eids_sm, ntpp_sm, sorted_lg, eids_lg, ntpp_lg):
    """Return list of mismatches; empty means exact layout match."""
    errs = []
    slots = len(topk_ids)
    counts = [0] * num_experts
    for e in topk_ids:
        if 0 <= e < num_experts:
            counts[e] += 1
    expected = {}
    for i, e in enumerate(topk_ids):
        if 0 <= e < num_experts:
            expected.setdefault(e, []).append(i)

    sm_flat = [int(v) for v in sorted_sm]
    lg_flat = [int(v) for v in sorted_lg]
    e_sm = [int(v) for v in eids_sm]
    e_lg = [int(v) for v in eids_lg]
    ntpp_s = int(ntpp_sm)
    ntpp_l = int(ntpp_lg)

    exp_sm_tot = sum(((c + sm_bs - 1) // sm_bs) * sm_bs for c in counts if 0 < c <= thresh)
    exp_lg_tot = sum(((c + lg_bs - 1) // lg_bs) * lg_bs for c in counts if c > thresh)
    exp_sm_blk = sum((c + sm_bs - 1) // sm_bs for c in counts if 0 < c <= thresh)
    exp_lg_blk = sum((c + lg_bs - 1) // lg_bs for c in counts if c > thresh)
    if ntpp_s != exp_sm_tot or ntpp_l != exp_lg_tot:
        errs.append(f"ntpp mismatch sm={ntpp_s}/{exp_sm_tot} lg={ntpp_l}/{exp_lg_tot}")
    if len(sm_flat) != exp_sm_tot or len(lg_flat) != exp_lg_tot:
        errs.append(f"sorted len mismatch sm={len(sm_flat)}/{exp_sm_tot} lg={len(lg_flat)}/{exp_lg_tot}")
    if len(e_sm) != exp_sm_blk or len(e_lg) != exp_lg_blk:
        errs.append(f"eids len mismatch sm={len(e_sm)}/{exp_sm_blk} lg={len(e_lg)}/{exp_lg_blk}")
    if errs:
        return errs

    for bucket, flat, eids, bs, pred in (
        ("sm", sm_flat, e_sm, sm_bs, lambda c: 0 < c <= thresh),
        ("lg", lg_flat, e_lg, lg_bs, lambda c: c > thresh),
    ):
        pos = 0
        bi = 0
        seen = 0
        for e in range(num_experts):
            c = counts[e]
            if not pred(c):
                continue
            blks = (c + bs - 1) // bs
            if eids[bi:bi + blks] != [e] * blks:
                errs.append(f"{bucket}: eids mismatch at e={e}")
                return errs
            bi += blks
            chunk = flat[pos:pos + blks * bs]
            vals = [v for v in chunk if v != slots]
            if len(vals) != c:
                errs.append(f"{bucket}: count mismatch at e={e}: {len(vals)} != {c}")
                return errs
            if sorted(vals) != sorted(expected[e]):
                errs.append(f"{bucket}: slot set mismatch at e={e}")
                return errs
            if chunk[c:] != [slots] * (blks * bs - c):
                errs.append(f"{bucket}: padding not sentinel at e={e}")
                return errs
            if len(set(vals)) != len(vals):
                errs.append(f"{bucket}: duplicate slot at e={e}")
                return errs
            seen += len(vals)
            pos += blks * bs
        if pos != len(flat) or bi != len(eids):
            errs.append(f"{bucket}: trailing mismatch pos={pos}/{len(flat)} bi={bi}/{len(eids)}")
    return errs


# ---------------------------------------------------------------------------
# Pure-torch Marlin MXFP4 packing (matches mxfp4_bf16tc_sm80.cu / vLLM layout)
# ---------------------------------------------------------------------------
def pack_marlin_mxfp4(nibbles: torch.Tensor, scales: torch.Tensor):
    """Pack logical E2M1 nibbles [E, N, K] and e8m0 scales [E, K//32, N].

    Returns:
      w_marlin [E, K//16, 2*N] int32 (4-bit Marlin layout)
      s_marlin [E, K//32, N] uint8 (Marlin-permuted e8m0 groups)
    """
    E, N, K = nibbles.shape
    assert N % 64 == 0 and K % 32 == 0, (N, K)
    B = N // 64
    R = K // 16
    KG = K // 32

    # Logical axes: [E, B, W_hi(2), W_lo(2), F(2), G(8), R, Reg(2), T(4), Par(2)]
    x = nibbles.reshape(E, B, 2, 2, 2, 8, R, 2, 4, 2)
    # Target int32 column = B*128 + G*16 + T*4 + W_hi*2 + W_lo
    # Target nibble slot = Par*4 + F*2 + Reg
    x = x.permute(0, 6, 1, 5, 8, 2, 3, 9, 4, 7).reshape(E, R, 2 * N, 8)
    xi = x.to(torch.int64)
    w_i64 = (
        xi[..., 0]
        | (xi[..., 1] << 4)
        | (xi[..., 2] << 8)
        | (xi[..., 3] << 12)
        | (xi[..., 4] << 16)
        | (xi[..., 5] << 20)
        | (xi[..., 6] << 24)
        | (xi[..., 7] << 28)
    )
    w_marlin = w_i64.to(torch.int32).contiguous()

    # Scale byte offset within each 64-column tile:
    # 8*G + 4*W_hi + 2*F + W_lo
    s = scales.reshape(E, KG, B, 2, 2, 2, 8)
    s = s.permute(0, 1, 2, 6, 3, 5, 4).reshape(E, KG, N).contiguous()
    return w_marlin, s


def unpack_marlin_mxfp4(w_marlin: torch.Tensor, s_marlin: torch.Tensor, N: int, K: int):
    """Inverse of pack_marlin_mxfp4 -> logical nibbles [E,N,K], scales [E,K//32,N]."""
    E = w_marlin.shape[0]
    B = N // 64
    R = K // 16
    KG = K // 32
    wi = w_marlin.to(torch.int64) & 0xFFFFFFFF
    parts = [((wi >> (4 * i)) & 0xF).to(torch.uint8) for i in range(8)]
    x = torch.stack(parts, dim=-1).reshape(E, R, B, 8, 4, 2, 2, 2, 2, 2)
    # target axes after flatten: [E,R,B,G,T,W_hi,W_lo,Par,F,Reg]
    # desired logical: [E,B,W_hi,W_lo,F,G,R,Reg,T,Par]
    x = x.permute(0, 2, 5, 6, 8, 3, 1, 9, 4, 7).reshape(E, N, K).contiguous()

    s = s_marlin.reshape(E, KG, B, 8, 2, 2, 2)
    # axes [E,KG,B,G,W_hi,F,W_lo] -> [E,KG,B,W_hi,W_lo,F,G]
    s = s.permute(0, 1, 2, 4, 6, 5, 3).reshape(E, KG, N).contiguous()
    return x, s


# ---------------------------------------------------------------------------
# CPU selftest
# ---------------------------------------------------------------------------
def _extract_extern_c_body(text: str) -> str:
    m = re.search(r'extern\s+"C"\s*\{', text)
    if m is None:
        raise AssertionError('extern "C" block not found')
    start = m.end()
    depth = 1
    i = start
    while i < len(text) and depth:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        raise AssertionError('unterminated extern "C" block')
    return text[start : i - 1]


def _parse_c_args(body: str, name: str) -> list[str]:
    m = re.search(r"\bint\s+" + re.escape(name) + r"\s*\(", body)
    if m is None:
        raise AssertionError(f"C function {name} not found")
    i = m.end()
    depth = 1
    j = i
    while j < len(body) and depth:
        if body[j] == "(":
            depth += 1
        elif body[j] == ")":
            depth -= 1
        j += 1
    args_text = body[i : j - 1].strip()
    if not args_text or args_text == "void":
        return []
    out = []
    for raw in args_text.split(","):
        arg = raw.strip()
        arg = re.sub(r"\s+[A-Za-z_][A-Za-z0-9_]*$", "", arg).strip()
        if "*" in arg:
            out.append("c_void_p")
        elif arg in ("int", "int32_t"):
            out.append("c_int")
        elif arg == "int64_t":
            out.append("c_int64")
        elif arg == "float":
            out.append("c_float")
        else:
            raise AssertionError(f"unrecognized arg type in {name}: {raw!r}")
    return out


def _parse_patch_argtypes(text: str, name: str) -> list[str]:
    m = re.search(
        r"opt_mxfp4_bf16tc_" + re.escape(name) + r"\.argtypes\s*=\s*\[(.*?)\]",
        text,
        re.S,
    )
    if m is None:
        raise AssertionError(f"argtypes for {name} not found in patch")
    body = "\n".join(line.split("#", 1)[0] for line in m.group(1).splitlines())
    out = []
    for tok in re.findall(r"ctypes\.(c_void_p|c_int|c_float|c_double|c_size_t)|_ct\.(c_void_p|c_int|c_float|c_double|c_size_t)|_vp|_ci|_cf", body):
        if isinstance(tok, tuple):
            t = next(x for x in tok if x)
            out.append(t)
        elif tok == "_vp":
            out.append("c_void_p")
        elif tok == "_ci":
            out.append("c_int")
        elif tok == "_cf":
            out.append("c_float")
    # The patch uses _ct.c_void_p directly.
    if not out:
        out = re.findall(r".*?(c_void_p|c_int|c_float)", body)
    return out


def tile_stats(bm: int, ctas64: int = 4, fuse_swiglu: bool = False) -> dict[str, int]:
    threads = 128
    min_ctas = (3 if fuse_swiglu else ctas64) if bm == 64 else 4
    stages = 3 if bm == 64 else 4
    meta_bytes = ((bm * 12 + (bm // 16) * 4 + 127) // 128) * 128
    a_bytes = bm * 64 * 2
    b_bytes = 4 * 2 * 32 * 16
    scale_bytes = 2 * 128
    stage_bytes = a_bytes + b_bytes + scale_bytes
    shared_bytes = meta_bytes + stages * stage_bytes
    return {
        "threads": threads,
        "min_ctas": min_ctas,
        "stages": stages,
        "meta_bytes": meta_bytes,
        "a_bytes": a_bytes,
        "b_bytes": b_bytes,
        "scale_bytes": scale_bytes,
        "shared_bytes": shared_bytes,
    }


def run_cpu_selftest(cu_path: str = str(CU_PATH), patch_path: str = str(PATCH_PATH)) -> None:
    cu = open(cu_path, "r", encoding="utf-8").read()
    patch = open(patch_path, "r", encoding="utf-8").read()
    patch_tp4_text = open(HERE / "patch_tp4_hybrid_moe.py", "r", encoding="utf-8").read()
    errors: list[str] = []
    n_checks = [0]

    def check(cond: bool, msg: str) -> None:
        n_checks[0] += 1
        if not cond:
            errors.append(msg)

    # 1. Occupancy selector & static_assert.
    m = re.search(
        r"#ifndef\s+OPT_BF16TC_BM64_CTAS\s*\n\s*#define\s+OPT_BF16TC_BM64_CTAS\s+(\d+)",
        cu,
    )
    check(m is not None and m.group(1) == "4",
          "OPT_BF16TC_BM64_CTAS must be defined and default to 4")
    check(re.search(
        r"OPT_BF16TC_BM64_CTAS\s*==\s*3\s*\|\|\s*OPT_BF16TC_BM64_CTAS\s*==\s*4",
        cu), "missing static_assert restricting OPT_BF16TC_BM64_CTAS to 3 or 4")
    check(re.search(
        r"min_ctas\s*=\s*\n?\s*\(\s*BM\s*==\s*64\s*\)\s*\?\s*(?:\(\s*FUSE_SWIGLU\s*\?\s*3\s*:\s*OPT_BF16TC_BM64_CTAS\s*\)|OPT_BF16TC_BM64_CTAS)\s*:\s*4",
        cu), "Bf16Tile min_ctas must select OPT_BF16TC_BM64_CTAS for BM=64")
    check(re.search(
        r"stages\s*=\s*\(\s*BM\s*==\s*64\s*\)\s*\?\s*3\s*:\s*4",
        cu), "Bf16Tile stages must be 3 for BM=64 and 4 otherwise")
    check(re.search(
        r"\(\s*ROWS_PER_COPY\s*&\s*7\s*\)\s*==\s*0", cu) is not None and
        re.search(r"ROWS_PER_COPY\s*\*\s*BK\s*\*\s*2\s*==\s*\(\s*1\s*<<\s*11\s*\)", cu) is not None,
        "ROWS_PER_COPY stride static_assert missing")

    # 2. Register squeeze invariants.
    for tok in ("a_ptrs[", "a_bytes[", "s_A_dst["):
        check(tok not in cu, f"old array {tok} still present in CUDA source")
    for tok in ("a_valid_mask", "s_A_dst0", "A_k"):
        check(tok in cu, f"expected register-squeezed symbol {tok} missing")
    check("s_off1" not in cu, "s_off1 live register should be removed")

    # 2b. P1-7 / P2-2 / P2-4 source checks.
    check(re.search(
        r"kSqueezeAPtrs\s*=\s*\(\s*BM\s*==\s*64\s*\)\s*&&\s*\(\s*!FUSE_SWIGLU\s*\)\s*&&\s*\(\s*OPT_BF16TC_BM64_CTAS\s*==\s*4\s*\)",
        cu) is not None,
        "kSqueezeAPtrs must require BM==64 && !FUSE_SWIGLU && OPT_BF16TC_BM64_CTAS==4")
    check(re.search(r"Bf16Tile<BM>\s*::", cu) is None,
          "Bf16Tile<BM> must be Bf16Tile<BM, FUSE_SWIGLU>")
    check(re.search(r"\[\[maybe_unused\]\]\s+const\s+__nv_bfloat16\*\s+a_reg_ptrs", cu) is not None,
          "a_reg_ptrs must be [[maybe_unused]]")
    check(re.search(r"\[\[maybe_unused\]\]\s+const\s+__nv_bfloat16\*\s+A_k", cu) is not None,
          "A_k must be [[maybe_unused]]")

    # 3. SMEM arithmetic.
    stats = {bm: tile_stats(bm) for bm in (16, 32, 64)}
    stats_w13_64 = tile_stats(64, fuse_swiglu=True)
    check(stats[64]["shared_bytes"] == 38528,
          f"BM=64 shared_bytes expected 38528, got {stats[64]['shared_bytes']}")
    check(stats[64]["min_ctas"] == 4, "BM=64 min_ctas expected 4")
    check(stats_w13_64["min_ctas"] == 3, "BM=64 fuse_swiglu min_ctas expected 3")
    check(tile_stats(64, ctas64=3)["min_ctas"] == 3,
          "BM=64 ctas64=3 min_ctas expected 3")
    check(tile_stats(64, ctas64=3, fuse_swiglu=False)["min_ctas"] == 3,
          "BM=64 ctas64=3 w2 min_ctas expected 3")
    check(4 * stats[64]["shared_bytes"] == 154112,
          "4 CTAs/SM for BM=64 expected 154112 bytes")
    check(4 * stats[64]["shared_bytes"] <= 167936,
          "BM=64 x4 CTAs exceeds 164 KiB SMEM carveout")

    # 4. ABI comparison with the patch argtypes.
    try:
        body = _extract_extern_c_body(cu)
        c_signatures = {
            "init": _parse_c_args(body, "opt_mxfp4_bf16tc_init"),
            "w13_swiglu": _parse_c_args(body, "opt_mxfp4_bf16tc_w13_swiglu"),
            "w2": _parse_c_args(body, "opt_mxfp4_bf16tc_w2"),
        }
        patch_signatures = {
            n: _parse_patch_argtypes(patch, n) for n in ("init", "w13_swiglu", "w2")
        }
        expected_counts = {"init": 0, "w13_swiglu": 17, "w2": 18}
        for n, cnt in expected_counts.items():
            check(len(c_signatures[n]) == cnt,
                  f"{n}: C signature has {len(c_signatures[n])} args, expected {cnt}")
            check(len(patch_signatures[n]) == cnt,
                  f"{n}: patch argtypes has {len(patch_signatures[n])} args, expected {cnt}")
            check(c_signatures[n] == patch_signatures[n],
                  f"{n}: ABI mismatch C={c_signatures[n]} patch={patch_signatures[n]}")
    except AssertionError as exc:
        check(False, f"ABI parse error: {exc}")

    # 5. Pure-Python pack/unpack roundtrip.
    try:
        g = torch.Generator().manual_seed(123)
        nib = torch.randint(0, 16, (1, 128, 64), generator=g, dtype=torch.uint8)
        sc = torch.randint(1, 140, (1, 2, 128), generator=g, dtype=torch.uint8)
        w, s = pack_marlin_mxfp4(nib, sc)
        nib2, sc2 = unpack_marlin_mxfp4(w, s, 128, 64)
        check(torch.equal(nib, nib2), "Marlin MXFP4 pack/unpack nibble mismatch")
        check(torch.equal(sc, sc2), "Marlin MXFP4 pack/unpack scale mismatch")
    except AssertionError as exc:
        check(False, f"pack/unpack roundtrip failed: {exc}")

    # 6. Boundary UE8M0 scale test (e = 0, 127, 128; prescaled vs 2-step fallback).
    def _bf16_value(bits: int) -> float:
        return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]

    try:
        for e in (0, 127, 128):
            bits = (e + 126) << 7
            check(bits <= 0x7F00,
                  f"e8m0 prescaled bits overflow for e={e}: 0x{bits:04x}")
            val = _bf16_value(bits)
            check(val == 2.0 ** (e - 1),
                  f"e8m0 prescaled mismatch e={e}: {val} != {2.0 ** (e - 1)}")
            raw = 0x40 if e == 0 else (e << 7)
            check(_bf16_value(raw) * (2.0 ** 126) == 2.0 ** (e - 1),
                  f"e8m0 2-step fallback mismatch e={e}")
        check((129 + 126) << 7 == 0x7F80,
              "e=129 must overflow prescaled path (fallback required)")
        # Double-packed bf16x2 layout check.
        b = (128 + 126) << 7
        check((b | (b << 16)) == 0x7F007F00, "bf16x2 pack mismatch for e=128")
    except Exception as exc:
        check(False, f"UE8M0 boundary test failed: {exc}")

    # 7. Track #7 sm80_align_hybrid_tp4 ABI + pure-Python layout simulation.
    try:
        body = _extract_extern_c_body(cu)
        c_sig = _parse_c_args(body, "sm80_align_hybrid_tp4")
        check(c_sig == HYBRID_ARG_TYPES,
              f"sm80_align_hybrid_tp4 ABI mismatch C={c_sig} expected={HYBRID_ARG_TYPES}")
        check(len(_hybrid_argtypes()) == len(HYBRID_ARG_TYPES),
              "bench hybrid argtypes length mismatch")
        check("sm80_align_hybrid_tp4_kernel<<<1, 512, 0, stream>>>" in cu,
              "hybrid align kernel must launch 1 block x 512 threads")
        check("__launch_bounds__(512, 1)" in cu,
              "hybrid align kernel missing __launch_bounds__(512, 1)")
        # Validate pure-Python reference + invariants on several distributions.
        import random
        rng = random.Random(20261219)
        cases = [
            ([], 384, 8, 8, 16),
            ([0], 1, 8, 8, 16),
            ([0, 0, 0], 1, 8, 8, 16),               # all sm
            ([0] * 200, 1, 8, 8, 32),               # all lg
            ([0, 1, 2, -1, 3, 999, 2] + [5] * 9, 8, 8, 8, 32),
        ]
        for _ in range(3):
            slots = rng.choice([64, 384, 1536, 2304])
            ids = [rng.randrange(384) for _ in range(slots)]
            cases.append((ids, 384, 8, 8, rng.choice([16, 32, 64])))
        for ids, E, th, sm_bs, lg_bs in cases:
            r = simulate_align_hybrid(ids, E, th, sm_bs, lg_bs)
            r_sm, r_e_sm, r_n_sm, r_lg, r_e_lg, r_n_lg = r
            errs = verify_hybrid_layout(
                ids, E, th, sm_bs, lg_bs,
                r_sm, r_e_sm, r_n_sm, r_lg, r_e_lg, r_n_lg,
            )
            check(not errs, f"hybrid reference self-check failed: {errs[:2]}")
            # No overlap / no dropped valid tokens.
            slots = len(ids)
            all_vals = [v for v in r_sm if v != slots] + [v for v in r_lg if v != slots]
            valid = [i for i, e in enumerate(ids) if 0 <= e < E]
            check(sorted(all_vals) == sorted(valid),
                  "hybrid partition dropped/duplicated tokens")
            check(len(all_vals) == len(set(all_vals)),
                  "hybrid partition has overlapping outputs")
    except AssertionError as exc:
        check(False, f"hybrid ABI/simulation error: {exc}")

    # 8. Track 4A: opt_mxfp4_bf16tc_w2_reduce 20-arg ABI + source invariants.
    try:
        body = _extract_extern_c_body(cu)
        c_red = _parse_c_args(body, "opt_mxfp4_bf16tc_w2_reduce")
        p_red = _parse_patch_argtypes(patch, "w2_reduce")
        check(len(W2_REDUCE_ARG_TYPES) == 20, "w2_reduce expected ABI must be 20 args")
        check(len(c_red) == 20,
              f"w2_reduce: C signature has {len(c_red)} args, expected 20")
        check(len(p_red) == 20,
              f"w2_reduce: patch argtypes has {len(p_red)} args, expected 20")
        check(c_red == W2_REDUCE_ARG_TYPES,
              f"w2_reduce: C ABI {c_red} != expected {W2_REDUCE_ARG_TYPES}")
        check(p_red == W2_REDUCE_ARG_TYPES,
              f"w2_reduce: patch ABI {p_red} != expected {W2_REDUCE_ARG_TYPES}")
    except Exception as exc:
        check(False, f"w2_reduce ABI parse failed: {exc}")

    for tok in (
        "int REDUCE_MODE = 0",
        "bf16x2_atomic_add",
        "atomicCAS",
        "__hadd2",
        "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900",
        "red.global.add.noftz.bf16x2",
        "STRIDE_F32",
        "static_assert(BM * STRIDE_F32 * 4 <= Tile::stages * Tile::stage_bytes",
        "for (int r = warp_id; r < active_rows; r += 4)",
        "col_u32 = c * 32 + lane",
        "for (int c = 0; c < 4; ++c)",
        "const int col = c * 32 + lane",
        "atomicAdd(dst + col, out_f32[r * STRIDE_F32 + col])",
        "f32_to_bf16_vec_kernel",
        "cudaMemsetAsync(Out_bf16, 0",
        "cudaMemsetAsync(Scratch_f32, 0",
        "opt_mxfp4_bf16tc_w2_reduce",
    ):
        check(tok in cu, f"w2_reduce CUDA source missing token: {tok}")
    for bm in (32, 64):
        for presc in ("true", "false"):
            for rmode in (1, 2):
                tok = f"ensure_bf16tc_attrs<{bm}, false, {presc}, {rmode}>"
                check(tok in cu, f"init() missing dynamic-SMEM preconfig: {tok}")
    for tok in (
        'VLLM_OPT_BF16TC_W2_FUSED_SUM',
        '"bf16", "1"',
        '"fp32", "2"',
        'hasattr(_blib, "opt_mxfp4_bf16tc_w2_reduce")',
        '_w2_rmode in (1, 2)',
        '_bm_b in (32, 64)',
        '_ob_w2_fused',
        'if not _ob_w2_fused:',
        '_opt_bf16tc_f32_scratch',
        'intermediate_cache13 is not None',
        'not _ob_inplace',
        'torch.empty((_orig_M, K)',
        'opt_mxfp4_bf16tc_w2_reduce(',
        'if _ob_w2_fused:',
    ):
        check(tok in patch, f"patch_track_b_v2 missing w2-reduce token: {tok}")

    # 8b. P0-2 CUDA/CU overlap guards + P1-5/P2 Track B hygiene.
    for tok in (
        "static inline bool ranges_overlap(const void* a, size_t a_bytes,",
        "reinterpret_cast<uintptr_t>(a)",
        "!(ua + a_bytes <= ub || ub + b_bytes <= ua)",
        "opt_bf16tc::ranges_overlap(Out_bf16, out_bytes, Mid, mid_bytes)",
        "opt_bf16tc::ranges_overlap(Scratch_f32, f32_bytes, Mid, mid_bytes)",
        "opt_bf16tc::ranges_overlap(Scratch_f32, f32_bytes, Out_bf16, out_bytes)",
        "const size_t mid_bytes = static_cast<size_t>(size_m) *",
        "sizeof(__nv_bfloat16)",
        "ensure_bf16tc_attrs<32, false, true, 1>(dev, capturing)",
        "ensure_bf16tc_attrs<64, false, false, 2>(dev, capturing)",
        "all 20 MoE kernel instantiations",
        "__shared__ int32_t s_buf[2 * 512 + 2]",
        "cross-warp atomicAdd",
    ):
        check(tok in cu, f"P0-2/P2 CUDA source missing token: {tok}")
    for bad in ("s_off_sm", "s_off_lg", "all 12 kernel", "s_buf[4 * 512 + 2]"):
        check(bad not in cu, f"stale P2 CUDA artifact present: {bad}")
    try:
        body = _extract_extern_c_body(cu)
        m_red = re.search(
            r"int opt_mxfp4_bf16tc_w2_reduce\(.*?(?=\nint sm80_align_hybrid_tp4\()",
            body, re.S,
        )
        check(m_red is not None, "could not isolate opt_mxfp4_bf16tc_w2_reduce body")
        if m_red is not None:
            red_src = m_red.group(0)
            check(red_src.find("ranges_overlap(Out_bf16") < red_src.find("cudaMemsetAsync("),
                  "w2_reduce overlap checks must run before cudaMemsetAsync")
            check(red_src.find("ensure_bf16tc_attrs") < red_src.find("cudaMemsetAsync("),
                  "w2_reduce SMEM attrs must be configured before cudaMemsetAsync")
    except Exception as exc:
        check(False, f"w2_reduce order parse failed: {exc}")

    for tok in (
        "def _ob_overlaps(_a, _b):",
        "and _a.device == _b.device",
        "and _a.data_ptr() < _b.data_ptr() + _b.numel() * _b.element_size()",
        "and _b.data_ptr() < _a.data_ptr() + _a.numel() * _a.element_size()",
        "not _ob_overlaps(output, _hs)",
        "(_w2_rmode != 1 or not _ob_overlaps(output, _ic2))",
        "not _ob_overlaps(_c13, output)",
        "not _ob_overlaps(_c13, _ic2)",
        "_opt_bf16tc_failed_devs",
        "tuple(torch.cuda.get_device_capability(_hs.device)) >= (8, 0)",
        "if _blib and _ob_dev in _dir_inited:",
        '_ob_en = os.environ.get("VLLM_OPT_BF16TC_MOE", "0") == "1"',
        "_ob_scope = locals() if _ob_pre else {}",
        "moe_sum is None or moe_sum is ops.moe_sum",
        "overlays-1214",
        "os.path.dirname(os.path.abspath(path))",
    ):
        check(tok in patch, f"patch_track_b_v2 missing P0-2/P1/P2 token: {tok}")
    check("/home/" not in patch,
          "patch_track_b_v2 must not hardcode user home paths")

    # 9. Patchers on temp copies of overlays-1214 (never touch overlays in place).
    import subprocess
    overlays_dir = _default_overlays_dir()
    marlin_src = overlays_dir / "marlin_moe.py"
    dsv4_src = overlays_dir / "dsv4_mxfp4_decode.py"
    patch_track_b = HERE / "patch_track_b_v2.py"
    patch_hybrid = HERE / "patch_tp4_hybrid_moe.py"
    hybrid_patched_text = None
    with tempfile.TemporaryDirectory(prefix="bf16tc_patch_test_") as td:
        tmp_marlin = os.path.join(td, "marlin_moe.py")
        tmp_dsv4 = os.path.join(td, "dsv4_mxfp4_decode.py")
        if marlin_src.is_file() and dsv4_src.is_file():
            _shutil.copyfile(marlin_src, tmp_marlin)
            _shutil.copyfile(dsv4_src, tmp_dsv4)
            original_marlin_text = open(tmp_marlin, encoding="utf-8").read()

            def _run(script, *extra):
                return subprocess.run(
                    [sys.executable, str(script), *extra],
                    capture_output=True, text=True, timeout=30,
                )

            # -- track_b: revert clean, check, apply, check, idempotent, compile, revert.
            r = _run(patch_track_b, "--overlays-dir", td, "--revert")
            check(r.returncode == 0, f"track_b revert failed: {r.stderr}")
            clean_b = open(tmp_marlin, encoding="utf-8").read()
            r = _run(patch_track_b, "--overlays-dir", td, "--check")
            check(r.returncode == 1, "track_b --check should fail before apply")
            r = _run(patch_track_b, "--overlays-dir", td)
            check(r.returncode == 0, f"track_b apply failed: {r.stderr}")
            patched_b = open(tmp_marlin, encoding="utf-8").read()
            check("# <<< OPT_BF16TC_MOE_BEGIN" in patched_b and
                  "# >>> OPT_BF16TC_MOE_END" in patched_b,
                  "track_b apply missing markers")
            check("VLLM_OPT_BF16TC_W2_FUSED_SUM" in patched_b,
                  "track_b apply missing fused-sum knob")
            py_compile.compile(tmp_marlin, cfile=os.path.join(td, "mb.pyc"), doraise=True)
            r = _run(patch_track_b, "--overlays-dir", td, "--check")
            check(r.returncode == 0, "track_b --check should pass after apply")
            r = _run(patch_track_b, "--overlays-dir", td)
            check(r.returncode == 0 and "skip" in r.stdout,
                  "track_b rerun should be idempotent")
            r = _run(patch_track_b, "--overlays-dir", td, "--revert")
            check(r.returncode == 0, f"track_b revert failed: {r.stderr}")
            check(open(tmp_marlin, encoding="utf-8").read() == clean_b,
                  "track_b revert not byte-identical")
            # Upgrade path from existing overlay copy (older marker block).
            with open(tmp_marlin, "w", encoding="utf-8") as f:
                f.write(original_marlin_text)
            r = _run(patch_track_b, "--src", tmp_marlin)
            check(r.returncode == 0, f"track_b upgrade apply failed: {r.stderr}")
            upgraded_b = open(tmp_marlin, encoding="utf-8").read()
            check("VLLM_OPT_BF16TC_W2_FUSED_SUM" in upgraded_b,
                  "track_b upgrade did not refresh block")
            py_compile.compile(tmp_marlin, cfile=os.path.join(td, "mb2.pyc"), doraise=True)
            r = _run(patch_track_b, "--src", tmp_marlin, "--check")
            check(r.returncode == 0, "track_b upgrade --check failed")

            # -- hybrid: clean, check, apply both regions, check, idempotent, compile, revert.
            r = _run(patch_hybrid, "--src", tmp_dsv4, "--revert")
            check(r.returncode == 0, f"hybrid revert failed: {r.stderr}")
            clean_d = open(tmp_dsv4, encoding="utf-8").read()
            r = _run(patch_hybrid, "--src", tmp_dsv4, "--check")
            check(r.returncode == 1, "hybrid --check should fail before apply")
            r = _run(patch_hybrid, "--src", tmp_dsv4)
            check(r.returncode == 0, f"hybrid apply failed: {r.stderr}")
            patched_d = open(tmp_dsv4, encoding="utf-8").read()
            hybrid_patched_text = patched_d
            for tok in (
                "# <<< OPT_TP4_HYBRID_MOE_BEGIN",
                "# >>> OPT_TP4_HYBRID_MOE_END",
                "# <<< OPT_TP4_HYBRID_WILL_USE_BEGIN",
                "# >>> OPT_TP4_HYBRID_WILL_USE_END",
                "# <<< OPT_TP4_W13_C13_MIN_M_BEGIN",
                "# >>> OPT_TP4_W13_C13_MIN_M_END",
                'VLLM_OPT_TP4_HYBRID_MID_MIN_M", 128',
                '_h_eff_min = min(_h_min_m, _h_mid_raw) if _h_mid_raw > 0 else _h_min_m',
                "_h_mid_raw > 0 and _h_mid_raw <= M < _h_min_m",
                "_h_vops.moe_sum(_h_ms, _h_y)",
                'VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M", "128"',
            ):
                check(tok in patched_d, f"hybrid apply missing token: {tok}")
            py_compile.compile(tmp_dsv4, cfile=os.path.join(td, "db.pyc"), doraise=True)
            r = _run(patch_hybrid, "--src", tmp_dsv4, "--check")
            check(r.returncode == 0, "hybrid --check should pass after apply")
            r = _run(patch_hybrid, "--src", tmp_dsv4)
            check(r.returncode == 0 and "skip" in r.stdout,
                  "hybrid rerun should be idempotent")
            r = _run(patch_hybrid, "--src", tmp_dsv4, "--revert")
            check(r.returncode == 0, f"hybrid revert failed: {r.stderr}")
            check(open(tmp_dsv4, encoding="utf-8").read() == clean_d,
                  "hybrid revert not byte-identical")
            # Upgrade existing marker-less or older marker block.
            _shutil.copyfile(dsv4_src, tmp_dsv4)
            r = _run(patch_hybrid, "--src", tmp_dsv4)
            check(r.returncode == 0, f"hybrid upgrade failed: {r.stderr}")
            r = _run(patch_hybrid, "--src", tmp_dsv4, "--check")
            check(r.returncode == 0, "hybrid upgrade --check failed")
        else:
            check(False, "overlays-1214 source files missing for patcher tests")

    # 10. Mid-M bucket selection + c13 crossover env semantics.
    _REGIME_KEYS = (
        "VLLM_OPT_TP4_HYBRID_MIN_M", "VLLM_OPT_TP4_HYBRID_THRESH",
        "VLLM_OPT_TP4_HYBRID_BM", "VLLM_OPT_TP4_HYBRID_MID_MIN_M",
        "VLLM_OPT_TP4_HYBRID_MID_THRESH", "VLLM_OPT_TP4_HYBRID_MID_BM",
    )

    def _env_int(name, default):
        try:
            raw = os.environ.get(name, "")
            return int(raw) if raw.strip() != "" else int(default)
        except Exception:
            return int(default)

    def _simulate_regime(M, env):
        saved = {k: os.environ.get(k) for k in _REGIME_KEYS}
        try:
            for k in _REGIME_KEYS:
                os.environ.pop(k, None)
            for k, v in env.items():
                os.environ[k] = str(v)
            min_m = _env_int("VLLM_OPT_TP4_HYBRID_MIN_M", 128)
            mid_raw = _env_int("VLLM_OPT_TP4_HYBRID_MID_MIN_M", 128)
            eff_min = min(min_m, mid_raw) if mid_raw > 0 else min_m
            if M < eff_min:
                return None
            if mid_raw > 0 and mid_raw <= M < min_m:
                th = _env_int("VLLM_OPT_TP4_HYBRID_MID_THRESH", 8)
                bm = _env_int("VLLM_OPT_TP4_HYBRID_MID_BM", 16)
            else:
                th = _env_int("VLLM_OPT_TP4_HYBRID_THRESH", 8)
                bm = _env_int("VLLM_OPT_TP4_HYBRID_BM", 16)
            if bm not in (16, 32):
                bm = 16
            return (th, bm)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    try:
        check(_simulate_regime(96, {}) is None,
              "mid-M must be disabled by default (MID_MIN_M=128)")
        check(_simulate_regime(128, {}) == (8, 16),
              "high-M default regime mismatch")
        check(_simulate_regime(48, {"VLLM_OPT_TP4_HYBRID_MID_MIN_M": 64}) is None,
              "M=48 must be below MID_MIN_M=64")
        for M in (64, 80, 96, 112, 127):
            check(_simulate_regime(M, {"VLLM_OPT_TP4_HYBRID_MID_MIN_M": 64}) == (8, 16),
                  f"mid-M default bucket mismatch at M={M}")
            check(_simulate_regime(M, {
                "VLLM_OPT_TP4_HYBRID_MID_MIN_M": 64,
                "VLLM_OPT_TP4_HYBRID_MID_THRESH": 12,
                "VLLM_OPT_TP4_HYBRID_MID_BM": 32,
                "VLLM_OPT_TP4_HYBRID_THRESH": 16,
                "VLLM_OPT_TP4_HYBRID_BM": 32,
            }) == (12, 32), f"mid-M custom bucket mismatch at M={M}")
        check(_simulate_regime(128, {
            "VLLM_OPT_TP4_HYBRID_MID_MIN_M": 64,
            "VLLM_OPT_TP4_HYBRID_THRESH": 16,
            "VLLM_OPT_TP4_HYBRID_BM": 32,
        }) == (16, 32), "high-M custom bucket mismatch")
        check(_simulate_regime(96, {
            "VLLM_OPT_TP4_HYBRID_MID_MIN_M": 80,
            "VLLM_OPT_TP4_HYBRID_MID_BM": 64,
        }) == (8, 16), "invalid mid-M BM must fall back to 16")
        check(_simulate_regime(80, {"VLLM_OPT_TP4_HYBRID_MID_MIN_M": 80}) == (8, 16),
              "mid-M boundary M=80 should be active")
        check(_simulate_regime(64, {"VLLM_OPT_TP4_HYBRID_MID_MIN_M": 80}) is None,
              "M=64 should be inactive when MID_MIN_M=80")
        check(_simulate_regime(80, {"VLLM_OPT_TP4_HYBRID_MID_MIN_M": 0}) is None,
              "MID_MIN_M=0 must disable Mid-M at M=80")
        check(_simulate_regime(96, {"VLLM_OPT_TP4_HYBRID_MID_MIN_M": 0}) is None,
              "MID_MIN_M=0 must disable Mid-M at M=96")
        check(_simulate_regime(128, {"VLLM_OPT_TP4_HYBRID_MID_MIN_M": 0}) == (8, 16),
              "MID_MIN_M=0 must still allow M=128 high-M regime")
        check(_simulate_regime(96, {"VLLM_OPT_TP4_HYBRID_MID_MIN_M": ""}) is None,
              "empty MID_MIN_M must fall back to default 128")
        check(_simulate_regime(96, {"VLLM_OPT_TP4_HYBRID_MID_MIN_M": "  "}) is None,
              "whitespace MID_MIN_M must fall back to default 128")
        check(_simulate_regime(128, {"VLLM_OPT_TP4_HYBRID_MID_MIN_M": "0"}) == (8, 16),
              "MID_MIN_M=0 must still allow M=128 high-M regime")
    except Exception as exc:
        check(False, f"mid-M regime simulation failed: {exc}")
    for tok in (
        "def _h_env_int(_name, _default):",
        "_h_eff_min = min(_h_min_m, _h_mid_raw) if _h_mid_raw > 0 else _h_min_m",
        "M >= _h_eff_min",
        "_h_mid_raw > 0 and _h_mid_raw <= M < _h_min_m",
        'VLLM_OPT_TP4_HYBRID_MID_MIN_M", 128',
        'VLLM_OPT_TP4_HYBRID_MID_THRESH", 8',
        'VLLM_OPT_TP4_HYBRID_MID_BM", 16',
        "_h_vops.moe_sum(_h_ms, _h_y)",
        "with torch.cuda.device(dev):",
        "torch.empty(1, dtype=torch.float32, device=dev)",
        "OPT_BF16TC_MOE_LIB",
        "VLLM_OPT_BF16TC_MOE_LIB",
        "render_will_use_block",
        "apply_will_use_block",
        "revert_will_use_block",
        "OPT_TP4_HYBRID_WILL_USE_BEGIN",
    ):
        check(tok in patch_tp4_text, f"hybrid patcher missing mid-M token: {tok}")

    try:
        check(hybrid_patched_text is not None, "missing patched hybrid source for c13 test")
        if hybrid_patched_text is not None:
            mf = re.search(
                r"(?ms)^(def _tp4_w13_cfg\(.*?)(?=^def _tp4_w2_cfg\()",
                hybrid_patched_text,
            )
            check(mf is not None, "could not extract _tp4_w13_cfg from patched source")
            if mf is not None:
                func_src = mf.group(1)
                check("if M <= 127:" not in func_src,
                      "c13 patch did not replace literal M <= 127")
                ns = {"os": os}
                exec(func_src, ns)
                w13_cfg = ns["_tp4_w13_cfg"]
                saved = {k: os.environ.get(k) for k in (
                    "VLLM_DSV4_MXFP4_TP4_W13_CFG",
                    "VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M",
                )}
                try:
                    os.environ.pop("VLLM_DSV4_MXFP4_TP4_W13_CFG", None)
                    os.environ.pop("VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M", None)
                    for M in (64, 80, 96, 112):
                        check(w13_cfg(M, 0, True) == (1, 2),
                              f"default c13 crossover should keep c1 at M={M}")
                    check(w13_cfg(128, 0, True) == (13, 1),
                          "default c13 crossover should select c13 at M=128")
                    os.environ["VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M"] = "64"
                    for M in (64, 80, 96, 112, 128):
                        check(w13_cfg(M, 0, True) == (13, 1),
                              f"C13_MIN_M=64 should select c13 at M={M}")
                    os.environ["VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M"] = "96"
                    for M in (64, 80):
                        check(w13_cfg(M, 0, True) == (1, 2),
                              f"C13_MIN_M=96 should keep c1 at M={M}")
                    for M in (96, 112, 128):
                        check(w13_cfg(M, 0, True) == (13, 1),
                              f"C13_MIN_M=96 should select c13 at M={M}")
                finally:
                    for k, v in saved.items():
                        if v is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = v
    except Exception as exc:
        check(False, f"c13 crossover exec test failed: {exc}")

    if errors:
        print("[cpu-selftest] FAIL")
        for e in errors:
            print("  - " + e)
        raise SystemExit(1)
    print(f"[cpu-selftest] PASS ({n_checks[0]} checks)")
    for bm in (16, 32, 64):
        st = stats[bm]
        print(
            f"  BM={bm:2d}: stages={st['stages']} min_ctas={st['min_ctas']} "
            f"meta={st['meta_bytes']} a={st['a_bytes']} b={st['b_bytes']} "
            f"scale={st['scale_bytes']} shared={st['shared_bytes']} "
            f"ctas_shared={st['min_ctas'] * st['shared_bytes']}"
        )
    print(
        f"  BM=64 w13 (FUSE_SWIGLU=True): min_ctas={stats_w13_64['min_ctas']} "
        f"shared={stats_w13_64['shared_bytes']} "
        f"ctas_shared={stats_w13_64['min_ctas'] * stats_w13_64['shared_bytes']}"
    )
    print("  hybrid align ABI + partition simulation: PASS")


# ---------------------------------------------------------------------------
# GPU harness
# ---------------------------------------------------------------------------
def load_bf16tc_lib(path: str):
    lib = ctypes.CDLL(path)
    lib.opt_mxfp4_bf16tc_init.argtypes = []
    lib.opt_mxfp4_bf16tc_init.restype = ctypes.c_int
    lib.opt_mxfp4_bf16tc_w13_swiglu.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.opt_mxfp4_bf16tc_w13_swiglu.restype = ctypes.c_int
    lib.opt_mxfp4_bf16tc_w2.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p,
    ]
    lib.opt_mxfp4_bf16tc_w2.restype = ctypes.c_int
    if hasattr(lib, "opt_mxfp4_bf16tc_w2_reduce"):
        lib.opt_mxfp4_bf16tc_w2_reduce.argtypes = _w2_reduce_argtypes()
        lib.opt_mxfp4_bf16tc_w2_reduce.restype = ctypes.c_int
    if hasattr(lib, "sm80_align_hybrid_tp4"):
        lib.sm80_align_hybrid_tp4.argtypes = _hybrid_argtypes()
        lib.sm80_align_hybrid_tp4.restype = ctypes.c_int
    return lib


def make_routing(M: int, E: int, topk: int, device, seed: int):
    g = torch.Generator(device=device).manual_seed(seed)
    logits = torch.rand((M, E), device=device, generator=g)
    topk_ids = torch.topk(logits, topk, dim=1).indices.to(torch.int32).contiguous()
    tw = torch.rand((M, topk), device=device, generator=g, dtype=torch.float32)
    tw = (tw / tw.sum(dim=1, keepdim=True)).contiguous()
    return topk_ids, tw


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.to(torch.float32).reshape(-1)
    bf = b.to(torch.float32).reshape(-1)
    return float((af * bf).sum() / (af.norm() * bf.norm() + 1e-30))


def call_kernels(lib, x, w13, s13, w2, s2, s_ids, e_ids, npad, tw, mid, out, bm, prescaled):
    M, H = x.shape
    topk = tw.shape[1]
    INTER = mid.shape[1]
    max_blks = int(e_ids.numel())
    stream = torch.cuda.current_stream(x.device).cuda_stream
    rc1 = lib.opt_mxfp4_bf16tc_w13_swiglu(
        x.data_ptr(), w13.data_ptr(), s13.data_ptr(), mid.data_ptr(),
        s_ids.data_ptr(), e_ids.data_ptr(), npad.data_ptr(),
        int(M), int(2 * INTER), int(H), int(topk),
        int(bm), int(max_blks), int(w13.shape[0]), int(prescaled),
        0.0, stream,
    )
    rc2 = lib.opt_mxfp4_bf16tc_w2(
        mid.data_ptr(), w2.data_ptr(), s2.data_ptr(), out.data_ptr(),
        s_ids.data_ptr(), e_ids.data_ptr(), npad.data_ptr(), tw.data_ptr(),
        int(M), int(H), int(INTER), int(topk),
        1, int(bm), int(max_blks), int(w2.shape[0]), int(prescaled), stream,
    )
    return rc1, rc2


def median_ms(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    vals = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return vals[len(vals) // 2]


def median_ms_cold(fn, flush_buf, warmup: int, iters: int) -> float:
    """Median event latency with an L2 flush before every timed call."""
    for _ in range(warmup):
        flush_buf.zero_()
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        flush_buf.zero_()
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    vals = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return vals[len(vals) // 2]


def run_gpu_test(args):
    if not torch.cuda.is_available():
        raise SystemExit("[FAIL] --gpu-test requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = False
    os.environ["VLLM_OPT_BF16TC_MOE"] = "0"
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    from vllm.scalar_type import scalar_types

    device = torch.device("cuda:0")
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    print(f"[gpu-test] device: {props.name} ({props.multi_processor_count} SMs)")

    libs = {
        "ctas3": load_bf16tc_lib(args.lib_ctas3),
        "ctas4": load_bf16tc_lib(args.lib_ctas4),
    }
    for name, lib in libs.items():
        rc = lib.opt_mxfp4_bf16tc_init()
        assert rc == 0, f"{name}: opt_mxfp4_bf16tc_init rc={rc}"

    E, topk, H, INTER = args.e, args.topk, args.hidden, args.inter
    max_M = max(max(args.acc_ms), max(args.bm_ms), max(args.bench_ms))
    mid_buf = torch.empty((max_M * topk, INTER), dtype=torch.bfloat16, device=device)
    out_buf = torch.empty((max_M * topk, H), dtype=torch.bfloat16, device=device)
    sum_buf = torch.empty((max_M, H), dtype=torch.bfloat16, device=device)

    # ---- Accuracy + bit-exact ctas3/ctas4 check vs live fused_marlin_moe ----
    kept = None
    for prescaled in (0, 1):
        print(f"\n=== Accuracy: prescaled={prescaled} E={E} H={H} INTER={INTER} topk={topk} ===")
        g = torch.Generator(device=device).manual_seed(7000 + prescaled * 100)
        w13 = torch.randint(-2**31, 2**31 - 1, (E, H // 16, 4 * INTER), dtype=torch.int32, device=device, generator=g).contiguous()
        w2 = torch.randint(-2**31, 2**31 - 1, (E, INTER // 16, 2 * H), dtype=torch.int32, device=device, generator=g).contiguous()
        hi = 127 if prescaled else 131
        s13 = torch.randint(115, hi, (E, H // 32, 2 * INTER), dtype=torch.uint8, device=device, generator=g).contiguous()
        s2 = torch.randint(115, hi, (E, INTER // 32, H), dtype=torch.uint8, device=device, generator=g).contiguous()
        s13_e8 = s13.view(torch.float8_e8m0fnu)
        s2_e8 = s2.view(torch.float8_e8m0fnu)

        for M in args.acc_ms:
            gen = torch.Generator(device=device).manual_seed(9000 + M)
            x = (torch.randn((M, H), device=device, generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16).contiguous()
            topk_ids, tw = make_routing(M, E, topk, device, seed=9500 + M)
            out_ref = fused_marlin_moe(
                x, w13, w2, None, None, s13_e8, s2_e8, tw, topk_ids,
                quant_type_id=scalar_types.float4_e2m1f.id,
                apply_router_weight_on_input=False,
                global_num_experts=E,
            )
            for bm in (16, 32, 64):
                s_ids, e_ids, npad = moe_align_block_size(topk_ids, bm, E, None, ignore_invalid_experts=True)
                mid = mid_buf[: M * topk]
                out = out_buf[: M * topk]
                res_sum = sum_buf[:M]
                result = {}
                for name, lib in libs.items():
                    mid.zero_()
                    out.zero_()
                    res_sum.zero_()
                    rc1, rc2 = call_kernels(
                        lib, x, w13, s13, w2, s2, s_ids, e_ids, npad, tw,
                        mid, out, bm, prescaled
                    )
                    assert rc1 == 0 and rc2 == 0, (
                        f"{name} prescaled={prescaled} BM={bm} M={M} rc=({rc1},{rc2})"
                    )
                    ops.moe_sum(out.view(M, topk, H), res_sum)
                    assert torch.isfinite(mid).all(), f"{name} mid has non-finite (M={M})"
                    assert torch.isfinite(res_sum).all(), f"{name} out has non-finite (M={M})"
                    cout = cos_sim(res_sum, out_ref)
                    assert cout >= 0.9998, (
                        f"{name} prescaled={prescaled} BM={bm} M={M}: out cos={cout:.7f}"
                    )
                    result[name] = (mid.clone(), res_sum.clone(), cout)
                d_mid = float((result["ctas3"][0].float() - result["ctas4"][0].float()).abs().max())
                d_out = float((result["ctas3"][1].float() - result["ctas4"][1].float()).abs().max())
                bits_mid = int(
                    (result["ctas3"][0].view(torch.uint16)
                     != result["ctas4"][0].view(torch.uint16)).sum().item()
                )
                bits_out = int(
                    (result["ctas3"][1].view(torch.uint16)
                     != result["ctas4"][1].view(torch.uint16)).sum().item()
                )
                assert d_mid == 0.0 and d_out == 0.0 and bits_mid == 0 and bits_out == 0, (
                    f"ctas3 vs ctas4 not bit-exact: prescaled={prescaled} BM={bm} M={M} "
                    f"max_diff mid={d_mid} out={d_out} "
                    f"bit_mismatch mid={bits_mid} out={bits_out}"
                )
                print(
                    f"  PASS prescaled={prescaled} BM={bm:2d} M={M:4d} "
                    f"out_cos={result['ctas3'][2]:.7f} ctas3==ctas4 "
                    f"(max_diff=0.0 uint16_diff=0/0)"
                )
        if prescaled == 0:
            del w13, s13, w2, s2, s13_e8, s2_e8
        else:
            kept = (w13, s13, w2, s2, s13_e8, s2_e8)

    w13, s13, w2, s2, s13_e8, s2_e8 = kept

    # ---- Latency: ctas3 vs ctas4 at BM=64 ----
    print(f"\n=== Latency BM=64: ctas3 vs ctas4 (ms, median of {args.iters} after {args.warmup} warmup) ===")
    print(
        f"{'M':>5} | {'w13_3':>8} {'w13_4':>8} {'spd13':>6} | "
        f"{'w2_3':>8} {'w2_4':>8} {'spd2':>6} | {'tot3':>8} {'tot4':>8} {'spdT':>6}"
    )
    for M in args.bench_ms:
        gen = torch.Generator(device=device).manual_seed(11000 + M)
        x = (torch.randn((M, H), device=device, generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16).contiguous()
        topk_ids, tw = make_routing(M, E, topk, device, seed=12000 + M)
        s_ids, e_ids, npad = moe_align_block_size(topk_ids, 64, E, None, ignore_invalid_experts=True)
        max_blks = min(int(e_ids.shape[0]), (M * topk + E * 63 + 63) // 64)
        mid = mid_buf[: M * topk]
        out = out_buf[: M * topk]
        stream = torch.cuda.current_stream(device).cuda_stream
        times = {}
        for name, lib in libs.items():
            def f13(lib=lib):
                return lib.opt_mxfp4_bf16tc_w13_swiglu(
                    x.data_ptr(), w13.data_ptr(), s13.data_ptr(), mid.data_ptr(),
                    s_ids.data_ptr(), e_ids.data_ptr(), npad.data_ptr(),
                    M, 2 * INTER, H, topk, 64, max_blks, E, 1, 0.0, stream,
                )
            def f2(lib=lib):
                return lib.opt_mxfp4_bf16tc_w2(
                    mid.data_ptr(), w2.data_ptr(), s2.data_ptr(), out.data_ptr(),
                    s_ids.data_ptr(), e_ids.data_ptr(), npad.data_ptr(), tw.data_ptr(),
                    M, H, INTER, topk, 1, 64, max_blks, E, 1, stream,
                )
            def fboth(lib=lib):
                r1 = lib.opt_mxfp4_bf16tc_w13_swiglu(
                    x.data_ptr(), w13.data_ptr(), s13.data_ptr(), mid.data_ptr(),
                    s_ids.data_ptr(), e_ids.data_ptr(), npad.data_ptr(),
                    M, 2 * INTER, H, topk, 64, max_blks, E, 1, 0.0, stream,
                )
                r2 = lib.opt_mxfp4_bf16tc_w2(
                    mid.data_ptr(), w2.data_ptr(), s2.data_ptr(), out.data_ptr(),
                    s_ids.data_ptr(), e_ids.data_ptr(), npad.data_ptr(), tw.data_ptr(),
                    M, H, INTER, topk, 1, 64, max_blks, E, 1, stream,
                )
                assert r1 == 0 and r2 == 0
            for fn in (f13, f2, fboth):
                rc = fn()
                if rc is not None:
                    assert rc == 0
            times[name] = (
                median_ms(f13, args.warmup, args.iters),
                median_ms(f2, args.warmup, args.iters),
                median_ms(fboth, args.warmup, args.iters),
            )
        a = times["ctas3"]
        b = times["ctas4"]
        print(
            f"{M:5d} | {a[0]:8.3f} {b[0]:8.3f} {a[0]/max(b[0],1e-9):6.3f} | "
            f"{a[1]:8.3f} {b[1]:8.3f} {a[1]/max(b[1],1e-9):6.3f} | "
            f"{a[2]:8.3f} {b[2]:8.3f} {a[2]/max(b[2],1e-9):6.3f}"
        )

    # ---- Latency: BM=16/32/64 comparison (ctas4) ----
    print(f"\n=== Latency BM sweep (ctas4, ms median) ===")
    print(f"{'M':>5} | {'BM16':>8} {'BM32':>8} {'BM64':>8} | {'best':>4}")
    for M in args.bm_ms:
        gen = torch.Generator(device=device).manual_seed(13000 + M)
        x = (torch.randn((M, H), device=device, generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16).contiguous()
        topk_ids, tw = make_routing(M, E, topk, device, seed=14000 + M)
        mid = mid_buf[: M * topk]
        out = out_buf[: M * topk]
        stream = torch.cuda.current_stream(device).cuda_stream
        bm_times = {}
        for bm in (16, 32, 64):
            s_ids, e_ids, npad = moe_align_block_size(topk_ids, bm, E, None, ignore_invalid_experts=True)
            max_blks = min(int(e_ids.shape[0]), (M * topk + E * (bm - 1) + bm - 1) // bm)
            def fboth(bm=bm, s_ids=s_ids, e_ids=e_ids, npad=npad, max_blks=max_blks):
                r1 = libs["ctas4"].opt_mxfp4_bf16tc_w13_swiglu(
                    x.data_ptr(), w13.data_ptr(), s13.data_ptr(), mid.data_ptr(),
                    s_ids.data_ptr(), e_ids.data_ptr(), npad.data_ptr(),
                    M, 2 * INTER, H, topk, bm, max_blks, E, 1, 0.0, stream,
                )
                r2 = libs["ctas4"].opt_mxfp4_bf16tc_w2(
                    mid.data_ptr(), w2.data_ptr(), s2.data_ptr(), out.data_ptr(),
                    s_ids.data_ptr(), e_ids.data_ptr(), npad.data_ptr(), tw.data_ptr(),
                    M, H, INTER, topk, 1, bm, max_blks, E, 1, stream,
                )
                assert r1 == 0 and r2 == 0
            bm_times[bm] = median_ms(fboth, args.warmup, args.iters)
        best = min(bm_times, key=bm_times.get)
        print(
            f"{M:5d} | {bm_times[16]:8.3f} {bm_times[32]:8.3f} {bm_times[64]:8.3f} | BM{best}"
        )

    if args.bench_dense_sel:
        bench_dense_sel(args.overlays_dir, args.warmup, args.iters)


# ---------------------------------------------------------------------------
# Track #7: Hybrid TP=4 align / MoE benchmark (GPU-0)
# ---------------------------------------------------------------------------
def run_hybrid_bench(args):
    if not torch.cuda.is_available():
        raise SystemExit("[FAIL] --hybrid-bench requires CUDA")
    torch.cuda.set_device(0)
    lib_path = args.lib_bf16tc or args.lib_ctas4
    if not lib_path:
        raise SystemExit("[FAIL] --hybrid-bench requires --lib-bf16tc (or --lib-ctas4)")
    lib = load_bf16tc_lib(lib_path)
    for sym in ("sm80_align_hybrid_tp4", "opt_mxfp4_bf16tc_w13_swiglu",
                "opt_mxfp4_bf16tc_w2", "opt_mxfp4_bf16tc_init"):
        if not hasattr(lib, sym):
            raise SystemExit(f"[FAIL] {lib_path} missing symbol {sym}")
    rc = lib.opt_mxfp4_bf16tc_init()
    assert rc == 0, f"opt_mxfp4_bf16tc_init rc={rc}"

    device = torch.device("cuda:0")
    E, topk, H, INTER = args.e, args.topk, args.hidden, args.inter
    ms = [int(v) for v in args.hybrid_ms.split(",") if v.strip()]
    thresh = int(args.hybrid_thresh)
    sm_bs = 8
    lg_bs = int(args.hybrid_bm)
    assert lg_bs in (16, 32, 64), lg_bs

    # Random Marlin-packed weights (same layout as --gpu-test) and scales <=128.
    g = torch.Generator(device=device).manual_seed(4242)
    w13 = torch.randint(-2**31, 2**31 - 1, (E, H // 16, 4 * INTER),
                        dtype=torch.int32, device=device, generator=g).contiguous()
    w2 = torch.randint(-2**31, 2**31 - 1, (E, INTER // 16, 2 * H),
                       dtype=torch.int32, device=device, generator=g).contiguous()
    s13 = torch.randint(115, 129, (E, H // 32, 2 * INTER),
                        dtype=torch.uint8, device=device, generator=g).contiguous()
    s2 = torch.randint(115, 129, (E, INTER // 32, H),
                       dtype=torch.uint8, device=device, generator=g).contiguous()
    stream = torch.cuda.current_stream(device).cuda_stream

    print(f"\n=== Hybrid align / MoE benchmark (GPU 0, E={E} topk={topk} "
          f"H={H} INTER={INTER} thresh={thresh} sm_bs={sm_bs} lg_bs={lg_bs}) ===")
    print(f"{'M':>5} {'slots':>6} | {'sm':>6} {'lg':>6} | {'align us':>9} "
          f"{'hot us':>9} {'full us':>9} | {'check':>6}")
    max_M = max(ms)
    mid_buf = torch.empty((max_M * topk, INTER), dtype=torch.bfloat16, device=device)
    out_buf = torch.empty((max_M * topk, H), dtype=torch.bfloat16, device=device)
    for M in ms:
        slots = M * topk
        topk_ids, tw = make_routing(M, E, topk, device, seed=31000 + M)
        tid_i32 = topk_ids.reshape(-1).to(torch.int32).contiguous()
        max_blk_sm = (slots + E * (sm_bs - 1)) // sm_bs + 2
        max_blk_lg = (slots + E * (lg_bs - 1)) // lg_bs + 2
        sorted_sm = torch.empty(max_blk_sm * sm_bs, dtype=torch.int32, device=device)
        eids_sm = torch.empty(max_blk_sm, dtype=torch.int32, device=device)
        ntpp_sm = torch.zeros(1, dtype=torch.int32, device=device)
        sorted_lg = torch.empty(max_blk_lg * lg_bs, dtype=torch.int32, device=device)
        eids_lg = torch.empty(max_blk_lg, dtype=torch.int32, device=device)
        ntpp_lg = torch.zeros(1, dtype=torch.int32, device=device)

        def run_align():
            return lib.sm80_align_hybrid_tp4(
                tid_i32.data_ptr(), int(slots), int(E), thresh, sm_bs, lg_bs,
                sorted_sm.data_ptr(), eids_sm.data_ptr(), ntpp_sm.data_ptr(),
                sorted_lg.data_ptr(), eids_lg.data_ptr(), ntpp_lg.data_ptr(),
                stream,
            )

        rc = run_align()
        assert rc == 0, f"sm80_align_hybrid_tp4 rc={rc}"
        torch.cuda.synchronize()
        ns = int(ntpp_sm.item())
        nl = int(ntpp_lg.item())
        errs = verify_hybrid_layout(
            tid_i32.cpu().tolist(), E, thresh, sm_bs, lg_bs,
            sorted_sm[:ns].cpu().tolist(), eids_sm[: ns // sm_bs].cpu().tolist(), ns,
            sorted_lg[:nl].cpu().tolist(), eids_lg[: nl // lg_bs].cpu().tolist(), nl,
        )
        chk = "PASS" if not errs else "FAIL"
        if errs:
            print("  layout errors:", errs[:4])
        align_ms = median_ms(run_align, args.warmup, args.iters)

        x = (torch.randn((M, H), device=device, generator=g, dtype=torch.float32)
             * 0.25).to(torch.bfloat16).contiguous()
        mid = mid_buf[:slots]
        out = out_buf[:slots]

        def run_hot():
            r1 = lib.opt_mxfp4_bf16tc_w13_swiglu(
                x.data_ptr(), w13.data_ptr(), s13.data_ptr(), mid.data_ptr(),
                sorted_lg.data_ptr(), eids_lg.data_ptr(), ntpp_lg.data_ptr(),
                int(M), int(2 * INTER), int(H), int(topk), lg_bs,
                max_blk_lg, int(E), 1, 0.0, stream,
            )
            r2 = lib.opt_mxfp4_bf16tc_w2(
                mid.data_ptr(), w2.data_ptr(), s2.data_ptr(), out.data_ptr(),
                sorted_lg.data_ptr(), eids_lg.data_ptr(), ntpp_lg.data_ptr(),
                tw.data_ptr(), int(M), int(H), int(INTER), int(topk), 1,
                lg_bs, max_blk_lg, int(E), 1, stream,
            )
            return r1, r2

        def run_full():
            rc_a = run_align()
            r1, r2 = run_hot()
            return rc_a, r1, r2

        assert run_hot() == (0, 0)
        assert run_full() == (0, 0, 0)
        hot_ms = median_ms(run_hot, args.warmup, args.iters)
        full_ms = median_ms(run_full, args.warmup, args.iters)
        print(f"{M:5d} {slots:6d} | {ns:6d} {nl:6d} | {align_ms * 1000:9.2f} "
              f"{hot_ms * 1000:9.2f} {full_ms * 1000:9.2f} {chk:>6}")


# ---------------------------------------------------------------------------
# Track 4A: fused w2 direct reduction GPU test
# ---------------------------------------------------------------------------
def run_w2_reduce_test(args):
    if not torch.cuda.is_available():
        raise SystemExit("[FAIL] --w2-reduce-test requires CUDA")
    lib_path = args.lib_bf16tc or args.lib_ctas4
    if not lib_path:
        raise SystemExit("[FAIL] --w2-reduce-test requires --lib-bf16tc (or --lib-ctas4)")
    lib = load_bf16tc_lib(lib_path)
    for sym in (
        "opt_mxfp4_bf16tc_init", "opt_mxfp4_bf16tc_w13_swiglu",
        "opt_mxfp4_bf16tc_w2", "opt_mxfp4_bf16tc_w2_reduce",
    ):
        if not hasattr(lib, sym):
            raise SystemExit(f"[FAIL] {lib_path} missing symbol {sym}")
    rc = lib.opt_mxfp4_bf16tc_init()
    assert rc == 0, f"opt_mxfp4_bf16tc_init rc={rc}"

    torch.backends.cuda.matmul.allow_tf32 = False
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    device = torch.device("cuda:0")
    torch.cuda.set_device(0)
    E, topk, H, INTER = args.e, args.topk, args.hidden, args.inter
    g = torch.Generator(device=device).manual_seed(7600)
    w13 = torch.randint(-2**31, 2**31 - 1, (E, H // 16, 4 * INTER),
                        dtype=torch.int32, device=device, generator=g).contiguous()
    w2 = torch.randint(-2**31, 2**31 - 1, (E, INTER // 16, 2 * H),
                       dtype=torch.int32, device=device, generator=g).contiguous()
    s13 = torch.randint(115, 128, (E, H // 32, 2 * INTER),
                        dtype=torch.uint8, device=device, generator=g).contiguous()
    s2 = torch.randint(115, 128, (E, INTER // 32, H),
                       dtype=torch.uint8, device=device, generator=g).contiguous()
    stream = torch.cuda.current_stream(device).cuda_stream

    def call_reduce(mid, out, scratch, s_ids, e_ids, npad, tw, M, bm, max_blks, mode):
        return lib.opt_mxfp4_bf16tc_w2_reduce(
            mid.data_ptr(), w2.data_ptr(), s2.data_ptr(),
            out.data_ptr(), scratch.data_ptr() if scratch is not None else 0,
            s_ids.data_ptr(), e_ids.data_ptr(), npad.data_ptr(), tw.data_ptr(),
            int(M), int(H), int(INTER), int(topk),
            1, int(bm), int(max_blks), int(E), 1, int(mode), stream,
        )

    # API validation (fail-closed, no writes).
    if args.w2_reduce_acc_ms:
        Mv = int(args.w2_reduce_acc_ms.split(",")[0])
        xv = torch.randn((Mv, H), device=device, dtype=torch.bfloat16)
        tids_v, tw_v = make_routing(Mv, E, topk, device, seed=7601)
        s_v, e_v, npad_v = moe_align_block_size(tids_v, 32, E, None, ignore_invalid_experts=True)
        mv = min(int(e_v.shape[0]), (Mv * topk + E * 31) // 32)
        mid_v = torch.empty((Mv * topk, INTER), dtype=torch.bfloat16, device=device)
        out_v = torch.empty((Mv, H), dtype=torch.bfloat16, device=device)
        scratch_v = torch.empty((Mv, H), dtype=torch.float32, device=device)
        bad = [
            (0, 32, scratch_v, "invalid reduce_mode"),
            (1, 16, scratch_v, "unsupported BM=16"),
            (2, 32, None, "missing fp32 scratch"),
        ]
        for mode, bm, scr, label in bad:
            rcv = lib.opt_mxfp4_bf16tc_w2_reduce(
                mid_v.data_ptr(), w2.data_ptr(), s2.data_ptr(),
                out_v.data_ptr(), scr.data_ptr() if scr is not None else 0,
                s_v.data_ptr(), e_v.data_ptr(), npad_v.data_ptr(), tw_v.data_ptr(),
                int(Mv), int(H), int(INTER), int(topk),
                1, int(bm), int(mv), int(E), 1, int(mode), stream,
            )
            assert rcv != 0, f"w2_reduce validation should reject: {label}"
        print("[w2-reduce-test] validation fail-closed checks: PASS")
        del xv, tids_v, tw_v, s_v, e_v, npad_v, mid_v, out_v, scratch_v

    # ---- Accuracy vs exact w2 + moe_sum reference ----
    print("\n=== w2_reduce accuracy vs w2 + ops.moe_sum (prescaled=1) ===")
    print(f"{'M':>5} {'BM':>3} {'mode':>5} | {'cos':>10} {'max_abs':>10} {'finite':>6} {'rc':>3}")
    acc_ms = [int(v) for v in args.w2_reduce_acc_ms.split(",") if v.strip()]
    thresh = {1: 0.9999, 2: 0.999995}
    for M in acc_ms:
        gen = torch.Generator(device=device).manual_seed(17000 + M)
        x = (torch.randn((M, H), device=device, generator=gen, dtype=torch.float32) * 0.25)
        x = x.to(torch.bfloat16).contiguous()
        topk_ids, tw = make_routing(M, E, topk, device, seed=17500 + M)
        for bm in (32, 64):
            s_ids, e_ids, npad = moe_align_block_size(
                topk_ids, bm, E, None, ignore_invalid_experts=True,
            )
            max_blks = min(int(e_ids.shape[0]), (M * topk + E * (bm - 1)) // bm)
            mid = torch.empty((M * topk, INTER), dtype=torch.bfloat16, device=device)
            r1 = lib.opt_mxfp4_bf16tc_w13_swiglu(
                x.data_ptr(), w13.data_ptr(), s13.data_ptr(), mid.data_ptr(),
                s_ids.data_ptr(), e_ids.data_ptr(), npad.data_ptr(),
                int(M), int(2 * INTER), int(H), int(topk),
                int(bm), int(max_blks), int(E), 1, 0.0, stream,
            )
            assert r1 == 0, f"w13 rc={r1} M={M} BM={bm}"
            ref_c = torch.empty((M * topk, H), dtype=torch.bfloat16, device=device)
            ref_out = torch.empty((M, H), dtype=torch.bfloat16, device=device)
            r2 = lib.opt_mxfp4_bf16tc_w2(
                mid.data_ptr(), w2.data_ptr(), s2.data_ptr(), ref_c.data_ptr(),
                s_ids.data_ptr(), e_ids.data_ptr(), npad.data_ptr(), tw.data_ptr(),
                int(M), int(H), int(INTER), int(topk),
                1, int(bm), int(max_blks), int(E), 1, stream,
            )
            assert r2 == 0, f"w2 ref rc={r2} M={M} BM={bm}"
            ops.moe_sum(ref_c.view(M, topk, H), ref_out)
            assert torch.isfinite(ref_out).all() and not torch.isnan(ref_out).any()
            for mode, label in ((1, "bf16"), (2, "fp32")):
                out = torch.empty((M, H), dtype=torch.bfloat16, device=device)
                scratch = (
                    torch.empty((M, H), dtype=torch.float32, device=device)
                    if mode == 2 else None
                )
                rc = call_reduce(mid, out, scratch, s_ids, e_ids, npad, tw,
                                 M, bm, max_blks, mode)
                assert rc == 0, f"w2_reduce rc={rc} M={M} BM={bm} mode={mode}"
                finite = bool(torch.isfinite(out).all().item())
                nan = bool(torch.isnan(out).any().item())
                assert finite and not nan, (
                    f"w2_reduce non-finite output M={M} BM={bm} mode={label}"
                )
                c = cos_sim(out, ref_out)
                max_abs = float((out.float() - ref_out.float()).abs().max().item())
                assert c >= thresh[mode], (
                    f"w2_reduce cos too low M={M} BM={bm} mode={label}: {c:.8f} < {thresh[mode]}"
                )
                print(f"{M:5d} {bm:3d} {label:>5} | {c:10.7f} {max_abs:10.5f} "
                      f"{str(finite and not nan):>6} {rc:3d}")
            del mid, ref_c, ref_out, s_ids, e_ids, npad

    # ---- Cold-L2 latency A/B: full w13 + w2 + moe_sum vs w13 + w2_reduce ----
    timing_ms = [int(v) for v in args.w2_reduce_ms.split(",") if v.strip()]
    if timing_ms:
        max_M = max(timing_ms)
        max_slots = max_M * topk
        mid_buf = torch.empty((max_slots, INTER), dtype=torch.bfloat16, device=device)
        out_buf = torch.empty((max_slots, H), dtype=torch.bfloat16, device=device)
        sum_buf = torch.empty((max_M, H), dtype=torch.bfloat16, device=device)
        scratch_buf = torch.empty((max_M, H), dtype=torch.float32, device=device)
        # 128 MiB flush > GA100 40-48 MiB L2 per partition.
        flush = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
        print("\n=== Cold-L2 full-layer latency A/B (ms median; flush 128MiB before each call) ===")
        print(f"{'M':>5} {'BM':>3} | {'base':>9} {'bf16':>9} {'spd1':>6} | "
              f"{'fp32':>9} {'spd2':>6} | {'win':>4}")
        for M in timing_ms:
            gen = torch.Generator(device=device).manual_seed(21000 + M)
            x = (torch.randn((M, H), device=device, generator=gen, dtype=torch.float32) * 0.25)
            x = x.to(torch.bfloat16).contiguous()
            topk_ids, tw = make_routing(M, E, topk, device, seed=21500 + M)
            mid = mid_buf[: M * topk]
            out = out_buf[: M * topk]
            sum_out = sum_buf[:M]
            scratch = scratch_buf[:M]
            for bm in (32, 64):
                s_ids, e_ids, npad = moe_align_block_size(
                    topk_ids, bm, E, None, ignore_invalid_experts=True,
                )
                max_blks = min(int(e_ids.shape[0]), (M * topk + E * (bm - 1)) // bm)

                def fn_base():
                    r1 = lib.opt_mxfp4_bf16tc_w13_swiglu(
                        x.data_ptr(), w13.data_ptr(), s13.data_ptr(), mid.data_ptr(),
                        s_ids.data_ptr(), e_ids.data_ptr(), npad.data_ptr(),
                        int(M), int(2 * INTER), int(H), int(topk),
                        int(bm), int(max_blks), int(E), 1, 0.0, stream,
                    )
                    r2 = lib.opt_mxfp4_bf16tc_w2(
                        mid.data_ptr(), w2.data_ptr(), s2.data_ptr(), out.data_ptr(),
                        s_ids.data_ptr(), e_ids.data_ptr(), npad.data_ptr(), tw.data_ptr(),
                        int(M), int(H), int(INTER), int(topk),
                        1, int(bm), int(max_blks), int(E), 1, stream,
                    )
                    assert r1 == 0 and r2 == 0, (r1, r2)
                    ops.moe_sum(out.view(M, topk, H), sum_out)

                def fn_fused(mode):
                    r1 = lib.opt_mxfp4_bf16tc_w13_swiglu(
                        x.data_ptr(), w13.data_ptr(), s13.data_ptr(), mid.data_ptr(),
                        s_ids.data_ptr(), e_ids.data_ptr(), npad.data_ptr(),
                        int(M), int(2 * INTER), int(H), int(topk),
                        int(bm), int(max_blks), int(E), 1, 0.0, stream,
                    )
                    r2 = call_reduce(
                        mid, sum_out, scratch if mode == 2 else None,
                        s_ids, e_ids, npad, tw, M, bm, max_blks, mode,
                    )
                    assert r1 == 0 and r2 == 0, (r1, r2)

                for fn in (fn_base, lambda: fn_fused(1), lambda: fn_fused(2)):
                    rc = fn()
                    assert rc is None or rc == 0
                torch.cuda.synchronize()
                base_ms = median_ms_cold(fn_base, flush, args.warmup, args.iters)
                bf16_ms = median_ms_cold(lambda: fn_fused(1), flush, args.warmup, args.iters)
                fp32_ms = median_ms_cold(lambda: fn_fused(2), flush, args.warmup, args.iters)
                spd1 = base_ms / max(bf16_ms, 1e-9)
                spd2 = base_ms / max(fp32_ms, 1e-9)
                win = "bf16" if bf16_ms <= fp32_ms else "fp32"
                print(f"{M:5d} {bm:3d} | {base_ms:9.3f} {bf16_ms:9.3f} {spd1:6.3f} | "
                      f"{fp32_ms:9.3f} {spd2:6.3f} | {win:>4}")
        del flush


# ---------------------------------------------------------------------------
# Track 4C: Mid-M M=64..127 hybrid TP=4 MoE + c13 crossover GPU sweep
# ---------------------------------------------------------------------------
def make_zipf_routing(M: int, E: int, topk: int, device, seed: int, alpha: float = 1.1):
    """Zipf-skewed top-k routing (realistic hot/cold expert imbalance)."""
    g = torch.Generator(device=device).manual_seed(seed)
    ranks = torch.arange(1, E + 1, device=device, dtype=torch.float32)
    logp = -float(alpha) * torch.log(ranks)
    logp = logp - torch.logsumexp(logp, dim=0)
    u = torch.rand((M, E), device=device, generator=g).clamp_(1e-6, 1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(u))
    scores = logp.unsqueeze(0) + gumbel
    vals, ids = torch.topk(scores, topk, dim=1)
    tw = torch.softmax(vals, dim=1).to(torch.float32).contiguous()
    return ids.to(torch.int32).contiguous(), tw


def run_mid_m_bench(args):
    if not torch.cuda.is_available():
        raise SystemExit("[FAIL] --mid-m-bench requires CUDA")
    lib_path = args.lib_bf16tc or args.lib_ctas4
    if not lib_path:
        raise SystemExit("[FAIL] --mid-m-bench requires --lib-bf16tc (or --lib-ctas4)")
    lib = load_bf16tc_lib(lib_path)
    for sym in (
        "opt_mxfp4_bf16tc_init", "opt_mxfp4_bf16tc_w13_swiglu",
        "opt_mxfp4_bf16tc_w2", "sm80_align_hybrid_tp4",
    ):
        if not hasattr(lib, sym):
            raise SystemExit(f"[FAIL] {lib_path} missing symbol {sym}")
    rc = lib.opt_mxfp4_bf16tc_init()
    assert rc == 0, f"opt_mxfp4_bf16tc_init rc={rc}"

    torch.backends.cuda.matmul.allow_tf32 = False
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    overlay_path = os.path.join(args.overlays_dir, "dsv4_mxfp4_decode.py")
    if not os.path.isfile(overlay_path):
        raise SystemExit(f"[FAIL] --mid-m-bench requires {overlay_path}")
    spec = importlib.util.spec_from_file_location(
        "dsv4_mxfp4_decode_mid_m_bench", overlay_path,
    )
    ov = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ov)
    try:
        ops2 = ov._ops2()
    except Exception as exc:
        raise SystemExit(f"[FAIL] --mid-m-bench cannot load _dsv4_moe2: {exc}")

    device = torch.device("cuda:0")
    torch.cuda.set_device(0)
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=device)
    E, topk, H, INTER = args.e, args.topk, args.hidden, args.inter
    if INTER != 576:
        raise SystemExit(f"[FAIL] --mid-m-bench expects --inter 576 (TP4 NI), got {INTER}")
    ctr = ov._counters(device)
    sync = ov._sync(device)
    if ctr is None or sync is None:
        raise SystemExit("[FAIL] --mid-m-bench could not allocate dec2 counters/sync")

    g = torch.Generator(device=device).manual_seed(4742)
    w1 = torch.randint(-2**31, 2**31 - 1, (E, H // 16, 4 * INTER),
                       dtype=torch.int32, device=device, generator=g).contiguous()
    w2 = torch.randint(-2**31, 2**31 - 1, (E, INTER // 16, 2 * H),
                       dtype=torch.int32, device=device, generator=g).contiguous()
    s1 = torch.randint(115, 128, (E, H // 32, 2 * INTER),
                       dtype=torch.uint8, device=device, generator=g).contiguous()
    s2 = torch.randint(115, 128, (E, INTER // 32, H),
                       dtype=torch.uint8, device=device, generator=g).contiguous()
    w1s = s1.view(torch.uint8)
    w2s = s2.view(torch.uint8)
    dummy = torch.empty(0, dtype=torch.bfloat16, device=device)
    limit = float(args.mid_m_limit)

    ms = [int(v) for v in args.mid_m_ms.split(",") if v.strip()]
    bms = [int(v) for v in args.mid_m_bms.split(",") if v.strip()]
    threshs = [int(v) for v in args.mid_m_threshs.split(",") if v.strip()]
    concs = [int(v) for v in args.mid_m_concs.split(",") if v.strip()]
    for bm in bms:
        assert bm in (16, 32), bm

    max_M = max(ms)
    max_slots = max_M * topk
    mid_buf = torch.empty((max_slots, INTER), dtype=torch.bfloat16, device=device)
    out_buf = torch.empty((max_slots, H), dtype=torch.bfloat16, device=device)
    sum_buf = torch.empty((max_M, H), dtype=torch.bfloat16, device=device)
    part_buf = torch.empty((5 * max_slots * 2 * INTER,), dtype=torch.float32, device=device)
    main_stream = torch.cuda.current_stream(device)

    print(f"\n=== Mid-M cold-L2 M sweep (align+W13+W2+moe_sum): native dec2 (c1 vs c13) "
          f"vs hybrid TP4 MoE (Zipf alpha=1.1, E={E} topk={topk} H={H} NI={INTER}) ===")
    print(f"{'M':>4} {'slots':>5} | {'nat c1':>8} {'nat c13':>8} | "
          f"{'BM':>2} {'th':>2} {'con':>3} {'hybrid':>8} | {'best':>28}")
    summary = []
    for M in ms:
        slots = M * topk
        topk_ids, tw = make_zipf_routing(M, E, topk, device, seed=47000 + M)
        tw_flat = tw.view(-1)
        tid_ptr = topk_ids.data_ptr()
        gen = torch.Generator(device=device).manual_seed(48000 + M)
        x = (torch.randn((M, H), device=device, generator=gen, dtype=torch.float32) * 0.25)
        x = x.to(torch.bfloat16).contiguous()
        mid = mid_buf[:slots]
        out = out_buf[:slots]
        sum_out = sum_buf[:M]
        w2_cfg = ov._tp4_w2_cfg(M)

        native_times = {}
        for name, (cfg, ks) in (("c1", (1, 2)), ("c13", (13, 1))):
            part = part_buf[: max(int(ks), 1) * slots * 2 * INTER]

            def fn_native(cfg=cfg, part=part):
                s_nat, e_nat, npad_nat = moe_align_block_size(
                    topk_ids, 8, E, None, ignore_invalid_experts=True,
                )
                ops2.gemm(
                    x, w1, w1s, s_nat, e_nat, npad_nat, tw_flat,
                    topk, slots, H, 2 * INTER, True, cfg, 0, True,
                    limit, 0, ctr, sync, part, mid,
                )
                ops2.gemm(
                    mid, w2, w2s, s_nat, e_nat, npad_nat, tw_flat,
                    topk, slots, INTER, H, False, w2_cfg, 0, False,
                    0.0, 0, ctr, sync, out, dummy,
                )
                ops.moe_sum(out.view(M, topk, H), sum_out)

            fn_native()
            torch.cuda.synchronize()
            assert torch.isfinite(sum_out).all() and not torch.isnan(sum_out).any(), (
                f"native {name} non-finite at M={M}"
            )
            native_times[name] = median_ms_cold(fn_native, flush, args.warmup, args.iters)

        hyb_rows = []
        for bm in bms:
            for th in threshs:
                for conc in concs:
                    max_sm = (slots + E * 7) // 8 + 2
                    max_lg_e = min(E, slots // max(th + 1, 1))
                    max_lg = (slots + max_lg_e * (bm - 1)) // bm + 2
                    s_sm = torch.empty(max_sm * 8, dtype=torch.int32, device=device)
                    e_sm = torch.empty(max_sm, dtype=torch.int32, device=device)
                    n_sm = torch.empty(1, dtype=torch.int32, device=device)
                    s_lg = torch.empty(max_lg * bm, dtype=torch.int32, device=device)
                    e_lg = torch.empty(max_lg, dtype=torch.int32, device=device)
                    n_lg = torch.empty(1, dtype=torch.int32, device=device)
                    w13_cfg, w13_ks = ov._tp4_w13_cfg(M, 0, True)
                    part = part_buf[: max(int(w13_ks), 1) * slots * 2 * INTER]
                    use_conc = bool(conc) and ov._hybrid_stream(device) is not None
                    aux = ov._hybrid_stream(device) if use_conc else None
                    ev_start = torch.cuda.Event() if use_conc else None
                    ev_done = torch.cuda.Event() if use_conc else None

                    def fn_hybrid(ss=s_sm, es=e_sm, ns=n_sm, sl=s_lg, el=e_lg,
                                  nl=n_lg, part=part, w13_cfg=w13_cfg,
                                  w2_cfg=w2_cfg, max_lg=max_lg, bm=bm, th=th,
                                  use_conc=use_conc, aux=aux, ev_start=ev_start,
                                  ev_done=ev_done):
                        rc_a = lib.sm80_align_hybrid_tp4(
                            tid_ptr, int(slots), int(E), int(th), 8, int(bm),
                            ss.data_ptr(), es.data_ptr(), ns.data_ptr(),
                            sl.data_ptr(), el.data_ptr(), nl.data_ptr(),
                            main_stream.cuda_stream,
                        )
                        assert rc_a == 0, rc_a
                        if use_conc:
                            ev_start.record(main_stream)
                        ops2.gemm(
                            x, w1, w1s, ss, es, ns, tw_flat,
                            topk, slots, H, 2 * INTER, True, w13_cfg, 0, True,
                            limit, 0, ctr, sync, part, mid,
                        )
                        ops2.gemm(
                            mid, w2, w2s, ss, es, ns, tw_flat,
                            topk, slots, INTER, H, False, w2_cfg, 0, False,
                            0.0, 0, ctr, sync, out, dummy,
                        )
                        if use_conc:
                            with torch.cuda.stream(aux):
                                aux.wait_event(ev_start)
                                r1 = lib.opt_mxfp4_bf16tc_w13_swiglu(
                                    x.data_ptr(), w1.data_ptr(), w1s.data_ptr(),
                                    mid.data_ptr(), sl.data_ptr(), el.data_ptr(),
                                    nl.data_ptr(), int(M), int(2 * INTER), int(H),
                                    int(topk), int(bm), int(max_lg), int(E), 1,
                                    limit, aux.cuda_stream,
                                )
                                r2 = lib.opt_mxfp4_bf16tc_w2(
                                    mid.data_ptr(), w2.data_ptr(), w2s.data_ptr(),
                                    out.data_ptr(), sl.data_ptr(), el.data_ptr(),
                                    nl.data_ptr(), tw_flat.data_ptr(), int(M),
                                    int(H), int(INTER), int(topk), 1, int(bm),
                                    int(max_lg), int(E), 1, aux.cuda_stream,
                                )
                                ev_done.record(aux)
                            main_stream.wait_event(ev_done)
                            assert r1 == 0 and r2 == 0, (r1, r2)
                        else:
                            r1 = lib.opt_mxfp4_bf16tc_w13_swiglu(
                                x.data_ptr(), w1.data_ptr(), w1s.data_ptr(),
                                mid.data_ptr(), sl.data_ptr(), el.data_ptr(),
                                nl.data_ptr(), int(M), int(2 * INTER), int(H),
                                int(topk), int(bm), int(max_lg), int(E), 1,
                                limit, main_stream.cuda_stream,
                            )
                            r2 = lib.opt_mxfp4_bf16tc_w2(
                                mid.data_ptr(), w2.data_ptr(), w2s.data_ptr(),
                                out.data_ptr(), sl.data_ptr(), el.data_ptr(),
                                nl.data_ptr(), tw_flat.data_ptr(), int(M),
                                int(H), int(INTER), int(topk), 1, int(bm),
                                int(max_lg), int(E), 1, main_stream.cuda_stream,
                            )
                            assert r1 == 0 and r2 == 0, (r1, r2)
                        ops.moe_sum(out.view(M, topk, H), sum_out)

                    fn_hybrid()
                    torch.cuda.synchronize()
                    assert torch.isfinite(sum_out).all() and not torch.isnan(sum_out).any(), (
                        f"hybrid non-finite at M={M} bm={bm} th={th} conc={conc}"
                    )
                    t_ms = median_ms_cold(fn_hybrid, flush, args.warmup, args.iters)
                    hyb_rows.append((t_ms, bm, th, int(use_conc)))
                    print(f"{M:4d} {slots:5d} | {native_times['c1']:8.3f} "
                          f"{native_times['c13']:8.3f} | {bm:2d} {th:2d} "
                          f"{int(use_conc):3d} {t_ms:8.3f} |")
        best = min(hyb_rows, key=lambda r: r[0])
        best_nat = min(native_times.values())
        spd = best_nat / max(best[0], 1e-9)
        summary.append((M, native_times["c1"], native_times["c13"], best, spd))
        print(f"  -> M={M} best hybrid BM={best[1]} thresh={best[2]} conc={best[3]} "
              f"{best[0]:.3f} ms ({spd:.2f}x vs best native)")

    print("\n=== Mid-M summary (ms) ===")
    print(f"{'M':>4} | {'nat c1':>8} {'nat c13':>8} | {'best hybrid':>8} "
          f"{'BM':>2} {'th':>2} {'con':>3} | {'speedup':>7}")
    for M, c1, c13, best, spd in summary:
        print(f"{M:4d} | {c1:8.3f} {c13:8.3f} | {best[0]:8.3f} "
              f"{best[1]:2d} {best[2]:2d} {best[3]:3d} | {spd:7.2f}x")


# ---------------------------------------------------------------------------
# Optional dense SEL benchmark
# ---------------------------------------------------------------------------
def bench_dense_sel(overlays_dir: str, warmup: int, iters: int) -> None:
    path = os.path.join(overlays_dir, "dsv41_dense_mxfp8.py")
    if not os.path.isfile(path):
        print(f"\n[dense-sel] SKIP: {path} not found")
        return
    try:
        if overlays_dir not in sys.path:
            sys.path.insert(0, overlays_dir)
        spec = importlib.util.spec_from_file_location("dsv41_dense_mxfp8_bench", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception as exc:
        print(f"\n[dense-sel] SKIP: import failed: {exc}")
        return

    device = torch.device("cuda:0")
    torch.cuda.set_device(0)
    os.environ.setdefault("VLLM_DSV41_DENSE_MXFP8_DECODE", "1")
    print("\n=== Dense Hdlab SEL benchmark (dsv41_dense_mxfp8.try_apply) ===")
    print(f"{'K':>5} {'N':>6} {'M':>4} | {'sel0 us':>9} {'sel1 us':>9} | {'cos':>9} {'speedup':>7}")
    old_env = os.environ.get("VLLM_OPT_DENSE_HDLAB_SEL")
    try:
        for K, N in DENSE_SHAPES:
            gen = torch.Generator(device=device).manual_seed(K * 131 + N)
            # Marlin MXFP8 layout: int32 [K/16, N*4] and e8m0 scales [K/32, N].
            w = torch.randint(
                -2**31, 2**31 - 1, (K // 16, N * 4), dtype=torch.int32,
                device=device, generator=gen,
            ).contiguous()
            sc = torch.randint(
                118, 129, (K // 32, N), dtype=torch.uint8,
                device=device, generator=gen,
            ).contiguous()
            layer = type("FakeLayer", (), {})()
            layer.weight = w
            layer.weight_scale = sc
            layer._dense_mxfp8_ok = True
            try:
                mod._alloc_scratch_on_stream(device, torch.cuda.current_stream(device))
            except Exception:
                pass
            for M in (1, 6, 12, 48, 96, 192):
                x = (
                    torch.randn((M, K), device=device, generator=gen, dtype=torch.float32) * 0.1
                ).to(torch.bfloat16).contiguous()
                outs = {}
                ts = {}
                ok = True
                for sel in ("0", "1"):
                    os.environ["VLLM_OPT_DENSE_HDLAB_SEL"] = sel
                    try:
                        o = mod.try_apply(x, layer, N, K, None)
                        if o is None:
                            ok = False
                            break
                        outs[sel] = o.clone()
                        ts[sel] = median_ms(
                            lambda sel=sel: mod.try_apply(x, layer, N, K, None),
                            warmup, iters,
                        ) * 1000.0
                    except Exception as exc:
                        print(f"{K:5d} {N:6d} {M:4d} | sel={sel} failed: {exc}")
                        ok = False
                        break
                if not ok:
                    continue
                cos = cos_sim(outs["0"], outs["1"])
                print(
                    f"{K:5d} {N:6d} {M:4d} | {ts['0']:9.2f} {ts['1']:9.2f} | "
                    f"{cos:9.6f} {ts['0'] / max(ts['1'], 1e-9):7.2f}x"
                )
    finally:
        if old_env is None:
            os.environ.pop("VLLM_OPT_DENSE_HDLAB_SEL", None)
        else:
            os.environ["VLLM_OPT_DENSE_HDLAB_SEL"] = old_env


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu-selftest", action="store_true",
                    help="run static source/ABI/SMEM checks (default)")
    ap.add_argument("--gpu-test", action="store_true",
                    help="run GPU accuracy + latency benchmark")
    ap.add_argument("--lib-ctas3", default=None, help="path to BM64 CTAS=3 .so")
    ap.add_argument("--lib-ctas4", default=None, help="path to BM64 CTAS=4 .so")
    ap.add_argument("--hybrid-bench", action="store_true",
                    help="run Track #7 sm80_align_hybrid_tp4 verification + bench")
    ap.add_argument("--w2-reduce-test", action="store_true",
                    help="verify fused w2 direct reduction + cold-L2 latency A/B")
    ap.add_argument("--mid-m-bench", action="store_true",
                    help="sweep mid-M M=48..112 native dec2 vs hybrid TP4 MoE")
    ap.add_argument("--lib-bf16tc", default=None,
                    help="path to libmxfp4_bf16tc.so for GPU tests")
    ap.add_argument("--hybrid-ms", default="128,192,256,384")
    ap.add_argument("--hybrid-bm", type=int, default=16, choices=(16, 32))
    ap.add_argument("--hybrid-thresh", type=int, default=8)
    ap.add_argument("--w2-reduce-acc-ms", default="193,512,1344")
    ap.add_argument("--w2-reduce-ms", default="1344,2752,4096")
    ap.add_argument("--mid-m-ms", default="48,64,80,96,112")
    ap.add_argument("--mid-m-bms", default="16,32")
    ap.add_argument("--mid-m-threshs", default="6,8,12,16")
    ap.add_argument("--mid-m-concs", default="0,1")
    ap.add_argument("--mid-m-limit", type=float, default=10.0)
    ap.add_argument("--bench-dense-sel", action="store_true",
                    help="also A/B dense dsv41_dense_mxfp8.try_apply SEL 0 vs 1")
    ap.add_argument("--overlays-dir", default=str(_default_overlays_dir().resolve()))
    ap.add_argument("--e", type=int, default=384)
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=5120)
    ap.add_argument("--inter", type=int, default=576)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--iters", type=int, default=40)
    args = ap.parse_args()

    gpu_modes = (
        args.gpu_test or args.bench_dense_sel or args.hybrid_bench
        or args.w2_reduce_test or args.mid_m_bench
    )
    if gpu_modes:
        if args.gpu_test and (not args.lib_ctas3 or not args.lib_ctas4):
            ap.error("--gpu-test requires --lib-ctas3 and --lib-ctas4")
        if args.cpu_selftest or not (
            args.gpu_test or args.hybrid_bench or args.w2_reduce_test
            or args.mid_m_bench
        ):
            run_cpu_selftest()
        if args.gpu_test:
            args.acc_ms = (1, 7, 17, 33, 65, 193, 512)
            args.bench_ms = (193, 256, 384, 512, 1024, 2048, 4096)
            args.bm_ms = (64, 128, 193, 256, 384, 512, 1024)
            run_gpu_test(args)
        elif args.hybrid_bench:
            run_hybrid_bench(args)
        elif args.w2_reduce_test:
            run_w2_reduce_test(args)
        elif args.mid_m_bench:
            run_mid_m_bench(args)
        elif args.bench_dense_sel:
            bench_dense_sel(args.overlays_dir, args.warmup, args.iters)
    else:
        run_cpu_selftest()


if __name__ == "__main__":
    main()
