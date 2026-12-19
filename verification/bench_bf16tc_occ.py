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
import re
import struct
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CU_PATH = (
    HERE / "mxfp4_bf16tc_sm80.cu"
    if (HERE / "mxfp4_bf16tc_sm80.cu").is_file()
    else HERE.parent / "kernels" / "mxfp4_bf16tc_sm80.cu"
)
PATCH_PATH = (
    HERE / "patch_track_b_v2.py"
    if (HERE / "patch_track_b_v2.py").is_file()
    else HERE.parent / "overlays" / "marlin_moe.py"
)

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
    ap.add_argument("--lib-bf16tc", default=None,
                    help="path to libmxfp4_bf16tc.so for --hybrid-bench")
    ap.add_argument("--hybrid-ms", default="128,192,256,384")
    ap.add_argument("--hybrid-bm", type=int, default=16, choices=(16, 32))
    ap.add_argument("--hybrid-thresh", type=int, default=8)
    ap.add_argument("--bench-dense-sel", action="store_true",
                    help="also A/B dense dsv41_dense_mxfp8.try_apply SEL 0 vs 1")
    _def_ovr = HERE.parent / "overlays" if (HERE.parent / "overlays").is_dir() else HERE.parent / "overlays-1214"
    ap.add_argument("--overlays-dir", default=str(_def_ovr.resolve()))
    ap.add_argument("--e", type=int, default=384)
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=5120)
    ap.add_argument("--inter", type=int, default=576)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--iters", type=int, default=40)
    args = ap.parse_args()

    if args.gpu_test or args.bench_dense_sel or args.hybrid_bench:
        if args.gpu_test and (not args.lib_ctas3 or not args.lib_ctas4):
            ap.error("--gpu-test requires --lib-ctas3 and --lib-ctas4")
        if args.cpu_selftest or not (args.gpu_test or args.hybrid_bench):
            run_cpu_selftest()
        if args.gpu_test:
            args.acc_ms = (1, 7, 17, 33, 65, 193, 512)
            args.bench_ms = (193, 256, 384, 512, 1024, 2048, 4096)
            args.bm_ms = (64, 128, 193, 256, 384, 512, 1024)
            run_gpu_test(args)
        elif args.hybrid_bench:
            run_hybrid_bench(args)
        elif args.bench_dense_sel:
            bench_dense_sel(args.overlays_dir, args.warmup, args.iters)
    else:
        run_cpu_selftest()


if __name__ == "__main__":
    main()
