#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verifier for Track 3 lock-free S=1 wide MXFP8 (M = 65..192).

CPU self-test (no GPU / nvcc required):
    python3 opt20pct/verify_dense_wide_m192.py --cpu-selftest

GPU test (requires a built libdense_mxfp8_wide.so and a CUDA device):
    python3 opt20pct/verify_dense_wide_m192.py --gpu-test \
        --lib /opt/opt20pct/libdense_mxfp8_wide.so \
        --table-json-out dense_wide_m192_sweep.json
    # then: python3 opt20pct/patch_dense_wide_m192.py \
    #           --table-json dense_wide_m192_sweep.json

The CPU self-test verifies:
  * patcher apply/idempotence/--check/--dry-run/--table-json/malformed-marker
    handling and file-mode preservation on a temporary copy only;
  * exact C++ <-> Python ABI parity for all four exported functions by parsing
    both dense_mxfp8_wide_sm80.cu and the patched overlay source;
  * the Marlin FP8 E4M3FN x UE8M0 lop3_ea / e8m0_fast_mul_bf16x2 /
    apply_hi_e8m0 bit arithmetic over all 256 FP8 bytes x scales
    {1, 64, 127, 134, 135, 150} against an exact BF16 RN-even reference;
  * mocked Python dispatch fail-closed behavior and fast-path routing for
    try_apply, try_apply_swiglu and try_apply_split.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import os
import py_compile
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OVERLAYS = (
    REPO / "overlays-1214"
    if (REPO / "overlays-1214").is_dir()
    else REPO / "overlays"
)
CUDA_SRC = Path(__file__).resolve().parent / "dense_mxfp8_wide_sm80.cu"
PATCHER = Path(__file__).resolve().parent / "patch_dense_wide_m192.py"

SCALES = (1, 64, 127, 134, 135, 150)
EXPECTED_ABI = {
    "sm80_dense_mxfp8_wide_init": 0,
    "sm80_dense_mxfp8_wide_gemm": 9,
    "sm80_dense_mxfp8_wide_swiglu": 10,
    "sm80_dense_mxfp8_wide_split": 11,
}
TP4_SHAPES = [
    ("gemm", 5120, 1792),
    ("swiglu", 5120, 1152),
    ("gemm", 2048, 5120),
    ("gemm", 1280, 8192),
    ("split", 1280, 12288),
    ("gemm", 15360, 5120),
    ("gemm", 5120, 1536),
    ("gemm", 6144, 6400),
    ("gemm", 576, 5120),
]
BUCKETS = (66, 78, 90, 102, 114, 126, 138, 150, 162, 174, 186, 192)

# ---------------------------------------------------------------------------
# CPU bit-exact model of the CUDA dequantization path
# ---------------------------------------------------------------------------
MASK32 = 0xFFFFFFFF


def lop3_ea(a: int, b: int, c: int) -> int:
    # lop3.b32 imm 0xEA with operands (a, b, c) == c | (a & b)
    return (c | (a & b)) & MASK32


def round_rne_shift(x: int, shift: int) -> int:
    if shift <= 0:
        return x << (-shift)
    div = x >> shift
    rem = x & ((1 << shift) - 1)
    half = 1 << (shift - 1)
    if rem > half or (rem == half and (div & 1)):
        div += 1
    return div


def bf16_decode(bits: int) -> tuple[int, int, int]:
    sign = (bits >> 15) & 1
    exp = (bits >> 7) & 0xFF
    mant = bits & 0x7F
    if exp == 0:
        return sign, mant, -133
    return sign, 128 + mant, exp - 134


def round_bf16(sig: int, e2: int, sign: int) -> int:
    if sig == 0:
        return (sign << 15) & 0xFFFF
    bl = sig.bit_length()
    e_unb = (bl - 1) + e2
    if e_unb >= -126:
        if bl <= 8:
            q = sig << (8 - bl)
        else:
            q = round_rne_shift(sig, bl - 8)
        if q == 256:
            q = 128
            e_unb += 1
        if e_unb > 127:
            return ((sign << 15) | 0x7F80) & 0xFFFF
        exp_field = e_unb + 127
        return ((sign << 15) | (exp_field << 7) | (q - 128)) & 0xFFFF
    p = e2 + 133
    q = round_rne_shift(sig, -p)
    if q >= 128:
        if q == 128:
            return ((sign << 15) | (1 << 7)) & 0xFFFF
        return ((sign << 15) | 0x7F80) & 0xFFFF
    return ((sign << 15) | q) & 0xFFFF


def bf16_fma(a: int, b: int, c: int) -> int:
    sa, siga, ea = bf16_decode(a)
    sb, sigb, eb = bf16_decode(b)
    sc, sigc, ec = bf16_decode(c)
    sp = siga * sigb
    ep = ea + eb
    psign = sa ^ sb
    if sp == 0 and sigc == 0:
        sign = psign if psign == sc else 0
        return (sign << 15) & 0xFFFF
    if sp == 0:
        return c & 0xFFFF
    if sigc == 0:
        return round_bf16(sp, ep, psign)
    e_common = min(ep, ec)
    spv = sp << (ep - e_common)
    scv = sigc << (ec - e_common)
    num = (spv if psign == 0 else -spv) + (scv if sc == 0 else -scv)
    if num == 0:
        return 0
    return round_bf16(abs(num), e_common, 1 if num < 0 else 0)


def bf16x2_fma(x: int, y: int, z: int) -> int:
    lo = bf16_fma(x & 0xFFFF, y & 0xFFFF, z & 0xFFFF)
    hi = bf16_fma((x >> 16) & 0xFFFF, (y >> 16) & 0xFFFF, (z >> 16) & 0xFFFF)
    return ((lo | (hi << 16)) & MASK32)


def e8m0_fast_mul_bf16x2(e: int) -> int:
    s = ((e + 120) << 7) & 0xFFFF
    return ((s | (s << 16)) & MASK32)


def e8m0_safe_mul_bf16x2(e: int) -> int:
    s = (((e + 120) if e <= 134 else 247) << 7) & 0xFFFF
    return ((s | (s << 16)) & MASK32)


def sc_word_has_hi(sc_word: int) -> bool:
    msb = sc_word & 0x80808080
    return ((((sc_word & 0x7F7F7F7F) + 0x79797979) & msb) != 0) & MASK32


def broadcast_scale_model(biased: int, byte_idx: int) -> int:
    b = (biased >> (8 * byte_idx)) & 0xFF
    return ((b << 7) | (b << 23)) & MASK32


def model_unpack_raw(w: int) -> tuple[int, int]:
    s0 = (w << 8) & MASK32
    m0 = ((w << 4) & 0x07F007F0) & MASK32
    b0 = lop3_ea(s0, 0x80008000, m0)
    m1 = ((w >> 4) & 0x07F007F0) & MASK32
    b1 = lop3_ea(w, 0x80008000, m1)
    return b0, b1


def model_unpack_marlin_fp8_u32(w: int, sc: int) -> tuple[int, int]:
    b0, b1 = model_unpack_raw(w)
    nz = 0x80008000
    b0 = bf16x2_fma(b0, sc, nz)
    b1 = bf16x2_fma(b1, sc, nz)
    return b0, b1


def model_apply_hi_e8m0(b0: int, b1: int, e: int) -> tuple[int, int]:
    if e > 134:
        sc2 = ((e << 7) | (e << 23)) & MASK32
        b0 = bf16x2_fma(b0, sc2, 0x80008000)
        b1 = bf16x2_fma(b1, sc2, 0x80008000)
    return b0, b1


def ref_fp8_scaled_bf16(b: int, e: int) -> int:
    """Exact FP8 E4M3FN value * 2^(e-127), rounded RN-even to BF16 bits."""
    sign = (b >> 7) & 1
    exp = (b >> 3) & 0xF
    mant = b & 7
    if exp == 0xF and mant == 7:
        return ((sign << 15) | 0x7FC0) & 0xFFFF
    if exp == 0:
        sig, e2 = mant, -9
    else:
        sig, e2 = 8 + mant, exp - 10
    if sig == 0:
        return (sign << 15) & 0xFFFF
    return round_bf16(sig, e2 + (e - 127), sign)


def run_dequant_selftest(check) -> None:
    # 1) lop3/unpack + fast scale / hi scale against exact BF16 RN-even.
    for b in range(256):
        for e in SCALES:
            w_same = b | (b << 8) | (b << 16) | (b << 24)
            if e <= 134:
                b0, b1 = model_unpack_marlin_fp8_u32(w_same, e8m0_fast_mul_bf16x2(e))
            else:
                b0, b1 = model_unpack_marlin_fp8_u32(w_same, e8m0_safe_mul_bf16x2(e))
                b0, b1 = model_apply_hi_e8m0(b0, b1, e)
            got = [b0 & 0xFFFF, (b0 >> 16) & 0xFFFF, b1 & 0xFFFF, (b1 >> 16) & 0xFFFF]
            ref = ref_fp8_scaled_bf16(b, e)
            if b in (0x7F, 0xFF):
                # E4M3FN NaN code points are never emitted by MXFP8 weight
                # quantization; the lop3 path reproduces the packed-bit lane
                # semantics (finite bit pattern, not NaN).  Check deterministic
                # finite output and exact raw-bit consistency.
                raw0, raw1 = model_unpack_raw(w_same)
                check(raw0 == raw1, f"raw symmetry b={b} e={e}")
                check(all(((x >> 7) & 0xFF) != 0xFF for x in got),
                      f"unexpected NaN b={b} e={e}")
            else:
                check(all(x == ref for x in got),
                      f"fast/hi dequant mismatch b=0x{b:02x} e={e}: "
                      f"got={[hex(x) for x in got]} ref=0x{ref:04x}")
            # Hi path must also be exact for e <= 134 (apply_hi is a no-op there).
            if e <= 134:
                hb0, hb1 = model_unpack_marlin_fp8_u32(w_same, e8m0_safe_mul_bf16x2(e))
                hb0, hb1 = model_apply_hi_e8m0(hb0, hb1, e)
                check((hb0, hb1) == (b0, b1),
                      f"hi path no-op mismatch b=0x{b:02x} e={e}")

    # 2) Distinct lane mapping (b0 low=byte0, b0 high=byte2,
    #    b1 low=byte1, b1 high=byte3) across all 256 bytes.
    for b in range(256):
        bs = [b, (b ^ 0x11) & 0xFF, (b ^ 0x22) & 0xFF, (b ^ 0x33) & 0xFF]
        if any(x in (0x7F, 0xFF) for x in bs):
            continue
        w = bs[0] | (bs[1] << 8) | (bs[2] << 16) | (bs[3] << 24)
        for e in SCALES:
            if e <= 134:
                b0, b1 = model_unpack_marlin_fp8_u32(w, e8m0_fast_mul_bf16x2(e))
            else:
                b0, b1 = model_unpack_marlin_fp8_u32(w, e8m0_safe_mul_bf16x2(e))
                b0, b1 = model_apply_hi_e8m0(b0, b1, e)
            got = [b0 & 0xFFFF, (b0 >> 16) & 0xFFFF, b1 & 0xFFFF, (b1 >> 16) & 0xFFFF]
            exp = [
                ref_fp8_scaled_bf16(bs[0], e),
                ref_fp8_scaled_bf16(bs[2], e),
                ref_fp8_scaled_bf16(bs[1], e),
                ref_fp8_scaled_bf16(bs[3], e),
            ]
            check(got == exp, f"lane map mismatch b=0x{b:02x} e={e}: "
                              f"{[hex(x) for x in got]} vs {[hex(x) for x in exp]}")

    # 3) sc_word_has_hi and broadcast_scale / e8m0_fast_mul consistency.
    for v in range(256):
        word = v | (v << 8) | (v << 16) | (v << 24)
        check(sc_word_has_hi(word) == (v > 134), f"has_hi single byte {v}")
    combos = [
        (1, 64, 127, 134), (1, 135, 64, 127), (150, 1, 64, 127),
        (134, 134, 134, 134), (255, 0, 0, 0), (0, 128, 0, 0),
        (127, 127, 127, 127), (134, 1, 135, 0),
    ]
    for c in combos:
        word = c[0] | (c[1] << 8) | (c[2] << 16) | (c[3] << 24)
        check(sc_word_has_hi(word) == any(x > 134 for x in c),
              f"has_hi combo {c}")
    for e in range(0, 135):
        biased = e + 0x78
        for byte_idx in range(4):
            w4 = (biased << (8 * byte_idx)) & MASK32
            check(broadcast_scale_model(w4, byte_idx) == e8m0_fast_mul_bf16x2(e),
                  f"broadcast/e8m0 mismatch e={e} byte={byte_idx}")


# ---------------------------------------------------------------------------
# Patcher CLI tests (always on temporary copies)
# ---------------------------------------------------------------------------
def _run_cli(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=60)


def _marker_counts(text: str) -> dict:
    return {
        "TABLES": (text.count("# >>> OPT_DENSE_WIDE_M192:TABLES BEGIN"),
                   text.count("# >>> OPT_DENSE_WIDE_M192:TABLES END")),
        "PREPARE": (text.count("# >>> OPT_DENSE_WIDE_M192:PREPARE BEGIN"),
                    text.count("# >>> OPT_DENSE_WIDE_M192:PREPARE END")),
        "GEMM": (text.count("# >>> OPT_DENSE_WIDE_M192:GEMM BEGIN"),
                 text.count("# >>> OPT_DENSE_WIDE_M192:GEMM END")),
        "SWIGLU": (text.count("# >>> OPT_DENSE_WIDE_M192:SWIGLU BEGIN"),
                   text.count("# >>> OPT_DENSE_WIDE_M192:SWIGLU END")),
        "SPLIT": (text.count("# >>> OPT_DENSE_WIDE_M192:SPLIT BEGIN"),
                  text.count("# >>> OPT_DENSE_WIDE_M192:SPLIT END")),
    }


def run_patcher_tests(check, src_path: Path) -> str:
    """Tests patcher on temp copies; returns the patched source with injected table."""
    orig = src_path.read_text(encoding="utf-8")
    patched_with_table = ""
    with tempfile.TemporaryDirectory(prefix="dw192_patcher_") as td:
        target = os.path.join(td, "dsv41_dense_mxfp8.py")
        shutil.copy2(src_path, target)
        os.chmod(target, 0o640)
        base = [sys.executable, str(PATCHER), "--overlays-dir", td]

        # dry-run on clean file leaves content/mode untouched
        before = open(target, "r", encoding="utf-8").read()
        r = _run_cli(base + ["--dry-run"])
        check(r.returncode == 0, f"patcher dry-run rc={r.returncode}: {r.stderr}")
        check("dry-run" in r.stdout, f"dry-run output missing: {r.stdout}")
        check(open(target, "r", encoding="utf-8").read() == before,
              "dry-run modified file")
        check(stat.S_IMODE(os.stat(target).st_mode) == 0o640,
              "dry-run changed mode")

        r = _run_cli(base + ["--check"])
        check(r.returncode == 1, f"--check should report unpatched (rc=1), got {r.returncode}")

        r = _run_cli(base)
        check(r.returncode == 0, f"patcher apply rc={r.returncode}: {r.stderr}")
        patched = open(target, "r", encoding="utf-8").read()
        check(patched != before, "patcher did not change file")
        check(stat.S_IMODE(os.stat(target).st_mode) == 0o640,
              "patcher did not preserve file mode 0640")
        mc = _marker_counts(patched)
        for name, (b, e) in mc.items():
            check(b == 1 and e == 1, f"marker pair {name}: {b}/{e}")
        check("VLLM_OPT_DENSE_WIDE_M192" in patched, "missing env gate")
        check('"0"' in patched or "'0'" in patched, "missing default-off env gate")
        check("VLLM_OPT_DENSE_WIDE_LIB" in patched, "missing lib path env")
        check("/opt/opt20pct/libdense_mxfp8_wide.so" in patched,
              "missing default library path")
        py_compile.compile(target, cfile=os.path.join(td, "m.pyc"), doraise=True)
        check(True, "patched py_compile")

        # idempotent second run
        r = _run_cli(base)
        check(r.returncode == 0 and "skip" in r.stdout,
              f"patcher not idempotent: rc={r.returncode} out={r.stdout!r}")
        check(open(target, "r", encoding="utf-8").read() == patched,
              "idempotent rerun changed file")
        r = _run_cli(base + ["--check"])
        check(r.returncode == 0, f"--check should be OK, got rc={r.returncode}")

        # table-json injection (supports entries list + nested shape)
        cfg_path = os.path.join(td, "table.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump({
                "entries": [
                    {"bucket": 66, "K": 5120, "N": 1792, "tile_cfg": 2},
                    {"bucket": 102, "K": 5120, "N": 1792, "tile_cfg": 2},
                    {"bucket": 102, "shape": [5120, 1152], "cfg": 1},
                    {"bucket": 102, "K": 1280, "N": 12288, "cfg": 3},
                    {"bucket": 150, "K": 2048, "N": 5120, "tile_cfg": 1,
                     "cos": 0.99999, "speedup": 1.2},
                    {"bucket": 999, "K": 2048, "N": 5120, "cfg": 1},
                    {"bucket": 66, "K": 5120, "N": 1792, "cfg": 99},
                ]
            }, f)
        r = _run_cli(base + ["--table-json", cfg_path])
        check(r.returncode == 0, f"table-json apply rc={r.returncode}: {r.stderr}")
        patched_with_table = open(target, "r", encoding="utf-8").read()
        for needle in (
            "(66, (5120, 1792)): 2",
            "(102, (5120, 1792)): 2",
            "(102, (5120, 1152)): 1",
            "(102, (1280, 12288)): 3",
            "(150, (2048, 5120)): 1",
        ):
            check(needle in patched_with_table, f"table injection missing {needle}")
        check("999" not in patched_with_table.split("OPT_DENSE_WIDE_TABLE")[1].split(
            "OPT_DENSE_WIDE_TP4_SHAPES")[0], "invalid bucket was injected")
        check("(66, (5120, 1792)): 99" not in patched_with_table,
              "invalid cfg was injected")
        py_compile.compile(target, cfile=os.path.join(td, "m2.pyc"), doraise=True)
        r = _run_cli(base + ["--table-json", cfg_path])
        check(r.returncode == 0 and "skip" in r.stdout,
              "table-json rerun not idempotent")
        check(open(target, "r", encoding="utf-8").read() == patched_with_table,
              "table-json rerun changed file")
        r = _run_cli(base + ["--check"])
        check(r.returncode == 0, "--check after table injection not OK")

        # malformed markers: BEGIN without END must fail closed, no write.
        malformed = "\n".join(
            ln for ln in patched_with_table.splitlines()
            if not ln.strip().startswith("# >>> OPT_DENSE_WIDE_M192:GEMM END")
        ) + "\n"
        malformed_path = os.path.join(td, "broken.py")
        with open(malformed_path, "w", encoding="utf-8") as f:
            f.write(malformed)
        r = _run_cli([sys.executable, str(PATCHER), "--src", malformed_path])
        check(r.returncode != 0, "malformed markers should fail")
        check("FAIL" in r.stdout or "FAIL" in r.stderr,
              f"malformed markers missing FAIL: {r.stdout} {r.stderr}")
        check(open(malformed_path, "r", encoding="utf-8").read() == malformed,
              "malformed file was modified")
        r = _run_cli([sys.executable, str(PATCHER), "--src", malformed_path, "--dry-run"])
        check(r.returncode != 0, "malformed markers dry-run should fail")

        # table dict format (what --gpu-test --table-json-out emits)
        cfg_path2 = os.path.join(td, "table_dict.json")
        with open(cfg_path2, "w", encoding="utf-8") as f:
            json.dump({
                "version": 1,
                "table": {"66,5120,1792": 1, "90,5120,1152": 2,
                          "102,1280,12288": 2},
                "entries": [],
            }, f)
        r = _run_cli(base + ["--table-json", cfg_path2])
        check(r.returncode == 0, f"table dict apply rc={r.returncode}: {r.stderr}")
        patched_dict = open(target, "r", encoding="utf-8").read()
        for needle in ("(66, (5120, 1792)): 1", "(90, (5120, 1152)): 2",
                       "(102, (1280, 12288)): 2"):
            check(needle in patched_dict, f"table dict missing {needle}")
        py_compile.compile(target, cfile=os.path.join(td, "m3.pyc"), doraise=True)

        # revert restores original clean text
        r = _run_cli(base + ["--revert"])
        check(r.returncode == 0, f"revert rc={r.returncode}: {r.stderr}")
        check(open(target, "r", encoding="utf-8").read() == orig,
              "revert did not restore original")

    return patched_with_table


# ---------------------------------------------------------------------------
# ABI parity
# ---------------------------------------------------------------------------
def _split_c_params(param_text: str) -> list[str]:
    param_text = param_text.strip()
    if not param_text or param_text == "void":
        return []
    depth = 0
    cur = []
    out = []
    for ch in param_text:
        if ch in "([<":
            depth += 1
        elif ch in ")]>":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        out.append("".join(cur).strip())
    return out


def run_abi_selftest(check, patched_text: str) -> None:
    cuda_text = CUDA_SRC.read_text(encoding="utf-8")
    for name, expected in EXPECTED_ABI.items():
        pattern = r"int\s+" + re.escape(name) + r"\s*\(([^;{)]*)\)\s*\{"
        matches = list(re.finditer(pattern, cuda_text, re.S))
        check(len(matches) == 1, f"CUDA export {name} matches={len(matches)}")
        if matches:
            params = _split_c_params(matches[0].group(1))
            check(len(params) == expected,
                  f"CUDA ABI {name}: {len(params)} args != {expected}")

    tree = ast.parse(patched_text)
    argtypes = {}
    call_counts: dict[str, list[int]] = {k: [] for k in EXPECTED_ABI}

    class Visitor(ast.NodeVisitor):
        def visit_Assign(self, node):
            if (isinstance(node.targets[0], ast.Attribute)
                    and node.targets[0].attr == "argtypes"):
                base = node.targets[0].value
                if isinstance(base, ast.Attribute) and base.attr in EXPECTED_ABI:
                    val = node.value
                    if isinstance(val, (ast.List, ast.Tuple)):
                        argtypes[base.attr] = len(val.elts)
            self.generic_visit(node)

        def visit_Call(self, node):
            if isinstance(node.func, ast.Attribute) and node.func.attr in EXPECTED_ABI:
                call_counts[node.func.attr].append(len(node.args))
            self.generic_visit(node)

    Visitor().visit(tree)
    for name, expected in EXPECTED_ABI.items():
        check(argtypes.get(name) == expected,
              f"Python argtypes {name}: {argtypes.get(name)} != {expected}")
        calls = call_counts[name]
        check(len(calls) >= 1, f"Python missing call to {name}")
        check(all(n == expected for n in calls),
              f"Python call arg counts {name}: {calls} != {expected}")
    # Ensure the eager init call exists in prepare path and CDLL load is present.
    check("ctypes.CDLL" in patched_text or "_ct.CDLL" in patched_text,
          "patched source missing CDLL load")
    check("_opt_dense_wide_prepare(dev)" in patched_text,
          "patched prepare hook missing init call")


# ---------------------------------------------------------------------------
# Mocked Python dispatch tests
# ---------------------------------------------------------------------------
class FakeWideLib:
    def __init__(self):
        self.calls = []

    def sm80_dense_mxfp8_wide_init(self):
        self.calls.append(("init", ()))
        return 0

    def sm80_dense_mxfp8_wide_gemm(self, *args):
        self.calls.append(("gemm", args))
        return 0

    def sm80_dense_mxfp8_wide_swiglu(self, *args):
        self.calls.append(("swiglu", args))
        return 0

    def sm80_dense_mxfp8_wide_split(self, *args):
        self.calls.append(("split", args))
        return 0


class _FakeStream:
    cuda_stream = 12345


class _FakeCudaDeviceCtx:
    def __init__(self, log, idx):
        self.log = log
        self.idx = idx

    def __enter__(self):
        self.log.append(self.idx)
        return self

    def __exit__(self, *exc):
        return False


def _load_patched_module(patched_text: str, td: str, name: str):
    dispatch = (
        "RANGES = {(5120,1792): [(1,192)], (5120,1152): [(1,192)],"
        " (1280,12288): [(1,192)], (2048,5120): [(1,192)],"
        " (1280,8192): [(1,192)], (576,5120): [(1,192)],"
        " (6144,6400): [(1,192)], (5120,1536): [(1,192)],"
        " (15360,5120): [(1,192)]}\n"
        "SPLITK_TIERS = {}\nSPLITK_WIDE_TIERS = {}\nSCRATCH_FLOATS = 1024\n"
    )
    with open(os.path.join(td, "dispatch_table.py"), "w", encoding="utf-8") as f:
        f.write(dispatch)
    path = os.path.join(td, "dsv41_dense_mxfp8.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(patched_text)
    sys.path.insert(0, td)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(td)


def _make_layer(K: int, N: int, ok: bool = True, bias=None,
                w=None, s=None, gather_output: bool = False):
    import torch
    if w is None:
        w = torch.empty((K // 16, N * 4), dtype=torch.int32)
    if s is None:
        s = torch.empty((K // 32, N), dtype=torch.uint8)
    return types.SimpleNamespace(
        _dense_mxfp8_ok=ok,
        bias=bias,
        gather_output=gather_output,
        input_size_per_partition=K,
        output_size_per_partition=N,
        weight=w,
        weight_scale=s,
    )


def run_mock_dispatch_tests(check, patched_text: str) -> None:
    import torch

    orig_cur_dev = torch.cuda.current_device
    orig_cur_stream = torch.cuda.current_stream
    orig_cuda_device = torch.cuda.device
    orig_env = {
        k: os.environ.get(k)
        for k in (
            "VLLM_OPT_DENSE_WIDE_M192",
            "VLLM_OPT_DENSE_WIDE_FORCE",
            "VLLM_OPT_DENSE_WIDE_LIB",
        )
    }

    with tempfile.TemporaryDirectory(prefix="dw192_mock_") as td:
        mod = _load_patched_module(patched_text, td, "dw192_patched_mock")
        try:
            torch.cuda.current_device = lambda: 0
            torch.cuda.current_stream = lambda *a, **k: _FakeStream()

            def reset_fake():
                fake = FakeWideLib()
                mod._OPT_DENSE_WIDE_LIB = fake
                mod._OPT_DENSE_WIDE_INIT_DEVS = {0}
                return fake

            def set_env(m192=None, force=None, lib=None):
                for k, v in (
                    ("VLLM_OPT_DENSE_WIDE_M192", m192),
                    ("VLLM_OPT_DENSE_WIDE_FORCE", force),
                    ("VLLM_OPT_DENSE_WIDE_LIB", lib),
                ):
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

            # ---- fast-path routing: try_apply (gemm) -------------------------
            set_env(m192="1", force="0")
            fake = reset_fake()
            K, N, M = 5120, 1792, 96
            layer = _make_layer(K, N)
            x = torch.empty((M, K), dtype=torch.bfloat16)
            out = mod.try_apply(x, layer, N, K, None)
            check(fake.calls and fake.calls[-1][0] == "gemm",
                  f"try_apply did not route gemm: {fake.calls}")
            if fake.calls and fake.calls[-1][0] == "gemm":
                args = fake.calls[-1][1]
                check(len(args) == 9, f"gemm call arg count {len(args)}")
                check(args[4:8] == (M, N, K, 2),
                      f"gemm args M,N,K,cfg = {args[4:8]} != {(M, N, K, 2)}")
                check(args[8] == 12345, f"gemm stream {args[8]}")
            check(out is not None and tuple(out.shape) == (M, N)
                  and out.dtype == torch.bfloat16, "gemm output shape/dtype")

            # 3D input reshape
            x3 = torch.empty((3, 32, K), dtype=torch.bfloat16)
            out3 = mod.try_apply(x3, layer, N, K, None)
            check(out3 is not None and tuple(out3.shape) == (3, 32, N),
                  "gemm 3D reshape")

            # ---- fail-closed: env=0 -------------------------------------------
            set_env(m192="0", force="0")
            fake = reset_fake()
            mod.select = lambda *a, **k: None
            out = mod.try_apply(x, layer, N, K, None)
            check(out is None and not fake.calls,
                  f"env=0 must fail closed: out={out} calls={fake.calls}")

            # ---- M<=64 / M>192 ------------------------------------------------
            set_env(m192="1", force="0")
            fake = reset_fake()
            x64 = torch.empty((64, K), dtype=torch.bfloat16)
            check(mod.try_apply(x64, layer, N, K, None) is None and not fake.calls,
                  "M=64 must not route wide")
            x193 = torch.empty((193, K), dtype=torch.bfloat16)
            check(mod.try_apply(x193, layer, N, K, None) is None and not fake.calls,
                  "M=193 must not route wide")
            check(mod._opt_dense_wide_try_gemm(
                x64, layer, K, N, None, 64) is None and not fake.calls,
                "helper M=64 must return None")
            check(mod._opt_dense_wide_try_gemm(
                x193, layer, K, N, None, 193) is None and not fake.calls,
                "helper M=193 must return None")

            # ---- bias != None -------------------------------------------------
            layer_bias = _make_layer(K, N, bias=torch.empty(N, dtype=torch.bfloat16))
            x = torch.empty((M, K), dtype=torch.bfloat16)
            check(mod.try_apply(x, layer_bias, N, K, layer_bias.bias) is None
                  and not fake.calls, "bias != None must fail closed")
            check(mod._opt_dense_wide_try_gemm(
                x, layer_bias, K, N, layer_bias.bias, M) is None and not fake.calls,
                "helper bias != None must fail closed")

            # ---- unaligned activation pointer ---------------------------------
            x_un = torch.empty(M * K + 1, dtype=torch.bfloat16)[1:].view(M, K)
            check(x_un.is_contiguous() and x_un.data_ptr() % 16 != 0,
                  "test setup: unaligned x should be unaligned")
            check(mod.try_apply(x_un, layer, N, K, None) is None and not fake.calls,
                  "unaligned x must fail closed")
            check(mod._opt_dense_wide_try_gemm(
                x_un, layer, K, N, None, M) is None and not fake.calls,
                "helper unaligned x must fail closed")

            # ---- unaligned weight pointer -------------------------------------
            w_un = torch.empty((K // 16) * (N * 4) + 1,
                               dtype=torch.int32)[1:].view(K // 16, N * 4)
            s_ok = torch.empty((K // 32, N), dtype=torch.uint8)
            layer_wun = _make_layer(K, N, w=w_un, s=s_ok)
            check(w_un.data_ptr() % 16 != 0, "test setup: unaligned w")
            check(mod.try_apply(x, layer_wun, N, K, None) is None and not fake.calls,
                  "unaligned weight must fail closed")

            # ---- non-contiguous activation ------------------------------------
            x_nc = torch.empty((M, K * 2), dtype=torch.bfloat16)[:, ::2]
            check(not x_nc.is_contiguous(), "test setup: non-contiguous x")
            check(not mod._opt_dense_wide_preconditions(
                x_nc, layer.weight, s_ok, K, N), "non-contig precondition")

            # ---- wrong Marlin layout shapes -----------------------------------
            layer_wshape1 = _make_layer(
                K, N, w=torch.empty((K // 16 + 1, N * 4), dtype=torch.int32),
                s=s_ok)
            layer_wshape2 = _make_layer(
                K, N, w=torch.empty((K // 16, N * 4 + 4), dtype=torch.int32),
                s=s_ok)
            layer_wdtype = _make_layer(
                K, N, w=torch.empty((K // 16, N * 4), dtype=torch.int16),
                s=s_ok)
            for nm, ly in (
                ("rows", layer_wshape1),
                ("cols", layer_wshape2),
                ("dtype", layer_wdtype),
            ):
                check(mod.try_apply(x, ly, N, K, None) is None and not fake.calls,
                      f"wrong Marlin shape {nm} must fail closed")

            # ---- missing .so --------------------------------------------------
            set_env(m192="1", force="0", lib="/nonexistent/dw192_missing.so")
            mod._OPT_DENSE_WIDE_LIB = None
            mod._OPT_DENSE_WIDE_INIT_DEVS = {0}
            check(mod._opt_dense_wide_get_lib() is False,
                  "missing .so must fail closed")
            check(mod._opt_dense_wide_try_gemm(x, layer, K, N, None, M) is None,
                  "missing .so helper must return None")
            mod._OPT_DENSE_WIDE_LIB = FakeWideLib()
            os.environ.pop("VLLM_OPT_DENSE_WIDE_LIB", None)

            # ---- prepare eager init (mocked, outside capture) -----------------
            prep_fake = FakeWideLib()
            mod._OPT_DENSE_WIDE_LIB = prep_fake
            mod._OPT_DENSE_WIDE_INIT_DEVS = set()
            dev_log = []
            torch.cuda.device = lambda idx: _FakeCudaDeviceCtx(dev_log, idx)
            dev0 = torch.device("cpu")
            # fake cuda device object accepted by _opt_dense_wide_prepare
            class _Dev:
                type = "cuda"
                index = 0
            mod._opt_dense_wide_prepare(_Dev())
            check(dev_log == [0] and prep_fake.calls == [("init", ())],
                  f"prepare init mismatch log={dev_log} calls={prep_fake.calls}")
            mod._opt_dense_wide_prepare(_Dev())
            check(prep_fake.calls == [("init", ())],
                  "prepare init must run once per device")
            torch.cuda.device = orig_cuda_device

            # ---- fast-path routing: try_apply_swiglu --------------------------
            set_env(m192="1", force="0")
            fake = reset_fake()
            K_sw, N_sw, M_sw = 5120, 1152, 96
            layer_sw = _make_layer(K_sw, N_sw)
            x_sw = torch.empty((M_sw, K_sw), dtype=torch.bfloat16)

            def _must_not_called(*a, **k):
                raise AssertionError("stock path called on wide fast path")

            mod._ops = _must_not_called
            mod.scratch = _must_not_called
            out_sw = mod.try_apply_swiglu(x_sw, layer_sw, 7.0)
            check(out_sw is not None and tuple(out_sw.shape) == (M_sw, N_sw // 2),
                  "swiglu output shape")
            check(fake.calls and fake.calls[-1][0] == "swiglu",
                  f"try_apply_swiglu did not route: {fake.calls}")
            if fake.calls and fake.calls[-1][0] == "swiglu":
                args = fake.calls[-1][1]
                check(len(args) == 10, f"swiglu call arg count {len(args)}")
                check(args[4:7] == (M_sw, N_sw, K_sw),
                      f"swiglu M,N,K {args[4:7]}")
                check(args[7] == 7.0 and args[8] == 1,
                      f"swiglu limit/cfg {args[7:9]}")
                check(args[9] == 12345, f"swiglu stream {args[9]}")
            # swiglu fail-closed env=0
            set_env(m192="0", force="0")
            fake = reset_fake()
            mod._ops = lambda: types.SimpleNamespace()
            mod.scratch = lambda dev: (None, None, None)
            mod.select = lambda *a, **k: None
            out_sw0 = mod.try_apply_swiglu(x_sw, layer_sw, 7.0)
            check(out_sw0 is None and not fake.calls,
                  f"swiglu env=0 must fail closed: {out_sw0} {fake.calls}")
            # swiglu bias fail-closed
            set_env(m192="1", force="0")
            fake = reset_fake()
            layer_sw_b = _make_layer(K_sw, N_sw, bias=torch.empty(N_sw, dtype=torch.bfloat16))
            check(mod.try_apply_swiglu(x_sw, layer_sw_b, 0.0) is None
                  and not fake.calls, "swiglu bias must fail closed")

            # ---- fast-path routing: try_apply_split ---------------------------
            set_env(m192="1", force="0")
            fake = reset_fake()
            K_sp, N0, N1, M_sp = 1280, 8192, 4096, 96
            w_sp = torch.empty((K_sp // 16, (N0 + N1) * 4), dtype=torch.int32)
            s_sp = torch.empty((K_sp // 32, N0 + N1), dtype=torch.uint8)
            x_sp = torch.empty((M_sp, K_sp), dtype=torch.bfloat16)
            mod._ops = _must_not_called
            mod.scratch = _must_not_called
            res = mod.try_apply_split(x_sp, w_sp, s_sp, N0, N1, K_sp)
            check(res is not None and len(res) == 2, "split result tuple")
            if res is not None:
                check(tuple(res[0].shape) == (M_sp, N0)
                      and tuple(res[1].shape) == (M_sp, N1),
                      "split output shapes")
            check(fake.calls and fake.calls[-1][0] == "split",
                  f"try_apply_split did not route: {fake.calls}")
            if fake.calls and fake.calls[-1][0] == "split":
                args = fake.calls[-1][1]
                check(len(args) == 11, f"split call arg count {len(args)}")
                check(args[5:10] == (M_sp, N0, N1, K_sp, 3),
                      f"split args M,N0,N1,K,cfg {args[5:10]}")
                check(args[10] == 12345, f"split stream {args[10]}")
            # split 3D
            x_sp3 = torch.empty((3, 32, K_sp), dtype=torch.bfloat16)
            res3 = mod.try_apply_split(x_sp3, w_sp, s_sp, N0, N1, K_sp)
            check(res3 is not None
                  and tuple(res3[0].shape) == (3, 32, N0)
                  and tuple(res3[1].shape) == (3, 32, N1), "split 3D reshape")
            # split fail-closed M=64 / env=0 / wrong layout
            set_env(m192="1", force="0")
            fake = reset_fake()
            x_sp64 = torch.empty((64, K_sp), dtype=torch.bfloat16)
            mod._ops = lambda: types.SimpleNamespace()
            mod.scratch = lambda dev: (None, None, None)
            mod.select = lambda *a, **k: None
            check(mod.try_apply_split(x_sp64, w_sp, s_sp, N0, N1, K_sp) is None
                  and not fake.calls, "split M=64 must fail closed")
            set_env(m192="0", force="0")
            fake = reset_fake()
            check(mod.try_apply_split(x_sp, w_sp, s_sp, N0, N1, K_sp) is None
                  and not fake.calls, "split env=0 must fail closed")
            set_env(m192="1", force="0")
            fake = reset_fake()
            w_bad = torch.empty((K_sp // 16, (N0 + N1) * 4 + 4), dtype=torch.int32)
            check(mod.try_apply_split(x_sp, w_bad, s_sp, N0, N1, K_sp) is None
                  and not fake.calls, "split wrong layout must fail closed")

            # ---- FORCE=1 routes all TP4 shapes with cfg 0 ---------------------
            set_env(m192="0", force="1")
            fake = reset_fake()
            K_f, N_f, M_f = 2048, 5120, 78
            layer_f = _make_layer(K_f, N_f)
            x_f = torch.empty((M_f, K_f), dtype=torch.bfloat16)
            out_f = mod.try_apply(x_f, layer_f, N_f, K_f, None)
            check(out_f is not None and tuple(out_f.shape) == (M_f, N_f),
                  "FORCE=1 TP4 shape must route")
            if fake.calls and fake.calls[-1][0] == "gemm":
                check(fake.calls[-1][1][7] == 0, "FORCE auto cfg must be 0")
            else:
                check(False, f"FORCE=1 no gemm call: {fake.calls}")
            # non-TP4 shape under FORCE=1 must still fail closed
            fake = reset_fake()
            K_n, N_n, M_n = 128, 128, 65
            layer_n = _make_layer(K_n, N_n)
            x_n = torch.empty((M_n, K_n), dtype=torch.bfloat16)
            check(mod.try_apply(x_n, layer_n, N_n, K_n, None) is None
                  and not fake.calls, "FORCE=1 non-TP4 must fail closed")
        finally:
            torch.cuda.current_device = orig_cur_dev
            torch.cuda.current_stream = orig_cur_stream
            torch.cuda.device = orig_cuda_device
            for k, v in orig_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def run_cpu_selftest(src_path: Path) -> None:
    errors: list[str] = []
    count = [0]

    def check(cond, msg):
        count[0] += 1
        if not cond:
            errors.append(str(msg))

    patched_text = run_patcher_tests(check, src_path)
    if patched_text:
        run_abi_selftest(check, patched_text)
        run_mock_dispatch_tests(check, patched_text)
    run_dequant_selftest(check)
    check(not _should_accept_sweep_entry(None, 100.0, 1.03),
          "None baseline must be rejected")
    check(not _should_accept_sweep_entry(98.0, 100.0, 1.03),
          "speedup 0.98 < 1.03 must be rejected")
    check(not _should_accept_sweep_entry(101.0, 100.0, 1.03),
          "speedup 1.01 < 1.03 must be rejected")
    check(_should_accept_sweep_entry(105.0, 100.0, 1.03),
          "speedup 1.05 >= 1.03 must be accepted")
    check(not _should_accept_sweep_entry(100.0, 0.0, 1.03),
          "non-positive best_us must be rejected")

    if errors:
        print("[cpu-selftest] FAIL")
        for e in errors[:50]:
            print("  -", e)
        if len(errors) > 50:
            print(f"  ... {len(errors) - 50} more")
        raise SystemExit(1)
    print(f"[cpu-selftest] PASS ({count[0]} checks)")


# ---------------------------------------------------------------------------
# GPU test: packing, reference, accuracy, CUDA graph, aux_stream, cold-L2 A/B
# ---------------------------------------------------------------------------
def _import_torch():
    import torch
    import torch.nn.functional as F
    return torch, F


def _load_wide_lib(lib_path: str):
    import ctypes as ct
    if not os.path.isfile(lib_path):
        raise SystemExit(f"[FAIL] wide library not found: {lib_path}")
    lib = ct.CDLL(lib_path)
    lib.sm80_dense_mxfp8_wide_init.argtypes = []
    lib.sm80_dense_mxfp8_wide_init.restype = ct.c_int
    lib.sm80_dense_mxfp8_wide_gemm.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
        ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p,
    ]
    lib.sm80_dense_mxfp8_wide_gemm.restype = ct.c_int
    lib.sm80_dense_mxfp8_wide_swiglu.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
        ct.c_int, ct.c_int, ct.c_int, ct.c_float, ct.c_int, ct.c_void_p,
    ]
    lib.sm80_dense_mxfp8_wide_swiglu.restype = ct.c_int
    lib.sm80_dense_mxfp8_wide_split.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
        ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p,
    ]
    lib.sm80_dense_mxfp8_wide_split.restype = ct.c_int
    return lib


def pack_marlin_mxfp8(torch, W_fp8_nk, S_nat_nk32):
    """Self-contained exact Marlin 8-bit repack matching dsv41_dense_mxfp8."""
    device = W_fp8_nk.device
    N, K = W_fp8_nk.shape
    assert N % 64 == 0 and K % 64 == 0
    assert S_nat_nk32.shape == (N, K // 32)
    w_u8 = W_fp8_nk.view(torch.uint8).contiguous()
    cc = torch.arange(64, device=device, dtype=torch.long).view(64, 1, 1)
    ww = torch.arange(4, device=device, dtype=torch.long).view(1, 4, 1)
    bb = torch.arange(4, device=device, dtype=torch.long).view(1, 1, 4)
    n_lo = (cc >> 3) & 7
    k_pair = (cc >> 1) & 3
    n_hi = ((cc & 1) << 2) + ww
    n_sel = (((n_hi << 3) | n_lo) + 0 * bb).reshape(-1)  # [1024]
    k_sub_val = torch.where(
        bb == 0, 2 * k_pair,
        torch.where(
            bb == 2, 2 * k_pair + 1,
            torch.where(bb == 1, 2 * k_pair + 8, 2 * k_pair + 9),
        ),
    )  # [64, 1, 4]
    k_sub = k_sub_val.expand(64, 4, 4).reshape(-1)
    dst_pos = (cc * 16 + ww * 4 + bb).reshape(-1)
    inv = torch.empty(1024, dtype=torch.long, device=device)
    inv[dst_pos] = torch.arange(1024, device=device, dtype=torch.long)
    kt_n = K // 16
    nt_n = N // 64
    k_all = (torch.arange(kt_n, device=device, dtype=torch.long)[None, :] * 16
             + k_sub[:, None])  # [1024, K/16]
    out_tiles = torch.empty((kt_n, nt_n, 1024), dtype=torch.uint8, device=device)
    for nt in range(nt_n):
        rows = w_u8[n_sel + nt * 64, :]  # [1024, K]
        gathered = torch.gather(rows, 1, k_all)  # [1024, K/16]
        tile = gathered.t().contiguous()  # [K/16, 1024]
        out_tiles[:, nt, :] = tile[:, inv]
    w_marlin = out_tiles.reshape(kt_n, N * 16).contiguous().view(torch.int32)
    # scales
    idx = torch.arange(N, device=device, dtype=torch.long)
    nblk = idx // 64
    nloc = idx % 64
    slo = nloc & 7
    shi = nloc >> 3
    swapped = (shi & 4) | ((shi & 1) << 1) | ((shi & 2) >> 1)
    p = nblk * 64 + ((slo << 3) | swapped)
    s_marlin = torch.empty((K // 32, N), dtype=torch.uint8, device=device)
    s_marlin[:, p] = S_nat_nk32.t().contiguous()
    return w_marlin, s_marlin


def dequant_marlin_reference_bf16(torch, W_fp8_nk, S_nat_nk32, limit_hi=False):
    N, K = W_fp8_nk.shape
    wf = W_fp8_nk.view(torch.float8_e4m3fn).to(torch.float32)
    sf = torch.exp2(S_nat_nk32.to(torch.float32) - 127.0)
    sf = sf.repeat_interleave(32, dim=1)
    return (wf * sf).to(torch.bfloat16).contiguous()


def _stream_ptr(stream) -> int:
    return int(stream.cuda_stream) if hasattr(stream, "cuda_stream") else int(stream)


def _launch_gemm(lib, A, w, s, out, cfg, stream):
    M, K = A.shape
    N = out.shape[1]
    rc = lib.sm80_dense_mxfp8_wide_gemm(
        A.data_ptr(), w.data_ptr(), s.data_ptr(), out.data_ptr(),
        int(M), int(N), int(K), int(cfg), _stream_ptr(stream),
    )
    if rc != 0:
        raise RuntimeError(f"wide_gemm rc={rc} M={M} N={N} K={K} cfg={cfg}")


def _launch_swiglu(lib, A, w, s, out, limit, cfg, stream):
    M, K = A.shape
    N_full = out.shape[1] * 2
    rc = lib.sm80_dense_mxfp8_wide_swiglu(
        A.data_ptr(), w.data_ptr(), s.data_ptr(), out.data_ptr(),
        int(M), int(N_full), int(K), float(limit), int(cfg),
        _stream_ptr(stream),
    )
    if rc != 0:
        raise RuntimeError(f"wide_swiglu rc={rc} M={M} N={N_full} K={K} cfg={cfg}")


def _launch_split(lib, A, w, s, out0, out1, cfg, stream):
    M, K = A.shape
    N0 = out0.shape[1]
    N1 = out1.shape[1]
    rc = lib.sm80_dense_mxfp8_wide_split(
        A.data_ptr(), w.data_ptr(), s.data_ptr(),
        out0.data_ptr(), out1.data_ptr(),
        int(M), int(N0), int(N1), int(K), int(cfg), _stream_ptr(stream),
    )
    if rc != 0:
        raise RuntimeError(f"wide_split rc={rc} M={M} N0={N0} N1={N1} K={K} cfg={cfg}")


def _metrics(torch, F, out, ref):
    o = out.to(torch.float32)
    r = ref.to(torch.float32)
    diff = (o - r).abs()
    max_abs = diff.max().item() if diff.numel() else 0.0
    rel = (diff.norm() / r.norm().clamp_min(1e-12)).item() if r.numel() else 0.0
    cos = F.cosine_similarity(o.flatten(), r.flatten(), dim=0).item() if r.numel() else 1.0
    return float(cos), float(rel), float(max_abs)


def _swiglu_ref(F, g, u, limit):
    if limit > 0.0:
        g = g.clamp(max=limit)
        u = u.clamp(min=-limit, max=limit)
    return F.silu(g) * u


def _make_shape_state(torch, op, K, N, device, seed, scale_hi=False):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    N_full = N
    W = (torch.randn((N_full, K), device=device, generator=gen, dtype=torch.float32) * 1.5).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    smax = 150 if scale_hi else 134
    S = torch.randint(120, smax + 1, (N_full, K // 32), device=device,
                      dtype=torch.int32, generator=gen).to(torch.uint8)
    w_m, s_m = pack_marlin_mxfp8(torch, W, S)
    W_ref = dequant_marlin_reference_bf16(torch, W, S)
    st = {
        "op": op, "K": K, "N": N, "w_m": w_m, "s_m": s_m, "W_ref": W_ref,
    }
    if op == "split":
        st["N0"] = 8192 if N == 12288 else N // 2
    return st


def _reference_for(torch, F, st, A, limit=0.0, w_f32=None):
    N, op = st["N"], st["op"]
    w = w_f32 if w_f32 is not None else st["W_ref"].to(torch.float32)
    if op == "gemm":
        return torch.matmul(A.to(torch.float32), w.t())
    if op == "split":
        N0 = st.get("N0", 8192 if N == 12288 else N // 2)
        ref_full = torch.matmul(A.to(torch.float32), w.t())
        return ref_full[:, :N0], ref_full[:, N0:]
    if op == "swiglu":
        half = N // 2
        g = torch.matmul(A.to(torch.float32), w[:half].t())
        u = torch.matmul(A.to(torch.float32), w[half:].t())
        return _swiglu_ref(F, g, u, limit)


def _run_accuracy_gpu(torch, F, lib, states, ms, args, device):
    ok = True
    rows = []
    for st in states:
        K, N, op = st["K"], st["N"], st["op"]
        w_f32 = st["W_ref"].to(torch.float32)
        for M in ms:
            gen = torch.Generator(device=device)
            gen.manual_seed(1000 + M + K + N)
            A = (torch.randn((M, K), device=device, generator=gen,
                             dtype=torch.float32) * 1.0).to(torch.bfloat16)
            if op == "gemm":
                out = torch.empty((M, N), dtype=torch.bfloat16, device=device)
                _launch_gemm(lib, A, st["w_m"], st["s_m"], out, 0,
                             torch.cuda.current_stream(device))
                ref = _reference_for(torch, F, st, A, 0.0, w_f32)
                cos, rel, max_abs = _metrics(torch, F, out, ref)
            elif op == "swiglu":
                limit = 7.0
                out = torch.empty((M, N // 2), dtype=torch.bfloat16, device=device)
                _launch_swiglu(lib, A, st["w_m"], st["s_m"], out, limit, 0,
                               torch.cuda.current_stream(device))
                ref = _reference_for(torch, F, st, A, limit, w_f32)
                cos, rel, max_abs = _metrics(torch, F, out, ref)
            else:
                N0 = st.get("N0", 8192 if N == 12288 else N // 2)
                N1 = N - N0
                o0 = torch.empty((M, N0), dtype=torch.bfloat16, device=device)
                o1 = torch.empty((M, N1), dtype=torch.bfloat16, device=device)
                _launch_split(lib, A, st["w_m"], st["s_m"], o0, o1, 0,
                              torch.cuda.current_stream(device))
                r0, r1 = _reference_for(torch, F, st, A, 0.0, w_f32)
                c0, rel0, m0 = _metrics(torch, F, o0, r0)
                c1, rel1, m1 = _metrics(torch, F, o1, r1)
                cos = min(c0, c1)
                rel = max(rel0, rel1)
                max_abs = max(m0, m1)
            good = cos >= args.min_cos and rel <= args.max_rel
            ok = ok and good
            rows.append((op, K, N, M, cos, rel, max_abs, good))
            if not good:
                print(f"  [ACC FAIL] op={op} K={K} N={N} M={M} "
                      f"cos={cos:.6f} rel={rel:.5f} max={max_abs:.4f}")
        del w_f32
        torch.cuda.empty_cache()
    worst = min((r[4] for r in rows), default=1.0)
    maxrel = max((r[5] for r in rows), default=0.0)
    print(f"[accuracy] {len(rows)} cases checked, worst cos={worst:.6f}, "
          f"max rel={maxrel:.5f}, pass={ok}")
    return ok


def _run_cuda_graph_gpu(torch, F, lib, states, args, device):
    ok = True
    for st in states:
        K, N, op = st["K"], st["N"], st["op"]
        M = 96 if op != "swiglu" else 96
        gen = torch.Generator(device=device)
        gen.manual_seed(7000 + K + N)
        A = torch.randn((M, K), device=device, generator=gen,
                        dtype=torch.float32).to(torch.bfloat16)
        limit = 7.0 if op == "swiglu" else 0.0
        if op == "gemm":
            out = torch.empty((M, N), dtype=torch.bfloat16, device=device)
            launch = lambda: _launch_gemm(
                lib, A, st["w_m"], st["s_m"], out, 0,
                torch.cuda.current_stream(device))
        elif op == "swiglu":
            out = torch.empty((M, N // 2), dtype=torch.bfloat16, device=device)
            launch = lambda: _launch_swiglu(
                lib, A, st["w_m"], st["s_m"], out, limit, 0,
                torch.cuda.current_stream(device))
        else:
            N0 = st.get("N0", 8192 if N == 12288 else N // 2)
            out0 = torch.empty((M, N0), dtype=torch.bfloat16, device=device)
            out1 = torch.empty((M, N - N0), dtype=torch.bfloat16, device=device)
            launch = lambda: _launch_split(
                lib, A, st["w_m"], st["s_m"], out0, out1, 0,
                torch.cuda.current_stream(device))
        # warmup on side stream before capture
        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s):
            for _ in range(3):
                launch()
        torch.cuda.current_stream(device).wait_stream(s)
        torch.cuda.synchronize(device)
        eager = out.clone() if op != "split" else (out0.clone(), out1.clone())
        g = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g):
                launch()
        except Exception as exc:
            print(f"  [GRAPH FAIL] capture op={op} K={K} N={N}: {exc}")
            ok = False
            continue
        g.replay()
        torch.cuda.synchronize(device)
        if op == "split":
            r0, r1 = _reference_for(torch, F, st, A)
            c0, rel0, _ = _metrics(torch, F, out0, r0)
            c1, rel1, _ = _metrics(torch, F, out1, r1)
            cos, rel = min(c0, c1), max(rel0, rel1)
            same = torch.equal(out0, eager[0]) and torch.equal(out1, eager[1])
        else:
            ref = _reference_for(torch, F, st, A, limit)
            cos, rel, _ = _metrics(torch, F, out, ref)
            same = torch.equal(out, eager)
        good = cos >= args.min_cos and rel <= args.max_rel
        ok = ok and good
        print(f"[cuda-graph] op={op} K={K} N={N} M={M} cos={cos:.6f} "
              f"rel={rel:.5f} replay_eq_eager={same} pass={good}")
    return ok


def _run_aux_stream_gpu(torch, F, lib, states, args, device):
    by_op = {st["op"]: st for st in states}
    st_g = by_op["gemm"]
    st_s = by_op["swiglu"]
    M = 96
    gen = torch.Generator(device=device)
    gen.manual_seed(9100)
    Ag = torch.randn((M, st_g["K"]), device=device, generator=gen,
                     dtype=torch.float32).to(torch.bfloat16)
    As = torch.randn((M, st_s["K"]), device=device, generator=gen,
                     dtype=torch.float32).to(torch.bfloat16)
    limit = 7.0
    og = torch.empty((M, st_g["N"]), dtype=torch.bfloat16, device=device)
    os_ = torch.empty((M, st_s["N"] // 2), dtype=torch.bfloat16, device=device)
    aux = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    for _ in range(8):
        with torch.cuda.stream(aux):
            _launch_swiglu(lib, As, st_s["w_m"], st_s["s_m"], os_, limit, 0, aux)
        _launch_gemm(lib, Ag, st_g["w_m"], st_g["s_m"], og, 0,
                     torch.cuda.current_stream(device))
    torch.cuda.synchronize(device)
    refg = _reference_for(torch, F, st_g, Ag)
    refs = _reference_for(torch, F, st_s, As, limit)
    cg, rg, _ = _metrics(torch, F, og, refg)
    cs, rs, _ = _metrics(torch, F, os_, refs)
    ok = (cg >= args.min_cos and rg <= args.max_rel
          and cs >= args.min_cos and rs <= args.max_rel)
    print(f"[aux_stream] concurrent gemm cos={cg:.6f} rel={rg:.5f}, "
          f"swiglu cos={cs:.6f} rel={rs:.5f}, pass={ok}")
    return ok


def _load_stock_dense(overlays_dir: str):
    path = os.path.join(overlays_dir, "dsv41_dense_mxfp8.py")
    if not os.path.isfile(path):
        return None
    sys.path.insert(0, overlays_dir)
    try:
        spec = importlib.util.spec_from_file_location("stock_dsv41_dense_mxfp8", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception as exc:
        print(f"[sweep] warn: cannot import stock overlay: {exc}")
        return None
    finally:
        sys.path.remove(overlays_dir)


def _should_accept_sweep_entry(base_us, best_us, min_speedup):
    """Return True iff a sweep winner beats baseline by >= min_speedup."""
    if base_us is None or best_us is None:
        return False
    if base_us <= 0.0 or best_us <= 0.0:
        return False
    return (base_us / best_us) >= min_speedup


def _time_cold_l2(mk_launch, flush, warmup, repeats):
    import torch
    stream = torch.cuda.current_stream(flush.device)
    for _ in range(warmup):
        mk_launch()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        flush.zero_()
        st = torch.cuda.Event(enable_timing=True)
        en = torch.cuda.Event(enable_timing=True)
        st.record(stream)
        mk_launch()
        en.record(stream)
        en.synchronize()
        times.append(st.elapsed_time(en) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def _run_sweep_gpu(torch, F, lib, args, device):
    stock = _load_stock_dense(args.overlays_dir)
    ops = None
    part4 = None
    if stock is not None:
        try:
            ops = stock._ops()
        except Exception as exc:
            print(f"[sweep] warn: stock _ops unavailable: {exc}")
    flush_bytes = int(args.flush_mb) * 1024 * 1024
    flush = torch.empty((flush_bytes,), dtype=torch.uint8, device=device)
    stream = torch.cuda.current_stream(device)
    stream_ptr = int(stream.cuda_stream)
    sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
    entries = []
    table = {}
    all_ok = True

    for op_name, K, N in TP4_SHAPES:
        st = _make_shape_state(torch, op_name, K, N, device, seed=11 + K + N)
        w_f32 = st["W_ref"].to(torch.float32)
        edge = {"swiglu": 7.0 if op_name == "swiglu" else 0.0}
        if op_name == "split":
            N0 = st.get("N0", 8192 if N == 12288 else N // 2)
            N1 = N - N0
        for bucket in args.sweep_buckets:
            M = bucket
            gen = torch.Generator(device=device)
            gen.manual_seed(3000 + bucket + K + N)
            A = torch.randn((M, K), device=device, generator=gen,
                            dtype=torch.float32).to(torch.bfloat16)
            ref = _reference_for(torch, F, st, A, edge["swiglu"], w_f32)
            # candidate configs
            if op_name == "swiglu":
                cfgs = [1, 2]
            else:
                cfgs = [1, 2] + ([3] if N % 128 == 0 else [])
            wide_results = []
            for cfg in cfgs:
                if op_name == "gemm":
                    out = torch.empty((M, N), dtype=torch.bfloat16, device=device)
                    launch = lambda o=out, c=cfg, sp=stream_ptr: _launch_gemm(
                        lib, A, st["w_m"], st["s_m"], o, c, sp)
                elif op_name == "swiglu":
                    out = torch.empty((M, N // 2), dtype=torch.bfloat16, device=device)
                    launch = lambda o=out, c=cfg, sp=stream_ptr: _launch_swiglu(
                        lib, A, st["w_m"], st["s_m"], o, edge["swiglu"], c, sp)
                else:
                    o0 = torch.empty((M, N0), dtype=torch.bfloat16, device=device)
                    o1 = torch.empty((M, N1), dtype=torch.bfloat16, device=device)
                    launch = lambda a0=o0, a1=o1, c=cfg, sp=stream_ptr: _launch_split(
                        lib, A, st["w_m"], st["s_m"], a0, a1, c, sp)
                launch()
                torch.cuda.synchronize(device)
                if op_name == "split":
                    r0, r1 = ref
                    c0, rel0, _ = _metrics(torch, F, o0, r0)
                    c1, rel1, _ = _metrics(torch, F, o1, r1)
                    cos, rel = min(c0, c1), max(rel0, rel1)
                else:
                    cos, rel, _ = _metrics(torch, F, out, ref)
                good = cos >= args.min_cos and rel <= args.max_rel
                all_ok = all_ok and good
                us = _time_cold_l2(launch, flush, args.warmup, args.repeats)
                wide_results.append((cfg, us, cos, rel, good))
                print(f"  wide op={op_name} M={M} bucket={bucket} K={K} N={N} "
                      f"cfg={cfg} us={us:.2f} cos={cos:.6f} rel={rel:.5f} ok={good}")
            # baseline stock splitk_wide
            base_us = None
            base = None
            if stock is not None and ops is not None:
                try:
                    sel = stock.select(M, K, N, sm_count)
                    if sel is not None and sel[0] == "splitk_wide":
                        _, bcfg, barg = sel
                        if part4 is None:
                            part4 = torch.empty(
                                max(int(stock._T.SCRATCH_FLOATS), 1),
                                dtype=torch.float32, device=device)
                        if op_name == "gemm" and hasattr(ops, "splitk_wide"):
                            out_b = torch.empty((M, N), dtype=torch.bfloat16, device=device)
                            launch_b = lambda: ops.splitk_wide(
                                A, st["w_m"], st["s_m"], out_b, part4, bcfg, barg)
                            base = ("splitk_wide", bcfg, barg)
                        elif op_name == "swiglu" and hasattr(ops, "splitk_wide_swiglu"):
                            out_b = torch.empty((M, N // 2), dtype=torch.bfloat16, device=device)
                            launch_b = lambda: ops.splitk_wide_swiglu(
                                A, st["w_m"], st["s_m"], out_b, part4, bcfg, barg,
                                edge["swiglu"])
                            base = ("splitk_wide_swiglu", bcfg, barg)
                        elif op_name == "split" and hasattr(ops, "splitk_wide_split"):
                            ob0 = torch.empty((M, N0), dtype=torch.bfloat16, device=device)
                            ob1 = torch.empty((M, N1), dtype=torch.bfloat16, device=device)
                            launch_b = lambda: ops.splitk_wide_split(
                                A, st["w_m"], st["s_m"], ob0, ob1, part4, bcfg, barg)
                            base = ("splitk_wide_split", bcfg, barg)
                        else:
                            launch_b = None
                        if launch_b is not None:
                            base_us = _time_cold_l2(
                                launch_b, flush, args.warmup, args.repeats)
                            print(f"  base op={op_name} M={M} bucket={bucket} "
                                  f"K={K} N={N} {base} us={base_us:.2f}")
                except Exception as exc:
                    print(f"  [sweep] warn baseline failed op={op_name} M={M} "
                          f"K={K} N={N}: {exc}")
            valid = [r for r in wide_results if r[4]]
            if valid:
                winner = min(valid, key=lambda r: r[1])
                cfg_w, us_w, cos_w, rel_w, _ = winner
                speedup = (base_us / us_w) if (base_us and us_w > 0) else None
                accepted = _should_accept_sweep_entry(
                    base_us, us_w, args.min_speedup
                )
                if accepted:
                    table[f"{bucket},{K},{N}"] = int(cfg_w)
                entries.append({
                    "op": op_name, "bucket": int(bucket), "M": int(M),
                    "K": int(K), "N": int(N), "cfg": int(cfg_w),
                    "us": float(us_w), "baseline_us": base_us,
                    "speedup": speedup, "cos": float(cos_w),
                    "rel": float(rel_w), "baseline": base,
                    "candidates": [
                        {"cfg": int(c), "us": float(u), "cos": float(co),
                         "rel": float(rl), "ok": bool(g)}
                        for (c, u, co, rl, g) in wide_results
                    ],
                })
                print(f"  WINNER op={op_name} bucket={bucket} K={K} N={N} "
                      f"cfg={cfg_w} us={us_w:.2f} base_us={base_us if base_us is None else round(base_us,2)} "
                      f"speedup={speedup if speedup is None else round(speedup,3)} "
                      f"accepted={accepted}")
            else:
                print(f"  [sweep] no valid candidate op={op_name} bucket={bucket} K={K} N={N}")
        del st, w_f32
        torch.cuda.empty_cache()

    blob = {
        "version": 1,
        "device": {
            "name": torch.cuda.get_device_name(device),
            "sm_count": sm_count,
        },
        "entries": entries,
        "table": table,
    }
    if args.table_json_out:
        outp = os.path.abspath(args.table_json_out)
        parent = os.path.dirname(outp)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(outp, "w", encoding="utf-8") as f:
            json.dump(blob, f, indent=2, sort_keys=True)
        print(f"[sweep] wrote {outp} ({len(table)} table entries)")
    print("[sweep] TABLE=" + json.dumps(table, sort_keys=True))
    return all_ok


def run_gpu_test(args) -> None:
    torch, F = _import_torch()
    if not torch.cuda.is_available():
        raise SystemExit("[FAIL] CUDA not available for --gpu-test")
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
    except Exception:
        pass
    lib = _load_wide_lib(args.lib)
    with torch.cuda.device(device):
        rc = int(lib.sm80_dense_mxfp8_wide_init())
    if rc != 0:
        raise SystemExit(f"[FAIL] sm80_dense_mxfp8_wide_init rc={rc}")
    print(f"[init] library={args.lib} device={torch.cuda.get_device_name(device)}")

    states = [
        _make_shape_state(torch, op, K, N, device, seed=17 + K + N)
        for (op, K, N) in TP4_SHAPES
    ]
    # Scale>134 slow path accuracy (safe fallback) on a representative shape.
    hi_state = _make_shape_state(torch, "gemm", 2048, 5120, device,
                                 seed=999, scale_hi=True)

    if args.ms:
        ms = [int(x) for x in args.ms.split(",") if x.strip()]
    else:
        ms = list(range(65, 193))
    ok = True
    if not args.no_accuracy:
        ok = _run_accuracy_gpu(torch, F, lib, states, ms, args, device) and ok
        # high-scale e8m0>134 path check at a few M values
        hi_wf32 = hi_state["W_ref"].to(torch.float32)
        for M_hi in (65, 96, 192):
            gen = torch.Generator(device=device)
            gen.manual_seed(4242 + M_hi)
            A_hi = torch.randn((M_hi, 2048), device=device, generator=gen,
                               dtype=torch.float32).to(torch.bfloat16)
            out_hi = torch.empty((M_hi, 5120), dtype=torch.bfloat16, device=device)
            _launch_gemm(lib, A_hi, hi_state["w_m"], hi_state["s_m"], out_hi, 0,
                         torch.cuda.current_stream(device))
            ref_hi = _reference_for(torch, F, hi_state, A_hi, 0.0, hi_wf32)
            c_hi, r_hi, _ = _metrics(torch, F, out_hi, ref_hi)
            good_hi = c_hi >= args.min_cos and r_hi <= args.max_rel
            ok = ok and good_hi
            print(f"[accuracy] e8m0>134 slow path M={M_hi} 2048x5120 "
                  f"cos={c_hi:.6f} rel={r_hi:.5f} pass={good_hi}")
        del hi_wf32
    if not args.no_graph:
        graph_states = [st for st in states if st["op"] in ("gemm", "swiglu", "split")]
        ok = _run_cuda_graph_gpu(torch, F, lib, graph_states, args, device) and ok
    if not args.no_aux:
        ok = _run_aux_stream_gpu(torch, F, lib, states, args, device) and ok
    if not args.no_sweep:
        ok = _run_sweep_gpu(torch, F, lib, args, device) and ok
    print(f"[gpu-test] {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--cpu-selftest", action="store_true")
    mode.add_argument("--gpu-test", action="store_true")
    ap.add_argument("--overlays-dir", default=str(DEFAULT_OVERLAYS))
    ap.add_argument("--lib", default=os.environ.get(
        "VLLM_OPT_DENSE_WIDE_LIB", "/opt/opt20pct/libdense_mxfp8_wide.so"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--ms", default="",
                    help="comma-separated M values for accuracy (default 65..192)")
    ap.add_argument("--sweep-buckets", default=",".join(str(x) for x in BUCKETS))
    ap.add_argument("--table-json-out", "--out-json", "--table-json",
                    dest="table_json_out", default=None)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--flush-mb", type=int, default=128)
    ap.add_argument("--min-cos", type=float, default=0.9995)
    ap.add_argument("--max-rel", type=float, default=0.03)
    ap.add_argument("--min-speedup", type=float, default=1.03)
    ap.add_argument("--no-accuracy", action="store_true")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--no-aux", action="store_true")
    ap.add_argument("--no-sweep", action="store_true")
    args = ap.parse_args()

    if args.cpu_selftest:
        src = Path(args.overlays_dir) / "dsv41_dense_mxfp8.py"
        if not src.is_file():
            raise SystemExit(f"[FAIL] overlay source not found: {src}")
        run_cpu_selftest(src)
        return 0
    if args.gpu_test:
        args.sweep_buckets = [int(x) for x in str(args.sweep_buckets).split(",") if x.strip()]
        run_gpu_test(args)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
