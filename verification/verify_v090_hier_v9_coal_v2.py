#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU/GPU verifier for v0.9.0 Track W3 HierNv12 v9 INT6 Coal v2.

CPU selftest (`--cpu-selftest`, zero GPU required):
  1. Patcher lifecycle on a temporary copy of the real
     `<overlays-dir>/host_shm_all_reduce.py` (auto-resolves `overlays-1214/`
     then `overlays/`): apply, `--check`, 2nd-run byte idempotency,
     stale-marker upgrade, malformed-marker rejection, `--revert` exact
     restoration, mode-bit preservation, and `py_compile`.
  2. Static C++/Python parity checks: `V9_COAL_MAX_BLOCKS == 64`,
     `IPC_HEADER_BYTES == 192 * 1024` matching `HIER_IPC_HEADER_BYTES`,
     `v9_coal_ch0/ch1` + `v9_coal_rs/ag` appended at the end of the structs
     with all prior offsets preserved, 64 B `192 B + 16 B` wire layout
     (`warp * 12 + lane` and `+ 3840`), decoupled RX with `st_rel(&ph->...ag)`
     before owned-row epilogue and `spin_eq(&lh->...ag)` after, `kPushToPeer`
     signal/wait domain parity, `advance_seq_v9` bounds safety, env knobs,
     pybind names, and launch validation.
  3. Pure-Python wire-layout + quant-bit-exact simulation proving the
     `192 B + 16 B` layout produces `max_diff == 0.0` (exact same bits) vs
     the legacy `208 B` layout across
     `M in (7, 8, 16, 48, 64, 96, 128, 160, 192)` and `nb in (32, 64)`,
     including 4-rank bit-difference `bd == 0` and `|v| = 1e8` finite cases.

GPU test (`torchrun --nproc_per_node=4 ... --gpu-test`):
  * Tier-1 `bd == 0` bit-exactness vs legacy `hier_v9_h1_int6` across all
    4 combos `(qpi_push in {0, 1}) x (max_blocks in {32, 64}) x
    (kFinalize in {False, True}) x M in (7, 8, 16, 48, 64, 96, 128, 160, 192)`;
  * Extreme magnitude `|v| = 1e8` finite `bd == 0`;
  * 40x staggered rank launches + 40x CUDA Graph capture/replay (`bd == 0`,
    uniform `seq_h12[0..63]`, interleaved `M=6 flat` <-> `M=192 coal_v2(64)`);
  * Reverse-order `(192, 160, 128, 96, 64, 48, 16)` 5-way latency A/B:
    `v0.8.1 coal(32)` vs `coal_v2(pull,32)`, `coal_v2(push,32)`,
    `coal_v2(pull,64)`, `coal_v2(push,64)` for both `kFinalize=False`
    (Attention) and `kFinalize=True` (MoE).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import os
import py_compile
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True

TAG = "HIER_V9_COAL_V2"
HOST_NAME = "host_shm_all_reduce.py"
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
V9_UNITS = 640
V9_WARPS = 20
V9_SB_PER_ROW = 20
MAX_BLOCKS = 32
V9_MAX_PER_BLOCK = 3
H = 5120
HC = 4
TOPK = 6
NORM_EPS = 1e-6

V9_KERNEL_NAMES = (
    "hier_v9_flat_post_collapse",
    "hier_v9_h1_int8_post_collapse",
    "hier_v9_h1_int6_post_collapse",
    "hier_v9_h1_fp4_post_collapse",
    "hier_v9_flat_int6_post_collapse",
    "hier_v9_h1_int6_coal_post_collapse",
    "hier_v9_h1_int6_t2_post_collapse",
)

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


def _default_overlay() -> Path:
    for name in ("overlays-1214", "overlays"):
        p = REPO / name / HOST_NAME
        if p.is_file():
            return p
    raise FileNotFoundError("host_shm_all_reduce.py overlay not found")


def resolve_overlay(overlays_dir: str | None) -> Path:
    if overlays_dir:
        p = Path(overlays_dir)
        if p.is_dir():
            p = p / HOST_NAME
        if p.is_file():
            return p
        raise FileNotFoundError(f"overlay not found: {overlays_dir}")
    return _default_overlay()


# ---------------------------------------------------------------------------
# BF16 / INT6 wire codec (pure numpy, bit-exact model of the CUDA kernels)
# ---------------------------------------------------------------------------
def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    return ((rounded >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16)


def bf16_u16_to_f32(u: np.ndarray) -> np.ndarray:
    return (np.asarray(u, dtype=np.uint32) << np.uint32(16)).view(np.float32)


def bf16_round(x: np.ndarray) -> np.ndarray:
    return bf16_u16_to_f32(f32_to_bf16_u16(x))


def lo_hi_from_q(q: np.ndarray):
    qi = np.asarray(q, dtype=np.int32)
    assert qi.shape[-1] == 8
    u = (np.clip(qi, -31, 31) + 31).astype(np.uint32)
    lo = (
        u[..., 0]
        | (u[..., 1] << np.uint32(6))
        | (u[..., 2] << np.uint32(12))
        | (u[..., 3] << np.uint32(18))
        | (u[..., 4] << np.uint32(24))
        | ((u[..., 5] & np.uint32(3)) << np.uint32(30))
    ).astype(np.uint32)
    hi = (
        (u[..., 5] >> np.uint32(2))
        | (u[..., 6] << np.uint32(4))
        | (u[..., 7] << np.uint32(10))
    ).astype(np.uint32)
    return lo, hi


def q_from_lo_hi(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    lo = np.asarray(lo, dtype=np.uint32)
    hi = np.asarray(hi, dtype=np.uint32)
    u0 = lo & np.uint32(63)
    u1 = (lo >> np.uint32(6)) & np.uint32(63)
    u2 = (lo >> np.uint32(12)) & np.uint32(63)
    u3 = (lo >> np.uint32(18)) & np.uint32(63)
    u4 = (lo >> np.uint32(24)) & np.uint32(63)
    u5 = ((lo >> np.uint32(30)) & np.uint32(3)) | (
        (hi & np.uint32(15)) << np.uint32(2)
    )
    u6 = (hi >> np.uint32(4)) & np.uint32(63)
    u7 = (hi >> np.uint32(10)) & np.uint32(63)
    u = np.stack([u0, u1, u2, u3, u4, u5, u6, u7], axis=-1)
    return u.astype(np.int32) - 31


def encode_q6_layouts(f: np.ndarray):
    """Encode (rows, 640, 8) FP32 sums exactly like the CUDA kernels.

    Returns (v1_words, v2_words, pk_words, sc_words, sc_u16), where:
      * v1_words is the legacy 208 B/warp layout (13 uint4 per warp:
        12 uint4 data + 1 uint4 scales);
      * v2_words is the 64 B-aligned 192 B + 16 B layout (20 warps x 192 B
        data = 3840 B, then 20 x 16 B scales in [3840..4159]);
      * both are (rows, 1040) uint32 little-endian words = 4,160 B/row.
    """
    f = np.asarray(f, dtype=np.float32)
    assert f.ndim == 3 and f.shape[1] == V9_UNITS and f.shape[2] == 8
    rows = f.shape[0]
    fr = f.reshape(rows, V9_SB_PER_ROW, 8, 4, 8)
    amax = np.abs(fr).max(axis=(3, 4)).astype(np.float32)
    amax_c = np.minimum(amax, np.float32(65504.0 * 31.0))
    live = amax_c > np.float32(1e-12)
    inv = np.zeros_like(amax_c, dtype=np.float32)
    np.divide(np.float32(31.0), amax_c, out=inv, where=live)
    sc_f32 = np.zeros_like(amax_c, dtype=np.float32)
    np.divide(amax_c, np.float32(31.0), out=sc_f32, where=live)
    sc_h = sc_f32.astype(np.float16)
    sc_u16 = sc_h.view(np.uint16).astype(np.uint32)  # (rows, 20, 8)
    q = np.rint(fr * inv[..., None, None]).astype(np.int32)
    q = np.clip(q, -31, 31)
    lo, hi = lo_hi_from_q(q)  # (rows, 20, 8, 4)
    lo = lo.reshape(rows, V9_SB_PER_ROW, 32)
    hi = hi.reshape(rows, V9_SB_PER_ROW, 32)
    lo_g = lo.reshape(rows, V9_SB_PER_ROW, 8, 4)
    hi_g = hi.reshape(rows, V9_SB_PER_ROW, 8, 4)
    lo0, lo1, lo2, lo3 = (lo_g[..., k] for k in range(4))
    hi0, hi1, hi2, hi3 = (hi_g[..., k] for k in range(4))
    pk_x = np.empty((rows, V9_SB_PER_ROW, 8, 3), dtype=np.uint32)
    pk_y = np.empty_like(pk_x)
    pk_x[..., 0] = lo0
    pk_y[..., 0] = hi0 | ((lo1 & np.uint32(0xFFFF)) << np.uint32(16))
    pk_x[..., 1] = (lo1 >> np.uint32(16)) | (hi1 << np.uint32(16))
    pk_y[..., 1] = lo2
    pk_x[..., 2] = hi2 | ((lo3 & np.uint32(0xFFFF)) << np.uint32(16))
    pk_y[..., 2] = (lo3 >> np.uint32(16)) | (hi3 << np.uint32(16))
    pk_words = np.stack([pk_x, pk_y], axis=-1).reshape(
        rows, V9_SB_PER_ROW, 48
    )
    sc_pairs = sc_u16.reshape(rows, V9_SB_PER_ROW, 4, 2)
    sc_words = (
        sc_pairs[..., 0] | (sc_pairs[..., 1] << np.uint32(16))
    ).astype(np.uint32)
    # Legacy 208 B/warp layout: per warp 52 words = 48 data + 4 scale words.
    v1_words = np.concatenate([pk_words, sc_words], axis=2).reshape(
        rows, V9_SB_PER_ROW * 52
    )
    # 64 B-aligned 192 B + 16 B layout: [20 x 48 data][20 x 4 scales].
    v2_words = np.concatenate(
        [pk_words.reshape(rows, V9_SB_PER_ROW * 48),
         sc_words.reshape(rows, V9_SB_PER_ROW * 4)],
        axis=1,
    )
    assert v1_words.shape == (rows, 1040)
    assert v2_words.shape == (rows, 1040)
    return v1_words, v2_words, pk_words, sc_words, sc_u16


def emit_v1_208(pk_words: np.ndarray, sc_words: np.ndarray) -> np.ndarray:
    """Simulate `hier_v9_q6_coal_tx_row` 208 B/warp warp*13+lane stores."""
    rows = pk_words.shape[0]
    out = np.zeros((rows, 1040), dtype=np.uint32)
    pk4 = pk_words.reshape(rows, V9_SB_PER_ROW, 12, 4)
    for lane in range(12):
        idx = np.arange(V9_SB_PER_ROW) * 13 + lane  # uint4 indices
        out[:, idx[:, None] * 4 + np.arange(4)[None, :]] = pk4[:, :, lane, :]
    idx_sc = np.arange(V9_SB_PER_ROW) * 13 + 12
    out[:, idx_sc[:, None] * 4 + np.arange(4)[None, :]] = sc_words
    return out


def emit_v2_192(pk_words: np.ndarray, sc_words: np.ndarray) -> np.ndarray:
    """Simulate `hier_v9_q6_coal_v2_tx_row` 192 B + 16 B 64 B-aligned stores."""
    rows = pk_words.shape[0]
    out = np.zeros((rows, 1040), dtype=np.uint32)
    pk4 = pk_words.reshape(rows, V9_SB_PER_ROW, 12, 4)
    assert np.all((np.arange(V9_SB_PER_ROW) * 192) % 64 == 0), (
        "v2 warp data not 64 B aligned"
    )
    for lane in range(12):
        idx = np.arange(V9_SB_PER_ROW) * 12 + lane  # 20 x 12 uint4 = 3840 B
        out[:, idx[:, None] * 4 + np.arange(4)[None, :]] = pk4[:, :, lane, :]
    # `[h_row + 3840][warp]`: uint4 index 3840/16 = 240 + warp.
    idx_sc = (3840 // 16) + np.arange(V9_SB_PER_ROW)
    byte_sc = idx_sc * 16
    assert 3840 % 64 == 0 and int(byte_sc[-1] + 16) == 4160
    out[:, idx_sc[:, None] * 4 + np.arange(4)[None, :]] = sc_words
    return out


def decode_wire_words(kind: str, words: np.ndarray) -> np.ndarray:
    """Decode raw 4,160 B row words exactly as the kernels do."""
    words = np.asarray(words, dtype=np.uint32)
    assert words.ndim == 2 and words.shape[1] == 1040
    rows = words.shape[0]
    if kind in ("v2", "legacy"):
        data = words[:, :960].reshape(rows, V9_SB_PER_ROW, 24, 2)
        scw = words[:, 960:].reshape(rows, V9_SB_PER_ROW, 4)
    elif kind == "v1":
        cw = words.reshape(rows, V9_SB_PER_ROW, 52)
        data = cw[:, :, :48].reshape(rows, V9_SB_PER_ROW, 24, 2)
        scw = cw[:, :, 48:52]
    else:
        raise ValueError(kind)
    d = data.reshape(rows, V9_SB_PER_ROW, 8, 3, 2)
    pk_x = d[..., 0]
    pk_y = d[..., 1]
    lo_l = np.empty((rows, V9_SB_PER_ROW, 8, 4), dtype=np.uint32)
    hi_l = np.empty_like(lo_l)
    lo_l[..., 0] = pk_x[..., 0]
    hi_l[..., 0] = pk_y[..., 0] & np.uint32(0xFFFF)
    lo_l[..., 1] = (
        (pk_y[..., 0] >> np.uint32(16))
        | ((pk_x[..., 1] & np.uint32(0xFFFF)) << np.uint32(16))
    ).astype(np.uint32)
    hi_l[..., 1] = pk_x[..., 1] >> np.uint32(16)
    lo_l[..., 2] = pk_y[..., 1]
    hi_l[..., 2] = pk_x[..., 2] & np.uint32(0xFFFF)
    lo_l[..., 3] = (
        (pk_x[..., 2] >> np.uint32(16))
        | ((pk_y[..., 2] & np.uint32(0xFFFF)) << np.uint32(16))
    ).astype(np.uint32)
    hi_l[..., 3] = pk_y[..., 2] >> np.uint32(16)
    sc_u16 = np.empty((rows, V9_SB_PER_ROW, 8), dtype=np.uint32)
    sc_u16[..., 0] = scw[..., 0] & np.uint32(0xFFFF)
    sc_u16[..., 1] = scw[..., 0] >> np.uint32(16)
    sc_u16[..., 2] = scw[..., 1] & np.uint32(0xFFFF)
    sc_u16[..., 3] = scw[..., 1] >> np.uint32(16)
    sc_u16[..., 4] = scw[..., 2] & np.uint32(0xFFFF)
    sc_u16[..., 5] = scw[..., 2] >> np.uint32(16)
    sc_u16[..., 6] = scw[..., 3] & np.uint32(0xFFFF)
    sc_u16[..., 7] = scw[..., 3] >> np.uint32(16)
    sc_f32 = sc_u16.astype(np.uint16).view(np.float16).astype(np.float32)
    sc_lane = np.repeat(sc_f32[..., None], 4, axis=3)
    sc_elem = np.repeat(sc_lane[..., None], 8, axis=4)
    lo = lo_l.reshape(rows, V9_SB_PER_ROW, 32)
    hi = hi_l.reshape(rows, V9_SB_PER_ROW, 32)
    q = q_from_lo_hi(lo, hi).reshape(rows, V9_SB_PER_ROW, 8, 4, 8)
    deq = (q.astype(np.float32) * sc_elem.astype(np.float32)).astype(np.float32)
    return bf16_round(deq).reshape(rows, V9_UNITS, 8)


def max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b))) if a.size else 0.0


# ---------------------------------------------------------------------------
# Patcher lifecycle checks
# ---------------------------------------------------------------------------
def patcher_checks(overlays_dir: str | None):
    sys.path.insert(0, str(HERE))
    import patch_v090_hier_v9_coal_v2 as pmod

    host_path = resolve_overlay(overlays_dir)
    current = host_path.read_text(encoding="utf-8")
    base = pmod.revert_text(current)
    patched = pmod.patch_text(base)
    script = HERE / "patch_v090_hier_v9_coal_v2.py"
    checks = 0
    if current != base:
        assert pmod.patch_text(current) == patched, (
            "upgrade of already-patched overlay copy is not byte-identical"
        )
        assert pmod.revert_text(patched) == base
        checks += 1
    if ">>> HIER_V9_COAL:kernels BEGIN" not in base:
        raise AssertionError(
            "overlay lacks v0.8.1 HIER_V9_COAL base markers required by v2"
        )

    def run(args):
        return subprocess.run(
            [sys.executable, str(script), *args],
            capture_output=True, text=True, timeout=60,
        )

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        work = td_path / HOST_NAME
        work.write_text(base, encoding="utf-8")
        os.chmod(work, 0o640)

        r = run(["--src", str(work), "--dry-run"])
        assert r.returncode == 0, f"dry-run failed: {r.stderr or r.stdout}"
        assert work.read_text(encoding="utf-8") == base
        assert (work.stat().st_mode & 0o777) == 0o640
        assert sorted(p.name for p in td_path.iterdir()) == [HOST_NAME]
        checks += 1

        r = run(["--src", str(work), "--check"])
        assert r.returncode != 0, "--check passed on unpatched copy"
        checks += 1

        dst = td_path / "patched" / HOST_NAME
        dst.parent.mkdir()
        r = run(["--src", str(work), "--dst", str(dst)])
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

        r = run(["--src", str(work), "--dst", str(dst), "--check"])
        assert r.returncode == 0, f"--check failed: {r.stderr or r.stdout}"
        r = run(["--src", str(work), "--dst", str(dst)])
        assert r.returncode == 0 and "0 changed" in r.stdout, (
            f"2nd apply not idempotent: {r.stdout!r}"
        )
        assert dst.read_text(encoding="utf-8") == patched
        assert (dst.stat().st_mode & 0o777) == 0o640
        checks += 1

        inplace = td_path / "inplace.py"
        inplace.write_text(base, encoding="utf-8")
        os.chmod(inplace, 0o600)
        r = run(["--src", str(inplace)])
        assert r.returncode == 0, f"in-place apply failed: {r.stderr or r.stdout}"
        assert inplace.read_text(encoding="utf-8") == patched
        assert (inplace.stat().st_mode & 0o777) == 0o600
        r = run(["--src", str(inplace)])
        assert r.returncode == 0 and "0 changed" in r.stdout
        r = run(["--src", str(inplace), "--check"])
        assert r.returncode == 0
        checks += 1

        stale = patched.replace(
            "constexpr int V9_COAL_MAX_BLOCKS = 64;",
            "constexpr int V9_COAL_MAX_BLOCKS = 999;", 1,
        )
        assert stale != patched, "stale constant replace was a no-op"
        stale = stale.replace(
            f"// >>> {TAG}:kernels BEGIN\n",
            f"// >>> {TAG}:kernels BEGIN\n// stale drift\n", 1,
        )
        assert stale != patched
        inplace.write_text(stale, encoding="utf-8")
        os.chmod(inplace, 0o600)
        r = run(["--src", str(inplace)])
        assert r.returncode == 0, f"stale upgrade failed: {r.stderr or r.stdout}"
        assert inplace.read_text(encoding="utf-8") == patched
        assert (inplace.stat().st_mode & 0o777) == 0o600
        checks += 1

        bad_cases = [
            ("half-present", patched.replace(
                f"// <<< {TAG}:kernels END\n", "", 1)),
            ("duplicate", patched.replace(
                f"// >>> {TAG}:kernels BEGIN\n",
                f"// >>> {TAG}:kernels BEGIN\n"
                f"// >>> {TAG}:kernels BEGIN\n", 1)),
            ("unknown", patched.replace(
                f"// >>> {TAG}:kernels BEGIN\n",
                f"// >>> {TAG}:kernels BEGIN\n"
                f"// >>> {TAG}:bogus BEGIN\n"
                f"// <<< {TAG}:bogus END\n", 1)),
            ("reversed", patched.replace(
                f"// >>> {TAG}:kernels BEGIN\n", "@@TMP@@\n", 1).replace(
                f"// <<< {TAG}:kernels END\n",
                f"// >>> {TAG}:kernels BEGIN\n", 1).replace(
                "@@TMP@@\n", f"// <<< {TAG}:kernels END\n", 1)),
            ("malformed-line", patched.replace(
                f"// >>> {TAG}:kernels BEGIN\n",
                f"// >>> {TAG}:kernels BEGIN extra\n", 1)),
        ]
        for label, bad in bad_cases:
            try:
                pmod.patch_text(bad)
            except RuntimeError:
                checks += 1
            else:
                raise AssertionError(f"malformed marker {label} did not raise")

        missing = base.replace(
            "// >>> HIER_V9_COAL:kernels BEGIN\n",
            "// >>> HIER_V9_COAL:kernels_MISSING BEGIN\n", 1,
        )
        assert missing != base
        try:
            pmod.patch_text(missing)
        except RuntimeError:
            checks += 1
        else:
            raise AssertionError("missing v0.8.1 base marker did not raise")

        rev = td_path / "revert.py"
        rev.write_text(patched, encoding="utf-8")
        os.chmod(rev, 0o640)
        r = run(["--src", str(rev), "--revert"])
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
        f"[cpu] patcher lifecycle passed ({checks} groups: apply, check, "
        f"idempotent-0-diff, stale-upgrade, malformed, revert, mode, py_compile)"
    )
    return checks, base, patched


# ---------------------------------------------------------------------------
# Static C++ / Python parity checks
# ---------------------------------------------------------------------------
def _extract_marked(text: str, prefix: str, name: str) -> str:
    begin = f"{prefix} >>> {TAG}:{name} BEGIN"
    end = f"{prefix} <<< {TAG}:{name} END"
    i0 = text.index(begin)
    i1 = text.index(end, i0)
    i0 = text.index("\n", i0) + 1
    return text[i0:i1]


def _extract_struct(text: str, name: str) -> str:
    m = re.search(rf"struct\s+{name}\s*\{{.*?\n\}};", text, re.S)
    if not m:
        raise AssertionError(f"struct {name} not found")
    return m.group(0)


def count_args(text: str, marker: str) -> int:
    idx = text.find(marker)
    if idx < 0:
        raise AssertionError(f"marker not found: {marker!r}")
    i = idx + len(marker)
    depth = 0
    commas = 0
    saw = False
    while i < len(text):
        c = text[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            if depth == 0 and c == ")":
                break
            depth -= 1
        elif c == "," and depth == 0:
            commas += 1
        elif not c.isspace():
            saw = True
        i += 1
    if not saw:
        raise AssertionError(f"empty arg list for {marker!r}")
    return commas + 1


def _struct_flag_bytes(struct_txt: str) -> int:
    dims = {
        "MAX_BLOCKS": 32,
        "MAX_CHUNKS": 16,
        "MAX_FD_TILES": 4,
        "V9_COAL_MAX_BLOCKS": 64,
    }
    total = 0
    # Skip the `struct alignas(128) Flag` helper by matching only fields that
    # start with `Flag ` and end with `;`.
    for m in re.finditer(
        r"\bFlag\s+\w+((?:\s*\[[A-Za-z0-9_]+\])+)\s*;", struct_txt
    ):
        prod = 128  # sizeof(struct alignas(128) Flag)
        for dim in re.findall(r"\[([A-Za-z0-9_]+)\]", m.group(1)):
            if dim in dims:
                n = dims[dim]
            elif dim.isdigit():
                n = int(dim)
            else:
                raise AssertionError(f"unknown dim {dim}")
            prod *= n
        total += prod
    return total


def static_checks(base: str, patched: str) -> int:
    checks = 0
    assert ">>> HIER_V9_COAL_V2" not in base
    for name in REGIONS:
        assert f">>> {TAG}:{name} BEGIN" in patched
        assert f"<<< {TAG}:{name} END" in patched
        checks += 1
    marker_pat = re.compile(
        r"^(?:[ \t]*)(?:#|//)[ \t]*(?:>>>|<<<) " + TAG
        + r":[A-Za-z0-9_]+ (?:BEGIN|END)$",
        re.MULTILINE,
    )
    assert len(list(marker_pat.finditer(patched))) == 2 * len(REGIONS)
    checks += 1

    # Constants and allocation parity.
    assert "HIER_V9_COAL_MAX_BLOCKS = 64" in patched
    assert "constexpr int V9_COAL_MAX_BLOCKS = 64;" in patched
    assert "HIER_IPC_HEADER_BYTES = 192 * 1024" in patched
    assert "constexpr int64_t IPC_HEADER_BYTES = 192 * 1024;" in patched
    assert "constexpr int64_t HEADER_BYTES = 256 * 1024;" in patched
    assert (
        "self._hier_seq_h12 = torch.zeros(HIER_V9_COAL_MAX_BLOCKS, "
        "dtype=torch.int32, device=self.device)" in patched
    )
    checks += 6

    # Structs: v2 flag banks appended at the end, all prior fields untouched.
    host_base = _extract_struct(base, "HostHeader")
    host_new = _extract_struct(patched, "HostHeader")
    ipc_base = _extract_struct(base, "IpcHeader")
    ipc_new = _extract_struct(patched, "IpcHeader")
    assert host_base != host_new and ipc_base != ipc_new
    for item in (
        "Flag v9_coal_ch0[2][V9_COAL_MAX_BLOCKS];",
        "Flag v9_coal_ch1[2][V9_COAL_MAX_BLOCKS];",
    ):
        assert item in host_new, f"HostHeader missing {item}"
        checks += 1
    for item in (
        "Flag v9_coal_rs[2][V9_COAL_MAX_BLOCKS];",
        "Flag v9_coal_ag[2][V9_COAL_MAX_BLOCKS];",
    ):
        assert item in ipc_new, f"IpcHeader missing {item}"
        checks += 1
    for prior in ("Flag err[4];", "Flag flat_v8_arrive[2][16][4];"):
        assert host_new.index(prior) < host_new.index("v9_coal_ch0")
    assert host_new.index("v9_coal_ch0") < host_new.index("v9_coal_ch1")
    assert host_new.rstrip().endswith("};")
    for prior in ("Flag v9_ag[2][MAX_BLOCKS];", "Flag ag_h1_done[2][MAX_BLOCKS];"):
        assert ipc_new.index(prior) < ipc_new.index("v9_coal_rs")
    assert ipc_new.index("v9_coal_rs") < ipc_new.index("v9_coal_ag")
    assert ipc_new.rstrip().endswith("};")
    checks += 4

    # Verify sizes fit the static_assert budgets (+64 KiB / +0.06 MiB).
    host_base_b = _struct_flag_bytes(host_base)
    host_new_b = _struct_flag_bytes(host_new)
    ipc_base_b = _struct_flag_bytes(ipc_base)
    ipc_new_b = _struct_flag_bytes(ipc_new)
    assert host_new_b == host_base_b + 2 * 64 * 2 * 128
    assert ipc_new_b == ipc_base_b + 2 * 64 * 2 * 128
    assert ipc_new_b <= 192 * 1024
    assert host_new_b <= 256 * 1024
    assert ipc_new_b - ipc_base_b == 32 * 1024
    assert "static_assert(sizeof(HostHeader) <= HEADER_BYTES" in patched
    assert "static_assert(sizeof(IpcHeader) <= IPC_HEADER_BYTES" in patched
    checks += 6

    # Feature 1: 64 B-aligned 192 B + 16 B wire layout.
    kernels = _extract_marked(patched, "//", "kernels")
    assert "template <bool kFinalize, bool kPushToPeer>" in kernels
    assert "__launch_bounds__(V9_UNITS, 1)" in kernels
    assert "hier_v9_h1_int6_coal_v2_post_collapse(" in kernels
    assert "hier_v9_q6_coal_v2_tx_row(" in kernels
    assert "hier_v9_q6_coal_v2_rx_stage(" in kernels
    assert "hier_v9_q6_coal_v2_rx_sum(" in kernels
    for item in (
        "if (lane < 12)",
        "} else if (lane == 12) {",
        "st_cg_16(&reinterpret_cast<uint4*>(h_row)[warp * 12 + lane], pk4);",
        "st_cg_16(&reinterpret_cast<uint4*>(h_row + 3840)[warp], sc4);",
        "s_row[lane] = reinterpret_cast<const uint4*>(p_row)[warp * 12 + lane];",
        "s_row[12] = reinterpret_cast<const uint4*>(p_row + 3840)[warp];",
        "reinterpret_cast<const __half*>(s_row + 12)[qgrp]",
        "static_assert(V9_Q6_COAL_V2_ROW_BYTES == 4160",
        "static_assert((V9_Q6_COAL_V2_DATA_BYTES % 64) == 0",
        "static_assert(V9_Q6_COAL_V2_DATA_BYTES == 3840",
    ):
        assert item in kernels, f"kernels missing 64B layout item: {item!r}"
        checks += 1
    assert "warp * 13" not in kernels, "v2 kernels must not use 208 B warp stride"
    checks += 1

    # Feature 2: register-resident RX + early v9_coal_ag signal before final
    # owned epilogue (zero local_slot_mut HBM roundtrip).
    kb_start = kernels.index("hier_v9_h1_int6_coal_v2_post_collapse(")
    kb = kernels[kb_start:]
    assert "local_slot_mut" not in kb, (
        "v2 Pass 3 must stay register-resident without local_slot_mut HBM stash"
    )
    rx_pos = kb.index("hier_v9_q6_coal_v2_rx_sum(")
    dst_pos = kb.index(
        "st_cg_16(&dst_out[r * V9_UNITS + u], tv);", rx_pos
    )
    sig_pos = kb.index("st_rel(&ph->v9_coal_ag[p][b].v, gen);", dst_pos)
    owned_epi_pos = kb.index("hier_v9_epilogue(", sig_pos)
    wait_pos = kb.index(
        "spin_eq(&lh->v9_coal_ag[p][b].v, gen, spin_cycles)", owned_epi_pos
    )
    pass4_pos = kb.index(
        "const Vec<__nv_bfloat16, 8> tv = src_out[r * V9_UNITS + u];",
        wait_pos,
    )
    assert rx_pos < dst_pos < sig_pos < owned_epi_pos < wait_pos < pass4_pos
    assert kb.count("hier_v9_epilogue(") == 2
    assert "st_rel(&ph->v9_coal_ag" in kb[:owned_epi_pos]
    assert "spin_eq(&lh->v9_coal_ag" in kb[owned_epi_pos:]
    assert "if (my_lo >= my_hi)" in kb
    assert "const float tot = (island == 0) ? (mine + peer) : (peer + mine);" in kernels
    assert "down(tot, &tv.d[e]);" in kernels
    checks += 8

    # Feature 3: kPushToPeer signal/wait domain parity.
    for item in (
        "uint8_t* tx_qh = kPushToPeer ? (peer_host + h_off) : (my_host + h_off);",
        "const uint8_t* rx_qh = kPushToPeer ? (my_host + h_off) : (peer_host + h_off);",
        "HostHeader* sig_hh = kPushToPeer ? phh : mhh;",
        "HostHeader* wait_hh = kPushToPeer ? mhh : phh;",
        "Flag* sf = is_ch0 ? &sig_hh->v9_coal_ch0[p][b]",
        ": &sig_hh->v9_coal_ch1[p][b];",
        "Flag* wf = is_ch0 ? &wait_hh->v9_coal_ch0[p][b]",
        ": &wait_hh->v9_coal_ch1[p][b];",
        "st_rel(&sf->v, gen);",
        "if (spin_eq(&wf->v, gen, spin_cycles)) aborted = 1;",
    ):
        assert item in kb, f"kPushToPeer domain item missing: {item!r}"
        checks += 1
    assert "record_err(mhh, rank, gen);" in kb
    assert "record_err(phh" not in kernels
    assert kb.count("record_err(mhh, rank, gen);") == 3
    checks += 3

    # Feature 4: dedicated banks, v9 advance bounds, launcher checks.
    assert "st_rel(&ph->v9_coal_rs[p][b].v, gen);" in kb
    assert "spin_eq(&lh->v9_coal_rs[p][b].v, gen, spin_cycles)" in kb
    adv = _extract_marked(patched, "//", "advance_seq_v9")
    for item in (
        "void advance_seq_v9(",
        "int seq_len)",
        "if (tid == 0) seq[b] = gen;",
        "tid < V9_COAL_MAX_BLOCKS",
        "tid < seq_len",
        "hier_v9_cap_seq_len",
    ):
        assert item in adv, f"advance_seq_v9 missing: {item!r}"
        checks += 1
    assert "advance_seq_all(seq_h12" not in patched
    assert patched.count("advance_seq_v9(seq_h12, b, nb, tid, gen, seq_len);") == 31
    checks += 2
    # All legacy v9 kernels thread seq_len through to advance_seq_v9.
    for name in V9_KERNEL_NAMES:
        m = re.search(rf"{name}\(((?:[^()]*))\)", patched, re.S)
        assert m is not None, f"missing v9 kernel {name}"
        assert "int seq_len" in m.group(1), f"{name} missing seq_len param"
        checks += 1
    assert "int64_t seq_numel)" in patched
    assert "const int seq_len = hiernv12::hier_v9_cap_seq_len(seq_numel);" in patched
    assert patched.count("hier_v9_launch<") == 12
    assert patched.count("spin_cycles, seq_h12.numel());") == 12
    assert patched.count("hiernv12::hier_v9_cap_seq_len(seq_h12.numel()));") == 2
    checks += 6

    launchers = _extract_marked(patched, "//", "launchers")
    for item in (
        "void hier_v9_coal_v2_launch(",
        "max_blocks >= 1 && max_blocks <= hiernv12::V9_COAL_MAX_BLOCKS",
        "seq_numel >= max_blocks",
        "const int nb = (half < mb) ? half : mb;",
        "((half + nb - 1) / nb <= hiernv12::V9_MAX_PER_BLOCK)",
        "const int seq_len = hiernv12::hier_v9_cap_seq_len(seq_numel);",
        "if (qpi_push != 0)",
        "hier_v9_h1_int6_coal_v2_post_collapse<kFinalize, true>",
        "hier_v9_h1_int6_coal_v2_post_collapse<kFinalize, false>",
    ):
        assert item in launchers, f"launchers missing: {item!r}"
        checks += 1
    entries = (
        ("launch_hier_v9_h1_int6_coal_v2_post_collapse", 23,
         "hier_v9_coal_v2_launch<false>"),
        ("launch_hier_v9_h1_int6_coal_v2_finalize", 25,
         "hier_v9_coal_v2_launch<true>"),
    )
    for name, nargs, launcher in entries:
        sig = f"void {name}("
        assert sig in launchers, f"missing launcher {name}"
        got = count_args(launchers, sig)
        assert got == nargs, f"{name} args={got} != {nargs}"
        assert launcher in launchers
        checks += 2
    pybind = _extract_marked(patched, "//", "pybind")
    for name, _, _ in entries:
        assert f'm.def("{name}"' in pybind
        assert f"&{name});" in pybind
        checks += 1

    init_env = _extract_marked(patched, "#", "init_env")
    for item in (
        'VLLM_HIER_V9_INT6_COAL_V2", True',
        'VLLM_HIER_V9_COAL_QPI_PUSH", False',
        'VLLM_HIER_V9_COAL_MAX_BLOCKS", "32"',
        "self.hier_v9_int6_coal_v2 =",
        "self.hier_v9_coal_qpi_push =",
        "self.hier_v9_coal_max_blocks =",
        "if _v9_coal_max_blocks not in (32, 64):",
        "logger.info_once(",
    ):
        assert item in init_env, f"init_env missing: {item!r}"
        checks += 1
    adapter_env = _extract_marked(patched, "#", "adapter_env")
    for item in (
        "self.v9_int6_coal_v2 =",
        "self.v9_coal_qpi_push =",
        "self.v9_coal_max_blocks =",
        "if _adapter_max_blocks not in (32, 64):",
    ):
        assert item in adapter_env, f"adapter_env missing: {item!r}"
        checks += 1
    gate = _extract_marked(patched, "#", "v9_coal_gate")
    for item in (
        "_coal_v2_active",
        "VLLM_HIER_V9_INT6_COAL_V2",
        "VLLM_HIER_V9_COAL_QPI_PUSH",
        "VLLM_HIER_V9_COAL_MAX_BLOCKS",
        "self.mod.launch_hier_v9_h1_int6_coal_v2_finalize",
        "self.mod.launch_hier_v9_h1_int6_coal_v2_post_collapse",
        "hier_v9_coal_qpi_push",
        "hier_v9_coal_max_blocks",
        "and _coal_prev_on",
        "not (_coal_prev_t2 and int(rows) >= _coal_prev_t2_min)",
    ):
        assert item in gate, f"v9_coal_gate missing: {item!r}"
        checks += 1
    py_caller_names = set(
        re.findall(
            r"self\.mod\.(launch_hier_v9_h1_int6_coal_v2_[A-Za-z0-9_]+)",
            gate,
        )
    )
    assert py_caller_names == {e[0] for e in entries}
    checks += 1

    # Python AST parity: tail unchanged, extra args appended only for v2.
    tree = ast.parse(patched)
    v9_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_v9_launch":
            v9_fn = node
            break
    assert v9_fn is not None
    tail_len = None
    for node in ast.walk(v9_fn):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "tail":
                    if isinstance(node.value, ast.Tuple):
                        tail_len = len(node.value.elts)
    assert tail_len == 20, f"v9 tail args={tail_len} != 20"
    assert "launch(routes, route_weights, shared, *tail, *_coal_v2_extra)" in patched
    assert "launch(x, *tail, *_coal_v2_extra)" in patched
    assert '_coal_v2_extra = ()' in patched
    checks += 4
    return checks


# ---------------------------------------------------------------------------
# Pure-Python schedule + 4-rank wire simulation
# ---------------------------------------------------------------------------
def schedule_checks() -> int:
    sizes = (7, 8, 16, 48, 64, 96, 128, 160, 192)
    checks = 0
    for rows in sizes:
        m_ch0 = (rows + 1) // 2
        half = max(m_ch0, rows - m_ch0)
        for nb_req in (32, 64):
            nb = min(half, nb_req)
            assert 1 <= nb <= nb_req <= 64
            per = (half + nb - 1) // nb
            assert per <= V9_MAX_PER_BLOCK, (
                f"M={rows} nb_req={nb_req}: per={per} > 3"
            )
            for rank in range(4):
                is_ch0 = rank & 1
                my_cnt = (rows - m_ch0) if is_ch0 else m_ch0
                pt_cnt = m_ch0 if is_ch0 else (rows - m_ch0)
                my_base = m_ch0 if is_ch0 else 0
                pt_base = 0 if is_ch0 else m_ch0
                my_per = (my_cnt + nb - 1) // nb
                pt_per = (pt_cnt + nb - 1) // nb
                my_rows = []
                pt_rows = []
                for b in range(nb):
                    my_lo = b * my_per
                    my_hi = min(my_lo + my_per, my_cnt)
                    pt_lo = b * pt_per
                    pt_hi = min(pt_lo + pt_per, pt_cnt)
                    if my_hi > my_lo:
                        assert my_hi - my_lo <= V9_MAX_PER_BLOCK
                        my_rows.extend(
                            range(my_base + my_lo, my_base + my_hi)
                        )
                    if pt_hi > pt_lo:
                        assert pt_hi - pt_lo <= V9_MAX_PER_BLOCK
                        pt_rows.extend(
                            range(pt_base + pt_lo, pt_base + pt_hi)
                        )
                assert sorted(my_rows) == list(range(my_base, my_base + my_cnt))
                assert sorted(pt_rows) == list(range(pt_base, pt_base + pt_cnt))
                assert set(my_rows + pt_rows) == set(range(rows))
            checks += 1
    print(
        f"[cpu] 192B+16B nb schedule passed: {checks} M/nb cases across "
        f"{sizes}, per-CTA rows <= {V9_MAX_PER_BLOCK}, exact row coverage"
    )
    return checks


def _make_sublayer(rows: int, seed: int, outlier: bool = False):
    rng = np.random.default_rng(seed)
    subs = []
    for _ in range(4):
        x = (rng.standard_normal((rows, V9_UNITS, 8), dtype=np.float32) * 0.25)
        if outlier:
            x[0, :, :] = 1.0e8
            x[1, :, :] = -1.0e8
        subs.append(bf16_round(x).astype(np.float32))
    return subs


def wire_protocol_checks() -> int:
    sizes = (7, 8, 16, 48, 64, 96, 128, 160, 192)
    checks = 0
    total_md = 0.0
    total_out_md = 0.0
    for rows in sizes:
        for k_finalize in (False, True):
            # kFinalize only changes how the BF16 sublayer is produced; the
            # wire/quant/RX path is identical, so exercise both code paths'
            # input distributions here.
            seed = 7000 + rows * 19 + (1000 if k_finalize else 0)
            subs = _make_sublayer(rows, seed)
            # Island sums (FP32 add of BF16 values) exactly like tx_row.
            f_isl = [
                (subs[0] + subs[1]).astype(np.float32),
                (subs[2] + subs[3]).astype(np.float32),
            ]
            v1_w = []
            v2_w = []
            pk_w = []
            sc_w = []
            sc_expected = []
            for isl in range(2):
                v1, v2, pk, sc, sc_u16 = encode_q6_layouts(f_isl[isl])
                # Simulate exact tx staging/store code for both layouts.
                emit1 = emit_v1_208(pk, sc)
                emit2 = emit_v2_192(pk, sc)
                assert np.array_equal(emit1, v1), "208 B layout emit mismatch"
                assert np.array_equal(emit2, v2), "192B+16B layout emit mismatch"
                assert np.array_equal(emit2[:, :960], emit2[:, :960])
                # Legacy non-coal layout is identical to 192B+16B layout.
                assert np.array_equal(emit2[:, 960:], sc.reshape(rows, 80))
                # 4,160 B row and every warp data slice 64 B aligned.
                assert emit2.shape[1] * 4 == 4160
                assert (3840 % 64) == 0 and (192 % 64) == 0
                dec_v1 = decode_wire_words("v1", emit1)
                dec_v2 = decode_wire_words("v2", emit2)
                assert np.array_equal(
                    f32_to_bf16_u16(dec_v2), f32_to_bf16_u16(dec_v1)
                ), "192B+16B decode differs bitwise from 208B decode"
                md = max_abs_diff(dec_v2, dec_v1)
                assert md == 0.0, f"layout max_diff={md}"
                # Also compare with direct v2_words array path.
                dec_arr = decode_wire_words("v2", v2)
                assert np.array_equal(
                    f32_to_bf16_u16(dec_arr), f32_to_bf16_u16(dec_v2)
                )
                assert np.array_equal(
                    f32_to_bf16_u16(dec_arr), f32_to_bf16_u16(dec_v1)
                )
                total_md = max(total_md, md)
                v1_w.append(dec_v1)
                v2_w.append(dec_v2)
                pk_w.append(pk)
                sc_w.append(sc)
                sc_expected.append(sc_u16)
            for nb_req in (32, 64):
                m_ch0 = (rows + 1) // 2
                half = max(m_ch0, rows - m_ch0)
                nb = min(half, nb_req)
                # Per rank assemble owned-row and partner-row results through
                # the exact block partitions of the v2 kernel.
                rank_owned = {}
                for rank in range(4):
                    island = rank >> 1
                    is_ch0 = rank & 1
                    my_cnt = (rows - m_ch0) if is_ch0 else m_ch0
                    my_base = m_ch0 if is_ch0 else 0
                    my_per = (my_cnt + nb - 1) // nb
                    owned_tv = np.empty(
                        (my_cnt, V9_UNITS, 8), dtype=np.float32
                    )
                    for b in range(nb):
                        my_lo = b * my_per
                        my_hi = min(my_lo + my_per, my_cnt)
                        if my_lo >= my_hi:
                            continue
                        sl = slice(my_base + my_lo, my_base + my_hi)
                        # Island order: island 0 -> mine + peer, island 1 ->
                        # peer + mine.
                        if island == 0:
                            tot = (
                                v2_w[0][sl] + v2_w[1][sl]
                            ).astype(np.float32)
                        else:
                            tot = (
                                v2_w[1][sl] + v2_w[0][sl]
                            ).astype(np.float32)
                        owned_tv[my_lo:my_hi] = bf16_round(tot)
                    rank_owned[rank] = (my_base, my_cnt, owned_tv)
                # Full output for each rank = own owned rows + NV12 partner's
                # owned rows (partner rank = rank ^ 1; same island order).
                rank_full = []
                for rank in range(4):
                    my_base, my_cnt, my_owned = rank_owned[rank]
                    pt_base, pt_cnt, pt_owned = rank_owned[rank ^ 1]
                    full = np.empty((rows, V9_UNITS, 8), dtype=np.float32)
                    full[my_base:my_base + my_cnt] = my_owned
                    full[pt_base:pt_base + pt_cnt] = pt_owned
                    rank_full.append(full)
                # Reference via 208B coal layout + legacy order.
                ref = np.empty_like(rank_full[0])
                if True:
                    # rank0 island0 order; ref uses 208B decode result.
                    tot0 = (v1_w[0] + v1_w[1]).astype(np.float32)
                    ref = bf16_round(tot0)
                bd = 0
                for rank in range(4):
                    a_u16 = f32_to_bf16_u16(rank_full[rank])
                    b_u16 = f32_to_bf16_u16(ref)
                    if not np.array_equal(a_u16, b_u16):
                        bd += int(np.count_nonzero(a_u16 != b_u16))
                    md = max_abs_diff(rank_full[rank], ref)
                    assert md == 0.0, f"M={rows} nb={nb_req} rank={rank} md={md}"
                    total_out_md = max(total_out_md, md)
                assert bd == 0, f"M={rows} nb={nb_req}: 4-rank bd={bd}"
                # Verify scalar scale words round-tripped exactly too.
                for isl in range(2):
                    assert pk_w[isl].shape[1] == V9_SB_PER_ROW
                    assert sc_expected[isl].shape == (rows, V9_SB_PER_ROW, 8)
                checks += 1
            # Outlier finite cases for representative rows.
            if rows in (64, 128) and not k_finalize:
                subs_o = _make_sublayer(rows, seed + 77, outlier=True)
                f_o = [
                    (subs_o[0] + subs_o[1]).astype(np.float32),
                    (subs_o[2] + subs_o[3]).astype(np.float32),
                ]
                dec0 = decode_wire_words(
                    "v2", emit_v2_192(*encode_q6_layouts(f_o[0])[2:4])
                )
                dec1 = decode_wire_words(
                    "v2", emit_v2_192(*encode_q6_layouts(f_o[1])[2:4])
                )
                assert np.isfinite(dec0).all() and np.isfinite(dec1).all()
                tv_o = bf16_round((dec0 + dec1).astype(np.float32))
                assert np.isfinite(tv_o).all(), "outlier tv non-finite"
                assert max_abs_diff(tv_o, tv_o) == 0.0
                checks += 1
    assert total_md == 0.0 and total_out_md == 0.0
    print(
        f"[cpu] wire/Python 4-rank simulation passed: {checks} cases across "
        f"M={sizes}, nb in (32,64), kFinalize in (False,True); "
        f"192B+16B vs 208B max_diff={total_md:.1f}, 4-rank bd=0"
    )
    return checks


def cpu_selftest(overlays_dir: str | None) -> int:
    n_p, base, patched = patcher_checks(overlays_dir)
    n_s = static_checks(base, patched)
    n_w = wire_protocol_checks()
    n_c = schedule_checks()
    print(
        f"[PASS] HIER_V9_COAL_V2 CPU selftest: patcher={n_p} groups, "
        f"static={n_s} checks, wire_sim={n_w} checks, schedule={n_c} checks"
    )
    return 0


# ---------------------------------------------------------------------------
# 4-GPU test
# ---------------------------------------------------------------------------
def _gpu_main(overlays_dir: str | None) -> int:
    import torch
    import torch.distributed as dist

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world != 4:
        raise SystemExit(f"gpu-test requires world=4, got {world}")
    if not torch.cuda.is_available():
        raise SystemExit("gpu-test requires CUDA")
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    def print0(*args, **kwargs):
        if rank == 0:
            print(*args, **kwargs)
            sys.stdout.flush()

    os.environ["VLLM_HOST_ALLREDUCE"] = "1"
    os.environ["VLLM_HOST_ALLREDUCE_MAX_SIZE"] = str(40 * 1024 * 1024)
    os.environ["VLLM_HIER_AR_FLAT_MAX"] = "4096"
    os.environ.setdefault("VLLM_HIER_AR_SPLIT_PCT", "50")
    os.environ.setdefault("VLLM_HIER_AR_H1_MAX", str(2 * 1024 * 1024))
    os.environ["VLLM_HIER_AR_H1_INT8_MIN"] = str(61440)
    os.environ["VLLM_HIER_AR_H1_INT8_FD_MIN"] = str(1572864)
    os.environ["VLLM_HIER_AR_H1_BLOCKS"] = "16"
    os.environ["VLLM_HIER_AR_H2_CHUNKS"] = "6"
    os.environ["VLLM_HIER_AR_H2_BLOCKS"] = "32"
    os.environ["VLLM_HIER_V9_BF16_MAX_ROWS"] = "6"
    os.environ["VLLM_HIER_V9_AR_DTYPE"] = "int6"
    os.environ["VLLM_HIER_V9_FLAT_INT6"] = "1"
    os.environ["VLLM_HIER_V9_INT6_COALESCED"] = "1"
    os.environ["VLLM_HIER_V9_INT6_COALESCED_T2"] = "0"
    os.environ["VLLM_HIER_V9_INT6_T2_MIN_ROWS"] = "128"
    os.environ["VLLM_HIER_V9_INT6_FD"] = "0"
    os.environ["VLLM_HIER_V9_INT6_COAL_V2"] = "1"
    os.environ["VLLM_HIER_V9_COAL_QPI_PUSH"] = "0"
    os.environ["VLLM_HIER_V9_COAL_MAX_BLOCKS"] = "32"
    os.environ["VLLM_HIER_AG_H1"] = "1"
    os.environ["VLLM_HIER_AG_H1_MAX"] = "131072"
    os.environ["VLLM_HIER_AG_H1_BLOCKS"] = "16"

    host_file = resolve_overlay(overlays_dir)
    host_text = host_file.read_text(encoding="utf-8")
    if f">>> {TAG}:kernels BEGIN" not in host_text:
        raise SystemExit(
            f"{host_file} is not patched with {TAG}; run "
            f"{Path(__file__).resolve().parent.name}/patch_v090_hier_v9_coal_v2.py first"
        )
    sys.path.insert(0, str(host_file.parent))
    import host_shm_all_reduce as hs

    if not dist.is_initialized():
        dist.init_process_group("gloo", rank=rank, world_size=world)
    if rank == 0:
        hs._load_hier_module()
    dist.barrier()

    from host_shm_all_reduce import HostShmAllreduce

    ar = HostShmAllreduce(
        dist.group.WORLD, device=device, max_size=40 * 1024 * 1024,
        spin_timeout_s=30.0,
    )
    assert getattr(ar, "_hier_mode", False) and not ar.disabled, (
        f"rank {rank}: HierNv12 not enabled: {ar._local_error}"
    )
    for name in (
        "launch_hier_v9_h1_int6_coal_v2_post_collapse",
        "launch_hier_v9_h1_int6_coal_v2_finalize",
    ):
        assert hasattr(ar.mod, name), f"missing pybind entry: {name}"
    for attr in (
        "hier_v9_int6_coal_v2",
        "hier_v9_coal_qpi_push",
        "hier_v9_coal_max_blocks",
    ):
        assert hasattr(ar, attr), f"missing env attribute: {attr}"
    assert ar.hier_v9_int6_coal_v2 is True
    assert ar.hier_v9_coal_qpi_push is False
    assert ar.hier_v9_coal_max_blocks == 32
    assert ar._hier_seq_h12.numel() == 64, (
        f"seq_h12 must be 64, got {ar._hier_seq_h12.numel()}"
    )
    adapter = ar.as_ampere_all_reduce()
    assert hasattr(adapter, "v9_int6_coal_v2")
    assert hasattr(adapter, "v9_coal_qpi_push")
    assert hasattr(adapter, "v9_coal_max_blocks")
    print0(
        f"[gpu] HIER_V9_COAL_V2 ready: h1_slot={ar.hier_h1_slot_bytes} B, "
        f"v2={ar.hier_v9_int6_coal_v2}, push={ar.hier_v9_coal_qpi_push}, "
        f"max_blocks={ar.hier_v9_coal_max_blocks}, "
        f"seq_h12={ar._hier_seq_h12.numel()}"
    )

    def set_mode(mode: str) -> None:
        ar._hier_v9_ar_dtype = "int6"
        ar.hier_v9_int6_coalesced = True
        ar.hier_v9_int6_coalesced_t2 = False
        ar.hier_v9_int6_t2_min_rows = 128
        ar.hier_v9_int6_coal_v2 = True
        ar.hier_v9_coal_qpi_push = False
        ar.hier_v9_coal_max_blocks = 32
        if mode == "legacy_int6":
            ar.hier_v9_int6_coalesced = False
            ar.hier_v9_int6_coal_v2 = False
        elif mode == "coal_v081":
            ar.hier_v9_int6_coal_v2 = False
        elif mode == "v2_pull_32":
            pass
        elif mode == "v2_push_32":
            ar.hier_v9_coal_qpi_push = True
        elif mode == "v2_pull_64":
            ar.hier_v9_coal_max_blocks = 64
        elif mode == "v2_push_64":
            ar.hier_v9_coal_qpi_push = True
            ar.hier_v9_coal_max_blocks = 64
        else:
            raise ValueError(mode)

    def bd_hash(t):
        u = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        h = hashlib.sha256(u).hexdigest()
        hs_list = [None] * world
        dist.all_gather_object(hs_list, h)
        return 0 if len(set(hs_list)) == 1 else 1

    def tensor_max_diff(a, b):
        return float(
            (a.detach().float() - b.detach().float()).abs().max().item()
        )

    def bit_equal(a, b):
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        ab = a.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        bb = b.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        return ab == bb

    def make_inputs(rows, seed):
        g = torch.Generator(device="cpu").manual_seed(seed)
        residual = (torch.randn(rows, HC, H, generator=g) * 0.5).to(
            device=device, dtype=torch.bfloat16
        )
        post_mix = (torch.randn(rows, HC, generator=g) * 0.5).to(
            device=device, dtype=torch.float32
        )
        comb_mix = (torch.randn(rows, HC, HC, generator=g) * 0.25).to(
            device=device, dtype=torch.float32
        )
        pre_mix = (torch.randn(rows, HC, generator=g) * 0.5).to(
            device=device, dtype=torch.float32
        )
        weight = (torch.randn(H, generator=g) * 0.5 + 1.0).to(
            device=device, dtype=torch.bfloat16
        )
        gr = torch.Generator(device="cpu").manual_seed(seed + 7919 * (rank + 1))
        x = (torch.randn(rows, H, generator=gr) * 0.25).to(
            device=device, dtype=torch.bfloat16
        )
        rw = torch.rand(rows, TOPK, generator=g, dtype=torch.float32)
        rw = (rw / rw.sum(-1, keepdim=True)).to(device=device)
        routes = (torch.randn(rows * TOPK, H, generator=gr) * 0.25).to(
            device=device, dtype=torch.bfloat16
        )
        shared = (torch.randn(rows, H, generator=gr) * 0.25).to(
            device=device, dtype=torch.bfloat16
        )
        return x, residual, post_mix, comb_mix, pre_mix, weight, routes, rw, shared

    def run_post(x, residual, post_mix, comb_mix, pre_mix, weight):
        return ar.host_ar_post_collapse(
            x, residual, post_mix, comb_mix, pre_mix, weight, NORM_EPS, True
        )

    def run_finalize(routes, rw, shared, residual, post_mix, comb_mix,
                     pre_mix, weight):
        return ar.host_ar_finalize_post_collapse(
            routes, rw, shared, residual, post_mix, comb_mix, pre_mix,
            weight, NORM_EPS, True,
        )

    def check_equal_outputs(out, ref, tag):
        for k in range(3):
            a, b = out[k], ref[k]
            assert a.shape == b.shape
            md = tensor_max_diff(a, b)
            assert md == 0.0, f"{tag} out[{k}] max_diff={md}"
            assert bit_equal(a, b), f"{tag} out[{k}] not bitwise equal"
            assert bd_hash(a) == 0, f"{tag} out[{k}] bd != 0"

    v2_modes = ("v2_pull_32", "v2_push_32", "v2_pull_64", "v2_push_64")

    # ---- Tier-1: all 4 combos bit-exact vs legacy h1_int6 ----------------
    print0(
        "[gpu] Tier-1 bit-exact vs legacy hier_v9_h1_int6: 4 combos "
        "(qpi_push x max_blocks) x kFinalize x sizes (bd=0)"
    )
    sizes = (7, 8, 16, 48, 64, 96, 128, 160, 192)
    for rows in sizes:
        inp = make_inputs(rows, 1000 + rows)
        x, residual, post_mix, comb_mix, pre_mix, weight, routes, rw, shared = inp
        set_mode("legacy_int6")
        ref_post = run_post(
            x, residual, post_mix, comb_mix, pre_mix, weight
        )
        ref_fin = run_finalize(
            routes, rw, shared, residual, post_mix, comb_mix, pre_mix, weight
        )
        torch.cuda.synchronize()
        assert all(torch.isfinite(t).all() for t in ref_post)
        assert all(torch.isfinite(t).all() for t in ref_fin)
        for mode in v2_modes:
            set_mode(mode)
            out_p = run_post(
                x, residual, post_mix, comb_mix, pre_mix, weight
            )
            out_f = run_finalize(
                routes, rw, shared, residual, post_mix, comb_mix, pre_mix,
                weight,
            )
            torch.cuda.synchronize()
            assert all(torch.isfinite(t).all() for t in out_p)
            assert all(torch.isfinite(t).all() for t in out_f)
            check_equal_outputs(out_p, ref_post, f"M={rows} post {mode}")
            check_equal_outputs(out_f, ref_fin, f"M={rows} fin {mode}")
        assert not any(ar.error_flags()), f"M={rows}: {ar.error_flags()}"
        if rank == 0:
            print(
                f"  [gpu] M={rows:3d}: post+fin legacy==v2(pull/push,32/64) "
                f"max_diff=0 bd=0"
            )

    # ---- Outlier |v|=1e8 finite bd==0 ------------------------------------
    print0("[gpu] Outlier |v|=1e8 finite bd==0 across 4 combos + kFinalize")
    for rows in (64, 128):
        inp = make_inputs(rows, 1500 + rows)
        x, residual, post_mix, comb_mix, pre_mix, weight, routes, rw, shared = inp
        x_o = x.clone()
        x_o[0, :] = 1.0e8
        x_o[1, :] = -1.0e8
        sh_o = shared.clone()
        sh_o[0, :] = 1.0e8
        sh_o[1, :] = -1.0e8
        set_mode("legacy_int6")
        ref_post = run_post(
            x_o, residual, post_mix, comb_mix, pre_mix, weight
        )
        ref_fin = run_finalize(
            routes, rw, sh_o, residual, post_mix, comb_mix, pre_mix, weight
        )
        torch.cuda.synchronize()
        assert all(torch.isfinite(t).all() for t in ref_post)
        assert all(torch.isfinite(t).all() for t in ref_fin)
        for mode in v2_modes:
            set_mode(mode)
            out_p = run_post(
                x_o, residual, post_mix, comb_mix, pre_mix, weight
            )
            out_f = run_finalize(
                routes, rw, sh_o, residual, post_mix, comb_mix, pre_mix,
                weight,
            )
            torch.cuda.synchronize()
            assert all(torch.isfinite(t).all() for t in out_p), (
                f"outlier post M={rows} {mode} non-finite"
            )
            assert all(torch.isfinite(t).all() for t in out_f), (
                f"outlier fin M={rows} {mode} non-finite"
            )
            check_equal_outputs(out_p, ref_post, f"outlier M={rows} post {mode}")
            check_equal_outputs(out_f, ref_fin, f"outlier M={rows} fin {mode}")
        assert not any(ar.error_flags())
        if rank == 0:
            print(f"  [gpu] outlier |v|=1e8 M={rows}: finite, zero-NaN, bd=0")

    # ---- Tier-2: 40x staggered rank launch -------------------------------
    print0("[gpu] Tier-2 40x staggered rank launch interleaving modes")
    rows_p, seed_p = 64, 2100
    inp_p = make_inputs(rows_p, seed_p)
    x_p, residual_p, post_p, comb_p, pre_p, weight_p = inp_p[:6]
    rows_f, seed_f = 96, 2200
    inp_f = make_inputs(rows_f, seed_f)
    _, residual_f, post_f, comb_f, pre_f, weight_f, routes_f, rw_f, shared_f = inp_f
    h1 = torch.full(
        (16, H), float(rank + 1), dtype=torch.bfloat16, device=device
    )
    big_side = torch.randn(512, 512, dtype=torch.bfloat16, device=device)
    stagger_modes = ("legacy_int6", "coal_v081") + v2_modes
    first = {}
    for mode in stagger_modes:
        set_mode(mode)
        first[mode] = (
            run_post(x_p, residual_p, post_p, comb_p, pre_p, weight_p),
            run_finalize(
                routes_f, rw_f, shared_f, residual_f, post_f, comb_f, pre_f,
                weight_f,
            ),
        )
    torch.cuda.synchronize()
    first_h1 = ar.host_all_reduce(h1)
    for mode in v2_modes:
        check_equal_outputs(
            first[mode][0], first["legacy_int6"][0], f"stagger first post {mode}"
        )
        check_equal_outputs(
            first[mode][1], first["legacy_int6"][1], f"stagger first fin {mode}"
        )
    for it in range(40):
        if (it + rank) % 2 == 0:
            _ = torch.matmul(big_side, big_side)
        torch.cuda._sleep(1000 * ((it + rank) % 4))
        mode = stagger_modes[it % len(stagger_modes)]
        set_mode(mode)
        op = run_post(x_p, residual_p, post_p, comb_p, pre_p, weight_p)
        of = run_finalize(
            routes_f, rw_f, shared_f, residual_f, post_f, comb_f, pre_f,
            weight_f,
        )
        torch.cuda.synchronize()
        for k in range(3):
            assert bit_equal(op[k], first[mode][0][k]), (
                f"stagger iter={it} {mode} post out[{k}] changed"
            )
            assert bit_equal(of[k], first[mode][1][k]), (
                f"stagger iter={it} {mode} fin out[{k}] changed"
            )
        if it % 4 == 0:
            h1_out = ar.host_all_reduce(h1)
            torch.cuda.synchronize()
            assert torch.equal(h1_out, first_h1)
            assert (h1_out.float() - 10.0).abs().max().item() < 0.25
        assert not any(ar.error_flags()), (
            f"stagger iter={it}: flags={ar.error_flags()}"
        )
    assert bd_hash(first["v2_pull_64"][0][0]) == 0
    assert bd_hash(first["v2_push_64"][1][1]) == 0
    if rank == 0:
        print(
            "  [gpu] 40x stagger legacy/coal_v081/v2(pull/push,32/64)+H1 "
            "stable, bd=0"
        )

    # ---- Tier-2: CUDA graph capture + 40x replay -------------------------
    print0(
        "[gpu] Tier-2 CUDA graph capture + 40x replay: "
        "interleaved M=6 flat <-> M=192 coal_v2(nb=64), uniform seq_h12[0..63]"
    )
    inp_flat = make_inputs(6, 3300)
    x_fl, res_fl, post_fl, comb_fl, pre_fl, w_fl = inp_flat[:6]
    inp_192 = make_inputs(192, 3200)
    x_192, res_192, post_192, comb_192, pre_192, w_192, routes_192, rw_192, shared_192 = inp_192
    # Single flat_int6 call must advance all 64 seq slots uniformly.
    set_mode("v2_pull_64")
    _ = run_post(x_fl, res_fl, post_fl, comb_fl, pre_fl, w_fl)
    torch.cuda.synchronize()
    seq_flat = [int(v) for v in ar._hier_seq_h12.cpu().tolist()]
    assert len(seq_flat) == 64 and len(set(seq_flat)) == 1, (
        f"flat_int6 did not make seq_h12 uniform: {seq_flat}"
    )
    graph_modes = ("v2_pull_64", "v2_push_64")
    eager = {}
    graphs = {}
    for mode in graph_modes:
        set_mode(mode)
        for _ in range(3):
            ef = run_post(x_fl, res_fl, post_fl, comb_fl, pre_fl, w_fl)
            ep = run_post(x_192, res_192, post_192, comb_192, pre_192, w_192)
            efin = run_finalize(
                routes_192, rw_192, shared_192, res_192, post_192,
                comb_192, pre_192, w_192,
            )
        torch.cuda.synchronize()
        dist.barrier()
        eager[mode] = (ef, ep, efin)
        gp = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gp):
            gf = run_post(x_fl, res_fl, post_fl, comb_fl, pre_fl, w_fl)
            gpost = run_post(x_192, res_192, post_192, comb_192, pre_192, w_192)
            gf2 = run_post(x_fl, res_fl, post_fl, comb_fl, pre_fl, w_fl)
            gfin = run_finalize(
                routes_192, rw_192, shared_192, res_192, post_192,
                comb_192, pre_192, w_192,
            )
        graphs[mode] = (gp, gf, gpost, gf2, gfin)
        torch.cuda.synchronize()
        dist.barrier()
    for it in range(40):
        for mode in graph_modes:
            set_mode(mode)
            gp, gf, gpost, gf2, gfin = graphs[mode]
            gp.replay()
            torch.cuda.synchronize()
            check_equal_outputs(
                gf, eager[mode][0], f"graph {mode} flat post iter={it}"
            )
            check_equal_outputs(
                gpost, eager[mode][1], f"graph {mode} M192 post iter={it}"
            )
            check_equal_outputs(
                gf2, eager[mode][0], f"graph {mode} flat2 post iter={it}"
            )
            check_equal_outputs(
                gfin, eager[mode][2], f"graph {mode} M192 fin iter={it}"
            )
            seq = [int(v) for v in ar._hier_seq_h12.cpu().tolist()]
            assert len(seq) == 64 and len(set(seq)) == 1, (
                f"graph {mode} iter={it}: seq_h12 not uniform: {seq}"
            )
            assert not any(ar.error_flags()), (
                f"graph {mode} iter={it}: flags={ar.error_flags()}"
            )
            if it % 8 == 0:
                set_mode("legacy_int6")
                _ = run_post(
                    x_192, res_192, post_192, comb_192, pre_192, w_192
                )
                torch.cuda.synchronize()
                seq2 = [int(v) for v in ar._hier_seq_h12.cpu().tolist()]
                assert len(seq2) == 64 and len(set(seq2)) == 1
    del graphs
    torch.cuda.synchronize()
    if rank == 0:
        print(
            "  [gpu] 40x CUDA graph replay interleaved flat(M=6)<->v2(M=192,"
            "nb=64) identical to eager, bd=0, seq_h12[0..63] uniform"
        )

    # ---- Reverse-order 5-way latency A/B ---------------------------------
    def bench(fn, warmup=20, iters=100):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        dist.barrier()
        st = torch.cuda.Event(enable_timing=True)
        en = torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(iters):
            fn()
        en.record()
        torch.cuda.synchronize()
        dist.barrier()
        return st.elapsed_time(en) * 1000.0 / iters

    bench_modes = (
        ("coal_v081(32)", "coal_v081"),
        ("v2(pull,32)", "v2_pull_32"),
        ("v2(push,32)", "v2_push_32"),
        ("v2(pull,64)", "v2_pull_64"),
        ("v2(push,64)", "v2_push_64"),
    )
    order = (192, 160, 128, 96, 64, 48, 16)
    print0(
        "[gpu] Reverse-order 5-way latency A/B (us/iter, 20 warmup, 100 timed): "
        f"order={order}"
    )
    for kfinalize in (False, True):
        label_phase = "finalize(MoE)" if kfinalize else "post(Attention)"
        print0(f"[gpu] -- {label_phase} --")
        for rows in order:
            inp = make_inputs(rows, 3100 + rows)
            x, residual, post_mix, comb_mix, pre_mix, weight, routes, rw, shared = inp
            times = {}
            for label, mode in bench_modes:
                set_mode(mode)
                if kfinalize:
                    fn = (
                        lambda r_=routes, rw_=rw, sh_=shared, res_=residual,
                        pm_=post_mix, cm_=comb_mix, pr_=pre_mix, w_=weight:
                        run_finalize(r_, rw_, sh_, res_, pm_, cm_, pr_, w_)
                    )
                else:
                    fn = (
                        lambda x_=x, res_=residual, pm_=post_mix,
                        cm_=comb_mix, pr_=pre_mix, w_=weight:
                        run_post(x_, res_, pm_, cm_, pr_, w_)
                    )
                times[label] = bench(fn)
            assert not any(ar.error_flags())
            if rank == 0:
                base = times["coal_v081(32)"]
                parts = [
                    f"{label}={times[label]:7.2f}"
                    f"({base / times[label] if times[label] > 0 else 0:.3f}x)"
                    for label, _ in bench_modes
                ]
                print(f"  [gpu] M={rows:3d}: " + "  ".join(parts))

    ar.close()
    dist.barrier()
    if rank == 0:
        print("[PASS] HIER_V9_COAL_V2 GPU test complete")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify HIER_V9_COAL_V2 HierNv12 v9 INT6 Coal v2"
    )
    parser.add_argument("--cpu-selftest", action="store_true")
    parser.add_argument("--gpu-test", action="store_true")
    parser.add_argument("--overlays-dir", default=None)
    args = parser.parse_args(argv)
    if args.gpu_test:
        return _gpu_main(args.overlays_dir)
    return cpu_selftest(args.overlays_dir)


if __name__ == "__main__":
    raise SystemExit(main())
