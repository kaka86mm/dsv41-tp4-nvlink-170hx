#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU/GPU verifier for v0.8.0 Track 3 HierNv12 v9 INT6 coalesced collectives.

CPU selftest (`--cpu-selftest`, zero GPU required):
  1. Patcher lifecycle on a temporary copy of the real
     `<overlays-dir>/host_shm_all_reduce.py` (auto-resolves `overlays-1214/`
     then `overlays/`): apply, `--check`, 2nd-run byte idempotency,
     stale-marker upgrade, malformed-marker rejection, `--revert`
     restoration, mode-bit preservation, and `py_compile`.
  2. Static C++/Python parity checks: 13 x uint4 SMEM staging, one coalesced
     `st_cg_16` burst per warp on lanes < 13, regular L1-cached `uint4` RX
     loads (no `ld.global.cg`), `#pragma unroll` over `V9_MAX_PER_BLOCK` with
     only constant `qlo[t]`/`qhi_sc[t]` indices, plain `gen` (no `t2_gen` /
     bit-31 isolation) for `h1_fd_ch0/ch1[p][b][0]` and `[1]`,
     explicit `kRowQ` mapping for `kQMode == 4 || kQMode == 5` to
     `V9_Q6_COAL_ROW_BYTES`, symmetric abort paths + `advance_seq_all`,
     pybind names matching Python callers, and unchanged
     `HostHeader`/`IpcHeader` layouts.
  3. Pure-Python bit-exact wire-layout and 4-rank protocol simulation proving
     `int6_coal` and `int6_t2` outputs are 0-bit different (`max_diff == 0`)
     from legacy `hier_v9_h1_int6_post_collapse` across random inputs,
     `M in {7, 48, 63, 64, 96, 127, 128, 160, 191, 192}`,
     `kFinalize in {False, True}`, and |v| = 1e8 outlier (finite, zero-NaN,
     4-rank bd == 0).

GPU test (`torchrun --nproc_per_node=4 ... --gpu-test`):
  * JIT-loads the patched `host_shm_all_reduce.py` (nvcc via
    torch.utils.cpp_extension) and verifies Tier-1 bit-exactness vs legacy
    (`max_diff == 0`, `bd == 0`, |v| = 1e8 finite) for both int6_coal and
    int6_t2 across M in {7, 16, 48, 63, 64, 96, 127, 128, 160, 191, 192}
    and kFinalize in {False, True};
  * Tier-2 40x interleaving stagger
    (`legacy <-> int6_coal <-> int6_t2 <-> H1 <-> ag_h1`) and CUDA Graph
    capture + 40x replay (`bd == 0`);
  * 3-way latency A/B (`legacy` vs `int6_coal` vs `int6_t2`) at
    M in {16, 48, 64, 96, 128, 160, 192} (20 warmup, 100 timed).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True

TAG = "HIER_V9_COAL"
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


def encode_q6_wire(f: np.ndarray):
    """Encode (rows, 640, 8) FP32 sums into legacy 4160 B wire words and
    coalesced 20 x 13 x uint4 wire words.

    Returns (legacy_words, coal_words, sc_u16_encode) where both word arrays
    are (rows, 1040) uint32 little-endian words (exactly 4,160 B per row).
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
    pk_words = np.stack([pk_x, pk_y], axis=-1)  # (rows, 20, 8, 3, 2)
    pk_words = pk_words.reshape(rows, V9_SB_PER_ROW, 48)
    sc_pairs = sc_u16.reshape(rows, V9_SB_PER_ROW, 4, 2)
    sc_words = (
        sc_pairs[..., 0] | (sc_pairs[..., 1] << np.uint32(16))
    ).astype(np.uint32)
    # Legacy layout: [20 * 48 data words][20 * 4 scale words] = 1040 words.
    legacy_words = np.concatenate(
        [pk_words.reshape(rows, V9_SB_PER_ROW * 48),
         sc_words.reshape(rows, V9_SB_PER_ROW * 4)],
        axis=1,
    )
    # Coal layout: per warp 52 words = 48 data words + 4 scale words.
    coal_words = np.concatenate(
        [pk_words, sc_words], axis=2
    ).reshape(rows, V9_SB_PER_ROW * 52)
    assert legacy_words.shape == (rows, 1040)
    assert coal_words.shape == (rows, 1040)
    return legacy_words, coal_words, sc_u16


def decode_q6_wire(kind: str, words: np.ndarray):
    """Decode legacy or coalesced 4160 B row wire words exactly as the kernels
    do (including shfl_up unpack + half scale load + bf16 dequant)."""
    words = np.asarray(words, dtype=np.uint32)
    assert words.ndim == 2 and words.shape[1] == 1040
    rows = words.shape[0]
    if kind == "legacy":
        data = words[:, :960].reshape(rows, V9_SB_PER_ROW, 24, 2)
        scw = words[:, 960:].reshape(rows, V9_SB_PER_ROW, 4)
    elif kind == "coal":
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
    sc_lane = np.repeat(sc_f32[..., None], 4, axis=3)  # (rows,20,8,4)
    sc_elem = np.repeat(sc_lane[..., None], 8, axis=4)  # (...,8)
    lo = lo_l.reshape(rows, V9_SB_PER_ROW, 32)
    hi = hi_l.reshape(rows, V9_SB_PER_ROW, 32)
    q = q_from_lo_hi(lo, hi).reshape(
        rows, V9_SB_PER_ROW, 8, 4, 8
    )
    deq = (q.astype(np.float32) * sc_elem.astype(np.float32)).astype(np.float32)
    deq_bf16 = bf16_round(deq).reshape(rows, V9_UNITS, 8)
    return deq_bf16, sc_u16


def max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def sim_epilogue(tv_f32, residual_u16, post_mix, comb_mix, pre_mix,
                 weight_u16, eps=NORM_EPS):
    rows = tv_f32.shape[0]
    xf = np.asarray(tv_f32, dtype=np.float32).reshape(rows, H)
    res = bf16_u16_to_f32(residual_u16).astype(np.float32).reshape(rows, HC, H)
    w = bf16_u16_to_f32(weight_u16).astype(np.float32).reshape(H)
    post = np.asarray(post_mix, dtype=np.float32).reshape(rows, HC)
    comb = np.asarray(comb_mix, dtype=np.float32).reshape(rows, HC, HC)
    pre = np.asarray(pre_mix, dtype=np.float32).reshape(rows, HC)
    streams = np.empty((rows, HC, H), dtype=np.uint16)
    col_acc = np.zeros((rows, H), dtype=np.float32)
    for j in range(HC):
        val = (post[:, j:j + 1] * xf).astype(np.float32)
        for k in range(HC):
            val = (comb[:, k, j:j + 1] * res[:, k, :] + val).astype(np.float32)
        o_u16 = f32_to_bf16_u16(val)
        streams[:, j, :] = o_u16
        rjf = bf16_u16_to_f32(o_u16).astype(np.float32)
        if j == 0:
            col_acc = (pre[:, 0:1] * rjf).astype(np.float32)
        else:
            col_acc = (pre[:, j:j + 1] * rjf + col_acc).astype(np.float32)
    col_bf16 = f32_to_bf16_u16(col_acc)
    col_f = bf16_u16_to_f32(col_bf16).astype(np.float32)
    sq = (col_f * col_f).mean(axis=1, keepdims=True).astype(np.float32)
    inv = (np.float32(1.0) / np.sqrt(sq + np.float32(eps))).astype(np.float32)
    li = f32_to_bf16_u16((col_f * inv * w[None, :]).astype(np.float32))
    return streams, li


# ---------------------------------------------------------------------------
# Patcher lifecycle checks
# ---------------------------------------------------------------------------
def patcher_checks(overlays_dir: str | None):
    sys.path.insert(0, str(HERE))
    import patch_v080_hier_v9_coalesced as pmod

    host_path = resolve_overlay(overlays_dir)
    current = host_path.read_text(encoding="utf-8")
    base = pmod.revert_text(current)
    patched = pmod.patch_text(base)
    script = HERE / "patch_v080_hier_v9_coalesced.py"
    checks = 0
    if current != base:
        if "HIER_V9_COAL_V2:" not in current:
            assert pmod.patch_text(current) == patched, (
                "upgrade of already-patched overlay copy is not byte-identical"
            )
        else:
            assert pmod.patch_text(patched) == patched
            assert pmod.patch_text(pmod.patch_text(current)) == pmod.patch_text(current)
        assert pmod.revert_text(patched) == base
        checks += 1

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

        r = run(["--src", str(work)])
        assert r.returncode == 0, f"apply failed: {r.stderr or r.stdout}"
        assert work.read_text(encoding="utf-8") == patched
        assert (work.stat().st_mode & 0o777) == 0o640
        r = subprocess.run(
            [sys.executable, "-m", "py_compile", str(work)],
            capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, f"py_compile failed: {r.stderr or r.stdout}"
        compile(work.read_text(encoding="utf-8"), str(work), "exec")
        checks += 1

        r = run(["--src", str(work), "--check"])
        assert r.returncode == 0, f"--check failed: {r.stderr or r.stdout}"
        r = run(["--src", str(work)])
        assert r.returncode == 0 and "0 changed" in r.stdout, (
            f"2nd apply not idempotent: {r.stdout!r}"
        )
        assert work.read_text(encoding="utf-8") == patched
        assert (work.stat().st_mode & 0o777) == 0o640
        checks += 1

        stale = patched.replace(
            "constexpr int V9_Q6_COAL_ROW_BYTES = V9_WARPS * 13 * 16;",
            "constexpr int V9_Q6_COAL_ROW_BYTES = 999;", 1,
        )
        assert stale != patched, "stale constant replace was a no-op"
        stale = stale.replace(
            "// >>> HIER_V9_COAL:kernels BEGIN\n",
            "// >>> HIER_V9_COAL:kernels BEGIN\n// stale drift\n", 1,
        )
        assert stale != patched
        work.write_text(stale, encoding="utf-8")
        os.chmod(work, 0o640)
        r = run(["--src", str(work)])
        assert r.returncode == 0, f"stale upgrade failed: {r.stderr or r.stdout}"
        assert work.read_text(encoding="utf-8") == patched
        assert (work.stat().st_mode & 0o777) == 0o640
        checks += 1

        bad_cases = [
            ("half-present", patched.replace(
                "// <<< HIER_V9_COAL:kernels END\n", "", 1)),
            ("duplicate", patched.replace(
                "// >>> HIER_V9_COAL:kernels BEGIN\n",
                "// >>> HIER_V9_COAL:kernels BEGIN\n"
                "// >>> HIER_V9_COAL:kernels BEGIN\n", 1)),
            ("unknown", patched.replace(
                "// >>> HIER_V9_COAL:kernels BEGIN\n",
                "// >>> HIER_V9_COAL:kernels BEGIN\n"
                "// >>> HIER_V9_COAL:bogus BEGIN\n"
                "// <<< HIER_V9_COAL:bogus END\n", 1)),
            ("reversed", patched.replace(
                "// >>> HIER_V9_COAL:kernels BEGIN\n",
                "@@TMP@@\n", 1).replace(
                "// <<< HIER_V9_COAL:kernels END\n",
                "// >>> HIER_V9_COAL:kernels BEGIN\n", 1).replace(
                "@@TMP@@\n",
                "// <<< HIER_V9_COAL:kernels END\n", 1)),
        ]
        for label, bad in bad_cases:
            try:
                pmod.patch_text(bad)
            except RuntimeError:
                checks += 1
            else:
                raise AssertionError(f"malformed marker {label} did not raise")

        missing = base.replace(
            "}  // namespace hiernv12\n",
            "}  // namespace hiernv12_MISSING\n", 1,
        )
        assert missing != base
        try:
            pmod.patch_text(missing)
        except RuntimeError:
            checks += 1
        else:
            raise AssertionError("missing anchor did not raise")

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


def static_checks(base: str, patched: str) -> int:
    checks = 0
    for name in (
        "kernels", "launch_checks", "launch_branches", "launchers", "pybind",
        "init_env", "adapter_env", "v9_coal_gate",
    ):
        assert f">>> {TAG}:{name} BEGIN" in patched
        assert f"<<< {TAG}:{name} END" in patched
        checks += 1

    # Header structs must be untouched (reuse existing h1_fd_ch0/ch1 banks).
    for struct in ("HostHeader", "IpcHeader"):
        assert _extract_struct(base, struct) == _extract_struct(patched, struct), (
            f"{struct} layout changed by {TAG}"
        )
        checks += 1
    for item in (
        "Flag h1_fd_ch0[2][MAX_BLOCKS][MAX_FD_TILES];",
        "Flag h1_fd_ch1[2][MAX_BLOCKS][MAX_FD_TILES];",
        "static_assert(sizeof(HostHeader) <= HEADER_BYTES, "
        "\"HostHeader too large\");",
        "constexpr int MAX_FD_TILES = 4;",
    ):
        assert item in patched, f"missing expected header item: {item}"
        checks += 1

    kernels = _extract_marked(patched, "//", "kernels")
    required = [
        "constexpr int V9_Q6_COAL_ROW_BYTES = V9_WARPS * 13 * 16;",
        "static_assert(V9_Q6_COAL_ROW_BYTES == 4160",
        "static_assert(V9_Q6_COAL_ROW_BYTES == V9_ROW_Q6_BYTES",
        "__shared__ uint4 s_q6_pk[V9_WARPS][13];",
        "hier_v9_q6_coal_tx_row(",
        "hier_v9_q6_coal_rx_row(",
        "hier_v9_h1_int6_coal_post_collapse(",
        "hier_v9_h1_int6_t2_post_collapse(",
        "st_cg_16(&reinterpret_cast<uint4*>(h_row)[warp * 13 + lane], pk4);",
        "s_row[lane] = reinterpret_cast<const uint4*>(p_row)[warp * 13 + lane];",
        "reinterpret_cast<const uint2*>(s_row)[qgrp * 3 + qsub]",
        "reinterpret_cast<const __half*>(s_row + 12)[qgrp]",
        "const uint32_t gen = seq_h12[b] + 1u;",
        "h1_fd_ch0[p][b][0]",
        "h1_fd_ch1[p][b][0]",
        "h1_fd_ch0[p][b][1]",
        "h1_fd_ch1[p][b][1]",
        "st_rel(&mf0->v, gen);",
        "st_rel(&mf1->v, gen);",
        "spin_eq(&pf0->v, gen, spin_cycles)",
        "spin_eq(&pf1->v, gen, spin_cycles)",
        "record_err(mhh, rank, gen);",
        "advance_seq_all(seq_h12, b, nb, tid, gen);",
        "hier_v9_sublayer<kFinalize>",
        "hier_v9_epilogue(",
        "hier_v9_q6_dequant(",
        "const int my_cnt_b = (my_hi > my_lo) ? (my_hi - my_lo) : 0;",
        "const int t0_cnt = (my_cnt_b + 1) / 2;",
    ]
    for item in required:
        assert item in kernels, f"kernel region missing: {item!r}"
        checks += 1

    # T2 pipeline must share plain monotonic `gen` with legacy (no bit-31 wrap
    # aliasing via t2_gen).
    t2_idx = kernels.index("hier_v9_h1_int6_t2_post_collapse(")
    t2_src = kernels[t2_idx:]
    assert "0x80000000u" not in t2_src, (
        "t2 kernel must not use 0x80000000u bit-31 isolation"
    )
    assert "t2_gen" not in t2_src, "t2 kernel must not reference t2_gen"
    assert "const uint32_t gen = seq_h12[b] + 1u;" in t2_src
    for item in (
        "Flag* mf0 = is_ch0 ? &mhh->h1_fd_ch0[p][b][0]\n"
        "                       : &mhh->h1_fd_ch1[p][b][0];\n"
        "    st_rel(&mf0->v, gen);",
        "Flag* mf1 = is_ch0 ? &mhh->h1_fd_ch0[p][b][1]\n"
        "                       : &mhh->h1_fd_ch1[p][b][1];\n"
        "    Flag* pf0 = is_ch0 ? &phh->h1_fd_ch0[p][b][0]\n"
        "                       : &phh->h1_fd_ch1[p][b][0];\n"
        "    st_rel(&mf1->v, gen);\n"
        "    if (spin_eq(&pf0->v, gen, spin_cycles)) aborted = 1;",
        "Flag* pf1 = is_ch0 ? &phh->h1_fd_ch0[p][b][1]\n"
        "                       : &phh->h1_fd_ch1[p][b][1];\n"
        "    if (spin_eq(&pf1->v, gen, spin_cycles)) aborted = 1;",
    ):
        assert item in t2_src, f"t2 plain-gen signal/wait missing: {item!r}"
        checks += 1
    checks += 2

    assert kernels.count("__launch_bounds__(V9_UNITS, 1)") == 2
    checks += 1
    assert kernels.count("__shared__ uint4 s_q6_pk[V9_WARPS][13];") == 2
    checks += 1
    # New kernels must be 16 B only; no fragmented st_cg_8/4/2.
    assert re.search(r"\bst_cg_(?:8|4|2)\b", kernels) is None, (
        "fragmented st_cg_8/4/2 found in coal/t2 kernels"
    )
    checks += 1
    assert kernels.count('asm volatile("st.global.cg.v4.u32') == 0, (
        "kernel region must call st_cg_16 helper, not hand-roll stores"
    )
    checks += 1
    # RX load must be regular cached uint4 (no ld.global.cg).
    assert "ld.global.cg" not in kernels
    assert "ld.acquire" not in kernels.split("hier_v9_q6_coal_rx_row")[1]
    checks += 2
    # TX coalescing: 13-lane single burst after __syncwarp.
    tx_start = kernels.index("uint2 hier_v9_q6_coal_tx_row(")
    tx_end = kernels.index("void hier_v9_q6_coal_rx_row(", tx_start)
    tx = kernels[tx_start:tx_end]
    assert tx.count("st_cg_16") == 1
    assert "__syncwarp();" in tx
    assert "if (lane < 13)" in tx
    assert "st_cg_16" not in tx[:tx.index("__syncwarp();")]
    assert tx.count("__syncwarp();") >= 2
    checks += 4
    # RX helper: cached load on lane < 13, SMEM lookup, syncwarp, dequant.
    rx_start = tx_end
    rx_end = kernels.index("template <bool kFinalize>\n__global__", rx_start)
    rx = kernels[rx_start:rx_end]
    assert "if (lane < 13)" in rx
    assert "reinterpret_cast<const uint4*>(p_row)[warp * 13 + lane]" in rx
    assert "ld.global.cg" not in rx
    assert "__syncwarp();" in rx
    assert "st_cg_16(&dst_out[r * V9_UNITS + u], tv);" in rx
    checks += 5

    # Full unroll over V9_MAX_PER_BLOCK for every qlo/qhi_sc access.
    loop_pat = "for (int t = 0; t < V9_MAX_PER_BLOCK; ++t)"
    n_loops = kernels.count(loop_pat)
    assert n_loops == 6, f"expected 6 unrolled V9_MAX_PER_BLOCK loops, got {n_loops}"
    lines = kernels.splitlines()
    for li, line in enumerate(lines):
        if loop_pat in line:
            prev = li - 1
            while prev >= 0 and not lines[prev].strip():
                prev -= 1
            assert prev >= 0 and lines[prev].strip() == "#pragma unroll", (
                f"loop missing #pragma unroll at kernel line {li}"
            )
    checks += 1
    for arr in ("qlo", "qhi_sc"):
        idxs = re.findall(rf"\b{arr}\[([^\]]+)\]", kernels)
        assert idxs, f"no {arr}[...] accesses found"
        # array declarations use V9_MAX_PER_BLOCK; all others must be constant t.
        assert all(ix == "V9_MAX_PER_BLOCK" or ix == "t" for ix in idxs), (
            f"dynamic {arr}[...] index detected: {sorted(set(idxs))}"
        )
    assert kernels.count("uint32_t qlo[V9_MAX_PER_BLOCK];") == 1
    assert kernels.count("uint32_t qhi_sc[V9_MAX_PER_BLOCK];") == 1
    assert kernels.count("__shared__ uint2 s_qsave[V9_MAX_PER_BLOCK][V9_UNITS];") == 1
    checks += 3
    # T2 tile conditions must be both branches of the two tile loops.
    assert kernels.count("if (t < t0_cnt)") == 2, (
        f"expected 2 Tile-0 loops, got {kernels.count('if (t < t0_cnt)')}"
    )
    assert kernels.count("if (t >= t0_cnt && t < my_cnt_b)") == 2
    checks += 1
    # Symmetric abort/advance counts (coal 3 aborts + final; t2 4 + final).
    assert kernels.count("advance_seq_all(seq_h12, b, nb, tid, gen);") == 9
    assert kernels.count("record_err(mhh, rank, gen);") == 7
    checks += 2

    # Launcher checks + kQMode 4/5 extension.
    lchecks = _extract_marked(patched, "//", "launch_checks")
    for item in (
        "if constexpr (kQMode == 4 || kQMode == 5)",
        "TORCH_CHECK(rows <= hiernv12::V9_CAPACITY",
        "V9_Q6_COAL_ROW_BYTES <= h1_slot_bytes",
        "V9_ROW_Q6_BYTES <= h1_slot_bytes",
        "V9_MAX_PER_BLOCK",
        "constexpr int64_t kRowQ =",
        "(kQMode == 4 || kQMode == 5) ? hiernv12::V9_Q6_COAL_ROW_BYTES :",
        "(kQMode == 1) ? hiernv12::V9_ROW_Q_BYTES :",
        "(kQMode == 2) ? hiernv12::V9_ROW_Q6_BYTES :",
        "(kQMode == 3) ? hiernv12::V9_ROW_Q4_BYTES :",
    ):
        assert item in lchecks, f"launch_checks missing: {item!r}"
        checks += 1
    lbranches = _extract_marked(patched, "//", "launch_branches")
    for item in (
        "else if constexpr (kQMode == 4)",
        "hier_v9_h1_int6_coal_post_collapse<kFinalize>",
        "else if constexpr (kQMode == 5)",
        "hier_v9_h1_int6_t2_post_collapse<kFinalize>",
        "<<<nb, hiernv12::V9_UNITS, 0, stream>>>",
    ):
        assert item in lbranches, f"launch_branches missing: {item!r}"
        checks += 1
    assert lbranches.count("<<<nb, hiernv12::V9_UNITS, 0, stream>>>") == 2
    checks += 1

    launchers = _extract_marked(patched, "//", "launchers")
    entries = (
        ("launch_v9_h1_int6_coal_post_collapse", 4, 21),
        ("launch_v9_h1_int6_coal_finalize_post_collapse", 4, 23),
        ("launch_v9_h1_int6_t2_post_collapse", 5, 21),
        ("launch_v9_h1_int6_t2_finalize_post_collapse", 5, 23),
    )
    for name, qmode, nargs in entries:
        sig = f"void {name}("
        assert sig in launchers, f"missing entry: {name}"
        got = count_args(launchers, sig)
        assert got == nargs, f"{name} args={got} != {nargs}"
        expected_launch = f"hier_v9_launch<{'true' if 'finalize' in name else 'false'}, {qmode}>"
        assert expected_launch in launchers, f"{name} missing {expected_launch}"
        checks += 2

    pybind = _extract_marked(patched, "//", "pybind")
    pybind_names = re.findall(r'm\.def\("(launch_v9_h1_int6_[^"]+)"', pybind)
    assert set(pybind_names) == {e[0] for e in entries}, (
        f"pybind names mismatch: {pybind_names}"
    )
    for name, _, _ in entries:
        assert f"&{name});" in pybind
        checks += 1
    checks += 1

    # Python env gates and dispatch names match pybind.
    init_env = _extract_marked(patched, "#", "init_env")
    for item in (
        'VLLM_HIER_V9_INT6_COALESCED", True',
        'VLLM_HIER_V9_INT6_COALESCED_T2", False',
        'VLLM_HIER_V9_INT6_T2_MIN_ROWS", "128"',
        "self.hier_v9_int6_coalesced =",
        "self.hier_v9_int6_coalesced_t2 =",
        "self.hier_v9_int6_t2_min_rows = max(1, min(192, _v9_coal_t2_min))",
        "try:",
        "except (TypeError, ValueError):",
        "logger.info_once(",
    ):
        assert item in init_env, f"init_env missing: {item!r}"
        checks += 1
    adapter_env = _extract_marked(patched, "#", "adapter_env")
    for item in (
        "self.v9_int6_coalesced =",
        "self.v9_int6_coalesced_t2 =",
        "self.v9_int6_t2_min_rows =",
    ):
        assert item in adapter_env, f"adapter_env missing: {item!r}"
        checks += 1
    gate = _extract_marked(patched, "#", "v9_coal_gate")
    for item in (
        "family != 1",
        'not locals().get("_fd_active", False)',
        '_coal_ar_dt == "int6" or (_coal_ar_dt == "fp4_moe" and not finalize)',
        "hier_v9_int6_coalesced_t2",
        "hier_v9_int6_coalesced",
        "hier_v9_int6_t2_min_rows",
        "if _coal_t2 and int(rows) >= _coal_t2_min:",
        "elif _coal_on:",
    ):
        assert item in gate, f"v9_coal_gate missing: {item!r}"
        checks += 1
    py_caller_names = set(
        re.findall(r"self\.mod\.(launch_v9_h1_int6_[A-Za-z0-9_]+)", gate)
    )
    assert py_caller_names == set(pybind_names), (
        f"Python caller names {py_caller_names} != pybind {set(pybind_names)}"
    )
    checks += 1

    # Python AST parity: base tail unchanged and dispatch call arity intact.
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
    assert count_args(launchers, "void launch_v9_h1_int6_coal_post_collapse(") == 1 + tail_len
    assert count_args(
        launchers, "void launch_v9_h1_int6_coal_finalize_post_collapse("
    ) == 3 + tail_len
    checks += 2

    assert len(list(re.finditer(
        r"^(?:[ \t]*)(?:#|//)[ \t]*(?:>>>|<<<) " + TAG + r":[A-Za-z0-9_]+ (?:BEGIN|END)$",
        patched, re.MULTILINE,
    ))) == 2 * 8
    checks += 1
    return checks


# ---------------------------------------------------------------------------
# CPU bit-exact wire + 4-rank protocol simulation
# ---------------------------------------------------------------------------
def t2_schedule_checks() -> int:
    checks = 0
    for rows in (7, 48, 63, 64, 96, 127, 128, 160, 191, 192):
        m_ch0 = (rows + 1) // 2
        m_ch1 = rows - m_ch0
        nb = min(max(m_ch0, m_ch1), MAX_BLOCKS)
        assert 1 <= nb <= MAX_BLOCKS
        sched = {}
        for rank in range(4):
            is_ch0 = rank & 1
            my_cnt = (rows - m_ch0) if is_ch0 else m_ch0
            my_base = m_ch0 if is_ch0 else 0
            my_per = (my_cnt + nb - 1) // nb
            order = []
            per_block = []
            for b in range(nb):
                my_lo = b * my_per
                my_hi = min(my_lo + my_per, my_cnt)
                cnt = max(0, my_hi - my_lo)
                t0 = (cnt + 1) // 2
                tile0 = [my_base + my_lo + t for t in range(V9_MAX_PER_BLOCK)
                         if t < t0]
                tile1 = [my_base + my_lo + t for t in range(V9_MAX_PER_BLOCK)
                         if t >= t0 and t < cnt]
                assert len(tile0) == min(t0, cnt)
                assert len(tile1) == cnt - len(tile0)
                assert not (set(tile0) & set(tile1))
                expected = set(range(my_base + my_lo, my_base + my_hi))
                assert set(tile0 + tile1) == expected, (
                    f"rows={rows} rank={rank} b={b}: tile coverage mismatch"
                )
                order.extend(tile0)
                order.extend(tile1)
                per_block.append((tile0, tile1))
            my_rows = list(range(my_base, my_base + my_cnt))
            assert sorted(order) == sorted(my_rows), (
                f"rows={rows} rank={rank}: schedule not a permutation"
            )
            sched[rank] = (order, my_rows, per_block)
        assert sched[0] == sched[2], f"rows={rows}: rank0/rank2 t2 schedule differ"
        assert sched[1] == sched[3], f"rows={rows}: rank1/rank3 t2 schedule differ"
        checks += 1
    print(
        "[cpu] T=2 tile schedule passed: all M in "
        "{7,48,63,64,96,127,128,160,191,192}, exact Tile0/Tile1 coverage, "
        "cross-island peer schedules identical"
    )
    return checks


def _make_case_inputs(rows: int, seed: int, k_finalize: bool, outlier: bool):
    rng = np.random.default_rng(seed)
    subs = []
    for r in range(4):
        if not k_finalize:
            x = (rng.standard_normal(
                (rows, V9_UNITS, 8), dtype=np.float32) * 0.25).astype(np.float32)
            if outlier:
                x[0, :, :] = 1.0e8
                x[1, :, :] = -1.0e8
            v = bf16_round(x)
        else:
            shared = (rng.standard_normal(
                (rows, V9_UNITS, 8), dtype=np.float32) * 0.25).astype(np.float32)
            rw = rng.random((rows, TOPK), dtype=np.float32)
            rw = (rw / rw.sum(axis=1, keepdims=True)).astype(np.float32)
            routes = (rng.standard_normal(
                (rows, TOPK, V9_UNITS, 8), dtype=np.float32) * 0.25
            ).astype(np.float32)
            acc = (routes[:, 0, :, :] * rw[:, 0, None, None]).astype(np.float32)
            for k in range(1, TOPK):
                acc = (routes[:, k, :, :] * rw[:, k, None, None] + acc).astype(
                    np.float32
                )
            v = bf16_round(acc + shared)
            if outlier:
                v[0, :, :] = bf16_round(np.full(
                    (V9_UNITS, 8), 1.0e8, dtype=np.float32))
                v[1, :, :] = bf16_round(np.full(
                    (V9_UNITS, 8), -1.0e8, dtype=np.float32))
        subs.append(v.astype(np.float32))
    residual_u16 = f32_to_bf16_u16(
        (rng.standard_normal((rows, HC, H), dtype=np.float32) * 0.5)
    )
    post = (rng.standard_normal((rows, HC), dtype=np.float32) * 0.5)
    comb = (rng.standard_normal((rows, HC, HC), dtype=np.float32) * 0.25)
    pre = (rng.standard_normal((rows, HC), dtype=np.float32) * 0.5)
    weight_u16 = f32_to_bf16_u16(
        (rng.standard_normal((H,), dtype=np.float32) * 0.5 + 1.0)
    )
    return subs, residual_u16, post.astype(np.float32), comb.astype(
        np.float32), pre.astype(np.float32), weight_u16


def _decode_both(f):
    leg_words, coal_words, sc_u16 = encode_q6_wire(f)
    leg_deq, leg_sc = decode_q6_wire("legacy", leg_words)
    coal_deq, coal_sc = decode_q6_wire("coal", coal_words)
    assert np.array_equal(coal_sc, sc_u16), "coal scale layout roundtrip failed"
    assert np.array_equal(leg_sc, sc_u16), "legacy scale roundtrip failed"
    assert np.array_equal(
        f32_to_bf16_u16(coal_deq), f32_to_bf16_u16(leg_deq)
    ), "coal decode differs bitwise from legacy"
    md = max_abs_diff(coal_deq, leg_deq)
    assert md == 0.0, f"coal vs legacy dequant max_diff={md}"
    return leg_deq, coal_deq, md


def wire_protocol_checks() -> int:
    sizes = (7, 48, 63, 64, 96, 127, 128, 160, 191, 192)
    checks = 0
    total_out_max_diff = 0.0
    for rows in sizes:
        # Tile schedule permutation must preserve bit-exact outputs.
        for k_finalize in (False, True):
            for outlier in ((False, True) if rows in (64, 128) else (False,)):
                seed = 5000 + rows * 17 + (1000 if k_finalize else 0) + (
                    77 if outlier else 0
                )
                (
                    subs, residual_u16, post, comb, pre, weight_u16,
                ) = _make_case_inputs(rows, seed, k_finalize, outlier)
                f0 = (subs[0] + subs[1]).astype(np.float32)
                f1 = (subs[2] + subs[3]).astype(np.float32)
                leg0, coal0, md0 = _decode_both(f0)
                leg1, coal1, md1 = _decode_both(f1)
                assert np.isfinite(coal0).all() and np.isfinite(coal1).all(), (
                    f"M={rows} fin={k_finalize} outlier={outlier}: non-finite "
                    f"coal dequant"
                )
                assert np.isfinite(leg0).all() and np.isfinite(leg1).all()
                # Deterministic island order, both arrangements bit-identical.
                tv_leg_i0 = bf16_round((leg0 + leg1).astype(np.float32))
                tv_leg_i1 = bf16_round((leg1 + leg0).astype(np.float32))
                tv_coal_i0 = bf16_round((coal0 + coal1).astype(np.float32))
                tv_coal_i1 = bf16_round((coal1 + coal0).astype(np.float32))
                assert np.array_equal(
                    f32_to_bf16_u16(tv_leg_i0), f32_to_bf16_u16(tv_leg_i1)
                ), "island order not bit-identical (legacy)"
                assert np.array_equal(
                    f32_to_bf16_u16(tv_coal_i0), f32_to_bf16_u16(tv_coal_i1)
                ), "island order not bit-identical (coal)"
                tv_md = max_abs_diff(tv_coal_i0, tv_leg_i0)
                assert tv_md == 0.0
                assert np.array_equal(
                    f32_to_bf16_u16(tv_coal_i0), f32_to_bf16_u16(tv_leg_i0)
                )
                if outlier:
                    assert np.isfinite(tv_coal_i0).all(), "outlier tv non-finite"
                # T=2 schedule row permutation through coal codec matches legacy.
                for rank in (0, 1):
                    order, my_rows, _ = t2_schedule_checks_rank(rows, rank)
                    f0_t = f0[order]
                    f1_t = f1[order]
                    _leg0_t, coal0_t, _ = _decode_both(f0_t)
                    _leg1_t, coal1_t, _ = _decode_both(f1_t)
                    tv_t = bf16_round((coal0_t + coal1_t).astype(np.float32))
                    assert np.array_equal(
                        f32_to_bf16_u16(tv_t),
                        f32_to_bf16_u16(tv_leg_i0[order]),
                    ), f"M={rows} rank={rank}: T=2 schedule output differs"
                    assert max_abs_diff(tv_t, tv_leg_i0[order]) == 0.0
                # Epilogue + 4-rank bd.
                leg_streams, leg_li = sim_epilogue(
                    tv_leg_i0, residual_u16, post, comb, pre, weight_u16
                )
                coal_streams, coal_li = sim_epilogue(
                    tv_coal_i0, residual_u16, post, comb, pre, weight_u16
                )
                out_md = max(
                    max_abs_diff(
                        bf16_u16_to_f32(coal_streams),
                        bf16_u16_to_f32(leg_streams),
                    ),
                    max_abs_diff(
                        bf16_u16_to_f32(coal_li),
                        bf16_u16_to_f32(leg_li),
                    ),
                )
                assert out_md == 0.0, f"coal output max_diff={out_md}"
                assert np.array_equal(coal_streams, leg_streams)
                assert np.array_equal(coal_li, leg_li)
                total_out_max_diff = max(
                    total_out_max_diff, md0, md1, tv_md, out_md
                )
                streams_f = bf16_u16_to_f32(coal_streams)
                li_f = bf16_u16_to_f32(coal_li)
                if outlier:
                    assert np.isfinite(streams_f).all(), (
                        "outlier streams non-finite"
                    )
                    assert np.isfinite(li_f).all(), (
                        "outlier layer_input non-finite"
                    )
                # 4-rank bit-difference: all ranks see identical island sums,
                # deterministic island order, identical epilogue inputs.
                rank_tv = [tv_coal_i0, tv_coal_i0, tv_coal_i1, tv_coal_i1]
                rank_outs = [
                    sim_epilogue(
                        rank_tv[r], residual_u16, post, comb, pre, weight_u16
                    )
                    for r in range(4)
                ]
                bd = 0
                for r in range(1, 4):
                    if not np.array_equal(rank_outs[0][0], rank_outs[r][0]):
                        bd += int(np.count_nonzero(
                            rank_outs[0][0] != rank_outs[r][0]))
                    if not np.array_equal(rank_outs[0][1], rank_outs[r][1]):
                        bd += int(np.count_nonzero(
                            rank_outs[0][1] != rank_outs[r][1]))
                assert bd == 0, f"M={rows}: 4-rank bd={bd}"
                checks += 1
                if outlier:
                    print(
                        f"  [cpu] |v|=1e8 M={rows} kFinalize={k_finalize}: "
                        f"finite, zero-NaN, max_diff={total_out_max_diff:.1f}, "
                        f"4-rank bd=0"
                    )
            # schedule structure per M/flag
            checks += 1
    assert total_out_max_diff == 0.0
    print(
        f"[cpu] wire/Python 4-rank simulation passed: {checks} M/kFinalize "
        f"cases, int6_coal/int6_t2 vs legacy max_diff={total_out_max_diff:.1f}"
    )
    return checks


def t2_schedule_checks_rank(rows: int, rank: int):
    m_ch0 = (rows + 1) // 2
    m_ch1 = rows - m_ch0
    nb = min(max(m_ch0, m_ch1), MAX_BLOCKS)
    is_ch0 = rank & 1
    my_cnt = (rows - m_ch0) if is_ch0 else m_ch0
    my_base = m_ch0 if is_ch0 else 0
    my_per = (my_cnt + nb - 1) // nb
    order = []
    for b in range(nb):
        my_lo = b * my_per
        my_hi = min(my_lo + my_per, my_cnt)
        cnt = max(0, my_hi - my_lo)
        t0 = (cnt + 1) // 2
        for t in range(V9_MAX_PER_BLOCK):
            if t < t0:
                order.append(my_base + my_lo + t)
        for t in range(V9_MAX_PER_BLOCK):
            if t >= t0 and t < cnt:
                order.append(my_base + my_lo + t)
    my_rows = list(range(my_base, my_base + my_cnt))
    return order, my_rows, nb


def cpu_selftest(overlays_dir: str | None) -> int:
    n_p, base, patched = patcher_checks(overlays_dir)
    n_s = static_checks(base, patched)
    n_t = t2_schedule_checks()
    n_w = wire_protocol_checks()
    print(
        f"[PASS] HIER_V9_COAL CPU selftest: patcher={n_p} groups, "
        f"static={n_s} checks, tile_schedule={n_t} checks, "
        f"wire_sim={n_w} checks"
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
    os.environ["VLLM_HIER_V9_FLAT_INT6"] = "0"
    os.environ["VLLM_HIER_V9_INT6_COALESCED"] = "1"
    os.environ["VLLM_HIER_V9_INT6_COALESCED_T2"] = "0"
    os.environ["VLLM_HIER_V9_INT6_T2_MIN_ROWS"] = "128"
    os.environ["VLLM_HIER_V9_INT6_FD"] = "0"
    os.environ["VLLM_HIER_AG_H1"] = "1"
    os.environ["VLLM_HIER_AG_H1_MAX"] = "131072"
    os.environ["VLLM_HIER_AG_H1_BLOCKS"] = "16"

    host_file = resolve_overlay(overlays_dir)
    host_text = host_file.read_text(encoding="utf-8")
    if f">>> {TAG}:kernels BEGIN" not in host_text:
        raise SystemExit(
            f"{host_file} is not patched with {TAG}; run "
            f"{Path(__file__).resolve().parent.name}/patch_v080_hier_v9_coalesced.py --cpu-selftest first"
        )
    sys.path.insert(0, str(host_file.parent))
    import host_shm_all_reduce as hs

    if not dist.is_initialized():
        dist.init_process_group("gloo", rank=rank, world_size=world)
    # JIT compile via torch.utils.cpp_extension.load (nvcc, sm_80).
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
        "launch_v9_h1_int6_coal_post_collapse",
        "launch_v9_h1_int6_coal_finalize_post_collapse",
        "launch_v9_h1_int6_t2_post_collapse",
        "launch_v9_h1_int6_t2_finalize_post_collapse",
    ):
        assert hasattr(ar.mod, name), f"missing pybind entry: {name}"
    for attr in (
        "hier_v9_int6_coalesced",
        "hier_v9_int6_coalesced_t2",
        "hier_v9_int6_t2_min_rows",
    ):
        assert hasattr(ar, attr), f"missing env attribute: {attr}"
    assert ar.hier_v9_int6_coalesced is True
    assert ar.hier_v9_int6_coalesced_t2 is False
    assert ar.hier_v9_int6_t2_min_rows == 128
    adapter = ar.as_ampere_all_reduce()
    assert hasattr(adapter, "v9_int6_coalesced")
    print0(
        f"[gpu] HIER_V9_COAL ready: h1_slot={ar.hier_h1_slot_bytes} B, "
        f"coal={ar.hier_v9_int6_coalesced}, t2={ar.hier_v9_int6_coalesced_t2}, "
        f"t2_min={ar.hier_v9_int6_t2_min_rows}"
    )

    def set_mode(mode: str) -> None:
        if mode == "legacy":
            ar.hier_v9_int6_coalesced = False
            ar.hier_v9_int6_coalesced_t2 = False
        elif mode == "coal":
            ar.hier_v9_int6_coalesced = True
            ar.hier_v9_int6_coalesced_t2 = False
        elif mode == "t2":
            ar.hier_v9_int6_coalesced = True
            ar.hier_v9_int6_coalesced_t2 = True
            ar.hier_v9_int6_t2_min_rows = 1
        else:
            raise ValueError(mode)
        ar._hier_v9_ar_dtype = "int6"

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

    def run_post(adapter_obj, x, residual, post_mix, comb_mix, pre_mix, weight):
        return adapter_obj.post_collapse(
            x, residual, post_mix, comb_mix, pre_mix, weight, NORM_EPS, True
        )

    def run_finalize(adapter_obj, routes, rw, shared, residual, post_mix,
                     comb_mix, pre_mix, weight):
        return adapter_obj.finalize_post_collapse(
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

    # ---- Tier-1: bit-exactness vs legacy for coal + t2 ------------------
    print0(
        "[gpu] Tier-1 bit-exact vs legacy for int6_coal + int6_t2 "
        "(post + finalize, bd=0, |v|=1e8 finite)"
    )
    sizes = (7, 16, 48, 63, 64, 96, 127, 128, 160, 191, 192)
    for rows in sizes:
        inp = make_inputs(rows, 1000 + rows)
        x, residual, post_mix, comb_mix, pre_mix, weight, routes, rw, shared = inp
        ref_post = {}
        ref_fin = {}
        for mode in ("legacy", "coal", "t2"):
            set_mode(mode)
            out_p = run_post(
                adapter, x, residual, post_mix, comb_mix, pre_mix, weight
            )
            out_f = run_finalize(
                adapter, routes, rw, shared, residual, post_mix, comb_mix,
                pre_mix, weight,
            )
            torch.cuda.synchronize()
            assert all(torch.isfinite(t).all() for t in out_p)
            assert all(torch.isfinite(t).all() for t in out_f)
            ref_post[mode] = out_p
            ref_fin[mode] = out_f
        for mode in ("coal", "t2"):
            check_equal_outputs(
                ref_post[mode], ref_post["legacy"], f"M={rows} post {mode}"
            )
            check_equal_outputs(
                ref_fin[mode], ref_fin["legacy"], f"M={rows} fin {mode}"
            )
        assert not any(ar.error_flags()), f"M={rows}: {ar.error_flags()}"
        if rank == 0:
            print(f"  [gpu] M={rows:3d}: post+fin legacy==coal==t2 max_diff=0 bd=0")

    # Outlier |v| = 1e8 for both kFinalize variants and both modes.
    for rows in (64, 128):
        x, residual, post_mix, comb_mix, pre_mix, weight, routes, rw, shared = (
            make_inputs(rows, 1500 + rows)
        )
        x_o = x.clone()
        x_o[0, :] = 1.0e8
        x_o[1, :] = -1.0e8
        sh_o = shared.clone()
        sh_o[0, :] = 1.0e8
        sh_o[1, :] = -1.0e8
        refs = {}
        for mode in ("legacy", "coal", "t2"):
            set_mode(mode)
            op = run_post(
                adapter, x_o, residual, post_mix, comb_mix, pre_mix, weight
            )
            of = run_finalize(
                adapter, routes, rw, sh_o, residual, post_mix, comb_mix,
                pre_mix, weight,
            )
            torch.cuda.synchronize()
            assert all(torch.isfinite(t).all() for t in op), (
                f"outlier post M={rows} {mode} non-finite"
            )
            assert all(torch.isfinite(t).all() for t in of), (
                f"outlier fin M={rows} {mode} non-finite"
            )
            refs[mode] = (op, of)
        for mode in ("coal", "t2"):
            check_equal_outputs(
                refs[mode][0], refs["legacy"][0],
                f"outlier M={rows} post {mode}",
            )
            check_equal_outputs(
                refs[mode][1], refs["legacy"][1],
                f"outlier M={rows} fin {mode}",
            )
        assert not any(ar.error_flags())
        if rank == 0:
            print(f"  [gpu] outlier |v|=1e8 M={rows}: finite, zero-NaN, bd=0")

    # ---- Tier-2: 40x stagger interleaving -------------------------------
    print0(
        "[gpu] Tier-2 40x stagger: legacy <-> int6_coal <-> int6_t2 <-> "
        "H1 <-> ag_h1"
    )
    rows_p, seed_p = 64, 2100
    inp_p = make_inputs(rows_p, seed_p)
    x_p, residual_p, post_p, comb_p, pre_p, weight_p = inp_p[:6]
    rows_f, seed_f = 96, 2200
    inp_f = make_inputs(rows_f, seed_f)
    _, residual_f, post_f, comb_f, pre_f, weight_f, routes_f, rw_f, shared_f = inp_f
    h1 = torch.full(
        (16, H), float(rank + 1), dtype=torch.bfloat16, device=device
    )
    h1_fd = torch.full(
        (160, H), float(rank + 1), dtype=torch.bfloat16, device=device
    )
    ag_rows, ag_cols = 48, 512
    g_ag = torch.Generator(device="cpu").manual_seed(2300 + rank)
    ag_cpu = torch.randint(
        -2**30, 2**30, (ag_rows, ag_cols), generator=g_ag, dtype=torch.int32
    )
    ag_dev = ag_cpu.to(device)
    ag_parts = [torch.empty_like(ag_cpu) for _ in range(world)]
    dist.all_gather(ag_parts, ag_cpu)
    ag_ref = torch.stack(ag_parts, dim=0)
    big_side = torch.randn(512, 512, dtype=torch.bfloat16, device=device)

    first = {}
    for mode in ("legacy", "coal", "t2"):
        set_mode(mode)
        first[mode] = (
            ar.host_ar_post_collapse(
                x_p, residual_p, post_p, comb_p, pre_p, weight_p,
                NORM_EPS, True,
            ),
            ar.host_ar_finalize_post_collapse(
                routes_f, rw_f, shared_f, residual_f, post_f, comb_f, pre_f,
                weight_f, NORM_EPS, True,
            ),
        )
    first_h1 = ar.host_all_reduce(h1)
    first_h1_fd = ar.host_all_reduce(h1_fd)
    first_ag = ar.host_all_gather(ag_dev)
    torch.cuda.synchronize()
    for mode in ("coal", "t2"):
        check_equal_outputs(
            first[mode][0], first["legacy"][0], f"stagger first post {mode}"
        )
        check_equal_outputs(
            first[mode][1], first["legacy"][1], f"stagger first fin {mode}"
        )
    assert torch.equal(first_ag.cpu(), ag_ref)
    for it in range(40):
        if (it + rank) % 2 == 0:
            _ = torch.matmul(big_side, big_side)
        for mode in ("legacy", "coal", "t2"):
            set_mode(mode)
            op = ar.host_ar_post_collapse(
                x_p, residual_p, post_p, comb_p, pre_p, weight_p,
                NORM_EPS, True,
            )
            of = ar.host_ar_finalize_post_collapse(
                routes_f, rw_f, shared_f, residual_f, post_f, comb_f, pre_f,
                weight_f, NORM_EPS, True,
            )
            torch.cuda.synchronize()
            assert torch.equal(op[0], first[mode][0][0]) and torch.equal(
                op[1], first[mode][0][1]
            ), f"stagger iter={it} {mode} post changed"
            assert torch.equal(of[0], first[mode][1][0]) and torch.equal(
                of[1], first[mode][1][1]
            ), f"stagger iter={it} {mode} fin changed"
        h1_out = ar.host_all_reduce(h1)
        h1_fd_out = ar.host_all_reduce(h1_fd)
        ag_out = ar.host_all_gather(ag_dev)
        torch.cuda.synchronize()
        assert torch.equal(h1_out, first_h1), f"stagger iter={it} H1 changed"
        assert torch.equal(h1_fd_out, first_h1_fd), (
            f"stagger iter={it} H1_INT8_FD changed"
        )
        assert (h1_out.float() - 10.0).abs().max().item() < 0.25
        assert (h1_fd_out.float() - 10.0).abs().max().item() < 0.25
        assert torch.equal(ag_out.cpu(), ag_ref), (
            f"stagger iter={it} ag_h1 payload changed"
        )
        assert not any(ar.error_flags()), (
            f"stagger iter={it}: flags={ar.error_flags()}"
        )
    assert bd_hash(first["coal"][0][0]) == 0
    assert bd_hash(first["t2"][1][1]) == 0
    if rank == 0:
        print(
            "  [gpu] 40x stagger interleaving legacy/coal/t2/H1/ag_h1 stable, "
            "bd=0"
        )

    # ---- Tier-2: CUDA graph capture + 40x replay ------------------------
    print0("[gpu] Tier-2 CUDA graph capture + 40x replay interleaving")
    # Warmup all modes before capture.
    for mode in ("legacy", "coal", "t2"):
        set_mode(mode)
        for _ in range(3):
            ar.host_ar_post_collapse(
                x_p, residual_p, post_p, comb_p, pre_p, weight_p,
                NORM_EPS, True,
            )
            ar.host_ar_finalize_post_collapse(
                routes_f, rw_f, shared_f, residual_f, post_f, comb_f, pre_f,
                weight_f, NORM_EPS, True,
            )
    torch.cuda.synchronize()
    dist.barrier()
    eager = {}
    for mode in ("legacy", "coal", "t2"):
        set_mode(mode)
        eager[mode] = (
            ar.host_ar_post_collapse(
                x_p, residual_p, post_p, comb_p, pre_p, weight_p,
                NORM_EPS, True,
            ),
            ar.host_ar_finalize_post_collapse(
                routes_f, rw_f, shared_f, residual_f, post_f, comb_f, pre_f,
                weight_f, NORM_EPS, True,
            ),
        )
    torch.cuda.synchronize()
    dist.barrier()
    graphs = {}
    for mode in ("coal", "t2"):
        set_mode(mode)
        gp = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gp):
            cap_p = ar.host_ar_post_collapse(
                x_p, residual_p, post_p, comb_p, pre_p, weight_p,
                NORM_EPS, True,
            )
        gf = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gf):
            cap_f = ar.host_ar_finalize_post_collapse(
                routes_f, rw_f, shared_f, residual_f, post_f, comb_f, pre_f,
                weight_f, NORM_EPS, True,
            )
        graphs[mode] = (gp, gf, cap_p, cap_f)
    torch.cuda.synchronize()
    dist.barrier()
    for it in range(40):
        for mode in ("coal", "t2"):
            gp, gf, cap_p, cap_f = graphs[mode]
            gp.replay()
            torch.cuda.synchronize()
            assert torch.equal(cap_p[0], eager[mode][0][0]) and torch.equal(
                cap_p[1], eager[mode][0][1]
            ), f"graph {mode} post replay iter={it} differs from eager"
            if it % 2 == 0:
                set_mode("legacy")
                ar.host_ar_post_collapse(
                    x_p, residual_p, post_p, comb_p, pre_p, weight_p,
                    NORM_EPS, True,
                )
                ar.host_all_reduce(h1)
                ar.host_all_gather(ag_dev)
                torch.cuda.synchronize()
            gf.replay()
            torch.cuda.synchronize()
            assert torch.equal(cap_f[0], eager[mode][1][0]) and torch.equal(
                cap_f[1], eager[mode][1][1]
            ), f"graph {mode} fin replay iter={it} differs from eager"
            assert bd_hash(cap_p[0]) == 0 and bd_hash(cap_f[1]) == 0
    seq = [int(v) for v in ar._hier_seq_h12.cpu().tolist()]
    assert len(set(seq)) == 1, f"_hier_seq_h12 not uniform: {seq}"
    assert not any(ar.error_flags()), f"graph replay flags={ar.error_flags()}"
    del graphs
    torch.cuda.synchronize()
    if rank == 0:
        print(
            f"  [gpu] 40x CUDA graph replay coal+t2 post/finalize identical "
            f"to eager, bd=0, seq uniform={seq[0]}"
        )

    # ---- 3-way latency A/B ----------------------------------------------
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

    print0(
        "[gpu] 3-way latency A/B (us/iter, 20 warmup, 100 timed): "
        "legacy vs int6_coal vs int6_t2"
    )
    for M in (16, 48, 64, 96, 128, 160, 192):
        xm, res_m, pm, cm, prm, wm, _, _, _ = make_inputs(M, 3100 + M)
        times = {}
        for mode in ("legacy", "coal", "t2"):
            set_mode(mode)
            times[mode] = bench(
                lambda: ar.host_ar_post_collapse(
                    xm, res_m, pm, cm, prm, wm, NORM_EPS, False
                )
            )
        assert not any(ar.error_flags())
        if rank == 0:
            tl, tc, tt = times["legacy"], times["coal"], times["t2"]
            print(
                f"  [gpu] M={M:3d}: legacy={tl:7.2f} us  "
                f"coal={tc:7.2f} us ({tl / tc if tc > 0 else 0:.3f}x)  "
                f"t2={tt:7.2f} us ({tl / tt if tt > 0 else 0:.3f}x)"
            )

    ar.close()
    dist.barrier()
    if rank == 0:
        print("[PASS] HIER_V9_COAL GPU test complete")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify HIER_V9_COAL coalesced + T=2 v9 collectives"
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
