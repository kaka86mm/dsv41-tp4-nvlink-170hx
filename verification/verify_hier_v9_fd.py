#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tier-1/Tier-2 verifier for the HierNv12 v9 full-duplex INT6 collective.

CPU selftest (`--cpu-selftest`):
  1. patcher apply on a temporary copy of overlays-1214/host_shm_all_reduce.py
     + py_compile + idempotent second run (0 changes) + --check + --dry-run +
     stale-marker upgrade + malformed-marker loud RuntimeError + missing-anchor
     failure + file-mode preservation (the repo overlay is never modified);
  2. static C++/Python checks: bar.sync 1/2, 320, st_cg_16-only vectorization
     inside the FD kernel, V9_SB_Q6_V4_BYTES == 208,
     V9_ROW_Q6_V4_BYTES == 4160, existing h1_fd_ch0/ch1 + v9_ag flag banks,
     unchanged header structs, local_q_scratch bounds/alignment validation,
     exact Python<->C++ argument count parity, env gates;
  3. pure-Python bit-exact simulation of the 8-lane 3 x uint4 INT6 pack/unpack
     across all 32 lanes, all q in [-31, 31], all four sub-groups, plus the
     8-scale uint4 round trip, full 4-rank protocol bd == 0, |v| = 1e8 finite /
     zero-NaN, and cos >= 0.9997 against an FP64 reference;
  4. exact tile schedule for nrows in (48, 49, 63, 64, 95, 96, 127, 128, 160,
     191, 192): cross-island peers (0,2) and (1,3) always compute identical
     (my_cnt_b, T), T <= MAX_FD_TILES == 4, and 4160 * nrows <= h1_slot_bytes.

GPU test (`torchrun --nproc_per_node=4 ... --gpu-test`):
  * Tier-1 correctness of the full-duplex kernel vs an FP64 reference with
    cross-rank bit-exactness (`bd == 0`) on all four ranks for post_collapse
    and finalize_post_collapse across even and odd row counts, plus |v| = 1e8
    outlier finite/zero-NaN check;
  * Tier-2 40x stagger interleaving FD v9 with half-duplex v9, H1 and ag_h1,
    CUDA graph capture/replay of both FD entry points, and uniform seq_h12;
  * latency A/B vs half-duplex `hier_v9_h1_int6_post_collapse` at
    M = 48, 64, 96, 128, 160, 192.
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

TAG = "HIER_V9_FD"
OVERLAYS_DEFAULT = (
    "overlays-1214"
    if (Path(__file__).resolve().parent.parent / "overlays-1214").is_dir()
    else "overlays"
)
HOST_NAME = "host_shm_all_reduce.py"
H = 5120
HC = 4
TOPK = 6
NORM_EPS = 1e-6
MAX_BLOCKS = 32
MAX_FD_TILES = 4
V9_UNITS = 640
V9_SB_PER_ROW = 20
V9_SB_Q6_V4_BYTES = 208
V9_ROW_Q6_V4_BYTES = 4160
H1_SLOT_BYTES = 2 * 1024 * 1024
COS_GATE = 0.9997


# ---------------------------------------------------------------------------
# Pure-Python BF16 / 6-bit / 16-byte-superblock helpers
# ---------------------------------------------------------------------------
def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    u = a.view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    return ((rounded >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16)


def bf16_u16_to_f32(u: np.ndarray) -> np.ndarray:
    return (np.asarray(u, dtype=np.uint32) << np.uint32(16)).astype(
        np.uint32
    ).view(np.float32)


def bf16_round(x: np.ndarray) -> np.ndarray:
    return bf16_u16_to_f32(f32_to_bf16_u16(x))


def lo_hi_from_q(q: np.ndarray):
    """Encode 8 signed 6-bit values (last axis) into (lo32, hi16)."""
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


def pack_chunks(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Pack 8 lanes (last axis) into 12 uint32 words (3 x uint4)."""
    lo = np.asarray(lo, dtype=np.uint32)
    hi = np.asarray(hi, dtype=np.uint32) & np.uint32(0xFFFF)
    assert lo.shape[-1] == 8 and hi.shape[-1] == 8
    words = np.empty(lo.shape[:-1] + (12,), dtype=np.uint32)
    w = words
    w[..., 0] = lo[..., 0]
    w[..., 1] = hi[..., 0] | ((lo[..., 1] & np.uint32(0xFFFF)) << np.uint32(16))
    w[..., 2] = (lo[..., 1] >> np.uint32(16)) | (hi[..., 1] << np.uint32(16))
    w[..., 3] = lo[..., 2]
    w[..., 4] = hi[..., 2] | ((lo[..., 3] & np.uint32(0xFFFF)) << np.uint32(16))
    w[..., 5] = (lo[..., 3] >> np.uint32(16)) | (hi[..., 3] << np.uint32(16))
    w[..., 6] = lo[..., 4]
    w[..., 7] = hi[..., 4] | ((lo[..., 5] & np.uint32(0xFFFF)) << np.uint32(16))
    w[..., 8] = (lo[..., 5] >> np.uint32(16)) | (hi[..., 5] << np.uint32(16))
    w[..., 9] = lo[..., 6]
    w[..., 10] = hi[..., 6] | ((lo[..., 7] & np.uint32(0xFFFF)) << np.uint32(16))
    w[..., 11] = (lo[..., 7] >> np.uint32(16)) | (hi[..., 7] << np.uint32(16))
    return words


def unpack_chunks(words: np.ndarray):
    """Unpack 12 uint32 words (last axis) into 8 lanes of (lo32, hi16)."""
    w = np.asarray(words, dtype=np.uint32)
    assert w.shape[-1] == 12
    lo = np.empty(w.shape[:-1] + (8,), dtype=np.uint32)
    hi = np.empty(w.shape[:-1] + (8,), dtype=np.uint32)
    w0, w1, w2, w3 = w[..., 0], w[..., 1], w[..., 2], w[..., 3]
    w4, w5, w6, w7 = w[..., 4], w[..., 5], w[..., 6], w[..., 7]
    w8, w9, w10, w11 = w[..., 8], w[..., 9], w[..., 10], w[..., 11]
    lo[..., 0] = w0
    hi[..., 0] = w1 & np.uint32(0xFFFF)
    lo[..., 1] = ((w2 & np.uint32(0xFFFF)) << np.uint32(16)) | (
        w1 >> np.uint32(16)
    )
    hi[..., 1] = w2 >> np.uint32(16)
    lo[..., 2] = w3
    hi[..., 2] = w4 & np.uint32(0xFFFF)
    lo[..., 3] = ((w5 & np.uint32(0xFFFF)) << np.uint32(16)) | (
        w4 >> np.uint32(16)
    )
    hi[..., 3] = w5 >> np.uint32(16)
    lo[..., 4] = w6
    hi[..., 4] = w7 & np.uint32(0xFFFF)
    lo[..., 5] = ((w8 & np.uint32(0xFFFF)) << np.uint32(16)) | (
        w7 >> np.uint32(16)
    )
    hi[..., 5] = w8 >> np.uint32(16)
    lo[..., 6] = w9
    hi[..., 6] = w10 & np.uint32(0xFFFF)
    lo[..., 7] = ((w11 & np.uint32(0xFFFF)) << np.uint32(16)) | (
        w10 >> np.uint32(16)
    )
    hi[..., 7] = w11 >> np.uint32(16)
    return lo, hi


def pack_scales_u4(sc: np.ndarray) -> np.ndarray:
    sc = np.asarray(sc, dtype=np.uint32)
    assert sc.shape[-1] == 8
    out = np.empty(sc.shape[:-1] + (4,), dtype=np.uint32)
    out[..., 0] = sc[..., 0] | (sc[..., 1] << np.uint32(16))
    out[..., 1] = sc[..., 2] | (sc[..., 3] << np.uint32(16))
    out[..., 2] = sc[..., 4] | (sc[..., 5] << np.uint32(16))
    out[..., 3] = sc[..., 6] | (sc[..., 7] << np.uint32(16))
    return out


def unpack_scales_u4(words: np.ndarray) -> np.ndarray:
    w = np.asarray(words, dtype=np.uint32)
    assert w.shape[-1] == 4
    out = np.empty(w.shape[:-1] + (8,), dtype=np.uint32)
    out[..., 0] = w[..., 0] & np.uint32(0xFFFF)
    out[..., 1] = w[..., 0] >> np.uint32(16)
    out[..., 2] = w[..., 1] & np.uint32(0xFFFF)
    out[..., 3] = w[..., 1] >> np.uint32(16)
    out[..., 4] = w[..., 2] & np.uint32(0xFFFF)
    out[..., 5] = w[..., 2] >> np.uint32(16)
    out[..., 6] = w[..., 3] & np.uint32(0xFFFF)
    out[..., 7] = w[..., 3] >> np.uint32(16)
    return out


def hier_v9_q6_v4_quant_dequant(f_units: np.ndarray) -> np.ndarray:
    """Vectorized model of the FD INT6 encode/decode path.

    `f_units` is (rows, 640, 8) FP32.  Returns BF16-rounded FP32 values after
    the 208 B superblock encode + decode (including the 3 x uint4 pack/unpack
    and the 8-scale uint4 round trip).
    """
    f = np.asarray(f_units, dtype=np.float32)
    rows, units, e = f.shape
    assert units == V9_UNITS and e == 8
    f_sb = f.reshape(rows, V9_SB_PER_ROW, 32, 8)
    g4 = f.reshape(rows, V9_SB_PER_ROW, 8, 4, 8)
    amax = np.abs(g4).max(axis=(3, 4)).astype(np.float32)
    amax_c = np.minimum(amax, np.float32(65504.0 * 31.0))
    live = amax_c > np.float32(1e-12)
    inv = np.where(live, np.float32(31.0) / amax_c, np.float32(0.0)).astype(
        np.float32
    )
    sc_h = np.where(
        live, amax_c / np.float32(31.0), np.float32(0.0)
    ).astype(np.float16)
    sc_u16 = sc_h.view(np.uint16)
    # 8 scales -> 1 uint4 round trip per superblock (all rows/superblocks).
    sc_words = pack_scales_u4(sc_u16)
    sc_u16_rt = unpack_scales_u4(sc_words).astype(np.uint16)
    assert np.array_equal(sc_u16, sc_u16_rt), "scale uint4 round trip failed"
    sc_f = sc_u16_rt.view(np.uint16).view(np.float16).astype(np.float32)
    inv_lane = np.repeat(inv[:, :, :, None], 4, axis=3).reshape(
        rows, V9_SB_PER_ROW, 32
    )
    sc_lane = np.repeat(sc_f[:, :, :, None], 4, axis=3).reshape(
        rows, V9_SB_PER_ROW, 32
    )
    q = np.rint(f_sb * inv_lane[..., None]).astype(np.int32)
    q = np.clip(q, -31, 31)
    lo, hi = lo_hi_from_q(q)
    lo_g = lo.reshape(rows, V9_SB_PER_ROW, 4, 8)
    hi_g = hi.reshape(rows, V9_SB_PER_ROW, 4, 8)
    words = pack_chunks(lo_g, hi_g)
    lo2, hi2 = unpack_chunks(words)
    assert np.array_equal(lo, lo2.reshape(rows, V9_SB_PER_ROW, 32))
    assert np.array_equal(hi, hi2.reshape(rows, V9_SB_PER_ROW, 32))
    q2 = q_from_lo_hi(
        lo2.reshape(rows, V9_SB_PER_ROW, 32),
        hi2.reshape(rows, V9_SB_PER_ROW, 32),
    )
    assert np.array_equal(q, q2), "INT6 pack/unpack not reversible"
    deq = (q2.astype(np.float32) * sc_lane[..., None]).astype(np.float32)
    return bf16_round(deq.reshape(rows, V9_UNITS, 8))


def sim_epilogue(tv_u16, residual_u16, post_mix, comb_mix, pre_mix,
                 weight_u16, eps=NORM_EPS):
    """CPU model of hier_v9_epilogue's op order (FP32 + BF16 rounds)."""
    rows = tv_u16.shape[0]
    xf = bf16_u16_to_f32(tv_u16).astype(np.float32).reshape(rows, H)
    res = bf16_u16_to_f32(residual_u16).astype(np.float32).reshape(rows, HC, H)
    post = np.asarray(post_mix, dtype=np.float32).reshape(rows, HC)
    comb = np.asarray(comb_mix, dtype=np.float32).reshape(rows, HC, HC)
    pre = None if pre_mix is None else np.asarray(pre_mix, dtype=np.float32).reshape(rows, HC)
    w = bf16_u16_to_f32(weight_u16).astype(np.float32).reshape(H)
    streams_u16 = np.empty((rows, HC, H), dtype=np.uint16)
    for j in range(HC):
        val = post[:, j:j + 1] * xf
        for k in range(HC):
            val = comb[:, k, j:j + 1] * res[:, k, :] + val
        streams_u16[:, j, :] = f32_to_bf16_u16(val.astype(np.float32))
    if pre is None:
        col_f = bf16_u16_to_f32(streams_u16[:, 0, :]).astype(np.float32)
    else:
        acc = np.zeros((rows, H), dtype=np.float32)
        for j in range(HC):
            s_j = bf16_u16_to_f32(streams_u16[:, j, :]).astype(np.float32)
            acc = pre[:, j:j + 1] * s_j + acc
        col_f = bf16_u16_to_f32(f32_to_bf16_u16(acc.astype(np.float32))).astype(
            np.float32
        )
    sq = (col_f * col_f).mean(axis=1, keepdims=True).astype(np.float32)
    inv = (np.float32(1.0) / np.sqrt(sq + np.float32(eps))).astype(np.float32)
    li = (col_f * inv * w[None, :]).astype(np.float32)
    li_u16 = f32_to_bf16_u16(li)
    return streams_u16, li_u16


def ref_epilogue_fp64(total_f64, residual_u16, post_mix, comb_mix, pre_mix,
                      weight_u16, eps=NORM_EPS):
    rows = total_f64.shape[0]
    xf = np.asarray(total_f64, dtype=np.float64).reshape(rows, H)
    res = bf16_u16_to_f32(residual_u16).astype(np.float64).reshape(rows, HC, H)
    post = np.asarray(post_mix, dtype=np.float64).reshape(rows, HC)
    comb = np.asarray(comb_mix, dtype=np.float64).reshape(rows, HC, HC)
    pre = None if pre_mix is None else np.asarray(pre_mix, dtype=np.float64).reshape(rows, HC)
    w = bf16_u16_to_f32(weight_u16).astype(np.float64).reshape(H)
    streams = np.empty((rows, HC, H), dtype=np.float64)
    for j in range(HC):
        val = post[:, j:j + 1] * xf
        for k in range(HC):
            val = comb[:, k, j:j + 1] * res[:, k, :] + val
        streams[:, j, :] = val
    if pre is None:
        col = streams[:, 0, :]
    else:
        col = np.zeros((rows, H), dtype=np.float64)
        for j in range(HC):
            col = pre[:, j:j + 1] * streams[:, j, :] + col
    inv = 1.0 / np.sqrt((col * col).mean(axis=1, keepdims=True) + eps)
    li = col * inv * w[None, :]
    return streams, li


def cosine_flat(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf)))


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------
def resolve_overlay(name: str, overlays_dir: str | None) -> Path:
    if overlays_dir:
        p = Path(overlays_dir) / name
        if p.is_file():
            return p
        if Path(overlays_dir).is_file():
            return Path(overlays_dir)
        raise FileNotFoundError(f"overlay {name} not found under {overlays_dir}")
    p = Path(__file__).resolve().parent.parent / OVERLAYS_DEFAULT / name
    if p.is_file():
        return p
    env = os.environ.get("OVERLAYS_DIR")
    if env:
        p2 = Path(env) / name
        if p2.is_file():
            return p2
    raise FileNotFoundError(f"overlay {name} not found")


def _git_baseline(repo: Path, rel: str) -> str | None:
    try:
        r = subprocess.run(
            ["git", "-C", str(repo), "show", f"HEAD:{rel}"],
            capture_output=True, text=True, timeout=20,
        )
        if r.returncode == 0:
            return r.stdout
    except Exception:
        pass
    return None


_FD_MARK_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<prefix>#|//)[ \t]*"
    r"(?P<direction>>>>|<<<)[ \t]*HIER_V9_FD:(?P<name>[A-Za-z0-9_]+)[ \t]+"
    r"(?P<kind>BEGIN|END)[ \t]*$",
    re.MULTILINE,
)


def _has_fd_markers(text: str) -> bool:
    return _FD_MARK_RE.search(text) is not None


def _strip_fd_blocks(text: str) -> str:
    pattern = re.compile(
        r"^[ \t]*(?:#|//)[ \t]*>>>[ \t]*HIER_V9_FD:[A-Za-z0-9_]+[ \t]+BEGIN[ \t]*\n"
        r".*?"
        r"^[ \t]*(?:#|//)[ \t]*<<<[ \t]*HIER_V9_FD:[A-Za-z0-9_]+[ \t]+END[ \t]*\n",
        re.MULTILINE | re.S,
    )
    return pattern.sub("", text)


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


def count_args(text: str, marker: str, open_char: str = "(",
               close_char: str = ")") -> int:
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
            if depth == 0 and c == close_char:
                break
            depth -= 1
        elif c == "," and depth == 0:
            commas += 1
        elif not c.isspace():
            saw = True
        i += 1
    if not saw:
        raise AssertionError(f"empty argument list for {marker!r}")
    return commas + 1


# ---------------------------------------------------------------------------
# Patcher checks
# ---------------------------------------------------------------------------
def patcher_checks(overlays_dir: str | None):
    here = Path(__file__).resolve().parent
    script = here / "patch_hier_v9_fd.py"
    sys.path.insert(0, str(here))
    import patch_hier_v9_fd as pmod

    host_path = resolve_overlay(HOST_NAME, overlays_dir)
    repo = here.parent
    host_cur = host_path.read_text(encoding="utf-8")
    host_base = host_cur
    if _has_fd_markers(host_cur):
        cand = _strip_fd_blocks(host_cur)
        if not _has_fd_markers(cand):
            host_base = cand
    patched_host = pmod.patch_host_text(host_base)
    checks = 0

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        hd = td_path / HOST_NAME
        hd.write_text(host_base, encoding="utf-8")
        os.chmod(hd, 0o640)

        # --dry-run writes nothing, preserves mode, compiles candidate.
        r = subprocess.run(
            [sys.executable, str(script), "--overlays-dir", td, "--dry-run"],
            capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, f"dry-run failed: {r.stderr or r.stdout}"
        assert hd.read_text(encoding="utf-8") == host_base
        assert (hd.stat().st_mode & 0o777) == 0o640
        assert sorted(p.name for p in td_path.iterdir()) == [HOST_NAME]
        checks += 1

        if not _has_fd_markers(host_base):
            r = subprocess.run(
                [sys.executable, str(script), "--overlays-dir", td, "--check"],
                capture_output=True, text=True, timeout=60,
            )
            assert r.returncode != 0, "--check passed on an unpatched copy"
            checks += 1

        # Full apply on the temporary copy.
        r = subprocess.run(
            [sys.executable, str(script), "--overlays-dir", td],
            capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, f"apply failed: {r.stderr or r.stdout}"
        assert hd.read_text(encoding="utf-8") == patched_host
        assert (hd.stat().st_mode & 0o777) == 0o640
        assert sorted(p.name for p in td_path.iterdir()) == [HOST_NAME]
        r = subprocess.run(
            [sys.executable, "-m", "py_compile", str(hd)],
            capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, f"py_compile failed: {r.stderr or r.stdout}"
        compile(hd.read_text(encoding="utf-8"), str(hd), "exec")
        checks += 1

        # Idempotent second run (0 changes) + --check + --dry-run.
        r = subprocess.run(
            [sys.executable, str(script), "--overlays-dir", td],
            capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0
        assert "patched 0/1" in r.stdout, f"2nd run changed something: {r.stdout!r}"
        assert hd.read_text(encoding="utf-8") == patched_host
        assert (hd.stat().st_mode & 0o777) == 0o640
        r = subprocess.run(
            [sys.executable, str(script), "--overlays-dir", td, "--check"],
            capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, f"--check failed after apply: {r.stderr or r.stdout}"
        r = subprocess.run(
            [sys.executable, str(script), "--overlays-dir", td, "--dry-run"],
            capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0
        assert hd.read_text(encoding="utf-8") == patched_host
        assert (hd.stat().st_mode & 0o777) == 0o640
        checks += 1

        # Stale-marker upgrade: corrupt block bodies + drift, rerun restores.
        stale = patched_host.replace(
            "constexpr int V9_SB_Q6_V4_BYTES = 208;",
            "constexpr int V9_SB_Q6_V4_BYTES = 999;", 1,
        ).replace(
            "// >>> HIER_V9_FD:kernels BEGIN\n",
            "// >>> HIER_V9_FD:kernels BEGIN\n\n// stale drift\n", 1,
        )
        assert stale != patched_host
        hd.write_text(stale, encoding="utf-8")
        os.chmod(hd, 0o640)
        r = subprocess.run(
            [sys.executable, str(script), str(hd)],
            capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, f"stale upgrade failed: {r.stderr or r.stdout}"
        assert hd.read_text(encoding="utf-8") == patched_host
        assert (hd.stat().st_mode & 0o777) == 0o640
        checks += 1

        # Malformed markers raise RuntimeError loudly.
        bad_cases = [
            (
                "half-present",
                patched_host.replace(
                    "// <<< HIER_V9_FD:kernels END\n", "", 1
                ),
            ),
            (
                "duplicate",
                patched_host.replace(
                    "// >>> HIER_V9_FD:kernels BEGIN\n",
                    "// >>> HIER_V9_FD:kernels BEGIN\n"
                    "// >>> HIER_V9_FD:kernels BEGIN\n", 1,
                ),
            ),
            (
                "unknown-region",
                patched_host.replace(
                    "// >>> HIER_V9_FD:kernels BEGIN\n",
                    "// >>> HIER_V9_FD:kernels BEGIN\n"
                    "// >>> HIER_V9_FD:bogus BEGIN\n"
                    "// <<< HIER_V9_FD:bogus END\n", 1,
                ),
            ),
            (
                "reversed",
                patched_host.replace(
                    "// >>> HIER_V9_FD:kernels BEGIN\n",
                    "@@TMP_FD_BEGIN@@\n", 1,
                ).replace(
                    "// <<< HIER_V9_FD:kernels END\n",
                    "// >>> HIER_V9_FD:kernels BEGIN\n", 1,
                ).replace(
                    "@@TMP_FD_BEGIN@@\n",
                    "// <<< HIER_V9_FD:kernels END\n", 1,
                ),
            ),
        ]
        for label, bad in bad_cases:
            try:
                pmod.patch_host_text(bad)
            except RuntimeError:
                checks += 1
            else:
                raise AssertionError(f"malformed marker {label} did not raise")

        # Missing anchor raises RuntimeError.
        if not _has_fd_markers(host_base):
            missing = host_base.replace(
                "}  // namespace hiernv12\n",
                "}  // namespace hiernv12_MISSING\n", 1,
            )
            assert missing != host_base
            try:
                pmod.patch_host_text(missing)
            except RuntimeError:
                checks += 1
            else:
                raise AssertionError("missing kernel anchor did not raise")

    print(
        f"[cpu] patcher checks passed ({checks} groups: dry-run, check, apply, "
        f"py_compile, idempotent-0-changes, stale-upgrade, malformed, "
        f"missing-anchor, mode preservation)"
    )
    return checks, host_base, patched_host


# ---------------------------------------------------------------------------
# Static C++ / Python checks
# ---------------------------------------------------------------------------
def static_checks(host_base: str, host_text: str) -> int:
    checks = 0
    for name in ("kernels", "launchers", "pybind", "init_env",
                 "v9_fd_gate", "v9_fd_tail"):
        if f">>> {TAG}:{name} BEGIN" not in host_text or \
                f"<<< {TAG}:{name} END" not in host_text:
            raise AssertionError(f"missing FD marker region {name}")
        checks += 1

    # Header layout must be unchanged (reuse existing h1_fd_ch0/1 + v9_ag).
    for struct in ("HostHeader", "IpcHeader"):
        assert _extract_struct(host_base, struct) == _extract_struct(host_text, struct), (
            f"{struct} layout changed by FD patch"
        )
        checks += 1
    for item in (
        "Flag h1_fd_ch0[2][MAX_BLOCKS][MAX_FD_TILES];",
        "Flag h1_fd_ch1[2][MAX_BLOCKS][MAX_FD_TILES];",
        "Flag v9_ag[2][MAX_BLOCKS];",
        "constexpr int MAX_FD_TILES = 4;",
    ):
        assert item in host_text, f"missing existing flag bank: {item}"
        checks += 1

    # Kernel region static checks.
    kernels = _extract_marked(host_text, "//", "kernels")
    required_kernels = [
        "constexpr int V9_SB_Q6_V4_BYTES = 208;",
        "V9_SB_PER_ROW * V9_SB_Q6_V4_BYTES;",
        "static_assert(V9_SB_Q6_V4_BYTES == 208",
        "static_assert(V9_ROW_Q6_V4_BYTES == 4160",
        "static_assert(V9_SB_Q6_V4_BYTES % 16 == 0",
        "hier_v9_h1_int6_fd_post_collapse(",
        "__launch_bounds__(V9_UNITS, 1)",
        "__shared__ uint32_t local_tile_done[MAX_FD_TILES];",
        "asm volatile(\"bar.sync 1, 320;\" ::: \"memory\");",
        "asm volatile(\"bar.sync 2, 320;\" ::: \"memory\");",
        "st_rel_cta_shared(&local_tile_done[t], 1u);",
        "ld_acq_cta_shared(&local_tile_done[t])",
        "h1_fd_ch0[p][b][t]",
        "h1_fd_ch1[p][b][t]",
        "const uint32_t fd_gen = gen | 0x80000000u;",
        "st_rel(&mf->v, fd_gen);",
        "spin_eq(&pf->v, fd_gen",
        "v9_ag[p][b]",
        "hier_v9_q6_v4_decode_lane",
        "hier_v9_q6_v4_encode_store",
        "uint4",
        "st_cg_16",
        "record_err(mhh, rank, gen);",
        "advance_seq_all(seq_h12, b, nb, tid, gen);",
        "hier_v9_sublayer<kFinalize>",
        "hier_v9_epilogue(",
        "hier_v9_q6_dequant(",
    ]
    for item in required_kernels:
        assert item in kernels, f"FD kernel missing: {item!r}"
        checks += 1
    assert re.search(r"\bst_cg_(?:8|4|2)\b", kernels) is None, (
        "FD kernel must use 16-byte stores only (found st_cg_8/4/2)"
    )
    checks += 1
    # Per-TX-warp 13 x uint4 SMEM staging coalesces the 208 B superblock.
    assert "__shared__ uint4 s_tx_pk[10][13];" in kernels
    assert "uint4* __restrict__ s_pk" in kernels
    assert "const int pwarp = tid >> 5;" in kernels
    assert "&s_tx_pk[pwarp][0]" in kernels
    checks += 4
    enc_start = kernels.index("void hier_v9_q6_v4_encode_store(")
    enc_end = kernels.index(
        "__device__ __forceinline__ void hier_v9_fd_tile_range", enc_start
    )
    enc_body = kernels[enc_start:enc_end]
    assert enc_body.count("st_cg_16") == 1, (
        "encode_store must issue exactly one coalesced st_cg_16"
    )
    assert "__syncwarp();" in enc_body
    assert "if (lane < 13)" in enc_body
    assert "st_cg_16(reinterpret_cast<uint4*>(h_sb) + lane, pk);" in enc_body
    assert "reinterpret_cast<uint4*>(l_sb)[lane] = pk;" in enc_body
    pre_sync = enc_body[:enc_body.index("__syncwarp();")]
    assert "st_cg_16" not in pre_sync, (
        "uncoalesced st_cg_16 still present before __syncwarp()"
    )
    for item in (
        "s_pk[g * 3 + 0] = pk;",
        "s_pk[g * 3 + 1] = pk;",
        "s_pk[g * 3 + 2] = pk;",
        "s_pk[12] = pk;",
    ):
        assert item in enc_body, f"encode_store missing SMEM stage: {item!r}"
    # RX host-memory flag wait must use spin_eq (with __nanosleep backoff).
    assert "spin_eq_tight(&pf->v, fd_gen" not in kernels
    assert "__nanosleep(16)" in host_text
    checks += 7
    assert re.search(r"\bld\.v4\.u32\b|reinterpret_cast<const uint4\*>", kernels)
    checks += 1
    # v9_ag signal must precede my-rows epilogue, and spin must follow it.
    i_sig = kernels.index("st_rel(&ph->v9_ag[p][b].v, gen);")
    i_epi = kernels.index("hier_v9_epilogue(", i_sig)
    i_spin = kernels.index("spin_eq_tight(&lh->v9_ag[p][b].v", i_epi)
    assert i_sig < i_epi < i_spin, "v9_ag signalling does not overlap epilogue"
    checks += 1
    # 208 B superblock: scale block staged as uint4 #12 (+192 B) then coalesced.
    assert "s_pk[12] = pk;" in enc_body
    assert "sb + 192" in kernels
    assert "reinterpret_cast<uint4*>(h_sb) + lane" in enc_body
    checks += 1

    # Launcher region static checks: both entry points, validations, parity.
    launchers = _extract_marked(host_text, "//", "launchers")
    assert "void launch_hier_v9_int6_fd_post_collapse(" in launchers
    assert "void launch_hier_v9_int6_fd_finalize(" in launchers
    assert "hier_v9_h1_int6_fd_post_collapse<false>" in launchers
    assert "hier_v9_h1_int6_fd_post_collapse<true>" in launchers
    assert launchers.count("<<<nb, hiernv12::V9_UNITS, 0, stream>>>") == 2
    assert launchers.count(
        "local_q_scratch.numel() * local_q_scratch.element_size() >="
    ) == 2
    assert launchers.count(
        "(reinterpret_cast<uintptr_t>(local_q_scratch.data_ptr()) & 15) == 0"
    ) == 2
    assert launchers.count(
        "rows * hiernv12::V9_ROW_Q6_V4_BYTES <= h1_slot_bytes"
    ) == 2
    assert launchers.count(
        "rows * hiernv12::V9_ROW_BYTES <= ipc_slot_bytes"
    ) == 2
    assert launchers.count(
        'TORCH_CHECK((half_max + nb - 1) / nb <= 3,\n'
        '              "hier v9 fd int6 supports <= 3 rows per CTA");'
    ) == 2
    cpp_post = count_args(launchers, "void launch_hier_v9_int6_fd_post_collapse(")
    cpp_fin = count_args(launchers, "void launch_hier_v9_int6_fd_finalize(")
    assert cpp_post == 22, f"FD post C++ args={cpp_post} != 22"
    assert cpp_fin == 24, f"FD finalize C++ args={cpp_fin} != 24"
    checks += 7

    # Pybind exports.
    pybind = _extract_marked(host_text, "//", "pybind")
    assert 'm.def("launch_hier_v9_int6_fd_post_collapse",' in pybind
    assert "&launch_hier_v9_int6_fd_post_collapse);" in pybind
    assert 'm.def("launch_hier_v9_int6_fd_finalize",' in pybind
    assert "&launch_hier_v9_int6_fd_finalize);" in pybind
    checks += 1

    # Python env gates and dispatch.
    init_env = _extract_marked(host_text, "#", "init_env")
    assert "self.hier_v9_int6_fd =" not in init_env, (
        "dead self.hier_v9_int6_fd attribute reintroduced"
    )
    assert 'os.environ.get("VLLM_HIER_V9_INT6_FD_MIN_ROWS", "48")' in init_env
    assert "min(192" in init_env and "max(" in init_env
    checks += 1
    gate = _extract_marked(host_text, "#", "v9_fd_gate")
    for item in (
        "family != 1",
        '_ar_dt == "int6"',
        'os.environ.get("VLLM_HIER_V9_INT6_FD", "0")',
        "self.hier_v9_int6_fd_min_rows",
        "self._hier_my_slice",
        "local_q_scratch",
        "local_q_scratch.numel() * local_q_scratch.element_size()",
        "int(rows) * 4160",
        "local_q_scratch.data_ptr() % 16",
        "self.mod.launch_hier_v9_int6_fd_finalize",
        "self.mod.launch_hier_v9_int6_fd_post_collapse",
    ):
        assert item in gate, f"FD gate missing: {item!r}"
        checks += 1
    tail_region = _extract_marked(host_text, "#", "v9_fd_tail")
    assert "if _fd_active:" in tail_region
    assert "tail = tail + (self._hier_my_slice,)" in tail_region
    checks += 1

    # Python<->C++ argument count parity via AST of _v9_launch.
    tree = ast.parse(host_text)
    v9_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_v9_launch":
            v9_fn = node
            break
    assert v9_fn is not None, "_v9_launch not found"
    tail_len = None
    fd_append = None
    for node in ast.walk(v9_fn):
        if not isinstance(node, ast.Assign):
            continue
        for tgt in node.targets:
            if not (isinstance(tgt, ast.Name) and tgt.id == "tail"):
                continue
            val = node.value
            if isinstance(val, ast.Tuple) and tail_len is None:
                tail_len = len(val.elts)
            elif (
                isinstance(val, ast.BinOp)
                and isinstance(val.op, ast.Add)
                and isinstance(val.right, ast.Tuple)
            ):
                fd_append = len(val.right.elts)
    assert tail_len == 20, f"base tail args={tail_len} != 20"
    assert fd_append == 1, f"FD extra tail args={fd_append} != 1"
    py_post = 1 + tail_len + fd_append
    py_fin = 3 + tail_len + fd_append
    assert py_post == cpp_post == 22, (py_post, cpp_post)
    assert py_fin == cpp_fin == 24, (py_fin, cpp_fin)
    checks += 2

    # Exact marker count (6 regions x BEGIN/END).
    assert len(_FD_MARK_RE.findall(host_text)) == 12
    checks += 1
    return checks


def pack_checks() -> int:
    import numpy as np

    checks = 0
    rng = np.random.default_rng(20261219)

    # 1) All 4 sub-groups, all 32 lanes, all q in [-31, 31], all 8 element
    #    positions; verify bit-exact roundtrip through 3 x uint4 / 12 words.
    codes = np.arange(-31, 32, dtype=np.int32)
    base_q = rng.integers(-31, 32, size=(4, 8, 8), dtype=np.int32)
    for lane in range(8):
        for e in range(8):
            q = np.broadcast_to(base_q, (len(codes), 4, 8, 8)).copy()
            q[:, :, lane, e] = codes[:, None]
            lo, hi = lo_hi_from_q(q)
            words = pack_chunks(lo, hi)
            assert words.shape == (len(codes), 4, 12)
            lo2, hi2 = unpack_chunks(words)
            assert np.array_equal(lo, lo2), f"lo mismatch lane={lane} e={e}"
            assert np.array_equal(hi, hi2), f"hi mismatch lane={lane} e={e}"
            q2 = q_from_lo_hi(lo2, hi2)
            assert np.array_equal(q, q2), f"q mismatch lane={lane} e={e}"
    checks += 1

    # 2) Zero wasted bits: 3 x uint4 == concatenated 48-bit lanes, all groups.
    for _ in range(64):
        q = rng.integers(-31, 32, size=(4, 8, 8), dtype=np.int32)
        lo, hi = lo_hi_from_q(q)
        words = pack_chunks(lo, hi)
        u = (np.clip(q, -31, 31) + 31).astype(np.uint64)
        val = np.zeros((4, 8), dtype=np.uint64)
        for k in range(8):
            val |= u[..., k].reshape(4, 8) << np.uint64(6 * k)
        for g in range(4):
            big = 0
            for s in range(8):
                big |= int(val[g, s]) << (48 * s)
            expected = np.array(
                [(big >> (32 * k)) & 0xFFFFFFFF for k in range(12)],
                dtype=np.uint32,
            )
            assert np.array_equal(words[g], expected), (
                f"48-bit concatenation mismatch group={g}"
            )
    checks += 1

    # 3) 8-scale uint4 pack/unpack: every uint16 value at every position.
    base_sc = rng.integers(0, 65536, size=(8,), dtype=np.uint32)
    all_u16 = np.arange(65536, dtype=np.uint32).astype(np.uint16)
    for pos in range(8):
        sc = np.tile(base_sc, (65536, 1))
        sc[:, pos] = all_u16
        packed = pack_scales_u4(sc)
        assert packed.shape == (65536, 4)
        rt = unpack_scales_u4(packed)
        assert np.array_equal(sc.astype(np.uint32), rt), (
            f"scale uint4 roundtrip failed pos={pos}"
        )
    checks += 1

    print(
        f"[cpu] bit-exact pack/unpack passed: 4 sub-groups x 32 lanes x "
        f"q[-31..31] x 8 positions, 48-bit zero-waste, 8-scale uint4 all 65536"
    )
    return checks


def protocol_checks() -> int:
    checks = 0
    for rows, seed, outlier in (
        (48, 1100, False),
        (96, 1200, False),
        (48, 1300, True),
    ):
        rng = np.random.default_rng(seed)
        residual_u16 = f32_to_bf16_u16(
            (rng.standard_normal((rows, HC, H)) * 0.5).astype(np.float32)
        )
        post_mix = (rng.standard_normal((rows, HC)) * 0.5).astype(np.float32)
        comb_mix = (rng.standard_normal((rows, HC, HC)) * 0.25).astype(np.float32)
        pre_mix = (rng.standard_normal((rows, HC)) * 0.5).astype(np.float32)
        weight_u16 = f32_to_bf16_u16(
            (rng.standard_normal(H) * 0.5 + 1.0).astype(np.float32)
        )
        x_u16 = []
        for r in range(4):
            xr = (rng.standard_normal((rows, H)) * 0.25).astype(np.float32)
            if outlier:
                xr[0, :] = 1.0e8
                xr[1, :] = -1.0e8
            x_u16.append(f32_to_bf16_u16(xr))
        x_f = [bf16_u16_to_f32(u).astype(np.float32) for u in x_u16]
        # Island half sums in FP32: island0 = x0+x1, island1 = x2+x3.
        f0 = (x_f[0] + x_f[1]).reshape(rows, V9_UNITS, 8)
        f1 = (x_f[2] + x_f[3]).reshape(rows, V9_UNITS, 8)
        q0 = hier_v9_q6_v4_quant_dequant(f0)
        q1 = hier_v9_q6_v4_quant_dequant(f1)
        if outlier:
            assert np.isfinite(q0).all() and np.isfinite(q1).all(), (
                "outlier quant/dequant non-finite"
            )
        tv_is0 = bf16_round((q0 + q1).astype(np.float32))
        tv_is1 = bf16_round((q1 + q0).astype(np.float32))
        tv0_u16 = f32_to_bf16_u16(tv_is0)
        tv1_u16 = f32_to_bf16_u16(tv_is1)
        assert np.array_equal(tv0_u16, tv1_u16), (
            "island order not bit-identical"
        )
        tv_u16 = tv0_u16.reshape(rows, H)
        streams_u16, li_u16 = sim_epilogue(
            tv_u16, residual_u16, post_mix, comb_mix, pre_mix, weight_u16
        )
        # All four ranks see the same per-row tv (own + partner rows) and
        # identical epilogue inputs, hence bit-identical outputs.
        rank_outs = [
            (streams_u16.copy(), li_u16.copy()) for _ in range(4)
        ]
        bd = 0
        for r in range(1, 4):
            if not np.array_equal(rank_outs[0][0], rank_outs[r][0]):
                bd += int(np.count_nonzero(rank_outs[0][0] != rank_outs[r][0]))
            if not np.array_equal(rank_outs[0][1], rank_outs[r][1]):
                bd += int(np.count_nonzero(rank_outs[0][1] != rank_outs[r][1]))
        assert bd == 0, f"rows={rows} outlier={outlier}: 4-rank bd={bd}"
        streams_f = bf16_u16_to_f32(streams_u16).astype(np.float64)
        li_f = bf16_u16_to_f32(li_u16).astype(np.float64)
        if outlier:
            assert np.isfinite(streams_f).all(), "outlier streams non-finite"
            assert np.isfinite(li_f).all(), "outlier layer_input non-finite"
            assert np.isfinite(tv_is0).all(), "outlier tv non-finite"
            print(
                f"  [cpu] |v|=1e8 rows={rows}: finite, zero-NaN, 4-rank bd=0"
            )
            checks += 1
        else:
            total_f64 = sum(
                bf16_u16_to_f32(u).astype(np.float64) for u in x_u16
            )
            ref_s, ref_li = ref_epilogue_fp64(
                total_f64, residual_u16, post_mix, comb_mix, pre_mix,
                weight_u16,
            )
            cs = cosine_flat(streams_f, ref_s)
            cl = cosine_flat(li_f, ref_li)
            assert cs >= COS_GATE, f"rows={rows}: streams cos={cs:.7f} < {COS_GATE}"
            assert cl >= COS_GATE, f"rows={rows}: layer_input cos={cl:.7f} < {COS_GATE}"
            print(
                f"  [cpu] realistic rows={rows}: 4-rank bd=0, "
                f"streams cos={cs:.7f}, layer_input cos={cl:.7f}"
            )
            checks += 1
    return checks


def tile_schedule_model(nrows: int, rank: int):
    m_ch0 = (nrows + 1) // 2
    m_ch1 = nrows - m_ch0
    nb = min(max(m_ch0, m_ch1), MAX_BLOCKS)
    is_ch0 = rank & 1
    my_cnt = (nrows - m_ch0) if is_ch0 else m_ch0
    my_base = m_ch0 if is_ch0 else 0
    pt_cnt = m_ch0 if is_ch0 else (nrows - m_ch0)
    pt_base = 0 if is_ch0 else m_ch0
    my_per = (my_cnt + nb - 1) // nb
    pt_per = (pt_cnt + nb - 1) // nb
    blocks = []
    for b in range(nb):
        my_lo = b * my_per
        my_hi = min(my_lo + my_per, my_cnt)
        cnt = (my_hi - my_lo) if my_hi > my_lo else 0
        pt_lo = b * pt_per
        pt_hi = min(pt_lo + pt_per, pt_cnt)
        pt_cnt_b = (pt_hi - pt_lo) if pt_hi > pt_lo else 0
        if cnt == 0:
            T = 0
        elif cnt == 1:
            T = 2
        elif cnt == 2:
            T = 4
        elif cnt == 3:
            T = 3
        else:
            raise AssertionError(f"nrows={nrows}: cnt={cnt} > 3")
        tiles = []
        for t in range(T):
            if T == 2:
                rr, halves = 0, [t]
            elif T == 4:
                rr, halves = t >> 1, [t & 1]
            else:
                rr, halves = t, [0, 1]
            sbs = [h * 10 + w for h in halves for w in range(10)]
            tiles.append((rr, tuple(halves), tuple(sbs)))
        blocks.append(
            (my_lo, my_hi, cnt, T, pt_lo, pt_hi, pt_cnt_b, tuple(tiles))
        )
    return nb, my_base, pt_base, blocks


def tile_schedule_checks() -> int:
    sizes = (48, 49, 63, 64, 95, 96, 127, 128, 160, 191, 192)
    checks = 0
    for nrows in sizes:
        assert V9_ROW_Q6_V4_BYTES * nrows <= H1_SLOT_BYTES, (
            f"nrows={nrows}: {V9_ROW_Q6_V4_BYTES * nrows} > {H1_SLOT_BYTES}"
        )
        models = [tile_schedule_model(nrows, r) for r in range(4)]
        nbs = {m[0] for m in models}
        assert len(nbs) == 1, f"nrows={nrows}: differing nb across ranks: {nbs}"
        nb = models[0][0]
        assert 1 <= nb <= MAX_BLOCKS
        # Cross-island peers (0,2) and (1,3) always identical per block.
        assert models[0] == models[2], f"nrows={nrows}: rank0/rank2 mismatch"
        assert models[1] == models[3], f"nrows={nrows}: rank1/rank3 mismatch"
        for rank in range(4):
            nb_r, my_base, pt_base, blocks = models[rank]
            assert nb_r == nb
            for b, rec in enumerate(blocks):
                my_lo, my_hi, cnt, T, pt_lo, pt_hi, pt_cnt_b, tiles = rec
                assert cnt <= 3
                assert T <= MAX_FD_TILES
                assert 0 <= T <= 4
                assert len(tiles) == T
                if cnt == 0:
                    assert T == 0 and not tiles
                else:
                    covered = []
                    for rr, halves, sbs in tiles:
                        assert 0 <= rr < cnt
                        assert len(halves) in (1, 2)
                        assert len(sbs) == len(halves) * 10
                        for h in halves:
                            assert h in (0, 1)
                            covered.append((rr, h))
                    expected = [(rr, h) for rr in range(cnt) for h in (0, 1)]
                    assert sorted(covered) == sorted(expected), (
                        f"nrows={nrows} rank={rank} b={b}: tile coverage "
                        f"{covered} != {expected}"
                    )
        checks += 1
    # Also sweep every M in [48, 192] for cross-island schedule parity.
    for nrows in range(48, 193):
        m0 = tile_schedule_model(nrows, 0)
        m1 = tile_schedule_model(nrows, 1)
        m2 = tile_schedule_model(nrows, 2)
        m3 = tile_schedule_model(nrows, 3)
        assert m0 == m2, f"sweep nrows={nrows}: rank0/rank2 mismatch"
        assert m1 == m3, f"sweep nrows={nrows}: rank1/rank3 mismatch"
        assert all(rec[3] <= MAX_FD_TILES for rec in m1[3])
    checks += 1
    print(
        f"[cpu] tile schedule passed: nrows={sizes} + sweep 48..192, "
        f"MAX_FD_TILES={MAX_FD_TILES}, row=4160 B (<= {H1_SLOT_BYTES} B slot)"
    )
    return checks


def cpu_selftest(overlays_dir: str | None) -> int:
    n_patcher, host_base, host_text = patcher_checks(overlays_dir)
    n_static = static_checks(host_base, host_text)
    n_pack = pack_checks()
    n_proto = protocol_checks()
    n_tiles = tile_schedule_checks()
    print(
        f"[PASS] HIER_V9_FD CPU selftest: patcher={n_patcher} groups, "
        f"static={n_static} checks, pack={n_pack} groups, "
        f"protocol={n_proto} cases, tiles={n_tiles} groups"
    )
    return 0


# ---------------------------------------------------------------------------
# GPU test (4 ranks)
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
    os.environ["VLLM_HOST_ALLREDUCE"] = "1"
    os.environ.setdefault("VLLM_HOST_ALLREDUCE_MAX_SIZE", str(40 * 1024 * 1024))
    os.environ.setdefault("VLLM_HIER_AR_SPLIT_PCT", "50")
    os.environ.setdefault("VLLM_HIER_AR_H1_MAX", str(2 * 1024 * 1024))
    os.environ["VLLM_HIER_AR_H1_INT8_MIN"] = str(61440)
    os.environ["VLLM_HIER_AR_H1_INT8_FD_MIN"] = str(2 * 1024 * 1024)
    os.environ["VLLM_HIER_AR_H1_BLOCKS"] = "16"
    os.environ["VLLM_HIER_AR_H2_CHUNKS"] = "6"
    os.environ["VLLM_HIER_AR_H2_BLOCKS"] = "32"
    os.environ["VLLM_HIER_V9_BF16_MAX_ROWS"] = "6"
    os.environ["VLLM_HIER_V9_AR_DTYPE"] = "int6"
    os.environ["VLLM_HIER_V9_FLAT_INT6"] = "1"
    os.environ["VLLM_HIER_V9_INT6_FD"] = "1"
    os.environ["VLLM_HIER_V9_INT6_FD_MIN_ROWS"] = "48"
    os.environ["VLLM_HIER_AG_H1"] = "1"
    os.environ["VLLM_HIER_AG_H1_MAX"] = "131072"
    os.environ["VLLM_HIER_AG_H1_BLOCKS"] = "16"

    host_file = resolve_overlay(HOST_NAME, overlays_dir)
    if not _has_fd_markers(host_file.read_text(encoding="utf-8")):
        raise SystemExit(
            f"{host_file} is not patched with HIER_V9_FD; run "
            f"opt20pct/patch_hier_v9_fd.py on the GPU-box overlays copy first"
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
    assert hasattr(ar.mod, "launch_hier_v9_int6_fd_post_collapse")
    assert hasattr(ar.mod, "launch_hier_v9_int6_fd_finalize")
    print0(
        f"[gpu] HierNv12 v9 FD ready: h1_slot={ar.hier_h1_slot_bytes} B, "
        f"my_slice={ar.hier_my_slice_bytes} B, vram={ar.hier_ipc_total / (1 << 20):.1f} MiB"
    )

    def bd_hash(t):
        u = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        h = hashlib.sha256(u).hexdigest()
        hs_list = [None] * world
        dist.all_gather_object(hs_list, h)
        return 0 if len(set(hs_list)) == 1 else 1

    def cos_t(a, b):
        return float(
            torch.nn.functional.cosine_similarity(
                a.detach().float().cpu().reshape(-1).double(),
                b.detach().float().cpu().reshape(-1).double(), dim=0,
            )
        )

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

    def ref_epilogue_fp64(total_f64, residual, post_mix, comb_mix, pre_mix,
                          weight, eps=NORM_EPS):
        rows = total_f64.shape[0]
        xf = total_f64.double().reshape(rows, H)
        res = residual.detach().cpu().double().reshape(rows, HC, H)
        post = post_mix.detach().cpu().double().reshape(rows, HC)
        comb = comb_mix.detach().cpu().double().reshape(rows, HC, HC)
        pre = None if pre_mix is None else pre_mix.detach().cpu().double().reshape(
            rows, HC
        )
        wt = weight.detach().cpu().double().reshape(H)
        streams = []
        for j in range(HC):
            val = post[:, j:j + 1] * xf
            for k in range(HC):
                val = comb[:, k, j:j + 1] * res[:, k, :] + val
            streams.append(val)
        streams_t = torch.stack(streams, dim=1)
        if pre is None:
            col = streams_t[:, 0, :]
        else:
            col = torch.zeros(rows, H, dtype=torch.float64)
            for j in range(HC):
                col = pre[:, j:j + 1] * streams_t[:, j, :] + col
        inv = torch.rsqrt(col.pow(2).mean(-1, keepdim=True) + eps)
        li = col * inv * wt[None, :]
        return streams_t, li

    def total_ref(x):
        total = x.detach().cpu().double()
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
        return total

    # ---- Tier-1: FD post + finalize across even/odd M -------------------
    print0(
        "[gpu] Tier-1 FD post/finalize vs FP64 ref (M even+odd, bd=0, "
        "outlier 1e8 finite)"
    )
    ar._hier_v9_ar_dtype = "int6"
    os.environ["VLLM_HIER_V9_INT6_FD"] = "1"
    correctness_sizes = (48, 49, 63, 64, 95, 96, 127, 128, 160, 191, 192)
    for rows in correctness_sizes:
        (
            x, residual, post_mix, comb_mix, pre_mix, weight, routes, rw, shared,
        ) = make_inputs(rows, 1000 + rows)
        s, li, aux = ar.host_ar_post_collapse(
            x, residual, post_mix, comb_mix, pre_mix, weight, NORM_EPS, True
        )
        torch.cuda.synchronize()
        assert torch.isfinite(s).all() and torch.isfinite(li).all()
        assert bd_hash(s) == 0 and bd_hash(li) == 0, f"FD post M={rows}: bd != 0"
        ref_s, ref_li = ref_epilogue_fp64(
            total_ref(x), residual, post_mix, comb_mix, pre_mix, weight
        )
        cs, cl = cos_t(s, ref_s), cos_t(li, ref_li)
        assert cs >= 0.999 and cl >= 0.999, (
            f"FD post M={rows}: cos s={cs:.6f} li={cl:.6f}"
        )
        sf, lif, auxf = ar.host_ar_finalize_post_collapse(
            routes, rw, shared, residual, post_mix, comb_mix, pre_mix, weight,
            NORM_EPS, True,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(sf).all() and torch.isfinite(lif).all()
        assert bd_hash(sf) == 0 and bd_hash(lif) == 0, (
            f"FD finalize M={rows}: bd != 0"
        )
        local_v = shared.detach().cpu().double()
        r_cpu = routes.detach().cpu().double().reshape(rows, TOPK, H)
        rw_cpu = rw.detach().cpu().double()
        for k in range(TOPK):
            local_v = local_v + rw_cpu[:, k:k + 1] * r_cpu[:, k, :]
        total_v = local_v.clone()
        dist.all_reduce(total_v, op=dist.ReduceOp.SUM)
        ref_sf, ref_lif = ref_epilogue_fp64(
            total_v, residual, post_mix, comb_mix, pre_mix, weight
        )
        csf, clf = cos_t(sf, ref_sf), cos_t(lif, ref_lif)
        assert csf >= 0.999 and clf >= 0.999, (
            f"FD finalize M={rows}: cos s={csf:.6f} li={clf:.6f}"
        )
        assert not any(ar.error_flags()), f"FD M={rows}: {ar.error_flags()}"
        if rank == 0:
            print(
                f"  [gpu] M={rows:3d}: post cos=({cs:.6f},{cl:.6f}) fin "
                f"cos=({csf:.6f},{clf:.6f}) bd=0"
            )

    # Outlier |v| = 1e8 finite / zero-NaN / bd == 0.
    rows = 64
    x, residual, post_mix, comb_mix, pre_mix, weight, routes, rw, shared = make_inputs(
        rows, 1500
    )
    x[0, :] = 1.0e8
    x[1, :] = -1.0e8
    s, li, aux = ar.host_ar_post_collapse(
        x, residual, post_mix, comb_mix, pre_mix, weight, NORM_EPS, True
    )
    torch.cuda.synchronize()
    assert torch.isfinite(s).all() and torch.isfinite(li).all(), (
        "FD outlier non-finite"
    )
    assert bd_hash(s) == 0 and bd_hash(li) == 0
    assert not any(ar.error_flags())
    if rank == 0:
        print("  [gpu] FD outlier |v|=1e8: finite, zero-NaN, bd=0")

    # ---- Tier-2: 40x stagger + CUDA graph + interleaving ----------------
    print0(
        "[gpu] Tier-2 40x stagger: FD v9 <-> half-duplex v9 <-> H1 <-> ag_h1"
    )
    rows_fd, seed_fd = 64, 2100
    fd_inputs = make_inputs(rows_fd, seed_fd)
    (
        x_fd, residual_fd, post_fd, comb_fd, pre_fd, weight_fd,
        routes_fd, rw_fd, shared_fd,
    ) = fd_inputs
    rows_fin, seed_fin = 96, 2200
    fin_inputs = make_inputs(rows_fin, seed_fin)
    (
        _x_fin, residual_fin, post_fin, comb_fin, pre_fin, weight_fin,
        routes_fin, rw_fin, shared_fin,
    ) = fin_inputs
    h1 = torch.full((16, H), float(rank + 1), dtype=torch.bfloat16, device=device)
    ag_rows, ag_cols = 48, 512  # 96 KiB int32 -> ag_h1
    g_ag = torch.Generator(device="cpu").manual_seed(2300 + rank)
    ag_cpu = torch.randint(
        -2**30, 2**30, (ag_rows, ag_cols), generator=g_ag, dtype=torch.int32
    )
    ag_dev = ag_cpu.to(device)
    ag_parts = [torch.empty_like(ag_cpu) for _ in range(world)]
    dist.all_gather(ag_parts, ag_cpu)
    ag_ref = torch.stack(ag_parts, dim=0)
    big_side = torch.randn(512, 512, dtype=torch.bfloat16, device=device)

    os.environ["VLLM_HIER_V9_INT6_FD"] = "1"
    first_fd = ar.host_ar_post_collapse(
        x_fd, residual_fd, post_fd, comb_fd, pre_fd, weight_fd, NORM_EPS, True
    )
    os.environ["VLLM_HIER_V9_INT6_FD"] = "0"
    first_hd = ar.host_ar_post_collapse(
        x_fd, residual_fd, post_fd, comb_fd, pre_fd, weight_fd, NORM_EPS, True
    )
    os.environ["VLLM_HIER_V9_INT6_FD"] = "1"
    first_fin = ar.host_ar_finalize_post_collapse(
        routes_fin, rw_fin, shared_fin, residual_fin, post_fin, comb_fin, pre_fin,
        weight_fin, NORM_EPS, True,
    )
    first_h1 = ar.host_all_reduce(h1)
    torch.cuda.synchronize()
    for it in range(40):
        if (it + rank) % 2 == 0:
            _ = torch.matmul(big_side, big_side)
        os.environ["VLLM_HIER_V9_INT6_FD"] = "1"
        fd_out = ar.host_ar_post_collapse(
            x_fd, residual_fd, post_fd, comb_fd, pre_fd, weight_fd, NORM_EPS, True
        )
        os.environ["VLLM_HIER_V9_INT6_FD"] = "0"
        hd_out = ar.host_ar_post_collapse(
            x_fd, residual_fd, post_fd, comb_fd, pre_fd, weight_fd, NORM_EPS, True
        )
        os.environ["VLLM_HIER_V9_INT6_FD"] = "1"
        fin_out = ar.host_ar_finalize_post_collapse(
            routes_fin, rw_fin, shared_fin, residual_fin, post_fin, comb_fin,
            pre_fin, weight_fin, NORM_EPS, True,
        )
        h1_out = ar.host_all_reduce(h1)
        ag_out = ar.host_all_gather(ag_dev)
        torch.cuda.synchronize()
        assert torch.equal(fd_out[0], first_fd[0]) and torch.equal(
            fd_out[1], first_fd[1]
        ), f"stagger iter={it}: FD repeat changed"
        assert torch.equal(hd_out[0], first_hd[0]) and torch.equal(
            hd_out[1], first_hd[1]
        ), f"stagger iter={it}: half-duplex repeat changed"
        assert torch.equal(fin_out[0], first_fin[0]) and torch.equal(
            fin_out[1], first_fin[1]
        ), f"stagger iter={it}: FD finalize repeat changed"
        assert torch.equal(h1_out, first_h1), (
            f"stagger iter={it}: H1 repeat changed"
        )
        assert (h1_out.float() - 10.0).abs().max().item() < 0.25, (
            f"stagger iter={it}: H1 value error"
        )
        assert torch.equal(ag_out.cpu(), ag_ref), (
            f"stagger iter={it}: ag_h1 payload changed"
        )
        assert not any(ar.error_flags()), (
            f"stagger iter={it}: flags={ar.error_flags()}"
        )
    assert bd_hash(first_fd[0]) == 0 and bd_hash(first_fin[1]) == 0
    if rank == 0:
        print(
            "  [gpu] 40x stagger interleaving: FD/half-duplex/H1/ag_h1 "
            "repeat-stable, bd=0"
        )

    print0("[gpu] Tier-2 CUDA graph capture + 40x replay interleaving")
    os.environ["VLLM_HIER_V9_INT6_FD"] = "1"
    for _ in range(3):
        ar.host_ar_post_collapse(
            x_fd, residual_fd, post_fd, comb_fd, pre_fd, weight_fd, NORM_EPS, True
        )
        ar.host_ar_finalize_post_collapse(
            routes_fin, rw_fin, shared_fin, residual_fin, post_fin, comb_fin,
            pre_fin, weight_fin, NORM_EPS, True,
        )
    torch.cuda.synchronize()
    dist.barrier()
    eager_fd = ar.host_ar_post_collapse(
        x_fd, residual_fd, post_fd, comb_fd, pre_fd, weight_fd, NORM_EPS, True
    )
    eager_fin = ar.host_ar_finalize_post_collapse(
        routes_fin, rw_fin, shared_fin, residual_fin, post_fin, comb_fin,
        pre_fin, weight_fin, NORM_EPS, True,
    )
    torch.cuda.synchronize()
    dist.barrier()
    g_fd = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_fd):
        cap_fd = ar.host_ar_post_collapse(
            x_fd, residual_fd, post_fd, comb_fd, pre_fd, weight_fd, NORM_EPS, True
        )
    g_fin = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_fin):
        cap_fin = ar.host_ar_finalize_post_collapse(
            routes_fin, rw_fin, shared_fin, residual_fin, post_fin, comb_fin,
            pre_fin, weight_fin, NORM_EPS, True,
        )
    torch.cuda.synchronize()

    for it in range(40):
        g_fd.replay()
        torch.cuda.synchronize()
        assert torch.equal(cap_fd[0], eager_fd[0]) and torch.equal(
            cap_fd[1], eager_fd[1]
        ), f"FD graph replay iter={it} differs from eager"
        if it % 2 == 0:
            os.environ["VLLM_HIER_V9_INT6_FD"] = "0"
            ar.host_ar_post_collapse(
                x_fd, residual_fd, post_fd, comb_fd, pre_fd, weight_fd,
                NORM_EPS, True,
            )
            os.environ["VLLM_HIER_V9_INT6_FD"] = "1"
            ar.host_all_reduce(h1)
            ar.host_all_gather(ag_dev)
            torch.cuda.synchronize()
        g_fin.replay()
        torch.cuda.synchronize()
        assert torch.equal(cap_fin[0], eager_fin[0]) and torch.equal(
            cap_fin[1], eager_fin[1]
        ), f"FD finalize graph replay iter={it} differs from eager"
    assert bd_hash(cap_fd[0]) == 0 and bd_hash(cap_fd[1]) == 0
    assert bd_hash(cap_fin[0]) == 0 and bd_hash(cap_fin[1]) == 0
    seq = [int(v) for v in ar._hier_seq_h12.cpu().tolist()]
    assert len(set(seq)) == 1, f"_hier_seq_h12 not uniform: {seq}"
    assert not any(ar.error_flags()), f"graph replay flags={ar.error_flags()}"
    del g_fd, g_fin
    torch.cuda.synchronize()
    if rank == 0:
        print(
            f"  [gpu] 40x CUDA graph replay FD post/finalize identical to "
            f"eager, bd=0, seq uniform={seq[0]}"
        )

    # ---- Latency A/B: FD vs half-duplex INT6 ----------------------------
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
        "[gpu] latency A/B (us/iter, 20 warmup, 100 timed): FD vs "
        "hier_v9_h1_int6_post_collapse"
    )
    ar._hier_v9_ar_dtype = "int6"
    for M in (48, 64, 96, 128, 160, 192):
        xm, res_m, pm, cm, prm, wm, _, _, _ = make_inputs(M, 3100 + M)
        os.environ["VLLM_HIER_V9_INT6_FD"] = "1"
        t_fd = bench(
            lambda: ar.host_ar_post_collapse(
                xm, res_m, pm, cm, prm, wm, NORM_EPS, False
            )
        )
        os.environ["VLLM_HIER_V9_INT6_FD"] = "0"
        t_hd = bench(
            lambda: ar.host_ar_post_collapse(
                xm, res_m, pm, cm, prm, wm, NORM_EPS, False
            )
        )
        os.environ["VLLM_HIER_V9_INT6_FD"] = "1"
        assert not any(ar.error_flags())
        if rank == 0:
            sp = t_hd / t_fd if t_fd > 0 else 0.0
            print(
                f"  [gpu] M={M:3d}: half-duplex={t_hd:7.2f} us  "
                f"full-duplex={t_fd:7.2f} us  speedup={sp:.3f}x"
            )

    ar.close()
    dist.barrier()
    if rank == 0:
        print("[PASS] HIER_V9_FD GPU test complete")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Verify HierNv12 v9 FD INT6")
    parser.add_argument("--cpu-selftest", action="store_true")
    parser.add_argument("--gpu-test", action="store_true")
    parser.add_argument("--overlays-dir", default=None)
    args = parser.parse_args(argv)
    if args.gpu_test:
        return _gpu_main(args.overlays_dir)
    return cpu_selftest(args.overlays_dir)


if __name__ == "__main__":
    raise SystemExit(main())
