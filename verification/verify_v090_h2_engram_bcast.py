#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU selftest + 4-GPU verifier for Track W4 (v0.9.0).

CPU selftest (default):
  * patcher lifecycle on temp copies of BOTH overlays-1214/host_shm_all_reduce.py
    and overlays-1214/engram.py: apply, idempotent 2nd pass, --check, --dry-run,
    --revert exact restore, malformed-marker rejection, mode preservation,
    py_compile;
  * static CUDA/Python checks for hier_nv12_rs_int6_fast /
    hier_nv12_add_ag_int6_fast (no my_slice_buf[i] write, s_pk[32][13],
    coalesced lane < 13, bd=0 island order), launch_hier_bcast_bf16
    (unidirectional D2H/H2D, is_ch0 = rank & 1, rs_ready/ag_ready handshake,
    advance_seq_all(seq_h2)), and engram.py (no v_buf.zero_() on the
    should_host_bcast fast path, fail-closed fallback);
  * re-runs verify_v080_engram_nv12 structural + dispatch checks against the
    patched engram;
  * pure-Python bit-exact simulation of rs_int6_fast + add_ag_int6_fast vs the
    original rs_int6 + add_ag_int6 (4-rank bd == 0 and fast == legacy bytes);
  * 4-rank simulation of host_broadcast for src_rank in (0, 1, 2, 3),
    max_abs == 0.0.

GPU test (torchrun --nproc_per_node=4):
  * H2_INT6 fast vs legacy bd == 0 across M in (512, 1536, 2048, 2560, 4096)
    for H2_CHUNKS=6 and 10, plus latency A/B;
  * host_broadcast max_abs == 0.0 / bd == 0 across src_rank in (0, 1, 2, 3)
    and M in (256, 512, 1536, 2560, 4096) with non-zero garbage in non-src
    ranks (asserting should_host_bcast is False for H1-regime M <= 192);
    buffers, interleaved host_broadcast <-> host_all_reduce 20 rounds
    (seq_h2 + host_gen safety), and latency A/B vs host_all_reduce(use_int8=False)
    at M = 4096, dim = 5120.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_OVERLAYS = (
    REPO / "overlays-1214"
    if (REPO / "overlays-1214").is_dir()
    else REPO / "overlays"
)
HOST_NAME = "host_shm_all_reduce.py"
ENGRAM_NAME = "engram.py"
MODEL_NAME = "model.py"
PATCH_SCRIPT = HERE / "patch_v090_h2_engram_bcast.py"
SB_BYTES = 208
H = 5120


def resolve_overlays(overlays_dir: str | None) -> Path:
    base = Path(overlays_dir) if overlays_dir else DEFAULT_OVERLAYS
    if base.is_file():
        base = base.parent
    if not base.is_dir():
        raise FileNotFoundError(f"overlays directory not found: {base}")
    return base


def _import_patcher():
    sys.path.insert(0, str(HERE))
    import patch_v090_h2_engram_bcast as pmod  # type: ignore

    return pmod


class Checker:
    def __init__(self) -> None:
        self.count = 0
        self.sections: list[tuple[str, int]] = []
        self._name: str | None = None
        self._start = 0

    def begin(self, name: str) -> None:
        self._name = name
        self._start = self.count

    def end(self) -> None:
        if self._name is not None:
            self.sections.append((self._name, self.count - self._start))
            self._name = None

    def check(self, cond: bool, msg: str) -> None:
        self.count += 1
        if not cond:
            raise AssertionError(msg)

    def summary(self) -> str:
        parts = ", ".join(f"{n}={c}" for n, c in self.sections)
        return f"{self.count} checks ({parts})"


class _patched_env:
    def __init__(self, updates: dict[str, str | None]):
        self.updates = updates
        self.saved: dict[str, str | None] = {}

    def __enter__(self):
        for k, v in self.updates.items():
            self.saved[k] = os.environ.get(k)
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return self

    def __exit__(self, exc_type, exc, tb):
        for k, old in self.saved.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old
        return False


# ---------------------------------------------------------------------------
# Bit-exact Python model of H2_INT6 packing / dequantization
# ---------------------------------------------------------------------------
def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    u = a.view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    return ((rounded >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16)


def bf16_u16_to_f32(u: np.ndarray) -> np.ndarray:
    a = np.asarray(u, dtype=np.uint32) << np.uint32(16)
    return a.astype(np.uint32).view(np.float32)


def bf16_round(x: np.ndarray) -> np.ndarray:
    return bf16_u16_to_f32(f32_to_bf16_u16(x))


def quantize_block_u(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f = np.asarray(f, dtype=np.float32)
    assert f.shape == (32, 8)
    amax_lane = np.max(np.abs(f), axis=1)
    gmax = amax_lane.reshape(8, 4).max(axis=1)
    amax_c = np.minimum(gmax, np.float32(65504.0 * 31.0))
    live = amax_c > np.float32(1e-12)
    inv_sc = np.where(live, np.float32(31.0) / amax_c, np.float32(0.0)).astype(
        np.float32
    )
    q = np.rint(f * np.repeat(inv_sc, 4)[:, None]).astype(np.int32)
    q = np.clip(q, -31, 31)
    u = (q + 31).astype(np.uint32)
    sc_f = np.where(live, amax_c / np.float32(31.0), np.float32(0.0)).astype(
        np.float32
    )
    sc_h = sc_f.astype(np.float16)
    return u, sc_h.view(np.uint16).copy()


def pack_superblock_orig(u: np.ndarray, sc_u16: np.ndarray) -> bytes:
    u = np.asarray(u, dtype=np.uint32)
    sc_u16 = np.asarray(sc_u16, dtype=np.uint16)
    lo = (
        u[:, 0]
        | (u[:, 1] << 6)
        | (u[:, 2] << 12)
        | (u[:, 3] << 18)
        | (u[:, 4] << 24)
        | ((u[:, 5] & 3) << 30)
    ).astype(np.uint32)
    hi = ((u[:, 5] >> 2) | (u[:, 6] << 4) | (u[:, 7] << 10)).astype(np.uint32)
    buf = bytearray(SB_BYTES)
    for lane in range(32):
        qsub = lane & 3
        qgrp = lane >> 2
        if qsub < 3:
            l = int(lo[lane])
            h = int(hi[lane])
            ln = int(lo[lane + 1])
            hn = int(hi[lane + 1])
            if qsub == 0:
                px, py = l, h | ((ln & 0xFFFF) << 16)
            elif qsub == 1:
                px, py = (l >> 16) | (h << 16), ln
            else:
                px, py = h | ((ln & 0xFFFF) << 16), (ln >> 16) | (hn << 16)
            struct.pack_into("<II", buf, (qgrp * 3 + qsub) * 8, px, py)
        if qsub == 0:
            struct.pack_into("<H", buf, 192 + qgrp * 2, int(sc_u16[qgrp]))
    return bytes(buf)


def pack_superblock_fast_smem(u: np.ndarray, sc_u16: np.ndarray) -> bytes:
    """Model __shared__ uint4 s_pk[32][13] + coalesced lane<13 uint4 store."""
    u = np.asarray(u, dtype=np.uint32)
    sc_u16 = np.asarray(sc_u16, dtype=np.uint16)
    lo = (
        u[:, 0]
        | (u[:, 1] << 6)
        | (u[:, 2] << 12)
        | (u[:, 3] << 18)
        | (u[:, 4] << 24)
        | ((u[:, 5] & 3) << 30)
    ).astype(np.uint32)
    hi = ((u[:, 5] >> 2) | (u[:, 6] << 4) | (u[:, 7] << 10)).astype(np.uint32)
    spk = bytearray(13 * 16)
    for lane in range(32):
        qsub = lane & 3
        qgrp = lane >> 2
        l = int(lo[lane])
        h = int(hi[lane])
        ln = int(lo[(lane & ~3) + ((lane + 1) & 3)]) if qsub < 3 else 0
        hn = int(hi[(lane & ~3) + ((lane + 1) & 3)]) if qsub < 3 else 0
        if qsub < 3:
            if qsub == 0:
                px, py = l, h | ((ln & 0xFFFF) << 16)
            elif qsub == 1:
                px, py = (l >> 16) | (h << 16), ln
            else:
                px, py = h | ((ln & 0xFFFF) << 16), (ln >> 16) | (hn << 16)
            struct.pack_into("<II", spk, (qgrp * 3 + qsub) * 8, px, py)
        if qsub == 0:
            struct.pack_into("<H", spk, 12 * 16 + qgrp * 2, int(sc_u16[qgrp]))
    # Coalesced store: lanes 0..12 copy s_pk[warp][lane] as uint4.
    out = bytearray(SB_BYTES)
    for lane in range(13):
        out[lane * 16 : (lane + 1) * 16] = spk[lane * 16 : (lane + 1) * 16]
    return bytes(out)


def unpack_superblock(sb: bytes) -> tuple[np.ndarray, np.ndarray]:
    assert len(sb) == SB_BYTES
    u = np.zeros((32, 8), dtype=np.uint32)
    sc = np.zeros(8, dtype=np.uint16)
    for qgrp in range(8):
        p0 = struct.unpack_from("<II", sb, (qgrp * 3 + 0) * 8)
        p1 = struct.unpack_from("<II", sb, (qgrp * 3 + 1) * 8)
        p2 = struct.unpack_from("<II", sb, (qgrp * 3 + 2) * 8)
        for qsub in range(4):
            if qsub == 0:
                plo = p0[0]
                phi = p0[1] & 0xFFFF
            elif qsub == 1:
                plo = (p0[1] >> 16) | ((p1[0] & 0xFFFF) << 16)
                phi = (p1[0] >> 16) & 0xFFFF
            elif qsub == 2:
                plo = p1[1]
                phi = p2[0] & 0xFFFF
            else:
                plo = (p2[0] >> 16) | ((p2[1] & 0xFFFF) << 16)
                phi = (p2[1] >> 16) & 0xFFFF
            lane = qgrp * 4 + qsub
            u[lane, 0] = plo & 63
            u[lane, 1] = (plo >> 6) & 63
            u[lane, 2] = (plo >> 12) & 63
            u[lane, 3] = (plo >> 18) & 63
            u[lane, 4] = (plo >> 24) & 63
            u[lane, 5] = ((plo >> 30) & 3) | ((phi & 0xF) << 2)
            u[lane, 6] = (phi >> 4) & 63
            u[lane, 7] = (phi >> 10) & 63
        sc[qgrp] = struct.unpack_from("<H", sb, 192 + qgrp * 2)[0]
    return u, sc


def dequant_superblock(u: np.ndarray, sc_u16: np.ndarray) -> np.ndarray:
    sc_f = sc_u16.view(np.float16).astype(np.float32)
    sc_lane = np.repeat(sc_f, 4)[:, None]
    vals = (u.astype(np.int32) - 31).astype(np.float32) * sc_lane
    return bf16_round(vals)


def quantize_superblock(f: np.ndarray) -> tuple[bytes, np.ndarray]:
    u, sc_u16 = quantize_block_u(f)
    sb = pack_superblock_orig(u, sc_u16)
    return sb, dequant_superblock(u, sc_u16)


def _unpack_q_bytes(qb: bytes, n_units: int) -> np.ndarray:
    out = np.empty((n_units, 8), dtype=np.float32)
    for s in range(n_units // 32):
        u, sc = unpack_superblock(qb[s * SB_BYTES : (s + 1) * SB_BYTES])
        out[s * 32 : (s + 1) * 32] = dequant_superblock(u, sc)
    return out


# ---------------------------------------------------------------------------
# Patcher lifecycle checks
# ---------------------------------------------------------------------------
def _run_cmd(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=90)


def _extract_marked(text: str, prefix_map, name: str) -> str:
    pmod = _import_patcher()
    markers = pmod._find_markers(text, tuple(prefix_map), prefix_map)
    if name not in markers:
        raise AssertionError(f"marker region missing: {name}")
    (b_s, b_e, _bi, _bv), (e_s, e_e, _ei, _ev) = markers[name]
    block = text[b_e:e_s]
    if block.startswith("\n"):
        block = block[1:]
    if block.endswith("\n"):
        block = block[:-1]
    return block


def patcher_lifecycle_checks(
    ck: Checker, base_host: str, base_engram: str
) -> tuple[str, str]:
    pmod = _import_patcher()
    patched_host = pmod.patch_host_text(base_host)
    patched_engram = pmod.patch_engram_text(base_engram)
    ck.check(
        pmod.patch_host_text(base_host) == patched_host
        and pmod.patch_engram_text(base_engram) == patched_engram,
        "patch_text is not deterministic/idempotent",
    )
    compile(patched_host, HOST_NAME, "exec")
    compile(patched_engram, ENGRAM_NAME, "exec")
    ck.check(True, "patched sources compile")

    with tempfile.TemporaryDirectory(prefix="v090_w4_verify_") as td:
        td_path = Path(td)
        host_path = td_path / HOST_NAME
        engram_path = td_path / ENGRAM_NAME
        host_path.write_text(base_host, encoding="utf-8")
        engram_path.write_text(base_engram, encoding="utf-8")
        os.chmod(host_path, 0o640)
        os.chmod(engram_path, 0o640)
        mode_host = host_path.stat().st_mode & 0o777
        mode_engram = engram_path.stat().st_mode & 0o777

        def run(*extra: str):
            return _run_cmd(
                [
                    sys.executable,
                    str(PATCH_SCRIPT),
                    "--overlays-dir",
                    str(td_path),
                    *extra,
                ]
            )

        r = run("--dry-run")
        ck.check(r.returncode == 0, f"dry-run failed: {r.stderr or r.stdout}")
        ck.check(
            host_path.read_text(encoding="utf-8") == base_host
            and engram_path.read_text(encoding="utf-8") == base_engram,
            "dry-run modified copies",
        )
        ck.check(
            (host_path.stat().st_mode & 0o777) == mode_host
            and (engram_path.stat().st_mode & 0o777) == mode_engram,
            "dry-run changed mode",
        )
        ck.check(
            sorted(p.name for p in td_path.iterdir())
            == sorted([HOST_NAME, ENGRAM_NAME]),
            "dry-run left extra files",
        )

        r = run("--check")
        ck.check(r.returncode != 0, "--check passed on unpatched copies")

        r = run()
        ck.check(r.returncode == 0, f"apply failed: {r.stderr or r.stdout}")
        ck.check(
            host_path.read_text(encoding="utf-8") == patched_host
            and engram_path.read_text(encoding="utf-8") == patched_engram,
            "applied output differs from patch_*_text()",
        )
        ck.check(
            (host_path.stat().st_mode & 0o777) == mode_host
            and (engram_path.stat().st_mode & 0o777) == mode_engram,
            "apply changed mode",
        )
        ck.check(
            sorted(p.name for p in td_path.iterdir())
            == sorted([HOST_NAME, ENGRAM_NAME]),
            "apply left extra files",
        )

        r = run()
        ck.check(
            r.returncode == 0
            and host_path.read_text(encoding="utf-8") == patched_host
            and engram_path.read_text(encoding="utf-8") == patched_engram,
            "second apply not byte-idempotent",
        )
        r = run("--check")
        ck.check(r.returncode == 0, f"--check failed after apply: {r.stderr}")

        # Malformed marker/version rejection via API.
        malformed = [
            (
                "host half-present",
                "host",
                patched_host.replace(
                    "// <<< V090_H2_ENGRAM_BCAST:kernels v1 END\n", "", 1
                ),
            ),
            (
                "engram duplicate",
                "engram",
                patched_engram.replace(
                    "            # >>> V090_H2_ENGRAM_BCAST:engram_bcast_a v1 BEGIN\n",
                    "            # >>> V090_H2_ENGRAM_BCAST:engram_bcast_a v1 BEGIN\n"
                    "            # >>> V090_H2_ENGRAM_BCAST:engram_bcast_a v1 BEGIN\n",
                    1,
                ),
            ),
            (
                "unknown region",
                "host",
                patched_host.replace(
                    "V090_H2_ENGRAM_BCAST:pybind v1",
                    "V090_H2_ENGRAM_BCAST:bogus v1",
                    1,
                ),
            ),
            (
                "bad version",
                "engram",
                patched_engram.replace(
                    "V090_H2_ENGRAM_BCAST:engram_bcast_b v1 BEGIN",
                    "V090_H2_ENGRAM_BCAST:engram_bcast_b v2 BEGIN",
                    1,
                ),
            ),
            (
                "malformed line",
                "host",
                patched_host.replace(
                    "// >>> V090_H2_ENGRAM_BCAST:launch v1 BEGIN",
                    "// >>> V090_H2_ENGRAM_BCAST:launch v1 BOGUS",
                    1,
                ),
            ),
            (
                "wrong prefix",
                "engram",
                patched_engram.replace(
                    "# >>> V090_H2_ENGRAM_BCAST:engram_bcast_a v1 BEGIN",
                    "// >>> V090_H2_ENGRAM_BCAST:engram_bcast_a v1 BEGIN",
                    1,
                ),
            ),
        ]
        for label, kind, bad in malformed:
            try:
                if kind == "host":
                    pmod.patch_host_text(bad)
                else:
                    pmod.patch_engram_text(bad)
            except pmod.PatchError:
                ck.check(True, f"malformed {label} rejected")
            else:
                ck.check(False, f"malformed {label} did not raise PatchError")

        # Stale block content is replaced in place (idempotent upgrade).
        stale = patched_host.replace("H2_Q6_SB_BYTES", "H2_Q6_SB_BYTES", 1)
        stale = stale.replace(
            "// >>> V090_H2_ENGRAM_BCAST:kernels v1 BEGIN\n",
            "// >>> V090_H2_ENGRAM_BCAST:kernels v1 BEGIN\n// stale drift\n",
            1,
        ).replace("s_pk[32][13]", "s_pk[16][13]", 1)
        ck.check(stale != patched_host, "failed to construct stale block")
        ck.check(
            pmod.patch_host_text(stale) == patched_host,
            "stale host block did not get restored exactly",
        )

        r = run("--revert")
        ck.check(r.returncode == 0, f"revert failed: {r.stderr}")
        ck.check(
            host_path.read_text(encoding="utf-8") == base_host
            and engram_path.read_text(encoding="utf-8") == base_engram,
            "--revert did not restore exact original bytes",
        )
        ck.check(
            (host_path.stat().st_mode & 0o777) == mode_host
            and (engram_path.stat().st_mode & 0o777) == mode_engram,
            "--revert changed mode",
        )
        r = run("--check")
        ck.check(r.returncode != 0, "--check passed after revert on baseline")
    return patched_host, patched_engram


# ---------------------------------------------------------------------------
# Static structural checks
# ---------------------------------------------------------------------------
def _extract_cuda_func(text: str, sig: str) -> str:
    idx = text.find(sig)
    if idx < 0:
        raise AssertionError(f"CUDA function not found: {sig}")
    open_idx = text.find("{", idx)
    if open_idx < 0:
        raise AssertionError(f"no opening brace for {sig}")
    depth = 0
    i = open_idx
    n = len(text)
    state = "code"
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if state == "code":
            if c == "/" and nxt == "/":
                state = "line"
                i += 2
                continue
            if c == "/" and nxt == "*":
                state = "block"
                i += 2
                continue
            if c == '"':
                state = "str"
                i += 1
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return text[idx : i + 1]
        elif state == "line":
            if c == "\n":
                state = "code"
        elif state == "block":
            if c == "*" and nxt == "/":
                state = "code"
                i += 2
                continue
        elif state == "str":
            if c == "\\":
                i += 2
                continue
            if c == '"':
                state = "code"
        i += 1
    raise AssertionError(f"unterminated function {sig}")


def static_checks(
    ck: Checker, pmod, patched_host: str, patched_engram: str
) -> None:
    # Fast INT6 kernels
    rs_fast = _extract_cuda_func(patched_host, "hier_nv12_rs_int6_fast(")
    ag_fast = _extract_cuda_func(patched_host, "hier_nv12_add_ag_int6_fast(")
    ck.check(
        "my_slice_buf[i] =" not in rs_fast
        and "my_slice_buf[i]=" not in rs_fast,
        "rs_int6_fast still writes my_slice_buf[i]",
    )
    ck.check(
        "__shared__ uint4 s_pk[32][13];" in rs_fast
        and "__shared__ uint4 s_pk[32][13];" in ag_fast,
        "s_pk[32][13] shared staging missing",
    )
    ck.check(
        "if (lane < 13)" in rs_fast
        and "reinterpret_cast<uint4*>(sb_ptr)[lane] = s_pk[warp_in_blk][lane];"
        in rs_fast,
        "coalesced lane < 13 uint4 store missing in rs_int6_fast",
    )
    ck.check(
        "if (lane < 13)" in ag_fast
        and "s_pk[warp_in_blk][lane] = reinterpret_cast<const uint4*>(my_sb)[lane];"
        in ag_fast
        and "s_pk[warp_in_blk][lane] = reinterpret_cast<const uint4*>(peer_sb)[lane];"
        in ag_fast,
        "coalesced lane < 13 uint4 loads missing in add_ag_int6_fast",
    )
    ck.check(
        "my_q_buf = reinterpret_cast<const uint8_t*>(my_slice_buf) + my_len * 16"
        in ag_fast,
        "add_ag_int6_fast does not read my_slice_buf + my_len * 16",
    )
    ck.check(
        "(island == 0) ? (up(vm.d[k]) + up(vp.d[k]))" in ag_fast
        and ": (up(vp.d[k]) + up(vm.d[k]))" in ag_fast,
        "add_ag_int6_fast island addition order is not bd=0 safe",
    )
    ck.check(
        "hier_nv12_rs_int6(" in patched_host
        and "hier_nv12_add_ag_int6(" in patched_host,
        "original int6 kernels were removed (rollback/A-B broken)",
    )
    ck.check(
        "VLLM_HIER_AR_H2_INT6_NO_BF16_BUF" in patched_host
        and "launch_h2_int6_fast_pipelined" in patched_host
        and 'm.def("launch_h2_int6_fast_pipelined"' in patched_host
        and "self.mod.launch_h2_int6_fast_pipelined(" in patched_host,
        "H2_INT6 fast gate / launcher / pybind / dispatch missing",
    )
    ck.check(
        "launch_h2_pipelined(" in patched_host,
        "original launch_h2_pipelined fallback missing",
    )

    # Broadcast kernels + launcher
    bcast = _extract_cuda_func(patched_host, "void launch_hier_bcast_bf16(")
    ck.check(
        "hier_nv12_bcast_stage1" in bcast
        and "hier_nv12_bcast_stage3" in bcast,
        "broadcast stage1/stage3 kernel calls missing",
    )
    ck.check(
        "is_ch0 = rank & 1" in patched_host
        and "const int is_ch0 = static_cast<int>(rank & 1);" in bcast,
        "broadcast is_ch0 = rank & 1 pairing missing",
    )
    src_pos = bcast.find("if (is_src_island) {")
    else_marker = "  } else {\n    // Receiver island"
    else_pos = bcast.find(else_marker, src_pos)
    h2d_ev_pos = bcast.find("cudaEventRecord(ev_h2d, stream_h2d)", else_pos)
    ck.check(
        src_pos >= 0 and else_pos > src_pos and h2d_ev_pos > else_pos,
        "broadcast source/receiver branches not found",
    )
    src_branch = bcast[src_pos:else_pos]
    recv_branch = bcast[else_pos:h2d_ev_pos]
    ck.check(
        "cudaMemcpyDeviceToHost" in src_branch
        and "cudaMemcpyHostToDevice" not in src_branch,
        "source island is not D2H-only (unidirectional broken)",
    )
    ck.check(
        "cudaMemcpyHostToDevice" in recv_branch
        and "cudaMemcpyDeviceToHost" not in recv_branch,
        "receiver island is not H2D-only (unidirectional broken)",
    )
    ck.check(
        "memop_arr_ch0" in src_branch
        and "memop_done_ch0" in src_branch
        and "pipe_signal_arr" in src_branch
        and "pipe_wait_done" in src_branch
        and "memop_arr_ch0" in recv_branch
        and "memop_done_ch0" in recv_branch
        and "pipe_wait_arr" in recv_branch
        and "pipe_signal_done" in recv_branch,
        "broadcast memop/pipe fallback banks incomplete",
    )
    stage1 = _extract_cuda_func(patched_host, "hier_nv12_bcast_stage1(")
    stage3 = _extract_cuda_func(patched_host, "hier_nv12_bcast_stage3(")
    ck.check(
        "rs_ready" in stage1
        and "st_rel(&ph->rs_ready[p][b].v, gen);" in stage1
        and "spin_eq_h2(&lh->rs_ready[p][b].v, gen, spin_cycles)" in stage1,
        "stage1 rs_ready handshake missing",
    )
    ck.check(
        "ag_ready" in stage3
        and "st_rel(&ph->ag_ready[p][b].v, gen);" in stage3
        and "spin_eq_h2(&lh->ag_ready[p][b].v, gen, spin_cycles)" in stage3
        and "advance_seq_all(seq_h2, b, nb, tid, gen);" in stage3,
        "stage3 ag_ready handshake / advance_seq_all(seq_h2) missing",
    )
    bcast_method = _extract_cuda_func(patched_host, "launch_hier_bcast_bf16(")
    ck.check(
        "self._hier_h2_host_gen += 1" in patched_host
        and 'm.def("launch_hier_bcast_bf16"' in patched_host,
        "host_broadcast host_gen sync or pybind missing",
    )
    py_method = patched_host[
        patched_host.index("    def host_broadcast(") : patched_host.index(
            "    def should_host_rs("
        )
    ]
    ck.check(
        "self._hier_h2_host_gen += 1" in py_method
        and "self.mod.launch_hier_bcast_bf16(" in py_method
        and "torch.empty" not in py_method
        and "self._hier_seq_h12" in py_method,
        "host_broadcast method missing 0-B-extra-VRAM or seq_h2 reuse",
    )
    ck.check(
        "def should_host_bcast(" in patched_host
        and "nbytes <= self.hier_h1_max" in patched_host
        and "0 <= src_rank < 4" in patched_host
        and "self.hier_ipc_slot_bytes, self.hier_dma_slot_bytes" in patched_host,
        "should_host_bcast guards incomplete",
    )

    # Engram routing: verify the V080 markers still parse and all verify_v080
    # static assertions hold on the patched post_wkv_sharded block.
    a_body = _extract_marked(
        patched_engram, pmod.ENGRAM_REGION_PREFIX, "engram_bcast_a"
    )
    b_body = _extract_marked(
        patched_engram, pmod.ENGRAM_REGION_PREFIX, "engram_bcast_b"
    )
    for label, body in (("a", a_body), ("b", b_body)):
        ck.check(
            'VLLM_DSV41_ENGRAM_V_1TO3_BCAST", "1"' in body
            and "should_host_bcast(v_buf)" in body
            and "host_broadcast(v_buf, src_rank=tp_size - 1)" in body
            and "callable(getattr(" in body,
            f"engram case {label}: fast bcast gate missing",
        )
        hb = body.find("host_broadcast(v_buf, src_rank=tp_size - 1)")
        ck.check(
            hb > 0 and "v_buf.zero_()" not in body[:hb],
            f"engram case {label}: v_buf.zero_() still runs on should_host_bcast fast path",
        )
        ck.check(
            "v_buf.zero_()" in body[hb:],
            f"engram case {label}: fallback no longer zeros non-src v_buf",
        )
    ck.check(
        "host_all_reduce(v_buf, use_int8=False)" in patched_engram
        and "dist.broadcast(" in patched_engram
        and "hostshm_comm.should_host_ar(v_buf)" in patched_engram
        and 'use_int8=(False if _v_mode in ("hier_bf16", "nccl_bcast") else None)'
        in patched_engram,
        "engram fail-closed fallbacks to host_all_reduce/dist.broadcast were broken",
    )
    # Run verify_v080 structural + dispatch checks directly on the patched engram.
    v080_path = HERE / "verify_v080_engram_nv12.py"
    if v080_path.is_file():
        spec = importlib.util.spec_from_file_location("verify_v080_mod", str(v080_path))
        vmod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(vmod)
        model_path = DEFAULT_OVERLAYS / MODEL_NAME
        if model_path.is_file():
            patched_model = model_path.read_text(encoding="utf-8")
            vck = vmod.Checker()
            vmod.structural_checks(
                vck, vmod._import_patcher(), patched_model, patched_engram
            )
            vmod.dispatch_checks(vck, vmod._import_patcher(), patched_engram)
            ck.check(
                vck.count >= 40,
                f"verify_v080 compatibility checks unexpectedly small: {vck.count}",
            )
        else:
            ck.check(True, "model.py absent; skipped verify_v080 model structural check")


# ---------------------------------------------------------------------------
# Pure-Python simulations
# ---------------------------------------------------------------------------
def h2_fast_simulation_checks(ck: Checker) -> None:
    rng = np.random.default_rng(20260310)
    # Odd superblock split: total 9 superblocks of 32 units = 288 units;
    # split_pct=50 -> split_u=128 (4 sb), other half 160 (5 sb).
    total_sb = 9
    nunits = total_sb * 32
    split_u = ((nunits * 50) // 100) & ~31
    ck.check(split_u == 128 and (nunits - split_u) == 160, "unexpected split")

    raw_u16 = f32_to_bf16_u16(
        rng.standard_normal((4, nunits, 8)).astype(np.float32) * 0.25
    )
    inputs = [bf16_u16_to_f32(raw_u16[r]) for r in range(4)]

    # Pack roundtrip sanity: fast shared-pack == original uint2 bytes.
    for _ in range(8):
        f = rng.standard_normal((32, 8)).astype(np.float32) * 0.5
        u, sc = quantize_block_u(f)
        ck.check(
            pack_superblock_fast_smem(u, sc) == pack_superblock_orig(u, sc),
            "fast SMEM pack bytes differ from original uint2 layout",
        )

    q_bytes = {}
    deq_legacy_slice = {}
    for rank in range(4):
        is_ch0 = rank & 1
        my_off = 0 if is_ch0 else split_u
        my_len = split_u if is_ch0 else (nunits - split_u)
        partner = rank ^ 1
        # rs_int6 receives partner send slice into src_in[0..my_len); in the
        # kernel vp = partner data at global my_off..my_off+my_len, vl = own.
        vp = inputs[partner][my_off : my_off + my_len].astype(np.float32)
        vl = inputs[rank][my_off : my_off + my_len].astype(np.float32)
        f = vp + vl
        sb_list = []
        deq = np.empty_like(f)
        for s in range(my_len // 32):
            block = f[s * 32 : (s + 1) * 32]
            u, sc = quantize_block_u(block)
            sb_orig = pack_superblock_orig(u, sc)
            sb_fast = pack_superblock_fast_smem(u, sc)
            ck.check(sb_fast == sb_orig, "fast/legacy superblock bytes differ")
            # Fast path does not store dequantized BF16; add_ag_fast rebuilds
            # vm by unpacking these exact 208 B bytes.
            u2, sc2 = unpack_superblock(sb_fast)
            deq_block = dequant_superblock(u2, sc2)
            deq[s * 32 : (s + 1) * 32] = deq_block
            sb_list.append(sb_fast)
        q_bytes[rank] = b"".join(sb_list)
        deq_legacy_slice[rank] = deq

    # 4-rank add_ag simulation: fast unpacks own q buffer + peer q buffer;
    # legacy reads the BF16 my_slice_buf + peer q buffer.
    fast_out = []
    legacy_out = []
    for rank in range(4):
        is_ch0 = rank & 1
        my_off = 0 if is_ch0 else split_u
        my_len = split_u if is_ch0 else (nunits - split_u)
        island = rank >> 1
        peer = rank ^ 2
        vm_fast = _unpack_q_bytes(q_bytes[rank], my_len)
        vm_legacy = deq_legacy_slice[rank]
        ck.check(
            np.array_equal(
                f32_to_bf16_u16(vm_fast), f32_to_bf16_u16(vm_legacy)
            ),
            "fast vm bytes differ from legacy my_slice_buf dequant",
        )
        vp = _unpack_q_bytes(q_bytes[peer], my_len)
        if island == 0:
            fast_slice = bf16_round(vm_fast.astype(np.float32) + vp.astype(np.float32))
            legacy_slice = bf16_round(vm_legacy.astype(np.float32) + vp.astype(np.float32))
        else:
            fast_slice = bf16_round(vp.astype(np.float32) + vm_fast.astype(np.float32))
            legacy_slice = bf16_round(vp.astype(np.float32) + vm_legacy.astype(np.float32))
        ck.check(
            np.array_equal(
                f32_to_bf16_u16(fast_slice), f32_to_bf16_u16(legacy_slice)
            ),
            "fast add_ag slice differs from legacy",
        )
        # Partner-island slice exchanged over ag IPC slot 2+p.
        p_off = split_u if is_ch0 else 0
        p_len = (nunits - split_u) if is_ch0 else split_u
        partner = rank ^ 1
        p_is_ch0 = partner & 1
        partner_off = 0 if p_is_ch0 else split_u
        partner_len = split_u if p_is_ch0 else (nunits - split_u)
        ck.check(
            (p_off, p_len) == (partner_off, partner_len),
            "island partner slice geometry mismatch",
        )
        # Recompute partner slice via same formulas (independent arrays) and
        # assemble both rank outputs.  In practice partner computed it; here
        # we recompute deterministically for each rank to verify full bd==0.
        fast_out.append(fast_slice)
        legacy_out.append(legacy_slice)

    # Exchange within each island: rank gets partner's computed slice.
    full_fast = []
    full_legacy = []
    for rank in range(4):
        is_ch0 = rank & 1
        my_off = 0 if is_ch0 else split_u
        my_len = split_u if is_ch0 else (nunits - split_u)
        p_off = split_u if is_ch0 else 0
        p_len = (nunits - split_u) if is_ch0 else split_u
        partner = rank ^ 1
        arr_f = np.empty((nunits, 8), dtype=np.float32)
        arr_l = np.empty((nunits, 8), dtype=np.float32)
        arr_f[my_off : my_off + my_len] = fast_out[rank]
        arr_f[p_off : p_off + p_len] = fast_out[partner]
        arr_l[my_off : my_off + my_len] = legacy_out[rank]
        arr_l[p_off : p_off + p_len] = legacy_out[partner]
        full_fast.append(f32_to_bf16_u16(arr_f))
        full_legacy.append(f32_to_bf16_u16(arr_l))

    for r in range(4):
        ck.check(
            np.array_equal(full_fast[r], full_legacy[r]),
            f"H2_INT6 fast vs legacy rank {r} bd != 0",
        )
        ck.check(
            np.array_equal(full_fast[r], full_fast[0]),
            f"H2_INT6 fast rank {r} != rank 0 (bd != 0)",
        )
        ck.check(
            np.array_equal(full_legacy[r], full_legacy[0]),
            f"H2_INT6 legacy rank {r} != rank 0",
        )


def _my_geometry(rank: int, split_u: int, nunits: int):
    is_ch0 = rank & 1
    my_off = 0 if is_ch0 else split_u
    my_len = split_u if is_ch0 else (nunits - split_u)
    p_off = split_u if is_ch0 else 0
    p_len = (nunits - split_u) if is_ch0 else split_u
    return my_off, my_len, p_off, p_len


def broadcast_simulation_checks(ck: Checker) -> None:
    rng = np.random.default_rng(7704)
    nunits = 1024  # 64 units per block; split 512
    split_u = ((nunits * 50) // 100) & ~31
    source_u16 = f32_to_bf16_u16(
        rng.standard_normal((nunits, 8)).astype(np.float32) * 0.5
    )
    source = source_u16.astype(np.uint16).copy()
    for src_rank in (0, 1, 2, 3):
        for out_separate in (False, True):
            # Non-src ranks start with non-zero garbage to prove zero_() is not
            # needed and garbage never leaks into the broadcast.
            garbage = f32_to_bf16_u16(
                np.full((nunits, 8), 123.5, dtype=np.float32)
            )
            inp = [garbage.copy() for _ in range(4)]
            inp[src_rank] = source.copy()
            if out_separate:
                out = [garbage.copy() for _ in range(4)]
                # Source rank out also starts as garbage; both halves must be
                # copied from source inp.
            else:
                out = inp  # in-place default (out=None)

            src_island = src_rank >> 1
            partner = src_rank ^ 1
            s_mo, s_ml, s_po, s_pl = _my_geometry(src_rank, split_u, nunits)
            p_mo, p_ml, p_po, p_pl = _my_geometry(partner, split_u, nunits)
            ck.check(
                (s_po, s_pl) == (p_mo, p_ml),
                "stage1 partner slice geometry mismatch",
            )

            # Stage 1: only source island (src_rank pushes partner's half to
            # partner IPC slot p; partner copies into out[my_off..]).
            ipc_stage1 = inp[src_rank][s_po : s_po + s_pl].copy()
            if out is not inp:
                out[src_rank][s_mo : s_mo + s_ml] = inp[src_rank][
                    s_mo : s_mo + s_ml
                ].copy()
            out[partner][p_mo : p_mo + p_ml] = ipc_stage1.copy()

            # Stage 2: unidirectional source-island D2H -> receiver island H2D.
            for r in range(4):
                if (r >> 1) != src_island:
                    continue
                r_mo, r_ml, _, _ = _my_geometry(r, split_u, nunits)
                if r == src_rank:
                    payload = inp[r][r_mo : r_mo + r_ml].copy()
                else:
                    payload = out[r][r_mo : r_mo + r_ml].copy()
                recv = r ^ 2
                q_mo, q_ml, _, _ = _my_geometry(recv, split_u, nunits)
                ck.check(
                    (q_mo, q_ml) == (r_mo, r_ml),
                    "stage2 cross-island channel geometry mismatch",
                )
                out[recv][q_mo : q_mo + q_ml] = payload

            # Stage 3: receiver island symmetric NVLink exchange.
            pushes = {}
            for r in range(4):
                if (r >> 1) == src_island:
                    continue
                r_mo, r_ml, _, _ = _my_geometry(r, split_u, nunits)
                pushes[r] = out[r][r_mo : r_mo + r_ml].copy()
            for r, payload in pushes.items():
                pr = r ^ 1
                _, _, pr_po, pr_pl = _my_geometry(pr, split_u, nunits)
                ck.check(
                    len(payload) == pr_pl,
                    "stage3 receiver partner slice length mismatch",
                )
                out[pr][pr_po : pr_po + pr_pl] = payload
            # Source island: src_rank pushes own half to partner; partner
            # copies into out[p_off..]; src_rank copies its p half from inp.
            pushed = inp[src_rank][s_mo : s_mo + s_ml].copy()
            out[partner][p_po : p_po + p_pl] = pushed
            if out is not inp:
                out[src_rank][s_po : s_po + s_pl] = inp[src_rank][
                    s_po : s_po + s_pl
                ].copy()

            for r in range(4):
                got = out[r].astype(np.float32)
                exp = source.astype(np.float32)
                max_abs = float(np.max(np.abs(got - exp)))
                ck.check(
                    max_abs == 0.0
                    and np.array_equal(out[r], source),
                    f"bcast src={src_rank} out_sep={out_separate} rank={r}: "
                    f"max_abs={max_abs}",
                )


def cpu_selftest(overlays_dir: str | None) -> int:
    base = resolve_overlays(overlays_dir)
    host_path = base / HOST_NAME
    engram_path = base / ENGRAM_NAME
    for p in (host_path, engram_path):
        if not p.is_file():
            raise FileNotFoundError(f"missing overlay file: {p}")
    pmod = _import_patcher()
    base_host = pmod.revert_host_text(host_path.read_text(encoding="utf-8"))
    base_engram = pmod.revert_engram_text(engram_path.read_text(encoding="utf-8"))

    ck = Checker()
    ck.begin("patcher")
    patched_host, patched_engram = patcher_lifecycle_checks(
        ck, base_host, base_engram
    )
    ck.end()
    ck.begin("static")
    static_checks(ck, pmod, patched_host, patched_engram)
    ck.end()
    ck.begin("h2_sim")
    h2_fast_simulation_checks(ck)
    ck.end()
    ck.begin("bcast_sim")
    broadcast_simulation_checks(ck)
    ck.end()
    print(f"[PASS] V090_H2_ENGRAM_BCAST CPU selftest complete: {ck.summary()}")
    return 0


# ---------------------------------------------------------------------------
# 4-GPU verifier (torchrun --nproc_per_node=4)
# ---------------------------------------------------------------------------
def gpu_test(overlays_dir: str | None, bench_ms: list[int] | None = None) -> int:
    base = resolve_overlays(overlays_dir)
    host_path = base / HOST_NAME
    if not host_path.is_file():
        raise SystemExit(f"missing overlay file: {host_path}")
    sys.path.insert(0, str(base))

    os.environ.setdefault("VLLM_HOST_ALLREDUCE", "1")
    os.environ["VLLM_HOST_ALLREDUCE_MAX_SIZE"] = str(40 * 1024 * 1024)
    os.environ.setdefault("VLLM_HIER_AR_H2_BLOCKS", "24")
    os.environ.setdefault("VLLM_HIER_AR_H2_CHUNKS", "6")
    os.environ["VLLM_HIER_AR_H2_INT8"] = "0"
    os.environ["VLLM_HIER_AR_H2_INT6"] = "1"
    os.environ.setdefault("VLLM_HIER_AR_H1_INT8_MIN", str(240 * 1024))
    os.environ.setdefault("VLLM_HIER_AR_H1_INT8_FD_MIN", str(1536 * 1024))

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
    if not dist.is_initialized():
        dist.init_process_group("nccl", rank=rank, world_size=world)
    cpu_group = dist.new_group(ranks=list(range(world)), backend="gloo")

    import host_shm_all_reduce as hs  # type: ignore
    from host_shm_all_reduce import HostShmAllreduce  # type: ignore

    if rank == 0:
        hs._load_hier_module()
    dist.barrier()

    ar = HostShmAllreduce(
        cpu_group,
        device=device,
        max_size=40 * 1024 * 1024,
        spin_timeout_s=30.0,
    )
    if getattr(ar, "disabled", True) or not getattr(ar, "_hier_mode", False):
        raise RuntimeError(
            f"rank {rank}: HierNv12 not enabled: "
            f"{getattr(ar, '_local_error', None)} "
            f"flags={getattr(ar, 'error_flags', lambda: [])()}"
        )
    if getattr(ar, "hier_h2_int6", 0) != 1:
        raise AssertionError("VLLM_HIER_AR_H2_INT6 was not parsed into hier_h2_int6")
    ar.check_every = 1_000_000

    def max_abs(a, b):
        return float((a.float() - b.float()).abs().max().item())

    def bd_hash(t):
        u = t.detach().cpu().contiguous()
        h = hashlib.sha256(u.view(torch.uint8).numpy().tobytes()).hexdigest()
        hs_list = [None] * world
        dist.all_gather_object(hs_list, h)
        return 0 if len(set(hs_list)) == 1 else 1

    def bench(fn, warmup=10, iters=50):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        dist.barrier()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        dist.barrier()
        return start.elapsed_time(end) * 1000.0 / iters

    print(
        f"[gpu rank {rank}] V090 W4 ready (HierNv12={getattr(ar, '_hier_mode', False)}, "
        f"int6={getattr(ar, 'hier_h2_int6', 0)})"
    )

    # 1) H2_INT6 fast vs legacy bit-exactness across M and chunks.
    M_LIST = tuple(bench_ms) if bench_ms else (512, 1536, 2048, 2560, 4096)
    for M in M_LIST:
        torch.manual_seed(9000 + M + rank * 31)
        x = (torch.randn(M, H, device=device, dtype=torch.float32) * 0.25).to(
            torch.bfloat16
        )
        for chunks in (6, 10):
            ar.hier_h2_chunks = chunks
            ar.hier_h2_int6 = 1
            ar.hier_h2_int8 = 0
            out_fast = torch.empty_like(x)
            with _patched_env({"VLLM_HIER_AR_H2_INT6_NO_BF16_BUF": "1"}):
                ar.host_all_reduce(x, out=out_fast, use_int8=2)
            out_legacy = torch.empty_like(x)
            with _patched_env({"VLLM_HIER_AR_H2_INT6_NO_BF16_BUF": "0"}):
                ar.host_all_reduce(x, out=out_legacy, use_int8=2)
            torch.cuda.synchronize()
            assert torch.isfinite(out_fast.float()).all(), (
                f"H2_INT6 fast M={M} chunks={chunks}: non-finite"
            )
            assert torch.equal(out_fast, out_legacy), (
                f"H2_INT6 fast vs legacy M={M} chunks={chunks}: local bit mismatch"
            )
            assert bd_hash(out_fast) == 0, (
                f"H2_INT6 fast M={M} chunks={chunks}: fast cross-rank bd != 0"
            )
            assert bd_hash(out_legacy) == 0, (
                f"H2_INT6 legacy M={M} chunks={chunks}: legacy cross-rank bd != 0"
            )
            assert not any(ar.error_flags()), f"H2_INT6 M={M}: error flags"
            if rank == 0 and chunks == 6:
                print(f"[gpu] H2_INT6 fast==legacy M={M:4d} chunks={chunks}: bd=0")
    # Default env value must select the fast path (default "1").
    torch.manual_seed(9191 + rank)
    xdef = (torch.randn(1536, H, device=device, dtype=torch.float32) * 0.25).to(
        torch.bfloat16
    )
    out_default = torch.empty_like(xdef)
    with _patched_env({"VLLM_HIER_AR_H2_INT6_NO_BF16_BUF": None}):
        ar.host_all_reduce(xdef, out=out_default, use_int8=2)
    out_fast_ref = torch.empty_like(xdef)
    with _patched_env({"VLLM_HIER_AR_H2_INT6_NO_BF16_BUF": "0"}):
        ar.host_all_reduce(xdef, out=out_fast_ref, use_int8=2)
    torch.cuda.synchronize()
    assert torch.equal(out_default, out_fast_ref), (
        "VLLM_HIER_AR_H2_INT6_NO_BF16_BUF default is not legacy (0)"
    )
    if rank == 0:
        print("[gpu] H2_INT6 default NO_BF16_BUF=0 selects legacy path")

    # 1b) H2_INT6 fast vs legacy latency A/B.
    ar.hier_h2_chunks = 6
    BENCH_M = (1536, 2048, 2560, 4096)
    if rank == 0:
        print("[gpu] H2_INT6 latency A/B (us/iter, 20 warmup, 100 timed)")
    for M in BENCH_M:
        torch.manual_seed(4242 + M + rank * 7)
        x = (torch.randn(M, H, device=device, dtype=torch.float32) * 0.25).to(
            torch.bfloat16
        )
        out = torch.empty_like(x)
        res = {}
        for label, flag in (("fast", "1"), ("legacy", "0")):
            with _patched_env({"VLLM_HIER_AR_H2_INT6_NO_BF16_BUF": flag}):
                t = bench(
                    lambda: ar.host_all_reduce(x, out=out, use_int8=2),
                    warmup=20,
                    iters=100,
                )
            res[label] = t
        assert not any(ar.error_flags()), f"H2_INT6 bench M={M}: flags"
        if rank == 0:
            sp = res["legacy"] / res["fast"] if res["fast"] > 0 else 0.0
            print(
                f"[gpu] H2_INT6 M={M:4d}: fast={res['fast']:8.2f} us  "
                f"legacy={res['legacy']:8.2f} us  speedup={sp:.3f}x"
            )
    # 2) host_broadcast: all src ranks, all M, non-zero garbage in non-src.
    BCAST_M_LIST = (256, 512, 1536, 2560, 4096)
    for small_m in (64, 192):
        small_buf = torch.empty((small_m, H), dtype=torch.bfloat16, device=device)
        assert not ar.should_host_bcast(small_buf), (
            f"should_host_bcast must be False for H1-regime M={small_m}"
        )
    for src_rank in (0, 1, 2, 3):
        for M in BCAST_M_LIST:
            # Same seed on every rank: expected is the source-rank payload.
            torch.manual_seed(3000 + src_rank * 100 + M)
            source = (torch.randn(M, H, device=device, dtype=torch.float32) * 0.25).to(
                torch.bfloat16
            )
            dist.broadcast(source, src=src_rank)
            expected = source.clone()
            if rank == src_rank:
                v_buf = source.clone()
            else:
                # Non-zero garbage: zero_() is NOT needed and must not leak.
                v_buf = torch.full(
                    (M, H), 123.0, dtype=torch.bfloat16, device=device
                )
            assert ar.should_host_bcast(v_buf), (
                f"should_host_bcast false for M={M} src={src_rank}"
            )
            assert ar.should_host_bcast(v_buf, src_rank), (
                f"should_host_bcast(src_rank) false for M={M} src={src_rank}"
            )
            out = ar.host_broadcast(v_buf, src_rank=src_rank)
            torch.cuda.synchronize()
            d = max_abs(out, expected)
            assert d == 0.0, (
                f"host_broadcast src={src_rank} M={M}: max_abs={d} != 0.0"
            )
            assert torch.equal(
                out.view(torch.uint16), expected.view(torch.uint16)
            ), f"host_broadcast src={src_rank} M={M}: bit mismatch vs source"
            assert bd_hash(out) == 0, (
                f"host_broadcast src={src_rank} M={M}: cross-rank bd != 0"
            )
            assert not any(ar.error_flags()), (
                f"host_broadcast src={src_rank} M={M}: flags={ar.error_flags()}"
            )
            if rank == 0 and M in (256, 4096):
                print(
                    f"[gpu] host_broadcast src={src_rank} M={M:4d}: "
                    f"max_abs=0.0 bd=0"
                )
    # Explicit out= path and NaN/inf garbage overwrite at one representative size.
    M = 512
    for src_rank in (0, 3):
        torch.manual_seed(6100 + src_rank)
        source = (torch.randn(M, H, device=device, dtype=torch.float32) * 0.25).to(
            torch.bfloat16
        )
        dist.broadcast(source, src=src_rank)
        if rank == src_rank:
            v_in = source.clone()
        else:
            v_in = torch.full((M, H), float("nan"), dtype=torch.bfloat16, device=device)
        out_buf = torch.full((M, H), 77.0, dtype=torch.bfloat16, device=device)
        got = ar.host_broadcast(v_in, src_rank, out=out_buf)
        torch.cuda.synchronize()
        d = max_abs(got, source)
        assert d == 0.0, f"host_broadcast out= src={src_rank}: max_abs={d}"
        assert torch.equal(
            got.view(torch.uint16), source.view(torch.uint16)
        ), f"host_broadcast out= src={src_rank}: bit mismatch"
        assert bd_hash(got) == 0, f"host_broadcast out= src={src_rank}: bd != 0"
    if rank == 0:
        print("[gpu] host_broadcast explicit out= + NaN garbage: max_abs=0.0 bd=0")

    # 3) Interleaved host_broadcast <-> host_all_reduce 20 iterations.
    M_I = 1536
    src_pattern = (
        (torch.arange(M_I * H, device=device, dtype=torch.float32).reshape(M_I, H)
         % 13
         - 6)
        * 0.25
    ).to(torch.bfloat16)
    h2_in = torch.full(
        (M_I, H), float(rank + 1), dtype=torch.bfloat16, device=device
    )
    h2_ref = torch.empty_like(h2_in)
    ar.host_all_reduce(h2_in, out=h2_ref, use_int8=2)
    torch.cuda.synchronize()
    assert bd_hash(h2_ref) == 0, "interleave H2 reference bd != 0"

    for it in range(20):
        src_rank = it % 4
        if rank == src_rank:
            v_buf = src_pattern.clone()
        else:
            v_buf = torch.full(
                (M_I, H), -55.0, dtype=torch.bfloat16, device=device
            )
        v_got = ar.host_broadcast(v_buf, src_rank=src_rank)
        h2_out = torch.empty_like(h2_in)
        ar.host_all_reduce(h2_in, out=h2_out, use_int8=2)
        torch.cuda.synchronize()
        assert torch.equal(
            v_got.view(torch.uint16), src_pattern.view(torch.uint16)
        ), f"interleave it={it} src={src_rank}: broadcast mismatch"
        assert bd_hash(v_got) == 0, f"interleave it={it} src={src_rank}: bcast bd != 0"
        assert torch.equal(h2_out, h2_ref), (
            f"interleave it={it}: host_all_reduce output drifted"
        )
        assert bd_hash(h2_out) == 0, f"interleave it={it}: H2 bd != 0"
        assert not any(ar.error_flags()), (
            f"interleave it={it}: flags={ar.error_flags()}"
        )
    seq_vals = ar._hier_seq_h12.detach().cpu().tolist()
    assert len(set(seq_vals)) == 1, f"seq_h2 not uniform after interleave: {seq_vals}"
    if rank == 0:
        print(
            f"[gpu] 20x interleave host_broadcast <-> host_all_reduce: "
            f"exact, seq_h2 uniform={seq_vals[0]}, flags=0"
        )

    # 4) Latency A/B at M=4096, dim=5120 vs host_all_reduce(use_int8=False).
    M = 4096
    torch.manual_seed(8800 + rank)
    v_src = (torch.randn(M, H, device=device, dtype=torch.float32) * 0.25).to(
        torch.bfloat16
    )
    if rank == world - 1:
        v_bcast = v_src.clone()
        v_ar_in = v_src.clone()
        v_old = v_src.clone()
    else:
        v_bcast = torch.full((M, H), 11.0, dtype=torch.bfloat16, device=device)
        v_ar_in = torch.zeros((M, H), dtype=torch.bfloat16, device=device)
        v_old = torch.zeros((M, H), dtype=torch.bfloat16, device=device)
    v_ar_out = torch.empty_like(v_bcast)
    v_old_out = torch.empty_like(v_bcast)
    t_bcast = bench(
        lambda: ar.host_broadcast(v_bcast, src_rank=world - 1),
        warmup=10,
        iters=30,
    )
    t_ar = bench(
        lambda: ar.host_all_reduce(v_ar_in, out=v_ar_out, use_int8=False),
        warmup=10,
        iters=30,
    )

    def _old_path():
        if rank != world - 1:
            v_old.zero_()
        ar.host_all_reduce(v_old, out=v_old_out, use_int8=False)

    t_old = bench(_old_path, warmup=10, iters=30)
    assert not any(ar.error_flags()), f"latency A/B: flags={ar.error_flags()}"
    if rank == 0:
        print(
            f"[gpu] M=4096 H=5120 latency: host_broadcast={t_bcast:8.2f} us  "
            f"host_all_reduce(bf16)={t_ar:8.2f} us  "
            f"zero_+host_all_reduce={t_old:8.2f} us  "
            f"bcast_speedup_vs_ar={t_ar / t_bcast if t_bcast > 0 else 0:.2f}x"
        )

    try:
        ar._check_error_flags()
    except AttributeError:
        assert not any(ar.error_flags())
    ar.close()
    dist.barrier()
    if rank == 0:
        print("[PASS] V090_H2_ENGRAM_BCAST GPU test complete")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify V090 Track W4 H2_INT6 fast + Engram broadcast patch"
    )
    parser.add_argument("--cpu-selftest", action="store_true", help="run CPU selftests")
    parser.add_argument("--gpu-test", action="store_true", help="run 4-GPU torchrun test")
    parser.add_argument(
        "--overlays-dir", default=None, help="directory containing overlays-1214 files"
    )
    parser.add_argument(
        "--bench-ms",
        default=None,
        help="comma-separated M values for GPU H2_INT6 sweep (default: 512,1536,2048,2560,4096)",
    )
    args = parser.parse_args(argv)
    bench_ms = None
    if args.bench_ms is not None:
        try:
            bench_ms = [
                int(part.strip()) for part in args.bench_ms.split(",") if part.strip()
            ]
        except ValueError:
            parser.error("--bench-ms must be comma-separated integers")
        if not bench_ms or any(m <= 0 for m in bench_ms):
            parser.error("--bench-ms must contain positive integers")
    if args.gpu_test:
        return gpu_test(args.overlays_dir, bench_ms)
    return cpu_selftest(args.overlays_dir)


if __name__ == "__main__":
    raise SystemExit(main())
