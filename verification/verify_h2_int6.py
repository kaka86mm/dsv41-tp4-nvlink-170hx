#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU selftest and 4-GPU verifier for HierNv12 H2_INT6.

CPU selftest (default):
  * applies opt20pct/patch_h2_int6.py to a temporary copy of
    overlays-1214/host_shm_all_reduce.py, checks idempotency, --check,
    stale-block upgrade, dry-run, mode preservation and malformed markers;
  * checks the patched source structurally (208-byte superblock, kernels,
    outlier clamp, rank-symmetric mode gate and 25-argument signature);
  * runs a bit-exact Python model of the 4-lane uint2 6-bit pack/unpack
    (all 63 codes at every lane/element, realistic BF16 cosine, outliers and
    4-rank bd==0 simulation);
  * exercises the patched Python dispatch block for all 12 mode combinations.

GPU test (torchrun --nproc_per_node=4):
  * runs H2_INT6 over M in (1024, 1344, 2048, 2752, 4096), H=5120 BF16,
    asserting 4-rank bd==0, cos >= 0.9995 vs FP32 sum and finite outliers;
  * runs a 20-round H2_INT6 -> H2_INT8 -> H2_BF16 -> H1 -> H2_INT6 stress;
  * benchmarks H2_BF16 / H2_INT8 / H2_INT6 (20 warmup, 100 timed iterations).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import py_compile
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SB_BYTES = 208
H = 5120
OVERLAYS_DIR = "overlays" if (Path(__file__).resolve().parent.parent / "overlays").is_dir() else "overlays-1214"
TARGET_NAME = "host_shm_all_reduce.py"


def resolve_target(overlays_dir: str | None = None) -> Path:
    """Locate overlays-1214/host_shm_all_reduce.py (with sibling-worktree fallback)."""
    if overlays_dir:
        p = Path(overlays_dir)
        if p.is_file():
            return p
        cand = p / TARGET_NAME
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"{TARGET_NAME} not found under {overlays_dir}")
    here = Path(__file__).resolve().parent
    repo = here.parent
    cands = [
        repo / OVERLAYS_DIR / TARGET_NAME,
        Path.cwd() / OVERLAYS_DIR / TARGET_NAME,
    ]
    for base in (repo.parent, Path.cwd().parent):
        try:
            for d in sorted(base.glob(f"*/{OVERLAYS_DIR}")):
                cands.append(d / TARGET_NAME)
        except OSError:
            pass
    for cand in cands:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"cannot find {OVERLAYS_DIR}/{TARGET_NAME}; pass --overlays-dir"
    )


# ---------------------------------------------------------------------------
# Bit-exact Python model of the CUDA int6 superblock layout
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
    """Return (u6 uint32 (32,8) in [0,62], group scales uint16 (8,) FP16)."""
    f = np.asarray(f, dtype=np.float32)
    assert f.shape == (32, 8)
    # 4-lane shuffle groups share the max-abs scale (8 scales per superblock).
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
    sc_u16 = sc_h.view(np.uint16).copy()
    return u, sc_u16
def pack_superblock(u: np.ndarray, sc_u16: np.ndarray) -> bytes:
    u = np.asarray(u, dtype=np.uint32)
    sc_u16 = np.asarray(sc_u16, dtype=np.uint16)
    assert u.shape == (32, 8)
    assert sc_u16.shape == (8,)
    assert int(u.max()) <= 62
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
            off = (qgrp * 3 + qsub) * 8
            struct.pack_into("<II", buf, off, px & 0xFFFFFFFF, py & 0xFFFFFFFF)
        if qsub == 0:
            off = 192 + qgrp * 2
            struct.pack_into("<H", buf, off, int(sc_u16[qgrp]))
    assert len(buf) == 208
    return bytes(buf)


def unpack_superblock(sb: bytes) -> tuple[np.ndarray, np.ndarray]:
    assert len(sb) == SB_BYTES
    u = np.zeros((32, 8), dtype=np.uint32)
    sc = np.zeros(8, dtype=np.uint16)
    for qgrp in range(8):
        p = []
        for qsub in range(3):
            off = (qgrp * 3 + qsub) * 8
            p.append(struct.unpack_from("<II", sb, off))
        p0, p1, p2 = p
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
    return bf16_u16_to_f32(f32_to_bf16_u16(vals))


def quantize_superblock(f: np.ndarray) -> tuple[bytes, np.ndarray]:
    u, sc_u16 = quantize_block_u(f)
    sb = pack_superblock(u, sc_u16)
    return sb, dequant_superblock(u, sc_u16)


# --------------------------------------------------------------------------
# CPU selftest sections
# --------------------------------------------------------------------------
def count_call_args(text: str, marker: str) -> int:
    idx = text.find(marker)
    if idx < 0:
        raise AssertionError(f"signature marker not found: {marker}")
    i = idx + len(marker)
    depth = 0
    commas = 0
    saw = False
    while i < len(text):
        c = text[i]
        if c in "([{<":
            depth += 1
        elif c in ")]}":
            if depth == 0 and c == ")":
                break
            depth -= 1
        elif c == ">" and depth > 0 and text[i - 1 : i] in ("->",):
            pass
        elif c == "," and depth == 0:
            commas += 1
        elif not c.isspace():
            saw = True
        i += 1
    if not saw:
        raise AssertionError("empty signature")
    return commas + 1


def structural_checks(patched: str) -> None:
    required = [
        "constexpr int H2_Q6_SB_BYTES = 208;",
        "h2_q6_dequant(",
        "hier_nv12_rs_int6(",
        "hier_nv12_add_ag_int6(",
        "65504.0f * 31.0f",
        "const int64_t max_len_u = (split_u > (nunits - split_u)) ? split_u : (nunits - split_u);",
        'self.hier_h2_int6 = 1 if os.environ.get("VLLM_HIER_AR_H2_INT6", "0").strip() == "1" else 0',
        "VLLM_HIER_AR_H2_INT6",
        "h2 chunks=%d [%d blk, quant=%s]",
        '"int6" if self.hier_h2_int6 else ("int8" if self.hier_h2_int8 else "bf16")',
    ]
    for item in required:
        if item not in patched:
            raise AssertionError(f"patched source missing: {item!r}")
    if '"h2 chunks=%d [%d blk, int8=%s]' in patched:
        raise AssertionError("old int8-only H2 startup log still present")
    if "static_cast<void*>(local_ipc)" in patched:
        raise AssertionError("stale static_cast<void*> pointer conversion present")
    nargs = count_call_args(patched, "void launch_h2_pipelined(")
    if nargs != 25:
        raise AssertionError(f"launch_h2_pipelined arg count {nargs} != 25")
    if patched.count("h2_int8 = self.hier_h2_int8 if use_int8 is None else (1 if use_int8 else 0)") != 0:
        raise AssertionError("old call_h2 dispatch expression still present")
    if "# >>> H2_INT6_PATCH:log_h2 BEGIN" not in patched:
        raise AssertionError("log_h2 marker block missing")
    print("[cpu] structural checks passed (kernels, args=25, env, quant log, dispatch)")


def dispatch_checks(patched: str) -> None:
    m = re.search(
        r"^(?P<indent>[ \t]*)# >>> H2_INT6_PATCH:call_h2 BEGIN\n"
        r"(?P<body>.*?)^(?P=indent)# <<< H2_INT6_PATCH:call_h2 END",
        patched,
        flags=re.M | re.S,
    )
    if not m:
        raise AssertionError("call_h2 marker block not found")
    indent = m.group("indent")
    body_lines = []
    for line in m.group("body").splitlines():
        if line.startswith(indent):
            body_lines.append(line[len(indent) :])
        elif not line.strip():
            body_lines.append("")
        else:
            raise AssertionError(f"unexpected indent inside call_h2 block: {line!r}")
    body = "\n".join(body_lines)
    combinations = 0
    for i6 in (0, 1):
        for i8 in (0, 1):
            for use in (None, True, False, 0, 1, 2, 3):
                ns = {
                    "use_int8": use,
                    "self": type("A", (), {"hier_h2_int6": i6, "hier_h2_int8": i8})(),
                }
                exec(body, ns)
                got = ns["h2_int8"]
                if use is None:
                    expected = 2 if i6 == 1 else (1 if i8 else 0)
                elif use is False or use == 0:
                    expected = 0
                elif isinstance(use, bool):
                    expected = 2 if i6 == 1 else 1
                elif int(use) in (1, 2):
                    expected = int(use)
                else:
                    expected = 0
                if got != expected:
                    raise AssertionError(
                        f"dispatch mismatch i6={i6} i8={i8} use_int8={use!r}: "
                        f"got {got}, expected {expected}"
                    )
                combinations += 1
    print(f"[cpu] dispatch logic passed ({combinations} combinations incl. explicit 1/2)")


def pack_unpack_checks() -> None:
    # (1) Every 6-bit code 0..62 at every (lane, e): exact roundtrip.
    rng = np.random.default_rng(1234567)
    base = rng.integers(0, 63, size=(32, 8), dtype=np.uint32)
    sc = np.arange(8, dtype=np.uint16) + 100
    total = 0
    for lane in range(32):
        for e in range(8):
            for code in range(63):
                u = base.copy()
                u[lane, e] = code
                sb = pack_superblock(u, sc)
                if len(sb) != 208:
                    raise AssertionError(f"packed size {len(sb)} != 208")
                du, dsc = unpack_superblock(sb)
                if not np.array_equal(du, u) or not np.array_equal(dsc, sc):
                    raise AssertionError(f"code={code} lane={lane} e={e} roundtrip failed")
                total += 1
    print(f"[cpu] 6-bit shuffle roundtrip: {total} (lane,e,code) cases, size=208 B")

    # (2) Realistic BF16 tensor cosine.
    rng = np.random.default_rng(9999)
    n_sb = 128
    xf = (rng.standard_normal((n_sb * 32, 8)) * 0.25).astype(np.float32)
    xf = bf16_u16_to_f32(f32_to_bf16_u16(xf))
    recon = np.empty_like(xf)
    for s in range(n_sb):
        sb, deq = quantize_superblock(xf[s * 32 : (s + 1) * 32])
        assert len(sb) == 208
        recon[s * 32 : (s + 1) * 32] = deq
    a = xf.reshape(-1).astype(np.float64)
    b = recon.reshape(-1).astype(np.float64)
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    if cos < 0.999:
        raise AssertionError(f"realistic BF16 cos={cos:.7f} < 0.999")
    print(f"[cpu] realistic BF16 quantization cos={cos:.7f} >= 0.999")

    # (3) Extreme outliers |v| = 1e8 -> finite, no overflow to Inf.
    f = (rng.standard_normal((32, 8)) * 0.25).astype(np.float32)
    f[0, 0] = 1.0e8
    f[1, 1] = -1.0e8
    f[31, 7] = 1.0e8
    sb, deq = quantize_superblock(f)
    if not np.isfinite(deq).all():
        raise AssertionError("outlier produced non-finite dequant")
    if not np.isfinite(np.frombuffer(sb[192:], dtype=np.float16)).all():
        raise AssertionError("outlier produced non-finite half scale")
    print("[cpu] outlier |v| = 1e8: all outputs finite (0 NaN/Inf)")

    # (4) 4-rank bit-identical simulation (island 0/1, ch 0/1), using the
    # packed 208 B superblocks unpacked and dequantized exactly as the kernel.
    rng = np.random.default_rng(424242)
    n_sb = 64
    ranks_in = []
    for _ in range(4):
        ranks_in.append(
            bf16_u16_to_f32(
                f32_to_bf16_u16(
                    rng.standard_normal((n_sb * 32, 8)).astype(np.float32) * 0.25
                )
            )
        )
    halves = {
        0: bf16_round(ranks_in[0].astype(np.float32) + ranks_in[1].astype(np.float32)),
        1: bf16_round(ranks_in[2].astype(np.float32) + ranks_in[3].astype(np.float32)),
    }
    dequant = {0: np.empty_like(halves[0]), 1: np.empty_like(halves[1])}
    for island in (0, 1):
        sb_list = []
        for s in range(n_sb):
            sb, deq_direct = quantize_superblock(
                halves[island][s * 32 : (s + 1) * 32]
            )
            if len(sb) != SB_BYTES:
                raise AssertionError(f"superblock size {len(sb)} != {SB_BYTES}")
            sb_list.append(sb)
            # Unpack/dequantize the exact packed 208 B superblock bytes.
            u, sc = unpack_superblock(sb_list[-1])
            deq = dequant_superblock(u, sc)
            if not np.array_equal(f32_to_bf16_u16(deq), f32_to_bf16_u16(deq_direct)):
                raise AssertionError("pack/unpack dequant diverges from direct dequant")
            dequant[island][s * 32 : (s + 1) * 32] = deq
        # Re-run the full dequant path from the stored sb_list to prove the
        # outputs above derive from packed bytes, not from quantize_superblock.
        for s, sb in enumerate(sb_list):
            u, sc = unpack_superblock(sb)
            deq = dequant_superblock(u, sc)
            dequant[island][s * 32 : (s + 1) * 32] = deq
    rank_out = []
    for rank in range(4):
        island = rank >> 1
        mine = dequant[island].astype(np.float32)
        peer = dequant[island ^ 1].astype(np.float32)
        tot = (mine + peer) if island == 0 else (peer + mine)
        rank_out.append(bf16_round(tot))
    for rank in range(1, 4):
        if not np.array_equal(f32_to_bf16_u16(rank_out[rank]), f32_to_bf16_u16(rank_out[0])):
            raise AssertionError(f"4-rank simulation: rank {rank} != rank 0 (bd != 0)")
    exact = (
        ranks_in[0].astype(np.float32)
        + ranks_in[1].astype(np.float32)
        + ranks_in[2].astype(np.float32)
        + ranks_in[3].astype(np.float32)
    )
    ref = bf16_u16_to_f32(f32_to_bf16_u16(exact)).reshape(-1).astype(np.float64)
    got = rank_out[0].reshape(-1).astype(np.float64)
    cos = float(np.dot(ref, got) / (np.linalg.norm(ref) * np.linalg.norm(got)))
    if cos < 0.9995:
        raise AssertionError(f"4-rank simulation cos={cos:.7f} < 0.9995")
    print(f"[cpu] 4-rank simulation (island 0/1, ch 0/1): bd == 0, cos={cos:.7f}")

def _build_unpatched_baseline(text: str) -> str:
    """Strip existing H2_INT6_PATCH blocks and restore original anchors."""
    import patch_h2_int6 as pmod

    markers = pmod._find_markers(text)
    if not markers:
        return text
    stub_launch = """void launch_h2_pipelined(at::Tensor inp, at::Tensor out,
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
                         int64_t use_int8) {
}
"""
    stub_log = """logger.info_once(
    "Host-shm all-reduce enabled in HierNv12 v8.1 mode for messages <= %d B "
    "(world=4, islands=(0,1)+(2,3), split=%d/%d, flat<=%d B [v8<=40K], "
    "h1<=%d B [bf16:%d blk, int8>=%d B:%d blk, fd>=%d B:%d blk/%dt], "
    "h2 chunks=%d [%d blk, int8=%s], ag<=%d B/rank, shm=%.1f MiB, "
    "vram=%.1f MiB per GPU).",
    self.host_cap,
    self.hier_split_pct,
    100 - self.hier_split_pct,
    self.hier_flat_max,
    self.hier_h1_max,
    self.hier_h1_blocks,
    self.hier_h1_int8_min,
    self.hier_h1_int8_blocks,
    self.hier_h1_int8_fd_min,
    self.hier_h1_fd_blocks,
    self.hier_h1_fd_tiles,
    self.hier_h2_chunks,
    self.hier_h2_blocks,
    "on" if self.hier_h2_int8 else "off",
    self.hier_ag_max,
    shm_mib,
    vram_mib,
)
"""
    items = sorted(markers.items(), key=lambda kv: kv[1][0][0], reverse=True)
    for name, ((bs, _be, indent), (_es, ee, _iend)) in items:
        end = ee + 1 if (ee < len(text) and text[ee] == "\n") else ee
        if name == "call_h2":
            repl = indent + pmod.CALL_H2_ANCHOR + "\n"
        elif name == "launch_h2":
            repl = stub_launch
        elif name == "log_h2":
            repl = "\n".join(indent + line if line else line for line in stub_log.split("\n"))
        else:
            repl = ""
        text = text[:bs] + repl + text[end:]
    return text


def cpu_selftest(overlays_dir: str | None) -> int:
    target = resolve_target(overlays_dir)
    if not target.is_file():
        raise AssertionError(f"target not found: {target}")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import patch_h2_int6 as pmod

    current = target.read_text(encoding="utf-8")
    baseline = _build_unpatched_baseline(current)
    if baseline != current:
        print("[cpu] stripped existing H2_INT6_PATCH blocks to rebuild unpatched baseline")
    patched = pmod.patch_text(baseline)
    structural_checks(patched)
    dispatch_checks(patched)
    patcher_checks_from(baseline, patched)

    patcher_src = (Path(__file__).resolve().parent / "patch_h2_int6.py").read_text(encoding="utf-8")
    if "LAUNCH_H2_FUNC.replace" in patcher_src:
        raise AssertionError("patch_h2_int6.py still has the .replace() workaround")
    if 'sep = "" if insert_at' in patcher_src:
        raise AssertionError("patch_h2_int6.py still has unused sep local")

    pack_unpack_checks()
    print("[PASS] H2_INT6 CPU selftest complete")
    return 0


def patcher_checks_from(original: str, patched: str) -> None:
    here = Path(__file__).resolve().parent
    script = here / "patch_h2_int6.py"
    sys.path.insert(0, str(here))
    import patch_h2_int6 as pmod

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        dst = td_path / TARGET_NAME
        dst.write_text(original, encoding="utf-8")
        os.chmod(dst, 0o640)
        mode_before = dst.stat().st_mode & 0o777

        r = subprocess.run(
            [sys.executable, str(script), str(dst), "--dry-run"],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise AssertionError(f"dry-run failed: {r.stderr or r.stdout}")
        if dst.read_text(encoding="utf-8") != original:
            raise AssertionError("dry-run modified file")
        if (dst.stat().st_mode & 0o777) != mode_before:
            raise AssertionError("dry-run changed mode")
        if [p.name for p in td_path.iterdir()] != [TARGET_NAME]:
            raise AssertionError("dry-run left extra files")

        r = subprocess.run(
            [sys.executable, str(script), str(dst), "--check"],
            capture_output=True, text=True,
        )
        if r.returncode == 0:
            raise AssertionError("--check passed on unpatched file")

        r = subprocess.run(
            [sys.executable, str(script), str(dst)],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise AssertionError(f"apply failed: {r.stderr or r.stdout}")
        if dst.read_text(encoding="utf-8") != patched:
            raise AssertionError("applied output differs from patch_text()")
        if (dst.stat().st_mode & 0o777) != mode_before:
            raise AssertionError("apply changed mode")
        compile(patched, str(dst), "exec")
        if [p.name for p in td_path.iterdir()] != [TARGET_NAME]:
            raise AssertionError("apply left extra files")

        r = subprocess.run(
            [sys.executable, str(script), str(dst)],
            capture_output=True, text=True,
        )
        if r.returncode != 0 or dst.read_text(encoding="utf-8") != patched:
            raise AssertionError("second apply not byte-idempotent")

        r = subprocess.run(
            [sys.executable, str(script), str(dst), "--check"],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise AssertionError(f"--check failed after apply: {r.stderr or r.stdout}")

        # Stale-block upgrade with blank-line drift.
        stale = patched.replace(
            "// >>> H2_INT6_PATCH:kernels BEGIN\n",
            "// >>> H2_INT6_PATCH:kernels BEGIN\n\n\n// stale drift\n",
            1,
        ).replace("H2_Q6_SB_BYTES = 208", "H2_Q6_SB_BYTES = 200", 1)
        if stale == patched:
            raise AssertionError("failed to construct stale block")
        stale_path = td_path / "stale.py"
        stale_path.write_text(stale, encoding="utf-8")
        r = subprocess.run(
            [sys.executable, str(script), str(stale_path)],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise AssertionError(f"stale upgrade failed: {r.stderr or r.stdout}")
        if stale_path.read_text(encoding="utf-8") != patched:
            raise AssertionError("stale upgrade did not restore exact bytes")
        stale_path.unlink()

        # Malformed cases via API.
        for label, bad, need_patch in [
            (
                "half-present marker",
                patched.replace("// <<< H2_INT6_PATCH:launch_h2 END\n", "", 1),
                False,
            ),
            (
                "duplicate marker",
                patched.replace(
                    "// >>> H2_INT6_PATCH:launch_h2 BEGIN\n",
                    "// >>> H2_INT6_PATCH:launch_h2 BEGIN\n// >>> H2_INT6_PATCH:launch_h2 BEGIN\n",
                    1,
                ),
                False,
            ),
            (
                "missing anchor",
                original.replace(
                    "void launch_h2_pipelined(at::Tensor inp, at::Tensor out,",
                    "void launch_h2_pipelined_MISSING(at::Tensor inp, at::Tensor out,",
                    1,
                ),
                False,
            ),
            (
                "duplicate anchor",
                original.replace(
                    "self.hier_h2_int8 = int(os.environ.get(\"VLLM_HIER_AR_H2_INT8\", \"0\"))",
                    "self.hier_h2_int8 = int(os.environ.get(\"VLLM_HIER_AR_H2_INT8\", \"0\"))\n"
                    "            self.hier_h2_int8 = int(os.environ.get(\"VLLM_HIER_AR_H2_INT8\", \"0\"))",
                    1,
                ),
                False,
            ),
        ]:
            try:
                pmod.patch_text(bad)
            except RuntimeError:
                pass
            else:
                raise AssertionError(f"{label} did not raise RuntimeError")

        # --output writes to new path and leaves source untouched.
        src2 = td_path / "src2.py"
        src2.write_text(original, encoding="utf-8")
        out_file = td_path / "out2.py"
        r = subprocess.run(
            [sys.executable, str(script), str(src2), "--output", str(out_file)],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise AssertionError(f"--output failed: {r.stderr or r.stdout}")
        if src2.read_text(encoding="utf-8") != original:
            raise AssertionError("--output modified source")
        if out_file.read_text(encoding="utf-8") != patched:
            raise AssertionError("--output content differs")

        print(
            "[cpu] patcher tests passed (dry-run, check, idempotent, "
            "stale upgrade, malformed markers/anchors, --output)"
        )


# --------------------------------------------------------------------------
# GPU test
# --------------------------------------------------------------------------
def gpu_test(overlays_dir: str | None) -> int:
    target = (
        Path(overlays_dir) / TARGET_NAME
        if overlays_dir and Path(overlays_dir).is_dir()
        else (Path(overlays_dir) if overlays_dir else resolve_target())
    )
    if not target.is_file():
        raise SystemExit(f"target not found: {target}")
    sys.path.insert(0, str(target.parent))

    os.environ.setdefault("VLLM_HOST_ALLREDUCE", "1")
    os.environ["VLLM_HOST_ALLREDUCE_MAX_SIZE"] = str(40 * 1024 * 1024)
    os.environ.setdefault("VLLM_HIER_AR_H2_BLOCKS", "24")
    os.environ.setdefault("VLLM_HIER_AR_H2_CHUNKS", "6")
    os.environ.setdefault("VLLM_HIER_AR_H2_INT8", "0")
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
        if "RANK" not in os.environ:
            raise SystemExit("gpu-test must be launched with torchrun")
        dist.init_process_group("gloo", rank=rank, world_size=world)

    import host_shm_all_reduce as hs
    from host_shm_all_reduce import HostShmAllreduce

    if rank == 0:
        hs._load_hier_module()
    dist.barrier()

    ar = HostShmAllreduce(
        dist.group.WORLD, device=device, max_size=40 * 1024 * 1024,
        spin_timeout_s=30.0,
    )
    if getattr(ar, "disabled", True) or not getattr(ar, "_hier_mode", False):
        raise RuntimeError(
            f"rank {rank}: HierNv12 not enabled: {getattr(ar, '_local_error', None)} "
            f"flags={getattr(ar, 'error_flags', lambda: [])()}"
        )
    if getattr(ar, "hier_h2_int6", 0) != 1:
        raise AssertionError("VLLM_HIER_AR_H2_INT6 was not parsed into hier_h2_int6")

    def set_mode(mode: int):
        if mode == 2:
            ar.hier_h2_int6 = 1
            ar.hier_h2_int8 = 0
            return True
        if mode == 1:
            ar.hier_h2_int6 = 0
            ar.hier_h2_int8 = 1
            return True
        ar.hier_h2_int6 = 0
        ar.hier_h2_int8 = 0
        return False

    def call_mode(x, mode, out=None):
        use_i8 = set_mode(mode)
        if out is None:
            out = torch.empty_like(x)
        return ar.host_all_reduce(x, out=out, use_int8=use_i8)

    def bd_allgather(t):
        u = t.detach().cpu().view(torch.uint8).contiguous()
        parts = [torch.empty_like(u) for _ in range(world)]
        dist.all_gather(parts, u)  # default group (CPU tensor -> gloo)
        bd = 0
        ref = parts[0]
        for p in parts[1:]:
            bd += int((p != ref).sum().item())
        return bd

    def bd_hash(t):
        h = hashlib.sha256(
            t.detach().cpu().view(torch.uint16).numpy().tobytes()
        ).hexdigest()
        hs = [None] * world
        dist.all_gather_object(hs, h)
        return 0 if len(set(hs)) == 1 else 1

    H = 5120
    M_LIST = (1024, 1344, 2048, 2752, 4096)
    print(f"[gpu rank {rank}] HierNv12 H2_INT6 enabled")

    # 1) H2_INT6 accuracy + bd == 0 via all_gather.
    for M in M_LIST:
        torch.manual_seed(1000 + M + rank * 31)
        x = (torch.randn(M, H, device=device, dtype=torch.float32) * 0.25).to(
            torch.bfloat16
        )
        out = call_mode(x, 2)
        torch.cuda.synchronize()
        ref = x.float().cpu()
        dist.all_reduce(ref, op=dist.ReduceOp.SUM)
        o = out.float().cpu()
        assert torch.isfinite(o).all(), f"H2_INT6 M={M}: non-finite output"
        cos = float(
            torch.nn.functional.cosine_similarity(
                o.reshape(-1).double(), ref.reshape(-1).double(), dim=0
            )
        )
        bd = bd_allgather(out)
        assert bd == 0, f"H2_INT6 M={M}: cross-rank bd={bd} != 0"
        assert cos >= 0.9995, f"H2_INT6 M={M}: cos={cos:.6f} < 0.9995"
        if rank == 0:
            print(f"[gpu] H2_INT6 M={M:4d}: bd=0 cos={cos:.6f}")

    # 1b) use_int8 parameter semantics (P1-8): None follows env, explicit
    # False/0 is always BF16, True uses INT6 when enabled, and int 1/2
    # explicitly selects INT8/INT6 even when hier_h2_int6 is set.
    M = 1024
    torch.manual_seed(7001 + rank * 13)
    xs = (torch.randn(M, H, device=device, dtype=torch.float32) * 0.25).to(
        torch.bfloat16
    )
    ar.hier_h2_int6 = 1
    ar.hier_h2_int8 = 0
    o_none = ar.host_all_reduce(xs)
    o_exp2 = ar.host_all_reduce(xs, use_int8=2)
    assert torch.equal(o_none, o_exp2), "use_int8=None != explicit INT6 with int6=1"
    o_false_env = ar.host_all_reduce(xs, use_int8=False)
    o_zero_env = ar.host_all_reduce(xs, use_int8=0)
    ar.hier_h2_int6 = 0
    ar.hier_h2_int8 = 0
    o_bf16 = ar.host_all_reduce(xs, use_int8=False)
    assert torch.equal(o_false_env, o_bf16), "use_int8=False with int6=1 not BF16"
    assert torch.equal(o_zero_env, o_bf16), "use_int8=0 with int6=1 not BF16"
    ar.hier_h2_int6 = 1
    ar.hier_h2_int8 = 1
    o_exp1 = ar.host_all_reduce(xs, use_int8=1)
    ar.hier_h2_int6 = 0
    ar.hier_h2_int8 = 1
    o_int8 = ar.host_all_reduce(xs, use_int8=True)
    assert torch.equal(o_exp1, o_int8), "use_int8=1 did not force INT8 path"
    ar.hier_h2_int6 = 1
    ar.hier_h2_int8 = 0
    assert bd_hash(o_none) == 0 and bd_hash(o_false_env) == 0
    assert bd_hash(o_exp1) == 0 and bd_hash(o_exp2) == 0
    if rank == 0:
        print("[gpu] H2_INT6 use_int8 matrix (None/True/False/0/1/2): bit-consistent")

    # 1c) Asymmetric split_pct=40 and odd superblock counts.
    old_split = ar.hier_split_pct
    ar.hier_split_pct = 40
    ar.hier_h2_int6 = 1
    ar.hier_h2_int8 = 0
    for M in (1024, 1009):
        torch.manual_seed(8100 + M + rank * 5)
        xa = (torch.randn(M, H, device=device, dtype=torch.float32) * 0.25).to(
            torch.bfloat16
        )
        oa = ar.host_all_reduce(xa, use_int8=None)
        torch.cuda.synchronize()
        ra = xa.float().cpu()
        dist.all_reduce(ra, op=dist.ReduceOp.SUM)
        oo = oa.float().cpu()
        assert torch.isfinite(oo).all(), f"H2_INT6 split40 M={M}: non-finite"
        cos = float(
            torch.nn.functional.cosine_similarity(
                oo.reshape(-1).double(), ra.reshape(-1).double(), dim=0
            )
        )
        assert bd_hash(oa) == 0, f"H2_INT6 split40 M={M}: bd != 0"
        assert cos >= 0.9995, f"H2_INT6 split40 M={M}: cos={cos:.6f}"
        if rank == 0:
            print(f"[gpu] H2_INT6 split_pct=40 M={M}: bd=0 cos={cos:.6f}")
    ar.hier_split_pct = old_split

    # 1d) Odd superblock counts at split=50.
    ar.hier_h2_int6 = 1
    ar.hier_h2_int8 = 0
    for M in (1009, 1345):
        torch.manual_seed(8200 + M + rank * 3)
        xo = (torch.randn(M, H, device=device, dtype=torch.float32) * 0.25).to(
            torch.bfloat16
        )
        oo2 = ar.host_all_reduce(xo, use_int8=None)
        torch.cuda.synchronize()
        ro = xo.float().cpu()
        dist.all_reduce(ro, op=dist.ReduceOp.SUM)
        of = oo2.float().cpu()
        assert torch.isfinite(of).all(), f"H2_INT6 odd-sb M={M}: non-finite"
        cos = float(
            torch.nn.functional.cosine_similarity(
                of.reshape(-1).double(), ro.reshape(-1).double(), dim=0
            )
        )
        assert bd_hash(oo2) == 0, f"H2_INT6 odd-sb M={M}: bd != 0"
        assert cos >= 0.9995, f"H2_INT6 odd-sb M={M}: cos={cos:.6f}"
        if rank == 0:
            print(f"[gpu] H2_INT6 odd-sb M={M}: bd=0 cos={cos:.6f}")

    # 1e) +/-Inf and NaN inputs: clamped, finite output, bit-identical ranks.
    M = 1024
    torch.manual_seed(8300 + rank)
    xinf = (torch.randn(M, H, device=device, dtype=torch.float32) * 0.25).to(
        torch.bfloat16
    )
    xinf[0, :] = 1.0e8
    xinf[1, :] = -1.0e8
    xinf[2, :] = float("inf")
    xinf[3, :] = float("-inf")
    xinf[4, :] = float("nan")
    oinf = ar.host_all_reduce(xinf, use_int8=None)
    torch.cuda.synchronize()
    assert torch.isfinite(oinf.float()).all(), "H2_INT6 inf/nan produced non-finite"
    assert bd_hash(oinf) == 0, "H2_INT6 inf/nan cross-rank mismatch"
    assert not any(ar.error_flags()), f"H2_INT6 inf/nan flags={ar.error_flags()}"
    if rank == 0:
        print("[gpu] H2_INT6 +/-Inf/NaN inputs: finite, bd=0")

    # 2) Outliers |v| = 1e8 finite.
    M = 1024
    torch.manual_seed(20260218 + rank)
    x_out = (torch.randn(M, H, device=device, dtype=torch.float32) * 0.25).to(
        torch.bfloat16
    )
    x_out[0, :] = 1.0e8
    x_out[1, :] = -1.0e8
    out = call_mode(x_out, 2)
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all(), "H2_INT6 outlier non-finite"
    assert bd_hash(out) == 0, "H2_INT6 outlier cross-rank mismatch"
    if rank == 0:
        print("[gpu] H2_INT6 outlier |v|=1e8: finite, bd=0")

    # 3) Interleaving: INT6 -> INT8 -> BF16 -> H1 -> INT6, 20 rounds.
    M_I = 1024
    torch.manual_seed(31415 + rank)
    xi6 = (torch.randn(M_I, H, device=device, dtype=torch.float32) * 0.25).to(
        torch.bfloat16
    )
    xi8 = (torch.randn(M_I, H, device=device, dtype=torch.float32) * 0.25).to(
        torch.bfloat16
    )
    xbf = (torch.randn(M_I, H, device=device, dtype=torch.float32) * 0.25).to(
        torch.bfloat16
    )
    xh1 = (torch.randn(128, H, device=device, dtype=torch.float32) * 0.25).to(
        torch.bfloat16
    )
    o_i6 = torch.empty_like(xi6)
    o_i8 = torch.empty_like(xi8)
    o_bf = torch.empty_like(xbf)
    o_h1 = torch.empty_like(xh1)
    for it in range(20):
        call_mode(xi6, 2, o_i6)
        call_mode(xi8, 1, o_i8)
        call_mode(xbf, 0, o_bf)
        set_mode(1)
        ar.host_all_reduce(xh1, out=o_h1, use_int8=True)
        call_mode(xi6, 2, o_i6)
        if it % 5 == 0:
            assert bd_hash(o_i6) == 0, f"interleave it={it}: INT6 bd != 0"
            assert bd_hash(o_i8) == 0, f"interleave it={it}: INT8 bd != 0"
            assert bd_hash(o_bf) == 0, f"interleave it={it}: BF16 bd != 0"
    torch.cuda.synchronize()
    assert bd_hash(o_i6) == 0, "interleave final INT6 bd != 0"
    assert not any(ar.error_flags()), f"interleave flags={ar.error_flags()}"
    if rank == 0:
        print("[gpu] 20-round interleave H2_INT6/INT8/BF16/H1: bd=0, flags=0")

    # 4) Latency A/B: 20 warmup, 100 CUDA-event timed iterations.
    BENCH_M = (1344, 2048, 2752, 4096)
    if rank == 0:
        print("[gpu] latency A/B (us/iter, 20 warmup, 100 timed)")
    for M in BENCH_M:
        torch.manual_seed(4242 + M + rank * 7)
        x = (torch.randn(M, H, device=device, dtype=torch.float32) * 0.25).to(
            torch.bfloat16
        )
        out = torch.empty_like(x)
        times = {}
        for label, mode in (("H2_BF16", 0), ("H2_INT8", 1), ("H2_INT6", 2)):
            set_mode(mode)
            for _ in range(20):
                ar.host_all_reduce(x, out=out, use_int8=(mode != 0))
            torch.cuda.synchronize()
            dist.barrier()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(100):
                ar.host_all_reduce(x, out=out, use_int8=(mode != 0))
            end.record()
            torch.cuda.synchronize()
            dist.barrier()
            times[label] = start.elapsed_time(end) * 1000.0 / 100.0
        assert not any(ar.error_flags()), f"bench M={M}: flags={ar.error_flags()}"
        if rank == 0:
            sp = times["H2_INT8"] / times["H2_INT6"] if times["H2_INT6"] > 0 else 0.0
            print(
                f"[gpu] M={M:4d}: BF16={times['H2_BF16']:8.2f} us  "
                f"INT8={times['H2_INT8']:8.2f} us  INT6={times['H2_INT6']:8.2f} us  "
                f"INT6 speedup vs INT8={sp:.3f}x (payload 272->208 B, -23.5%)"
            )

    try:
        ar._check_error_flags()
    except AttributeError:
        assert not any(ar.error_flags())
    ar.close()
    dist.barrier()
    if rank == 0:
        print("[PASS] H2_INT6 GPU test complete")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify HierNv12 H2_INT6 patch")
    parser.add_argument("--cpu-selftest", action="store_true", help="run CPU selftests")
    parser.add_argument("--gpu-test", action="store_true", help="run 4-GPU torchrun test")
    parser.add_argument("--overlays-dir", default=None, help="directory with host_shm_all_reduce.py")
    args = parser.parse_args(argv)

    if args.gpu_test:
        return gpu_test(args.overlays_dir)
    cpu_selftest(args.overlays_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
