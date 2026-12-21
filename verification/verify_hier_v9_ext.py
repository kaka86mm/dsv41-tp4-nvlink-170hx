#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tier-1/Tier-2 verifier for the HierNv12 v9 extensions.

CPU selftest (`--cpu-selftest`):
  1. patcher idempotency / --check / --dry-run / stale-upgrade / malformed
     markers / missing anchors / py_compile / mode preservation on temp
     copies of overlays-1214/host_shm_all_reduce.py and ampere_indexer.py;
  2. static C++ sanity (header static_asserts and computed sizes,
     V9_ROW_Q6_BYTES == 4160 and 64 B alignment, launcher/Python arg-count
     parity, `HierNv12AmpereAllGather.supports()` guard matrix);
  3. pure-Python reference checks of `hier_ag_h1_4` rank-major in-place and
     side-by-side layouts and `flat_int6` 4-rank bd == 0 + cos >= 0.9997 +
     |v|=1e8 finite.

GPU test (`torchrun --nproc_per_node=4 ... --gpu-test`):
  * Tier-1 correctness + bd == 0 for M=1..6 flat_int6 (normal + outliers),
    post_collapse and finalize_post_collapse vs an FP64 emulation;
  * Tier-1 bit-exactness of hier_ag_h1_4 (rank-major in-place and
    side-by-side) at 4 KB, 16 KB, 48 KB, 96 KB (48x512 int32), 122.9 KB
    ([192, 320] bf16 Engram) and 128 KB vs torch.cat;
  * Tier-2 CUDA graph capture + 40x replay interleaving for flat_int6 and
    ag_h1 (in-place + side-by-side);
  * latency A/B: flat_int6 vs flat_bf16 at M=2,4,6 and ag_h1 vs ag_dma at
    96 KB and 122.9 KB.
"""

from __future__ import annotations

import argparse
import ast
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import numpy as np

TAG = "HIER_V9_EXT"
REPO = Path(__file__).resolve().parent.parent
DEFAULT_OVERLAYS = (
    REPO / "overlays-1214" if (REPO / "overlays-1214").is_dir() else REPO / "overlays"
)
OVERLAYS_DEFAULT = DEFAULT_OVERLAYS.name
HOST_NAME = "host_shm_all_reduce.py"
INDEXER_NAME = "ampere_indexer.py"
H = 5120
HC = 4
TOPK = 6
NORM_EPS = 1e-6


# ---------------------------------------------------------------------------
# Pure-Python BF16 / 6-bit helpers
# ---------------------------------------------------------------------------
def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    u = a.view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    return ((rounded >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16)


def bf16_u16_to_f32(u: np.ndarray) -> np.ndarray:
    return (np.asarray(u, dtype=np.uint32) << np.uint32(16)).astype(np.uint32).view(np.float32)


def bf16_round(x: np.ndarray) -> np.ndarray:
    return bf16_u16_to_f32(f32_to_bf16_u16(x))


def q6_dequant_row(f: np.ndarray) -> np.ndarray:
    """Simulate the flat_int6 per-warp 6-bit offset-binary quantization.

    `f` is (rows, 640, 8) BF16-valued FP32; each warp's 32 lanes form one
    superblock, and each 4-lane group shares a FP16 scale (max |v|, clamp to
    65504*31, round-to-nearest-even code, dequant to BF16).
    """
    f = np.asarray(f, dtype=np.float32)
    rows, units, e = f.shape
    assert units == 640 and e == 8
    g = f.reshape(rows, 160, 4, 8)
    amax = np.abs(g).max(axis=(2, 3))
    amax_c = np.minimum(amax, np.float32(65504.0 * 31.0))
    live = amax_c > np.float32(1e-12)
    inv = np.where(live, np.float32(31.0) / amax_c, np.float32(0.0))
    inv = np.where(live, inv, np.float32(0.0)).astype(np.float32)
    # __float2int_rn = round to nearest, ties to even; clip to [-31, 31].
    q = np.rint(g * inv[:, :, None, None]).astype(np.int32)
    q = np.clip(q, -31, 31).astype(np.float32)
    sc = np.where(live, amax_c / np.float32(31.0), np.float32(0.0)).astype(np.float16)
    sc_f = sc.astype(np.float32)
    deq = q * sc_f[:, :, None, None]
    return bf16_round(deq.reshape(rows, units, 8))


def simulate_hier_ag_h1(payloads, *, in_place, side_by_side, row_u, gen):
    """Pure-Python two-phase protocol model of `hier_ag_h1_4`."""
    nunits = payloads[0].shape[0]
    nb = max(1, min(16, (nunits + 63) // 64))
    p = gen & 1
    host = [[bytearray(128 * 1024) for _ in range(4)] for _ in range(2)]
    ipc = [[bytearray(128 * 1024) for _ in range(4)] for _ in range(4)]
    total_units = 4 * nunits
    if side_by_side:
        outs = [np.zeros((total_units, 16), dtype=np.uint8) for _ in range(4)]
    else:
        outs = [np.zeros((4, nunits, 16), dtype=np.uint8) for _ in range(4)]
        if in_place:
            for r in range(4):
                outs[r][r] = payloads[r]

    def write_out(buf, dst_rank, units):
        if side_by_side:
            for i in range(nunits):
                row = i // row_u
                col = i % row_u
                buf[(row * 4 + dst_rank) * row_u + col] = units[i]
        else:
            buf[dst_rank] = units

    # Phase 1: publish to out[rank], partner IPC slot p, own host channel.
    for r in range(4):
        isl = r >> 1
        ch = r & 1
        partner = r ^ 1
        if not in_place:
            write_out(outs[r], r, payloads[r])
        ipc[partner][p][: nunits * 16] = payloads[r].tobytes()
        host[isl][p * 2 + ch][: nunits * 16] = payloads[r].tobytes()

    # Phase 2: read partner IPC + remote same-channel host, forward.
    for r in range(4):
        isl = r >> 1
        ch = r & 1
        partner = r ^ 1
        rem_same = r ^ 2
        vp = np.frombuffer(ipc[r][p][: nunits * 16], dtype=np.uint8).reshape(nunits, 16)
        write_out(outs[r], partner, vp.copy())
        vr = np.frombuffer(
            host[1 - isl][p * 2 + ch][: nunits * 16], dtype=np.uint8
        ).reshape(nunits, 16)
        write_out(outs[r], rem_same, vr.copy())
        ipc[partner][2 + p][: nunits * 16] = vr.tobytes()

    # Phase 3: read partner-forwarded other-island payload.
    for r in range(4):
        rem_other = r ^ 3
        vf = np.frombuffer(
            ipc[r][2 + p][: nunits * 16], dtype=np.uint8
        ).reshape(nunits, 16)
        write_out(outs[r], rem_other, vf.copy())
    return outs


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------
def resolve_overlay(name: str, overlays_dir: str | None) -> Path:
    if overlays_dir:
        base = Path(overlays_dir)
        if base.is_file():
            return base
        cand = base / name
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"{name} not found under {overlays_dir}")
    for base in (
        DEFAULT_OVERLAYS,
        REPO / "overlays-1214",
        REPO / "overlays",
        Path.cwd() / "overlays-1214",
        Path.cwd() / "overlays",
    ):
        cand = base / name
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"cannot find {name} under overlays-1214 or overlays; pass --overlays-dir"
    )


def _strip_marker_region(text: str, name: str) -> str:
    pattern = re.compile(
        r"^[ \t]*(?://|#)[ \t]*>>>[ \t]*"
        + re.escape(TAG)
        + r":"
        + re.escape(name)
        + r"[ \t]+BEGIN[ \t]*\n.*?^[ \t]*(?://|#)[ \t]*<<<[ \t]*"
        + re.escape(TAG)
        + r":"
        + re.escape(name)
        + r"[ \t]+END[ \t]*\n?",
        re.MULTILINE | re.DOTALL,
    )
    return pattern.sub("", text)


def count_args(text: str, marker: str, open_char: str = "(", close_char: str = ")") -> int:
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


def count_python_calls(text: str, name: str) -> list[int]:
    """Arg counts of each `name(` call in Python text (trailing comma aware)."""
    counts = []
    for m in re.finditer(re.escape(name) + r"\(", text):
        i = m.end()
        depth = 1
        parts = []
        cur = ""
        while i < len(text):
            c = text[i]
            if c in "([{":
                depth += 1
                cur += c
            elif c in ")]}":
                depth -= 1
                if depth == 0:
                    break
                cur += c
            elif c == "," and depth == 1:
                if cur.strip():
                    parts.append(cur.strip())
                cur = ""
            else:
                cur += c
            i += 1
        if cur.strip():
            parts.append(cur.strip())
        counts.append(len(parts))
    return counts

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


# ---------------------------------------------------------------------------
# Patcher checks
# ---------------------------------------------------------------------------
def patcher_checks(overlays_dir: str | None) -> int:
    here = Path(__file__).resolve().parent
    script = here / "patch_hier_v9_ext.py"
    sys.path.insert(0, str(here))
    import patch_hier_v9_ext as pmod

    host_path = resolve_overlay(HOST_NAME, overlays_dir)
    idx_path = resolve_overlay(INDEXER_NAME, overlays_dir)
    repo = here.parent
    host_cur = host_path.read_text(encoding="utf-8")
    idx_cur = idx_path.read_text(encoding="utf-8")
    try:
        host_rel = str(host_path.resolve().relative_to(repo.resolve()))
    except ValueError:
        host_rel = f"overlays-1214/{HOST_NAME}"
    try:
        idx_rel = str(idx_path.resolve().relative_to(repo.resolve()))
    except ValueError:
        idx_rel = f"overlays-1214/{INDEXER_NAME}"
    host_base = _git_baseline(repo, host_rel)
    idx_base = _git_baseline(repo, idx_rel)
    # If HEAD is already patched (e.g. after commit), strip via our own
    # unpatched reconstruction is impossible for replaced functions; in that
    # case still exercise idempotency/stale/malformed paths on the current text.
    if host_base is None or "HIER_V9_EXT:" in host_base:
        host_base = host_cur
    if idx_base is None or "HIER_V9_EXT:" in idx_base:
        idx_base = idx_cur

    patched_host = pmod.patch_host_text(host_base)
    patched_idx = pmod.patch_indexer_text(idx_base)
    checks = 0

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        hd = td_path / HOST_NAME
        idp = td_path / INDEXER_NAME
        hd.write_text(host_base, encoding="utf-8")
        idp.write_text(idx_base, encoding="utf-8")
        os.chmod(hd, 0o640)
        os.chmod(idp, 0o640)
        modes = {hd: 0o640, idp: 0o640}

        # --dry-run writes nothing, preserves mode, compiles candidate.
        r = subprocess.run(
            [sys.executable, str(script), "--overlays-dir", td, "--dry-run"],
            capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, f"dry-run failed: {r.stderr or r.stdout}"
        assert hd.read_text(encoding="utf-8") == host_base
        assert idp.read_text(encoding="utf-8") == idx_base
        assert (hd.stat().st_mode & 0o777) == 0o640
        assert (idp.stat().st_mode & 0o777) == 0o640
        assert sorted(p.name for p in td_path.iterdir()) == sorted([HOST_NAME, INDEXER_NAME])
        checks += 1

        if "HIER_V9_EXT:" not in host_base:
            r = subprocess.run(
                [sys.executable, str(script), "--overlays-dir", td, "--check"],
                capture_output=True, text=True, timeout=60,
            )
            assert r.returncode != 0, "--check passed on unpatched files"
            checks += 1

        # Full apply on both files.
        r = subprocess.run(
            [sys.executable, str(script), "--overlays-dir", td],
            capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, f"apply failed: {r.stderr or r.stdout}"
        assert hd.read_text(encoding="utf-8") == patched_host
        assert idp.read_text(encoding="utf-8") == patched_idx
        assert (hd.stat().st_mode & 0o777) == 0o640
        assert (idp.stat().st_mode & 0o777) == 0o640
        compile(hd.read_text(encoding="utf-8"), str(hd), "exec")
        compile(idp.read_text(encoding="utf-8"), str(idp), "exec")
        assert sorted(p.name for p in td_path.iterdir()) == sorted([HOST_NAME, INDEXER_NAME])
        checks += 1

        # Idempotent rerun + --check.
        r = subprocess.run(
            [sys.executable, str(script), "--overlays-dir", td],
            capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0
        assert hd.read_text(encoding="utf-8") == patched_host
        assert idp.read_text(encoding="utf-8") == patched_idx
        r = subprocess.run(
            [sys.executable, str(script), "--overlays-dir", td, "--check"],
            capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, f"--check failed after apply: {r.stderr or r.stdout}"
        checks += 1

        # Stale-upgrade: corrupt marker block bodies + blank-line drift.
        stale_host = patched_host.replace(
            "AG_H1_SLOT_BYTES = 128 * 1024;", "AG_H1_SLOT_BYTES = 64 * 1024;", 1
        ).replace(
            "// >>> HIER_V9_EXT:kernels BEGIN\n",
            "// >>> HIER_V9_EXT:kernels BEGIN\n\n// stale drift\n", 1,
        )
        assert stale_host != patched_host
        hd.write_text(stale_host, encoding="utf-8")
        r = subprocess.run(
            [sys.executable, str(script), str(hd)],
            capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, f"stale host upgrade failed: {r.stderr or r.stdout}"
        assert hd.read_text(encoding="utf-8") == patched_host
        stale_idx = patched_idx.replace(
            "def _ensure_hier_ampere_all_gather(row_bytes: int, capacity: int) -> bool:",
            "def _ensure_hier_ampere_all_gather(row_bytes, capacity):", 1,
        )
        assert stale_idx != patched_idx
        idp.write_text(stale_idx, encoding="utf-8")
        r = subprocess.run(
            [sys.executable, str(script), str(idp)],
            capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, f"stale indexer upgrade failed: {r.stderr or r.stdout}"
        assert idp.read_text(encoding="utf-8") == patched_idx
        checks += 1

        # Malformed markers raise PatchError.
        bad_cases = [
            (
                "half-present",
                patched_host.replace("// <<< HIER_V9_EXT:kernels END\n", "", 1),
            ),
            (
                "duplicate",
                patched_host.replace(
                    "// >>> HIER_V9_EXT:ipc_flags BEGIN\n",
                    "// >>> HIER_V9_EXT:ipc_flags BEGIN\n"
                    "// >>> HIER_V9_EXT:ipc_flags BEGIN\n",
                    1,
                ),
            ),
            (
                "unknown-region",
                patched_host.replace(
                    "// >>> HIER_V9_EXT:ipc_flags BEGIN\n",
                    "// >>> HIER_V9_EXT:ipc_flags BEGIN\n"
                    "// >>> HIER_V9_EXT:bogus BEGIN\n"
                    "// <<< HIER_V9_EXT:bogus END\n",
                    1,
                ),
            ),
        ]
        for label, bad in bad_cases:
            try:
                pmod.patch_host_text(bad)
            except pmod.PatchError:
                checks += 1
            else:
                raise AssertionError(f"malformed host marker {label} did not raise")

        # Missing anchors raise PatchError on unpatched and already-patched
        # overlays alike: strip the marker region first so the anchor path
        # (not the marker-replace branch) is genuinely exercised.
        host_anchor = "  Flag v9_ag[2][MAX_BLOCKS];\n"
        missing_host = _strip_marker_region(host_base, "ipc_flags")
        assert host_anchor in missing_host
        missing_host = missing_host.replace(
            host_anchor, "  Flag v9_ag_MISSING[2][MAX_BLOCKS];\n", 1
        )
        assert missing_host != host_base
        try:
            pmod.patch_host_text(missing_host)
        except pmod.PatchError:
            checks += 1
        else:
            raise AssertionError("missing host anchor did not raise")
        idx_anchor = '_ampere_all_gather: "AmpereAllGather | None" = None\n'
        missing_idx = _strip_marker_region(idx_base, "ampere_helper")
        assert idx_anchor in missing_idx
        missing_idx = missing_idx.replace(
            idx_anchor, '_ampere_all_gather_MISSING = None\n', 1,
        )
        assert missing_idx != idx_base
        try:
            pmod.patch_indexer_text(missing_idx)
        except pmod.PatchError:
            checks += 1
        else:
            raise AssertionError("missing indexer anchor did not raise")

        # --only host_shm / --only indexer isolation.
        sub = td_path / "only"
        sub.mkdir()
        h2 = sub / HOST_NAME
        i2 = sub / INDEXER_NAME
        h2.write_text(host_base, encoding="utf-8")
        i2.write_text(idx_base, encoding="utf-8")
        r = subprocess.run(
            [sys.executable, str(script), "--overlays-dir", str(sub), "--only", "host_shm"],
            capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0
        assert h2.read_text(encoding="utf-8") == patched_host
        assert i2.read_text(encoding="utf-8") == idx_base
        r = subprocess.run(
            [sys.executable, str(script), "--overlays-dir", str(sub), "--only", "indexer"],
            capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0
        assert i2.read_text(encoding="utf-8") == patched_idx
        checks += 1

    print(f"[cpu] patcher checks passed ({checks} groups: dry-run, check, apply, idempotent, "
          f"stale, malformed, missing-anchor, mode, --only)")
    return checks, patched_host, patched_idx


# ---------------------------------------------------------------------------
# Static C++ / Python checks
# ---------------------------------------------------------------------------
_CONST_MAP = {
    "MAX_BLOCKS": 32,
    "MAX_CHUNKS": 16,
    "MAX_FD_TILES": 4,
    "MAX_RANKS": 4,
    "V9_COAL_MAX_BLOCKS": 64,
}


def _struct_flag_bytes(text: str, struct_name: str) -> int:
    m = re.search(rf"struct\s+{struct_name}\s*\{{(.*?)\n\}};", text, re.S)
    if not m:
        raise AssertionError(f"struct {struct_name} not found")
    total_flags = 0
    for line in m.group(1).splitlines():
        line = line.strip()
        if not line.startswith("Flag "):
            continue
        mm = re.match(r"Flag\s+\w+((?:\[[^\]]+\])+);", line)
        if not mm:
            raise AssertionError(f"cannot parse Flag field: {line!r}")
        prod = 1
        for dim in re.findall(r"\[([^\]]+)\]", mm.group(1)):
            dim = dim.strip()
            if dim in _CONST_MAP:
                prod *= _CONST_MAP[dim]
            elif dim.isdigit():
                prod *= int(dim)
            else:
                raise AssertionError(f"unknown struct dim {dim!r}")
        total_flags += prod
    return total_flags * 128  # sizeof(Flag) == 128 bytes (alignas(128))


def static_checks(host_text: str, idx_text: str) -> int:
    checks = 0
    required_host = [
        "static_assert(sizeof(HostHeader) <= HEADER_BYTES, \"HostHeader too large\");",
        "static_assert(sizeof(IpcHeader) <= IPC_HEADER_BYTES, \"IpcHeader too large\");",
        "Flag ag_h1_nv12[2][MAX_BLOCKS];",
        "Flag ag_h1_done[2][MAX_BLOCKS];",
        "Flag ag_h1_ch0[2][MAX_BLOCKS];",
        "Flag ag_h1_ch1[2][MAX_BLOCKS];",
        "constexpr int64_t AG_H1_SLOT_BYTES = 128 * 1024;",
        "template <bool kInPlace, bool kSideBySide>",
        "__launch_bounds__(256, 4)",
        "hier_ag_h1_4(",
        "__launch_bounds__(V9_UNITS, 1)",
        "hier_v9_flat_int6_post_collapse(",
        "static_assert(V9_ROW_Q6_BYTES == 4160",
        "static_assert(V9_ROW_Q6_BYTES % 64 == 0",
        "VLLM_HIER_AG_H1",
        "VLLM_HIER_AG_H1_MAX",
        "VLLM_HIER_AG_H1_BLOCKS",
        "VLLM_HIER_V9_FLAT_INT6",
        "VLLM_HIER_V9_AR_DTYPE",
        "_hier_seq_ag_h1",
        "def as_ampere_all_gather(",
        "class HierNv12AmpereAllGather:",
        "m.def(\"launch_ag_h1\", &launch_ag_h1);",
        "m.def(\"launch_hier_v9_flat_int6_post_collapse\",",
        "m.def(\"launch_hier_v9_flat_int6_finalize\",",
    ]
    for item in required_host:
        if item not in host_text:
            raise AssertionError(f"patched host missing required text: {item!r}")
        checks += 1

    required_idx = [
        "_ensure_hier_ampere_all_gather(",
        "as_ampere_all_gather(",
        "VLLM_HIER_AG_H1",
        "init_ampere_all_gather(",
    ]
    for item in required_idx:
        if item not in idx_text:
            raise AssertionError(f"patched indexer missing required text: {item!r}")
        checks += 1

    # Header bank sizes and field ordering.
    host_bytes = _struct_flag_bytes(host_text, "HostHeader")
    ipc_bytes = _struct_flag_bytes(host_text, "IpcHeader")
    m_hdr = re.search(r"constexpr\s+int(?:64_t)?\s+HEADER_BYTES\s*=\s*(\d+)\s*\*\s*1024", host_text)
    m_ihdr = re.search(r"constexpr\s+int(?:64_t)?\s+IPC_HEADER_BYTES\s*=\s*(\d+)\s*\*\s*1024", host_text)
    hdr_cap = int(m_hdr.group(1)) * 1024 if m_hdr else 256 * 1024
    ihdr_cap = int(m_ihdr.group(1)) * 1024 if m_ihdr else 128 * 1024
    assert host_bytes <= hdr_cap, f"HostHeader={host_bytes} > {hdr_cap}"
    assert ipc_bytes <= ihdr_cap, f"IpcHeader={ipc_bytes} > {ihdr_cap}"
    assert host_bytes > 0 and ipc_bytes > 0
    checks += 1
    assert host_text.index("Flag err[4];") < host_text.index("Flag ag_h1_ch0[2][MAX_BLOCKS];"), (
        "ag_h1_ch0 must be after err[4] to preserve err_offset"
    )
    assert host_text.index("Flag v9_ag[2][MAX_BLOCKS];") < host_text.index(
        "Flag ag_h1_nv12[2][MAX_BLOCKS];"
    ), "ag_h1_nv12 must be after v9_ag"
    checks += 1

    # V9_ROW_Q6_BYTES == 4160, 64B aligned, -59.375% cross-QPI bytes.
    m_units = re.search(r"constexpr int V9_UNITS = (\d+)", host_text)
    assert m_units and int(m_units.group(1)) == 640
    m_sb = re.search(r"constexpr int V9_SB_PER_ROW = V9_UNITS / (\d+)", host_text)
    assert m_sb and int(m_sb.group(1)) == 32
    sb_per_row = int(m_units.group(1)) // int(m_sb.group(1))
    assert sb_per_row == 20
    row_q6 = sb_per_row * 192 + sb_per_row * 16
    assert row_q6 == 4160 and row_q6 % 64 == 0
    assert 4160 < 10240 and abs(4160 / 10240 - 0.40625) < 1e-12
    checks += 1

    # Launcher / Python argument-count parity.
    ag_cpp = count_args(host_text, "void launch_ag_h1(", "(", ")")
    assert ag_cpp == 15, f"launch_ag_h1 C++ args={ag_cpp} != 15"
    py_calls = count_python_calls(host_text, "self.mod.launch_ag_h1")
    assert py_calls and all(n == ag_cpp for n in py_calls), (
        f"launch_ag_h1 Python call arg counts {py_calls} != C++ {ag_cpp}"
    )
    py_class_calls = count_python_calls(host_text, "self._comm.mod.launch_ag_h1")
    assert py_class_calls and all(n == ag_cpp for n in py_class_calls), (
        f"adapter launch_ag_h1 Python arg counts {py_class_calls} != {ag_cpp}"
    )
    checks += 1
    flat_post = count_args(host_text, "void launch_hier_v9_flat_post_collapse(")
    flat_fin = count_args(host_text, "void launch_hier_v9_flat_finalize(")
    i6_post = count_args(host_text, "void launch_hier_v9_flat_int6_post_collapse(")
    i6_fin = count_args(host_text, "void launch_hier_v9_flat_int6_finalize(")
    assert i6_post == flat_post == 21, (flat_post, i6_post)
    assert i6_fin == flat_fin == 23, (flat_fin, i6_fin)
    checks += 1

    # M == 1 must stay lossless: gate requires 2 <= rows.
    gate = host_text[host_text.index("# >>> HIER_V9_EXT:v9_flat_int6_gate BEGIN") :
                     host_text.index("# <<< HIER_V9_EXT:v9_flat_int6_gate END")]
    assert "2 <= int(rows)" in gate and "_ar_dt_flat == \"int6\"" in gate
    assert 'os.environ.get("VLLM_HIER_V9_FLAT_INT6", "1")' in gate
    checks += 1

    # flat_int6 epilogue call must pass xf (13 args) before s_sums.
    i6_start = host_text.index("hier_v9_flat_int6_post_collapse(\n")
    i6_end = host_text.index("void launch_ag_h1(", i6_start)
    i6_region = host_text[i6_start:i6_end]
    assert "hier_v9_epilogue(post_mix, comb_mix, pre_mix, residual, norm_weight, streams," in i6_region
    assert ", u, norm_eps, xf, s_sums);" in i6_region, "flat_int6 epilogue missing xf"
    assert count_args(i6_region, "hier_v9_epilogue(") == 13, "epilogue arg count != 13"
    checks += 1

    # Dedicated 4 x 128 KiB ag_h1 regions appended after ag_dma (no aliasing).
    for s in (
        "self.hier_ipc_ag_h1_base = self.hier_ipc_ag_dma_base + 4 * self.hier_ag_dma_slot_bytes",
        "self.hier_ipc_total = self.hier_ipc_ag_h1_base + 4 * 131072",
        "self.hier_host_ag_h1_base = self.hier_host_ag_dma_base + 2 * self.hier_ag_dma_slot_bytes",
        "self.hier_host_total = self.hier_host_ag_h1_base + 4 * 131072",
        "self.hier_ipc_ag_h1_base, self.hier_host_ag_h1_base,",
        "self._comm.hier_ipc_ag_h1_base, self._comm.hier_host_ag_h1_base,",
    ):
        assert s in host_text, f"missing dedicated ag_h1 layout: {s}"
    for m in re.finditer(r"launch_ag_h1\(", host_text):
        seg = host_text[m.end(): m.end() + 900]
        end = seg.find("\n            )")
        call = seg if end < 0 else seg[:end]
        assert "ag_dma_base" not in call, "launch_ag_h1 still passed ag_dma bases"
    checks += 1

    # Supports() guard matrix via extracted class.
    checks += _supports_matrix_checks(host_text)
    checks += _ampere_lazy_capacity_checks(host_text, idx_text)
    return checks


def _supports_matrix_checks(host_text: str) -> int:
    tree = ast.parse(host_text)
    cls = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "HierNv12AmpereAllGather":
            cls = node
            break
    assert cls is not None, "HierNv12AmpereAllGather class not found"
    src = "from __future__ import annotations\n" + ast.get_source_segment(host_text, cls)
    ns = {"torch": type("FakeTorch", (), {"Tensor": object})}
    exec(compile(src, "<HierNv12AmpereAllGather>", "exec"), ns)
    Cls = ns["HierNv12AmpereAllGather"]

    class FakeTensor:
        def __init__(self, shape, dtype="bf16", ptr=0x1000, contig=True, cuda=True):
            self.shape = tuple(shape)
            self.dtype = dtype
            self._ptr = int(ptr)
            self._contig = bool(contig)
            self.is_cuda = bool(cuda)

        def dim(self):
            return len(self.shape)

        def element_size(self):
            return {"bf16": 2, "float16": 2, "int32": 4, "float32": 4}[self.dtype]

        def is_contiguous(self):
            return self._contig

        def data_ptr(self):
            return self._ptr

        def __getitem__(self, idx):
            assert isinstance(idx, int)
            row_elems = int(np.prod(self.shape[1:])) if len(self.shape) > 1 else 1
            off = idx * row_elems * self.element_size()
            return FakeTensor(self.shape[1:], self.dtype, self._ptr + off,
                              self._contig, self.is_cuda)

        def new_empty(self, shape):
            return FakeTensor(shape, self.dtype, self._ptr + 0x100000,
                              True, self.is_cuda)

    class FakeMod:
        def __init__(self):
            self.calls = []

        def launch_ag_h1(self, *args):
            self.calls.append(args)

    class FakeComm:
        def __init__(self, **kw):
            self.world_size = 4
            self.rank = 1
            self.disabled = False
            self._hier_mode = True
            self.hier_ag_h1 = True
            self.hier_ag_h1_max = 131072
            self.hier_ag_h1_blocks = 16
            self.spin_cycles = 1000
            self.calls = 0
            self.check_every = 10 ** 9
            self.hier_ipc_ag_dma_base = 1
            self.hier_host_ag_dma_base = 2
            self.hier_ipc_ag_h1_base = 0x1111
            self.hier_host_ag_h1_base = 0x2222
            self._hier_local_ipc = 0
            self._hier_peer_ipc = 0
            self._hier_my_host_dev = 0
            self._hier_peer_host_dev = 0
            self._hier_seq_ag_h1 = object()
            self.mod = FakeMod()
            for k, v in kw.items():
                setattr(self, k, v)

        def _check_error_flags(self):
            pass

    checks = 0
    comm = FakeComm()
    ag = Cls(comm, row_bytes=128, capacity=4, side_by_side=False)
    rows = 2
    cols = 64  # 128 B / 2 B elem
    out = FakeTensor((4 * rows, cols), "bf16", 0x10000)
    local = FakeTensor((rows, cols), "bf16", 0x10000 + 1 * rows * 128)
    assert ag.supports(local, out)
    checks += 1
    # mismatch: wrong local alias
    bad_local = FakeTensor((rows, cols), "bf16", 0x10000 + 2 * rows * 128)
    assert not ag.supports(bad_local, out)
    checks += 1
    # wrong out shape
    assert not ag.supports(local, FakeTensor((rows, cols), "bf16", 0x10000))
    checks += 1
    # rows > capacity
    big_local = FakeTensor((5, cols), "bf16", 0x10000 + 5 * 128)
    big_out = FakeTensor((20, cols), "bf16", 0x10000)
    assert not ag.supports(big_local, big_out)
    checks += 1
    # wrong row_bytes
    assert not ag.supports(FakeTensor((rows, 32), "bf16", 0x20000), out)
    checks += 1
    # dtype mismatch
    assert not ag.supports(local, FakeTensor((4 * rows, cols), "int32", 0x10000))
    checks += 1
    # non-contiguous / misaligned
    assert not ag.supports(FakeTensor((rows, cols), "bf16", 0x10000 + 256, contig=False), out)
    assert not ag.supports(FakeTensor((rows, cols), "bf16", 0x10000 + 256 + 8), out)
    checks += 2
    # 1-D / empty
    assert not ag.supports(FakeTensor((64,), "bf16", 0x10000), out)
    assert not ag.supports(FakeTensor((0, cols), "bf16", 0x10000), FakeTensor((0, cols)))
    checks += 2
    # nbytes > hier_ag_h1_max
    comm_small = FakeComm(hier_ag_h1_max=64)
    ag_small = Cls(comm_small, row_bytes=128, capacity=4)
    assert not ag_small.supports(local, out)
    checks += 1
    # guards: disabled / hier off / env off-like / world != 4 / row_bytes bad
    for kw in (
        {"disabled": True},
        {"_hier_mode": False},
        {"hier_ag_h1": False},
        {"world_size": 2},
    ):
        c = FakeComm(**kw)
        a = Cls(c, row_bytes=128, capacity=4)
        assert not a.supports(local, out)
        checks += 1
    c_bad = FakeComm()
    a_bad = Cls(c_bad, row_bytes=120, capacity=4)
    assert not a_bad.supports(FakeTensor((2, 60), "bf16", 0), out)
    checks += 1
    # side-by-side matrix
    sbs = Cls(comm, row_bytes=128, capacity=4, side_by_side=True)
    sl = FakeTensor((2, cols), "bf16", 0x20000)
    so = FakeTensor((2, 4 * cols), "bf16", 0x30000)
    assert sbs.supports(sl, so)
    assert not sbs.supports(sl, FakeTensor((4 * 2, cols), "bf16", 0x30000))
    assert not sbs.supports(FakeTensor((2, cols), "int32", 0x20000), so)
    checks += 3
    # call record: in-place rank-major vs side-by-side
    ag(local, out)
    assert len(comm.mod.calls) == 1
    args = comm.mod.calls[0]
    assert len(args) == 15, f"launch_ag_h1 python call has {len(args)} args"
    assert args[8] == 0x1111 and args[9] == 0x2222, "ag_h1 bases not passed"
    assert args[12] == 1 and args[13] == 0 and args[14] == 128
    checks += 3
    res = sbs.gather_columns(sl)
    assert res is not None and tuple(res.shape) == (2, 4 * cols)
    assert len(comm.mod.calls) == 2
    args2 = comm.mod.calls[1]
    assert len(args2) == 15 and args2[12] == 0 and args2[13] == 1
    assert args2[8] == 0x1111 and args2[9] == 0x2222
    checks += 3
    return checks


def _ampere_lazy_capacity_checks(host_text: str, idx_text: str) -> int:
    """Regression: first lazy call with share_rows=1 must not lock capacity.

    M=4 warmup gives share_rows=1; a later C=32 batch needs share_rows=48
    (48 x 512 int32 = 96 KiB <= 128 KiB) and must still be supported.
    """
    tree = ast.parse(host_text)
    cls_node = next(
        n for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "HierNv12AmpereAllGather"
    )
    cls_src = (
        "from __future__ import annotations\n"
        + ast.get_source_segment(host_text, cls_node)
    )
    ns_cls = {"torch": type("FakeTorch", (), {"Tensor": object})}
    exec(compile(cls_src, "<cls>", "exec"), ns_cls)
    Cls = ns_cls["HierNv12AmpereAllGather"]

    class FakeTensor:
        def __init__(self, shape, dtype="bf16", ptr=0x1000, contig=True, cuda=True):
            self.shape = tuple(shape)
            self.dtype = dtype
            self._ptr = int(ptr)
            self._contig = bool(contig)
            self.is_cuda = bool(cuda)

        def dim(self):
            return len(self.shape)

        def element_size(self):
            return {"bf16": 2, "float16": 2, "int32": 4, "float32": 4}[self.dtype]

        def is_contiguous(self):
            return self._contig

        def data_ptr(self):
            return self._ptr

        def __getitem__(self, idx):
            n = 1
            for d in self.shape[1:]:
                n *= d
            off = idx * n * self.element_size()
            return FakeTensor(self.shape[1:], self.dtype, self._ptr + off,
                              self._contig, self.is_cuda)

    class FakeComm:
        def __init__(self):
            self.world_size = 4
            self.rank = 1
            self.disabled = False
            self._hier_mode = True
            self.hier_ag_h1 = True
            self.hier_ag_h1_max = 131072
            self.hier_ag_h1_blocks = 16
            self.spin_cycles = 1000
            self.calls = 0
            self.check_every = 10 ** 9
            self.hier_ipc_ag_h1_base = 0x1111
            self.hier_host_ag_h1_base = 0x2222
            self._hier_local_ipc = 1
            self._hier_peer_ipc = 2
            self._hier_my_host_dev = 3
            self._hier_peer_host_dev = 4
            self._hier_seq_ag_h1 = object()
            self.mod = None

        def as_ampere_all_gather(self, row_bytes, capacity, side_by_side=False):
            return Cls(self, row_bytes, capacity, side_by_side)

    comm = FakeComm()
    huge = FakeTensor((10 ** 6, 4), "float32", ptr=0x500000)
    group = type("FakeGroup", (), {
        "device_communicator": type("FakeDevComm", (), {"hostshm_comm": comm})(),
    })()
    ns = {
        "os": os,
        "get_tp_group": lambda: group,
        "_ampere_all_gather": None,
        "allow_inplace": True,
        "share_rows": 1,
        "topk_indices_buffer": FakeTensor((8, 512), "int32", ptr=0x400000),
    }
    tree_idx = ast.parse(idx_text)
    fn_node = next(
        n for n in tree_idx.body
        if isinstance(n, ast.FunctionDef) and n.name == "_ensure_hier_ampere_all_gather"
    )
    fn_src = (
        "from __future__ import annotations\n"
        + ast.get_source_segment(idx_text, fn_node)
    )
    exec(compile(fn_src, "<helper>", "exec"), ns)
    m = re.search(
        r"^[ \t]*# >>> HIER_V9_EXT:ampere_lazy BEGIN\n(.*?)^[ \t]*# <<< HIER_V9_EXT:ampere_lazy END",
        idx_text, re.S | re.M,
    )
    assert m, "ampere_lazy marker block missing"
    lazy_src = textwrap.dedent(m.group(1))
    exec(compile(lazy_src, "<lazy>", "exec"), ns)
    ag = ns["_ampere_all_gather"]
    assert ag is not None and ag.capacity >= 64, (
        f"lazy first bind capacity too small: {None if ag is None else ag.capacity}"
    )
    # Second call: C=32 x 6 / 4 = 48 share rows at 512 int32 = 96 KiB.
    ns["share_rows"] = 48
    ns["topk_indices_buffer"] = FakeTensor((512, 512), "int32", ptr=0x700000)
    exec(compile(lazy_src, "<lazy2>", "exec"), ns)
    ag2 = ns["_ampere_all_gather"]
    assert ag2 is ag
    row_bytes = 512 * 4
    out = FakeTensor((4 * 48, 512), "int32", ptr=0x900000)
    local = FakeTensor((48, 512), "int32",
                       ptr=out.data_ptr() + 1 * 48 * row_bytes)
    assert ag2.supports(local, out), "C=32 share_rows=48 no longer supported"
    return 3


# ---------------------------------------------------------------------------
# Pure-Python reference checks
# ---------------------------------------------------------------------------
def ag_h1_python_checks() -> int:
    rng = np.random.default_rng(20260218)
    total_cases = 0
    # (rows, cols, dtype bytes) covering 4KB..128KB + 122.9KB side-by-side.
    shapes = [
        (4, 256, 4),      # 4 KiB int32
        (16, 256, 4),     # 16 KiB
        (48, 256, 4),     # 48 KiB
        (48, 512, 4),     # 96 KiB in-place rank-major
        (192, 320, 2),    # 122.88 KiB side-by-side Engram bf16
        (32, 1024, 4),    # 128 KiB
    ]
    for rows, cols, elem_b in shapes:
        row_bytes = cols * elem_b
        nbytes = rows * row_bytes
        assert nbytes <= 131072 and nbytes % 16 == 0
        nunits = nbytes // 16
        row_u = row_bytes // 16
        payloads = [
            rng.integers(0, 256, size=(rows, cols, elem_b), dtype=np.uint8).reshape(nunits, 16)
            for _ in range(4)
        ]
        for gen in (1, 2):  # exercise both ping-pong slots
            # rank-major in-place
            outs = simulate_hier_ag_h1(
                payloads, in_place=True, side_by_side=False, row_u=row_u, gen=gen
            )
            ref_rm = np.concatenate(payloads, axis=0).reshape(4, nunits, 16)
            for r in range(4):
                if not np.array_equal(outs[r], ref_rm):
                    raise AssertionError(
                        f"ag_h1 rank-major in-place mismatch size={nbytes} rank={r} gen={gen}"
                    )
            # rank-major non-in-place
            outs_ni = simulate_hier_ag_h1(
                payloads, in_place=False, side_by_side=False, row_u=row_u, gen=gen
            )
            for r in range(4):
                if not np.array_equal(outs_ni[r], ref_rm):
                    raise AssertionError(f"ag_h1 rank-major non-inplace mismatch size={nbytes}")
            # side-by-side
            outs_sbs = simulate_hier_ag_h1(
                payloads, in_place=False, side_by_side=True, row_u=row_u, gen=gen
            )
            ref_sbs = np.empty((4, 4 * nunits, 16), dtype=np.uint8)
            # build expected row-major [rows, 4*cols]
            parts = [p.reshape(rows, row_u, 16) for p in payloads]
            ref_cols = np.concatenate(parts, axis=1).reshape(4 * nunits, 16)
            for r in range(4):
                if not np.array_equal(outs_sbs[r], ref_cols):
                    raise AssertionError(f"ag_h1 side-by-side mismatch size={nbytes}")
            total_cases += 3
    print(f"[cpu] hier_ag_h1 layout simulation passed ({total_cases} cases, ping-pong p=0/1)")
    return total_cases


def flat_int6_python_checks() -> int:
    rng = np.random.default_rng(77001)
    cases = 0
    for M in (2, 4, 6):
        # rank inputs as BF16-valued FP32, shape (M, 640, 8)
        xs = [
            bf16_round((rng.standard_normal((M, 640, 8)).astype(np.float32) * 0.25))
            for _ in range(4)
        ]
        half0 = bf16_round(xs[0] + xs[1])
        half1 = bf16_round(xs[2] + xs[3])
        deq0 = q6_dequant_row(half0)
        deq1 = q6_dequant_row(half1)
        outs = []
        for r in range(4):
            island = r >> 1
            mine = deq0 if island == 0 else deq1
            peer = deq1 if island == 0 else deq0
            tot = (mine + peer) if island == 0 else (peer + mine)
            outs.append(f32_to_bf16_u16(tot))
        for r in range(1, 4):
            if not np.array_equal(outs[r], outs[0]):
                raise AssertionError(f"flat_int6 M={M}: rank {r} != rank 0 (bd != 0)")
        exact = (xs[0] + xs[1] + xs[2] + xs[3]).astype(np.float32)
        a = bf16_u16_to_f32(outs[0]).reshape(-1).astype(np.float64)
        b = exact.reshape(-1).astype(np.float64)
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        if cos < 0.9997:
            raise AssertionError(f"flat_int6 M={M}: cos={cos:.7f} < 0.9997")
        cases += 1
        print(f"[cpu] flat_int6 M={M}: bd == 0, cos={cos:.7f} >= 0.9997")

    # |v| = 1e8 outlier saturation: all finite, bit-identical.
    f = (rng.standard_normal((2, 640, 8)).astype(np.float32) * 0.25)
    f = bf16_round(f)
    f[0, 0, 0] = 1.0e8
    f[1, 5, 7] = -1.0e8
    deq = q6_dequant_row(f)
    if not np.isfinite(deq).all():
        raise AssertionError("flat_int6 outlier produced non-finite values")
    cases += 1
    print("[cpu] flat_int6 outlier |v|=1e8: all finite")
    return cases


# ---------------------------------------------------------------------------
# CPU selftest entry
# ---------------------------------------------------------------------------
def cpu_selftest(overlays_dir: str | None) -> int:
    n_patcher, host_text, idx_text = patcher_checks(overlays_dir)
    n_static = static_checks(host_text, idx_text)
    n_ag = ag_h1_python_checks()
    n_flat = flat_int6_python_checks()
    print(
        f"[PASS] HIER_V9_EXT CPU selftest: patcher={n_patcher} groups, "
        f"static={n_static} checks, ag_h1={n_ag} cases, flat_int6={n_flat} cases"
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
    os.environ["VLLM_HIER_AR_FLAT_MAX"] = "1024"
    os.environ["VLLM_HIER_AG_FLAT_MAX"] = "1024"
    os.environ.setdefault("VLLM_HIER_AR_SPLIT_PCT", "50")
    os.environ.setdefault("VLLM_HIER_AR_H1_MAX", str(2 * 1024 * 1024))
    os.environ.setdefault("VLLM_HIER_AR_H1_INT8_MIN", str(240 * 1024))
    os.environ.setdefault("VLLM_HIER_AG_H1", "1")
    os.environ.setdefault("VLLM_HIER_AG_H1_MAX", "131072")
    os.environ.setdefault("VLLM_HIER_AG_H1_BLOCKS", "16")
    os.environ.setdefault("VLLM_HIER_V9_AR_DTYPE", "int6")
    os.environ.setdefault("VLLM_HIER_V9_FLAT_INT6", "1")

    host_file = resolve_overlay(HOST_NAME, overlays_dir)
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
    assert hasattr(ar, "as_ampere_all_gather"), "as_ampere_all_gather missing"

    def bd_hash(t):
        u = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        import hashlib
        h = hashlib.sha256(u).hexdigest()
        hs_list = [None] * world
        dist.all_gather_object(hs_list, h)
        return 0 if len(set(hs_list)) == 1 else 1

    def cos_t(a, b):
        return float(
            torch.nn.functional.cosine_similarity(
                a.float().reshape(-1).double(), b.float().reshape(-1).double(), dim=0
            )
        )

    def make_inputs(rows, seed):
        g = torch.Generator(device="cpu").manual_seed(seed)
        residual = (torch.randn(rows, HC, 5120, generator=g) * 0.5).to(device=device, dtype=torch.bfloat16)
        post_mix = (torch.randn(rows, HC, generator=g) * 0.5).to(device=device, dtype=torch.float32)
        comb_mix = (torch.randn(rows, HC, HC, generator=g) * 0.25).to(device=device, dtype=torch.float32)
        pre_mix = (torch.randn(rows, HC, generator=g) * 0.5).to(device=device, dtype=torch.float32)
        weight = (torch.randn(5120, generator=g) * 0.5 + 1.0).to(device=device, dtype=torch.bfloat16)
        gr = torch.Generator(device="cpu").manual_seed(seed + 7919 * (rank + 1))
        x = (torch.randn(rows, 5120, generator=gr) * 0.25).to(device=device, dtype=torch.bfloat16)
        rw = torch.rand(rows, TOPK, generator=g, dtype=torch.float32)
        rw = (rw / rw.sum(-1, keepdim=True)).to(device=device)
        routes = (torch.randn(rows * TOPK, 5120, generator=gr) * 0.25).to(
            device=device, dtype=torch.bfloat16
        )
        shared = (torch.randn(rows, 5120, generator=gr) * 0.25).to(
            device=device, dtype=torch.bfloat16
        )
        return x, residual, post_mix, comb_mix, pre_mix, weight, routes, rw, shared

    def ref_epilogue(total_bf16, residual, post_mix, comb_mix, pre_mix, weight, eps=1e-6):
        rows = total_bf16.shape[0]
        xf = total_bf16.detach().float().cpu().reshape(rows, 5120)
        res = residual.detach().float().cpu().reshape(rows, HC, 5120)
        post = post_mix.detach().float().cpu().reshape(rows, HC)
        comb = comb_mix.detach().float().cpu().reshape(rows, HC, HC)
        pre = pre_mix.detach().float().cpu().reshape(rows, HC) if pre_mix is not None else None
        streams = []
        for j in range(HC):
            val = post[:, j:j + 1] * xf
            for k in range(HC):
                val = comb[:, k, j:j + 1] * res[:, k, :] + val
            o = val.to(torch.bfloat16)
            streams.append(o)
        streams_t = torch.stack(streams, dim=1)
        if pre is None:
            col = streams_t[:, 0, :].float()
        else:
            col_f = torch.zeros(rows, 5120, dtype=torch.float32)
            for j in range(HC):
                col_f = pre[:, j:j + 1] * streams_t[:, j, :].float() + col_f
            col = col_f.to(torch.bfloat16).float()
        inv = torch.rsqrt(col.pow(2).mean(-1, keepdim=True) + eps)
        li = (col * inv * weight.detach().float().cpu()[None, :]).to(torch.bfloat16)
        return streams_t, li

    # ---- 1) flat_int6 Tier-1 (M=1..6, post + finalize, outliers) --------
    print0("[gpu] flat_int6 Tier-1 M=1..6 post/finalize")
    for rows in (1, 2, 3, 4, 5, 6):
        x, residual, post_mix, comb_mix, pre_mix, weight, routes, rw, shared = make_inputs(
            rows, 1000 + rows
        )
        ar._hier_v9_ar_dtype = "int6"
        s, li, aux = ar.host_ar_post_collapse(
            x, residual, post_mix, comb_mix, pre_mix, weight, 1e-6, True
        )
        torch.cuda.synchronize()
        assert torch.isfinite(s).all() and torch.isfinite(li).all()
        assert bd_hash(s) == 0 and bd_hash(li) == 0, f"flat_int6 M={rows}: bd != 0"
        # FP64 reference sum of per-rank x
        total = x.double().cpu()
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
        ref_s, ref_li = ref_epilogue(total.to(torch.bfloat16).float(), residual, post_mix, comb_mix, pre_mix, weight)
        cs = cos_t(s.cpu(), ref_s)
        cl = cos_t(li.cpu(), ref_li)
        assert cs >= 0.99 and cl >= 0.99, f"flat_int6 M={rows}: cos s={cs:.6f} li={cl:.6f}"
        # finalize path
        sf, lif, auxf = ar.host_ar_finalize_post_collapse(
            routes, rw, shared, residual, post_mix, comb_mix, pre_mix, weight, 1e-6, True
        )
        torch.cuda.synchronize()
        assert torch.isfinite(sf).all() and bd_hash(sf) == 0 and bd_hash(lif) == 0
        local_v = shared.double().cpu()
        r_cpu = routes.detach().double().cpu().reshape(rows, TOPK, 5120)
        rw_cpu = rw.detach().double().cpu()
        for k in range(TOPK):
            local_v += rw_cpu[:, k:k + 1] * r_cpu[:, k, :]
        dist.all_reduce(local_v, op=dist.ReduceOp.SUM)
        ref_sf, ref_lif = ref_epilogue(local_v.to(torch.bfloat16).float(), residual, post_mix, comb_mix, pre_mix, weight)
        assert cos_t(sf.cpu(), ref_sf) >= 0.99 and cos_t(lif.cpu(), ref_lif) >= 0.99
        if rank == 0:
            print(f"  [gpu] flat_int6 M={rows}: post cos=({cs:.6f},{cl:.6f}) finalize ok, bd=0")

    # outliers +-1e8 for flat_int6
    rows = 4
    x, residual, post_mix, comb_mix, pre_mix, weight, routes, rw, shared = make_inputs(rows, 1500)
    x[0, :] = 1.0e8
    x[1, :] = -1.0e8
    ar._hier_v9_ar_dtype = "int6"
    s, li, aux = ar.host_ar_post_collapse(x, residual, post_mix, comb_mix, pre_mix, weight, 1e-6, False)
    torch.cuda.synchronize()
    assert torch.isfinite(s).all() and torch.isfinite(li).all(), "flat_int6 outlier non-finite"
    assert bd_hash(s) == 0 and bd_hash(li) == 0
    assert not any(ar.error_flags())
    if rank == 0:
        print("  [gpu] flat_int6 outlier |v|=1e8: finite, bd=0")

    # ---- 2) ag_h1 Tier-1 bit-exact --------------------------------------
    print0("[gpu] hier_ag_h1_4 Tier-1 bit-exact")
    ag_cases = [
        (4, 256, torch.int32),     # 4 KiB
        (16, 256, torch.int32),    # 16 KiB
        (48, 256, torch.int32),    # 48 KiB
        (48, 512, torch.int32),    # 96 KiB (in-place)
        (192, 320, torch.bfloat16),# 122.88 KiB Engram
        (32, 1024, torch.int32),   # 128 KiB
    ]
    for rows, cols, dtype in ag_cases:
        row_bytes = cols * (4 if dtype == torch.int32 else 2)
        g = torch.Generator(device="cpu").manual_seed(2000 + rows + cols + rank * 17)
        if dtype == torch.int32:
            payload_cpu = torch.randint(-2**30, 2**30, (rows, cols), generator=g, dtype=torch.int32)
        else:
            payload_cpu = (torch.randn(rows, cols, generator=g) * 0.25).to(torch.bfloat16)
        payload = payload_cpu.to(device)
        # gather reference bytes on CPU via gloo
        local_bytes = payload_cpu.contiguous().view(torch.uint8).reshape(rows, row_bytes)
        parts = [torch.empty_like(local_bytes) for _ in range(world)]
        dist.all_gather(parts, local_bytes)
        ref_rm = torch.cat(parts, dim=0)  # [4*rows, row_bytes]
        ref_sbs = torch.cat(parts, dim=1)  # [rows, 4*row_bytes]

        # rank-major in-place adapter
        ag_rm = ar.as_ampere_all_gather(row_bytes=row_bytes, capacity=rows, side_by_side=False)
        out = torch.zeros((world * rows, cols), dtype=dtype, device=device)
        local = out[rank * rows : (rank + 1) * rows]
        local.copy_(payload)
        assert ag_rm.supports(local, out)
        ag_rm(local, out)
        torch.cuda.synchronize()
        got = out.cpu().view(torch.uint8).reshape(world * rows, row_bytes)
        assert torch.equal(got, ref_rm), f"ag_h1 rank-major mismatch rows={rows} cols={cols}"
        assert bd_hash(out) == 0

        # side-by-side adapter / gather_columns
        ag_sbs = ar.as_ampere_all_gather(row_bytes=row_bytes, capacity=rows, side_by_side=True)
        out_sbs = torch.empty((rows, world * cols), dtype=dtype, device=device)
        assert ag_sbs.supports(payload, out_sbs)
        ag_sbs(payload, out_sbs)
        torch.cuda.synchronize()
        got_sbs = out_sbs.cpu().view(torch.uint8).reshape(rows, world * row_bytes)
        assert torch.equal(got_sbs, ref_sbs), f"ag_h1 sbs mismatch rows={rows} cols={cols}"
        gc = ag_sbs.gather_columns(payload)
        torch.cuda.synchronize()
        assert gc is not None
        assert torch.equal(gc.cpu().view(torch.uint8).reshape(rows, world * row_bytes), ref_sbs)
        assert bd_hash(out_sbs) == 0
        # host_all_gather path also routes to ag_h1 (ag_flat_max set to 1 KiB)
        hg = ar.host_all_gather(payload)
        torch.cuda.synchronize()
        assert tuple(hg.shape) == (world, rows, cols)
        assert torch.equal(
            hg.cpu().view(torch.uint8).reshape(world * rows, row_bytes), ref_rm
        )
        assert bd_hash(hg) == 0
        if rank == 0:
            print(f"  [gpu] ag_h1 {row_bytes//1024} KiB ({rows}x{cols}): rank-major in-place + sbs + host_all_gather bd=0 exact")

    # repeated ping-pong interleaving for ag_h1
    rows, cols, dtype = 48, 512, torch.int32
    row_bytes = cols * 4
    ag_rm = ar.as_ampere_all_gather(row_bytes=row_bytes, capacity=rows, side_by_side=False)
    out = torch.zeros((world * rows, cols), dtype=dtype, device=device)
    local = out[rank * rows : (rank + 1) * rows]
    for it in range(20):
        g = torch.Generator(device="cpu").manual_seed(3000 + it * 31 + rank)
        payload_cpu = torch.randint(-2**30, 2**30, (rows, cols), generator=g, dtype=torch.int32)
        local.copy_(payload_cpu.to(device))
        ag_rm(local, out)
        torch.cuda.synchronize()
        parts = [torch.empty_like(payload_cpu.view(torch.uint8).reshape(rows, row_bytes)) for _ in range(world)]
        dist.all_gather(parts, payload_cpu.view(torch.uint8).reshape(rows, row_bytes))
        ref_rm = torch.cat(parts, dim=0)
        got = out.cpu().view(torch.uint8).reshape(world * rows, row_bytes)
        assert torch.equal(got, ref_rm), f"ag_h1 ping-pong it={it} mismatch"
    assert not any(ar.error_flags())
    if rank == 0:
        print("  [gpu] ag_h1 20x ping-pong interleave: exact, flags=0")
    # Interleaved ag_h1 <-> ag_dma <-> ag_h1 stress: dedicated 512 KiB
    # regions must prevent any cross-island overwrite without an exit barrier.
    for label, rows_x, cols_x, dtype_x in (
        ("96KB", 48, 512, torch.int32),
        ("122.9KB", 192, 320, torch.bfloat16),
    ):
        ar.hier_ag_h1 = True
        for it in range(10):
            ga = torch.Generator(device="cpu").manual_seed(4000 + it * 17 + rank)
            gb = torch.Generator(device="cpu").manual_seed(5000 + it * 29 + rank)
            gc = torch.Generator(device="cpu").manual_seed(6000 + it * 41 + rank)
            if dtype_x == torch.int32:
                pa_cpu = torch.randint(-2**30, 2**30, (rows_x, cols_x), generator=ga, dtype=torch.int32)
                pb_cpu = torch.randint(-2**30, 2**30, (rows_x, cols_x), generator=gb, dtype=torch.int32)
                pc_cpu = torch.randint(-2**30, 2**30, (rows_x, cols_x), generator=gc, dtype=torch.int32)
            else:
                pa_cpu = (torch.randn(rows_x, cols_x, generator=ga) * 0.25).to(torch.bfloat16)
                pb_cpu = (torch.randn(rows_x, cols_x, generator=gb) * 0.25).to(torch.bfloat16)
                pc_cpu = (torch.randn(rows_x, cols_x, generator=gc) * 0.25).to(torch.bfloat16)
            row_bx = cols_x * (4 if dtype_x == torch.int32 else 2)
            refs = []
            for p_cpu in (pa_cpu, pb_cpu, pc_cpu):
                pr = p_cpu.view(torch.uint8).reshape(rows_x, row_bx)
                plist = [torch.empty_like(pr) for _ in range(world)]
                dist.all_gather(plist, pr)
                refs.append(torch.cat(plist, dim=0))
            pa, pb, pc = pa_cpu.to(device), pb_cpu.to(device), pc_cpu.to(device)
            ar.hier_ag_h1 = True
            oa = ar.host_all_gather(pa)
            ar.hier_ag_h1 = False
            ob = ar.host_all_gather(pb)
            ar.hier_ag_h1 = True
            oc = ar.host_all_gather(pc)
            torch.cuda.synchronize()
            assert torch.equal(oa.cpu().view(torch.uint8).reshape(world * rows_x, row_bx), refs[0])
            assert torch.equal(ob.cpu().view(torch.uint8).reshape(world * rows_x, row_bx), refs[1])
            assert torch.equal(oc.cpu().view(torch.uint8).reshape(world * rows_x, row_bx), refs[2])
        assert not any(ar.error_flags())
        ar.hier_ag_h1 = True
        if rank == 0:
            print(f"  [gpu] ag_h1 -> ag_dma -> ag_h1 stress {label}: 10x exact, no aliasing")

    # ---- Tier-2 CUDA graph capture + 40x replay interleaving ----
    print0("[gpu] CUDA graph capture + 40x replay interleaving")
    rows = 4
    x, residual, post_mix, comb_mix, pre_mix, weight, routes, rw, shared = make_inputs(rows, 2500)
    ar._hier_v9_ar_dtype = "int6"
    eager_s, eager_li, eager_aux = ar.host_ar_post_collapse(
        x, residual, post_mix, comb_mix, pre_mix, weight, 1e-6, True
    )
    torch.cuda.synchronize()
    for _ in range(3):
        ar.host_ar_post_collapse(
            x, residual, post_mix, comb_mix, pre_mix, weight, 1e-6, True
        )
    torch.cuda.synchronize()
    dist.barrier()
    g_fi = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_fi):
        cap_s, cap_li, cap_aux = ar.host_ar_post_collapse(
            x, residual, post_mix, comb_mix, pre_mix, weight, 1e-6, True
        )
    torch.cuda.synchronize()

    # ag_h1 tensors for graph + interleaving (96 KiB rank-major and 122.9 KiB sbs)
    rows_i, cols_i = 48, 512
    row_bytes_i = cols_i * 4
    g = torch.Generator(device="cpu").manual_seed(2600 + rank)
    pay_i_cpu = torch.randint(-2**30, 2**30, (rows_i, cols_i), generator=g, dtype=torch.int32)
    parts_i = [torch.empty_like(pay_i_cpu.view(torch.uint8).reshape(rows_i, row_bytes_i)) for _ in range(world)]
    dist.all_gather(parts_i, pay_i_cpu.view(torch.uint8).reshape(rows_i, row_bytes_i))
    ref_rm_i = torch.cat(parts_i, dim=0)
    ag_rm_i = ar.as_ampere_all_gather(row_bytes=row_bytes_i, capacity=rows_i, side_by_side=False)
    out_i = torch.empty((world * rows_i, cols_i), dtype=torch.int32, device=device)
    local_i = out_i[rank * rows_i : (rank + 1) * rows_i]
    local_i.copy_(pay_i_cpu.to(device))
    ag_rm_i(local_i, out_i)
    torch.cuda.synchronize()

    rows_s, cols_s, dtype_s = 192, 320, torch.bfloat16
    row_bytes_s = cols_s * 2
    gs = torch.Generator(device="cpu").manual_seed(2700 + rank)
    pay_s_cpu = (torch.randn(rows_s, cols_s, generator=gs) * 0.25).to(torch.bfloat16)
    parts_s = [torch.empty_like(pay_s_cpu.view(torch.uint8).reshape(rows_s, row_bytes_s)) for _ in range(world)]
    dist.all_gather(parts_s, pay_s_cpu.view(torch.uint8).reshape(rows_s, row_bytes_s))
    ref_sbs_s = torch.cat(parts_s, dim=1)
    ag_sbs_s = ar.as_ampere_all_gather(row_bytes=row_bytes_s, capacity=rows_s, side_by_side=True)
    out_s = torch.empty((rows_s, world * cols_s), dtype=dtype_s, device=device)
    pay_s = pay_s_cpu.to(device)
    ag_sbs_s(pay_s, out_s)
    torch.cuda.synchronize()

    # capture ag_h1 in-place graph
    g_ag_in = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_ag_in):
        ag_rm_i(local_i, out_i)
    torch.cuda.synchronize()
    # capture ag_h1 side-by-side graph (preallocated out)
    g_ag_sbs = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_ag_sbs):
        ag_sbs_s(pay_s, out_s)
    torch.cuda.synchronize()

    for it in range(40):
        g_fi.replay()
        torch.cuda.synchronize()
        # interleave eager calls between replays
        if it % 3 == 0:
            ar.host_ar_post_collapse(
                x, residual, post_mix, comb_mix, pre_mix, weight, 1e-6, True
            )
            torch.cuda.synchronize()
        g_ag_in.replay()
        torch.cuda.synchronize()
        g_ag_sbs.replay()
        torch.cuda.synchronize()
        if it % 2 == 0:
            if it % 4 == 0:
                out_i[: rank * rows_i].zero_()
                out_i[(rank + 1) * rows_i :].zero_()
                ag_rm_i(local_i, out_i)
            else:
                out_s.zero_()
                ag_sbs_s(pay_s, out_s)
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    assert torch.equal(cap_s, eager_s), "flat_int6 graph replay streams != eager"
    assert torch.equal(cap_li, eager_li), "flat_int6 graph replay layer_input != eager"
    assert torch.equal(cap_aux, eager_aux), "flat_int6 graph replay aux != eager"
    assert bd_hash(cap_s) == 0 and bd_hash(out_i) == 0 and bd_hash(out_s) == 0
    assert torch.equal(
        out_i.cpu().view(torch.uint8).reshape(world * rows_i, row_bytes_i), ref_rm_i
    ), "ag_h1 in-place graph replay mismatch"
    assert torch.equal(
        out_s.cpu().view(torch.uint8).reshape(rows_s, world * row_bytes_s), ref_sbs_s
    ), "ag_h1 side-by-side graph replay mismatch"
    assert not any(ar.error_flags()), f"graph replay flags={ar.error_flags()}"
    if rank == 0:
        print("  [gpu] 40x graph replay interleaving: flat_int6 + ag_h1(in-place/sbs) identical, bd=0")

    # ---- 4) Latency A/B ----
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

    print0("[gpu] latency A/B (us/iter, 20 warmup, 100 timed)")
    for M in (2, 4, 6):
        xm, res_m, pm, cm, prm, wm, _, _, _ = make_inputs(M, 3100 + M)
        ar._hier_v9_ar_dtype = "int6"
        t_i6 = bench(
            lambda: ar.host_ar_post_collapse(xm, res_m, pm, cm, prm, wm, 1e-6, False)
        )
        ar._hier_v9_ar_dtype = "int8"  # family 1 -> flat_post_collapse BF16
        t_bf = bench(
            lambda: ar.host_ar_post_collapse(xm, res_m, pm, cm, prm, wm, 1e-6, False)
        )
        assert not any(ar.error_flags())
        if rank == 0:
            sp = t_bf / t_i6 if t_i6 > 0 else 0.0
            print(
                f"  [gpu] flat M={M}: bf16={t_bf:8.2f} us  int6={t_i6:8.2f} us  "
                f"speedup={sp:.3f}x (4160 B vs 10240 B, -59.4%)"
            )
    ar._hier_v9_ar_dtype = "int6"

    for label, rows_b, cols_b, dtype_b in (
        ("96KB", 48, 512, torch.int32),
        ("122.9KB", 192, 320, torch.bfloat16),
    ):
        g = torch.Generator(device="cpu").manual_seed(3200 + rows_b + rank)
        if dtype_b == torch.int32:
            pay_cpu = torch.randint(-2**30, 2**30, (rows_b, cols_b), generator=g, dtype=torch.int32)
        else:
            pay_cpu = (torch.randn(rows_b, cols_b, generator=g) * 0.25).to(torch.bfloat16)
        pay = pay_cpu.to(device)
        ar.hier_ag_h1 = True
        o_h1 = ar.host_all_gather(pay)
        ar.hier_ag_h1 = False
        o_dma = ar.host_all_gather(pay)
        torch.cuda.synchronize()
        assert torch.equal(o_h1, o_dma), f"ag_h1 != ag_dma bytes at {label}"
        ar.hier_ag_h1 = True
        t_h1 = bench(lambda: ar.host_all_gather(pay))
        ar.hier_ag_h1 = False
        t_dma = bench(lambda: ar.host_all_gather(pay))
        ar.hier_ag_h1 = True
        assert not any(ar.error_flags())
        if rank == 0:
            sp = t_dma / t_h1 if t_h1 > 0 else 0.0
            print(
                f"  [gpu] ag {label}: ag_dma={t_dma:8.2f} us  ag_h1={t_h1:8.2f} us  "
                f"speedup={sp:.3f}x"
            )

    ar.close()
    dist.barrier()
    if rank == 0:
        print("[PASS] HIER_V9_EXT GPU test complete")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Verify HierNv12 v9 extensions")
    parser.add_argument("--cpu-selftest", action="store_true")
    parser.add_argument("--gpu-test", action="store_true")
    parser.add_argument("--overlays-dir", default=None)
    args = parser.parse_args(argv)
    if args.gpu_test:
        return _gpu_main(args.overlays_dir)
    return cpu_selftest(args.overlays_dir)


if __name__ == "__main__":
    raise SystemExit(main())
