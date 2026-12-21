#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unified verifier for v0.8.0 Track 1 & 4 overlay patchers.

Usage:
  python3 opt20pct/verify_v080_overlap_moe.py --cpu-selftest
  python3 opt20pct/verify_v080_overlap_moe.py --gpu-test [options]

CPU selftest runs strictly on temp copies of the real overlays-1214 sources
(never modifying in place) and covers:
  * patch_tp4_hybrid_moe.py + patch_v080_prefill_m0.py mechanics: apply,
    --check, second-run byte idempotency, stale-marker upgrade, malformed
    marker rejection, --revert restoration, mode-bit preservation, py_compile.
  * defer_coeff fix behavior in try_run(): fires pending mhc coeff before
    _try_run_v2/MoE at M=64,96,128,192 (E=384 & E=128), is idempotent when
    already fired by fgta (M=6,48), and honors VLLM_OPT_DEFER_COEFF_FIX=0.
  * Hybrid cold-bucket W13 cfg override ("", c1, c11, c13, invalid fail-closed)
    and VLLM_OPT_TP4_HYBRID_E128_THRESH (0, 6, E=384 unaffected), with
    mul_topk_weights_in_gemm2=False.
  * `_scales_ok` eager `(ptr, 254)` call populating both `(ptr, 254)` and
    `ptr` cache entries, cached capture queries returning True/False, and
    uncached capture-time `_scales_ok(128)` fallback warning.
  * PREFILL_AR_M0 parsing, validation, stock fallback at M=2048/1024, and
    malformed/negative/non-64-multiple fail-closed behavior.

GPU-0 --gpu-test (for execution on an SM80 CUDA GPU) verifies defer_coeff
stream overlap timing/order and runs a focused Cold-L2 hybrid threshold sweep
over M in {80,96,112,128,160,192}, THRESH in {6,8,10,12,16},
cold_cfg in {c1,c11,c13}, mul_tw=False.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import os
import py_compile
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OVERLAYS = (
    REPO / "overlays-1214"
    if (REPO / "overlays-1214").is_dir()
    else REPO / "overlays"
)
PATCH_TP4 = HERE / "patch_tp4_hybrid_moe.py"
PATCH_M0 = HERE / "patch_v080_prefill_m0.py"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Checks:
    def __init__(self) -> None:
        self.passed = 0
        self.failed: list[str] = []

    def ok(self, cond: bool, msg: str) -> bool:
        if cond:
            self.passed += 1
        else:
            self.failed.append(msg)
        return bool(cond)

    def eq(self, got, want, msg: str) -> bool:
        return self.ok(got == want, f"{msg}: got {got!r}, want {want!r}")

    def finish(self, label: str) -> None:
        if self.failed:
            print(f"[{label}] FAIL")
            for msg in self.failed:
                print("  - " + msg)
            raise SystemExit(1)
        print(f"[{label}] PASS ({self.passed} checks)")


def _run_cli(script: Path, *args: str, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _tmp_compile(path: Path, tag: str) -> None:
    with tempfile.TemporaryDirectory(prefix="v080_pyc_") as td:
        py_compile.compile(
            str(path), cfile=os.path.join(td, tag + ".pyc"), doraise=True
        )


def _apply_all_dsv4(text: str, dsv4mod) -> tuple[str, list[str]]:
    statuses: list[str] = []
    for fn, render in (
        (dsv4mod.apply_block, dsv4mod.render_block),
        (dsv4mod.apply_c13_block, dsv4mod.render_c13_block),
        (dsv4mod.apply_will_use_block, dsv4mod.render_will_use_block),
        (dsv4mod.apply_defer_block, dsv4mod.render_defer_block),
        (dsv4mod.apply_scales_ok_block, dsv4mod.render_scales_ok_block),
    ):
        out, status = fn(text, render())
        statuses.append(status)
        if out is not None:
            text = out
    return text, statuses


def _revert_all_dsv4(text: str, dsv4mod) -> tuple[str, list[str]]:
    statuses: list[str] = []
    for fn in (
        dsv4mod.revert_scales_ok_block,
        dsv4mod.revert_defer_block,
        dsv4mod.revert_will_use_block,
        dsv4mod.revert_c13_block,
        dsv4mod.revert_block,
    ):
        out, status = fn(text)
        statuses.append(status)
        if out is not None:
            text = out
    return text, statuses


@contextlib.contextmanager
def _env_guard(keys):
    saved = {k: os.environ.get(k) for k in keys}
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---------------------------------------------------------------------------
# CPU selftest
# ---------------------------------------------------------------------------
def test_patcher_mechanics(c: Checks, dsv4mod, m0mod, dsv4_real, model_real) -> None:
    print("\n== 1. Patcher mechanics on temp copies (overlays-1214 untouched)")
    dsv4_clean, _ = _revert_all_dsv4(dsv4_real, dsv4mod)
    dsv4_patched_expected, _ = _apply_all_dsv4(dsv4_clean, dsv4mod)
    model_clean, _ = m0mod.revert_block(model_real)
    if model_clean is None:
        model_clean = model_real
    model_patched_expected, st = m0mod.apply_block(model_clean, m0mod.render_block())
    c.eq(st, "apply", "model m0 expected apply status")
    c.ok(model_patched_expected is not None,
         "model m0 expected patched source not None")

    # ---------------- dsv4_mxfp4_decode patcher ----------------
    c.ok("VLLM_OPT_TP4_HYBRID_MOE" in PATCH_TP4.read_text(encoding="utf-8"),
         "patch_tp4_hybrid_moe.py source readable")
    with tempfile.TemporaryDirectory(prefix="v080_dsv4_mech_") as tds:
        td = Path(tds)
        src = td / "dsv4_mxfp4_decode.py"
        src.write_text(dsv4_real, encoding="utf-8")
        os.chmod(src, 0o751)

        # --revert from live marker copy -> clean baseline; preserves mode.
        r = _run_cli(PATCH_TP4, "--src", str(src), "--revert")
        c.eq(r.returncode, 0, f"dsv4 --revert rc ({r.stderr.strip()})")
        c.eq(src.read_text(encoding="utf-8"), dsv4_clean,
             "dsv4 --revert must match expected clean baseline")
        c.eq(stat.S_IMODE(os.stat(src).st_mode), 0o751,
             "dsv4 mode bits after --revert")
        r = _run_cli(PATCH_TP4, "--src", str(src), "--revert", "--check")
        c.eq(r.returncode, 0, "dsv4 --revert --check should report absent")
        r = _run_cli(PATCH_TP4, "--src", str(src), "--check")
        c.eq(r.returncode, 1, "dsv4 --check should fail before apply")

        # --dry-run leaves source untouched.
        r = _run_cli(PATCH_TP4, "--src", str(src), "--dry-run")
        c.eq(r.returncode, 0, f"dsv4 --dry-run rc ({r.stderr.strip()})")
        c.eq(src.read_text(encoding="utf-8"), dsv4_clean,
             "dsv4 --dry-run must not modify source")

        # Apply.
        r = _run_cli(PATCH_TP4, "--src", str(src))
        c.eq(r.returncode, 0, f"dsv4 apply rc ({r.stderr.strip()})")
        patched = src.read_text(encoding="utf-8")
        for tok in (
            "# <<< OPT_TP4_HYBRID_MOE_BEGIN",
            "# >>> OPT_TP4_HYBRID_MOE_END",
            "# <<< OPT_TP4_HYBRID_WILL_USE_BEGIN",
            "# >>> OPT_TP4_HYBRID_WILL_USE_END",
            "# <<< OPT_TP4_W13_C13_MIN_M_BEGIN",
            "# >>> OPT_TP4_W13_C13_MIN_M_END",
            "# <<< OPT_DEFER_COEFF_FIX_BEGIN",
            "# >>> OPT_DEFER_COEFF_FIX_END",
            "# <<< OPT_TP4_HYBRID_SCALES_OK_BEGIN",
            "# >>> OPT_TP4_HYBRID_SCALES_OK_END",
            "VLLM_OPT_TP4_HYBRID_E128_THRESH",
            "VLLM_OPT_TP4_HYBRID_COLD_W13_CFG",
            "VLLM_OPT_DEFER_COEFF_FIX",
        ):
            c.ok(tok in patched, f"dsv4 patched source missing token {tok!r}")
        c.eq(patched, dsv4_patched_expected,
             "dsv4 CLI apply must match expected patched bytes")
        c.eq(stat.S_IMODE(os.stat(src).st_mode), 0o751,
             "dsv4 mode bits preserved after apply")
        _tmp_compile(src, "dsv4_apply")
        c.ok(True, "dsv4 patched source py_compile OK")

        # --check passes after apply.
        r = _run_cli(PATCH_TP4, "--src", str(src), "--check")
        c.eq(r.returncode, 0, "dsv4 --check should pass after apply")

        # Second-run byte idempotency.
        r = _run_cli(PATCH_TP4, "--src", str(src))
        c.eq(r.returncode, 0, "dsv4 second apply rc")
        c.ok("skip" in r.stdout, "dsv4 second apply must report skip")
        c.eq(src.read_text(encoding="utf-8"), patched,
             "dsv4 second apply must be byte-identical")

        # Stale defer_coeff marker upgrade.
        stale_defer = patched
        m_df = re.search(
            r"(?ms)^[ \t]*# <<< OPT_DEFER_COEFF_FIX_BEGIN.*?^[ \t]*# >>> OPT_DEFER_COEFF_FIX_END[^\n]*\n",
            stale_defer,
        )
        c.ok(m_df is not None, "dsv4 defer markers present for stale test")
        if m_df is not None:
            stale_defer = (
                stale_defer[: m_df.start()]
                + "    # <<< OPT_DEFER_COEFF_FIX_BEGIN\n"
                + "    pass  # stale old defer fix\n"
                + "    # >>> OPT_DEFER_COEFF_FIX_END\n"
                + stale_defer[m_df.end():]
            )
            src.write_text(stale_defer, encoding="utf-8")
            os.chmod(src, 0o751)
            r = _run_cli(PATCH_TP4, "--src", str(src), "--check")
            c.eq(r.returncode, 1, "dsv4 stale defer markers must fail --check")
            r = _run_cli(PATCH_TP4, "--src", str(src))
            c.eq(r.returncode, 0, f"dsv4 stale defer upgrade rc ({r.stderr.strip()})")
            c.eq(src.read_text(encoding="utf-8"), patched,
                 "dsv4 stale defer upgrade must refresh block")
            c.eq(stat.S_IMODE(os.stat(src).st_mode), 0o751,
                 "dsv4 mode bits preserved after stale defer upgrade")
            _tmp_compile(src, "dsv4_stale_defer")

        # Stale hybrid block upgrade.
        m_hyb = re.search(
            r"(?ms)^[ \t]*# <<< OPT_TP4_HYBRID_MOE_BEGIN.*?^[ \t]*# >>> OPT_TP4_HYBRID_MOE_END[^\n]*\n",
            patched,
        )
        c.ok(m_hyb is not None, "dsv4 hybrid markers present for stale test")
        if m_hyb is not None:
            stale_hyb = (
                patched[: m_hyb.start()]
                + "    # <<< OPT_TP4_HYBRID_MOE_BEGIN\n"
                + "    pass  # stale old hybrid block\n"
                + "    # >>> OPT_TP4_HYBRID_MOE_END\n"
                + patched[m_hyb.end():]
            )
            src.write_text(stale_hyb, encoding="utf-8")
            os.chmod(src, 0o751)
            r = _run_cli(PATCH_TP4, "--src", str(src))
            c.eq(r.returncode, 0, f"dsv4 stale hybrid upgrade rc ({r.stderr.strip()})")
            c.eq(src.read_text(encoding="utf-8"), patched,
                 "dsv4 stale hybrid upgrade must refresh block")

        # Malformed markers fail closed and leave source untouched.
        malformed = {
            "hybrid_missing_end": dsv4_clean
            + "\n    # <<< OPT_TP4_HYBRID_MOE_BEGIN\n",
            "defer_missing_end": patched.replace(
                "# >>> OPT_DEFER_COEFF_FIX_END\n", "", 1
            ),
            "defer_orphan_end": dsv4_clean
            + "\n    # >>> OPT_DEFER_COEFF_FIX_END\n",
            "c13_missing_end": dsv4_clean.replace(
                "    if M <= 127:\n",
                "    # <<< OPT_TP4_W13_C13_MIN_M_BEGIN\n    if M <= 127:\n",
                1,
            ),
        }
        for name, bad in malformed.items():
            bad_path = td / f"bad_{name}.py"
            bad_path.write_text(bad, encoding="utf-8")
            r = _run_cli(PATCH_TP4, "--src", str(bad_path))
            c.ok(r.returncode != 0,
                 f"dsv4 malformed {name} must be rejected (rc={r.returncode})")
            c.eq(bad_path.read_text(encoding="utf-8"), bad,
                 f"dsv4 malformed {name} must leave file unchanged")

        # Revert restoration from patched copy.
        r = _run_cli(PATCH_TP4, "--src", str(src), "--revert")
        c.eq(r.returncode, 0, f"dsv4 restore --revert rc ({r.stderr.strip()})")
        c.eq(src.read_text(encoding="utf-8"), dsv4_clean,
             "dsv4 --revert must restore clean baseline byte-identically")
        c.eq(stat.S_IMODE(os.stat(src).st_mode), 0o751,
             "dsv4 mode bits preserved after revert")
        _tmp_compile(src, "dsv4_revert")
        r = _run_cli(PATCH_TP4, "--src", str(src), "--revert", "--check")
        c.eq(r.returncode, 0, "dsv4 revert --check after restore")

        # --output on an already-current source and on an already-clean revert
        # must still materialize the output path (P2-2 skip bug).
        patched_src = td / "dsv4_patched_out_src.py"
        patched_src.write_text(dsv4_patched_expected, encoding="utf-8")
        os.chmod(patched_src, 0o750)
        out_patched = td / "dsv4_patched_output.py"
        r = _run_cli(
            PATCH_TP4, "--src", str(patched_src), "--output", str(out_patched)
        )
        c.eq(r.returncode, 0, f"dsv4 apply --output rc ({r.stderr.strip()})")
        c.ok(out_patched.is_file(), "dsv4 apply --output must create output file")
        if out_patched.is_file():
            c.eq(out_patched.read_text(encoding="utf-8"), dsv4_patched_expected,
                 "dsv4 apply --output must match patched bytes")
            c.eq(stat.S_IMODE(os.stat(out_patched).st_mode), 0o750,
                 "dsv4 apply --output must preserve source mode bits")

        clean_src = td / "dsv4_clean_out_src.py"
        clean_src.write_text(dsv4_clean, encoding="utf-8")
        os.chmod(clean_src, 0o744)
        out_reverted = td / "dsv4_reverted_output.py"
        r = _run_cli(
            PATCH_TP4, "--src", str(clean_src), "--revert",
            "--output", str(out_reverted),
        )
        c.eq(r.returncode, 0, f"dsv4 revert --output rc ({r.stderr.strip()})")
        c.ok(out_reverted.is_file(),
             "dsv4 --revert --output must create output file")
        if out_reverted.is_file():
            c.eq(out_reverted.read_text(encoding="utf-8"), dsv4_clean,
                 "dsv4 --revert --output must match clean bytes")
            c.eq(stat.S_IMODE(os.stat(out_reverted).st_mode), 0o744,
                 "dsv4 --revert --output must preserve source mode bits")

    # ---------------- model.py PREFILL_AR_M0 patcher ----------------
    with tempfile.TemporaryDirectory(prefix="v080_m0_mech_") as tds:
        td = Path(tds)
        src = td / "model.py"
        dst = td / "model_dst.py"
        src.write_text(model_clean, encoding="utf-8")
        os.chmod(src, 0o640)

        r = _run_cli(PATCH_M0, "--src", str(src), "--revert", "--check")
        c.eq(r.returncode, 0, "m0 --revert --check on clean source should be 0")
        r = _run_cli(PATCH_M0, "--src", str(src), "--check")
        c.eq(r.returncode, 1, "m0 --check should fail before apply")
        r = _run_cli(PATCH_M0, "--src", str(src), "--dry-run")
        c.eq(r.returncode, 0, f"m0 --dry-run rc ({r.stderr.strip()})")
        c.eq(src.read_text(encoding="utf-8"), model_clean,
             "m0 --dry-run must not modify source")

        r = _run_cli(PATCH_M0, "--src", str(src))
        c.eq(r.returncode, 0, f"m0 apply rc ({r.stderr.strip()})")
        patched = src.read_text(encoding="utf-8")
        for tok in (
            "# <<< OPT_V080_PREFILL_M0_BEGIN",
            "# >>> OPT_V080_PREFILL_M0_END",
            "VLLM_DSV41_PREFILL_AR_M0",
            "logger.info_once(",
            "_v080_m0_env % 64 == 0",
            "256 <= _v080_m0_env <= full_num_tokens - 256",
        ):
            c.ok(tok in patched, f"m0 patched source missing token {tok!r}")
        c.eq(patched, model_patched_expected,
             "m0 CLI apply must match expected patched bytes")
        c.eq(stat.S_IMODE(os.stat(src).st_mode), 0o640,
             "m0 mode bits preserved after apply")
        _tmp_compile(src, "m0_apply")
        c.ok(True, "m0 patched source py_compile OK")
        r = _run_cli(PATCH_M0, "--src", str(src), "--check")
        c.eq(r.returncode, 0, "m0 --check should pass after apply")
        r = _run_cli(PATCH_M0, "--src", str(src))
        c.eq(r.returncode, 0, "m0 second apply rc")
        c.ok("skip" in r.stdout, "m0 second apply must report skip")
        c.eq(src.read_text(encoding="utf-8"), patched,
             "m0 second apply must be byte-identical")

        # --dst writes out-of-place without touching src.
        clean_src = td / "model_clean.py"
        clean_src.write_text(model_clean, encoding="utf-8")
        r = _run_cli(PATCH_M0, "--src", str(clean_src), "--dst", str(dst))
        c.eq(r.returncode, 0, f"m0 --dst apply rc ({r.stderr.strip()})")
        c.eq(clean_src.read_text(encoding="utf-8"), model_clean,
             "m0 --dst must leave src untouched")
        c.eq(dst.read_text(encoding="utf-8"), patched,
             "m0 --dst output must match patched bytes")
        _tmp_compile(dst, "m0_dst")

        # Stale-marker upgrade.
        anchor = m0mod.ANCHOR
        stale = model_clean.replace(
            anchor,
            "                    " + m0mod.BEGIN_MARK + "\n"
            "                    m0 = 4096  # stale old m0 block\n"
            "                    " + m0mod.END_MARK + "\n",
            1,
        )
        src.write_text(stale, encoding="utf-8")
        os.chmod(src, 0o640)
        r = _run_cli(PATCH_M0, "--src", str(src), "--check")
        c.eq(r.returncode, 1, "m0 stale markers must fail --check")
        r = _run_cli(PATCH_M0, "--src", str(src))
        c.eq(r.returncode, 0, f"m0 stale upgrade rc ({r.stderr.strip()})")
        c.eq(src.read_text(encoding="utf-8"), patched,
             "m0 stale-marker upgrade must refresh block")
        c.eq(stat.S_IMODE(os.stat(src).st_mode), 0o640,
             "m0 mode bits preserved after stale upgrade")
        _tmp_compile(src, "m0_stale")

        # Malformed markers fail closed.
        malformed = {
            "begin_without_end": model_clean.replace(
                anchor,
                "                    " + m0mod.BEGIN_MARK + "\n" + anchor,
                1,
            ),
            "end_without_begin": model_clean.replace(
                anchor,
                anchor + "                    " + m0mod.END_MARK + "\n",
                1,
            ),
            "duplicate_begin": model_clean.replace(
                anchor,
                "                    " + m0mod.BEGIN_MARK + "\n"
                "                    m0 = 1\n"
                "                    " + m0mod.END_MARK + "\n"
                "                    " + m0mod.BEGIN_MARK + "\n"
                "                    m0 = 2\n"
                "                    " + m0mod.END_MARK + "\n",
                1,
            ),
        }
        for name, bad in malformed.items():
            bad_path = td / f"bad_{name}.py"
            bad_path.write_text(bad, encoding="utf-8")
            r = _run_cli(PATCH_M0, "--src", str(bad_path))
            c.ok(r.returncode != 0,
                 f"m0 malformed {name} must be rejected (rc={r.returncode})")
            c.eq(bad_path.read_text(encoding="utf-8"), bad,
                 f"m0 malformed {name} must leave file unchanged")

        # Revert restoration.
        r = _run_cli(PATCH_M0, "--src", str(src), "--revert")
        c.eq(r.returncode, 0, f"m0 --revert rc ({r.stderr.strip()})")
        c.eq(src.read_text(encoding="utf-8"), model_clean,
             "m0 --revert must restore original byte-identically")
        c.eq(stat.S_IMODE(os.stat(src).st_mode), 0o640,
             "m0 mode bits preserved after revert")
        _tmp_compile(src, "m0_revert")


# ---------------------------------------------------------------------------
# Behavioral: defer_coeff fix in try_run()
# ---------------------------------------------------------------------------
def test_defer_coeff_behavior(c: Checks, dsv4_patched: str) -> None:
    print("\n== 2. defer_coeff fix behavior (try_run dispatch order)")

    m_pend = re.search(
        r"(?ms)^_PENDING_MHC_COEFF:.*?^def finish_pending_mhc_coeff\(.*?\n    return entry\[1\]\n",
        dsv4_patched,
    )
    m_tr = re.search(
        r"(?ms)^(def try_run\(.*?)(?=^def _try_run_v2\()",
        dsv4_patched,
    )
    if not c.ok(m_pend is not None, "could not extract pending-mhc helpers"):
        return
    if not c.ok(m_tr is not None, "could not extract try_run"):
        return
    pend_src = m_pend.group(0)
    try_src = m_tr.group(1)
    c.ok("fire_pending_mhc_coeff(hidden_states.device)" in try_src,
         "patched try_run must call fire_pending_mhc_coeff")

    class _DType:
        def __init__(self, name):
            self.name = name

        def __repr__(self):
            return self.name

    T_INT32 = _DType("int32")
    T_INT64 = _DType("int64")
    T_BF16 = _DType("bfloat16")
    T_F32 = _DType("float32")
    T_U8 = _DType("uint8")
    QT = object()
    DEV = types.SimpleNamespace(index=0)
    STREAM = types.SimpleNamespace(cuda_stream=777)
    ACT = types.SimpleNamespace(is_gated=True)

    class _FakeTensor:
        def __init__(self, shape, dtype, is_cuda=True, elem_size=1):
            self.shape = tuple(shape)
            self.dtype = dtype
            self.is_cuda = is_cuda
            self.device = DEV
            self._elem = elem_size

        def size(self, dim=None):
            return self.shape if dim is None else self.shape[dim]

        def is_contiguous(self):
            return True

        def numel(self):
            n = 1
            for d in self.shape:
                n *= d
            return n

        def element_size(self):
            return self._elem

    fake_torch = types.SimpleNamespace(
        int32=T_INT32,
        int64=T_INT64,
        bfloat16=T_BF16,
        float32=T_F32,
        uint8=T_U8,
        cuda=types.SimpleNamespace(
            current_stream=lambda dev: STREAM,
            get_device_capability=lambda dev: (8, 0),
        ),
    )

    mod_vllm = types.ModuleType("vllm")
    mod_st = types.ModuleType("vllm.scalar_type")
    mod_st.scalar_types = types.SimpleNamespace(float4_e2m1f=QT)
    mod_vllm.scalar_type = mod_st
    saved_mods = {k: sys.modules.get(k) for k in ("vllm", "vllm.scalar_type")}
    sys.modules["vllm"] = mod_vllm
    sys.modules["vllm.scalar_type"] = mod_st

    try:
        def make_env(recorder, scales_ok=False):
            ns = {
                "os": os,
                "torch": fake_torch,
                "logger": types.SimpleNamespace(info=lambda *a, **k: None),
                "sys": sys,
            }
            exec(pend_src, ns)
            calls = []

            def _fake_v2(*args, **kwargs):
                calls.append(True)
                return recorder(args, kwargs)

            ns.update({
                "_K": 5120,
                "_NI": 2304,
                "_NI_SUPPORTED": (2304, 1152, 576),
                "_max_tokens": lambda: 192,
                "_ops": lambda: object(),
                "_dq": lambda: 0,
                "_fused_act": lambda: False,
                "_fused_sum": lambda: False,
                "_sum_max_tokens": lambda: 32,
                "_plain_moe_sum": lambda moe_sum: True,
                "_plain_clamp_limit": lambda *a, **k: None,
                "_scales_ok": lambda *a, **k: scales_ok,
                "_counters": lambda dev: object(),
                "_try_run_v2": _fake_v2,
                "_calls": calls,
            })
            exec(try_src, ns)
            return ns

        def call_try_run(ns, M, E, hidden_cuda=True):
            return ns["try_run"](
                hidden_states=_FakeTensor((M, 5120), T_BF16, is_cuda=hidden_cuda),
                w1=_FakeTensor((E, 320, 2304), T_INT32),
                w2=_FakeTensor((E, 36, 10240), T_INT32),
                w1_scale=_FakeTensor((E, 160, 1152), T_U8),
                w2_scale=_FakeTensor((E, 18, 5120), T_U8),
                topk_weights=_FakeTensor((M, 6), T_F32),
                topk_ids=_FakeTensor((M, 6), T_INT32),
                quant_type=QT,
                bias1=None,
                bias2=None,
                global_scale1=None,
                global_scale2=None,
                activation=ACT,
                sorted_token_ids=object(),
            )

        env_keys = ("VLLM_OPT_DEFER_COEFF_FIX",)

        # 2a. Fires before _try_run_v2 for M=64,96,128,192, E=384 & E=128.
        with _env_guard(env_keys):
            os.environ.pop("VLLM_OPT_DEFER_COEFF_FIX", None)
            for E in (384, 128):
                for M in (64, 96, 128, 192):
                    fired = {"n": 0, "saw": None}
                    ns = make_env(lambda a, k, fired=fired: (
                        fired.__setitem__("saw", entry_ref[0][1]),
                        ("sentinel", False),
                    )[1])
                    def _fn(fired=fired):
                        fired["n"] += 1
                        return "coeff_val"
                    ns["register_pending_mhc_coeff"](DEV, _fn)
                    entry_ref = [ns["_PENDING_MHC_COEFF"][(0, 777)]]
                    res = call_try_run(ns, M, E)
                    c.eq(fired["n"], 1,
                         f"defer fix must fire exactly once at M={M} E={E}")
                    c.eq(fired["saw"], "coeff_val",
                         f"pending mhc coeff must be fired BEFORE _try_run_v2 at M={M} E={E}")
                    c.eq(len(ns["_calls"]), 1,
                         f"_try_run_v2 must be called once at M={M} E={E}")
                    c.eq(res, ("sentinel", False),
                         f"try_run result passthrough at M={M} E={E}")

        # 2b. Idempotent when already fired by fgta (M=6, 48).
        with _env_guard(env_keys):
            os.environ.pop("VLLM_OPT_DEFER_COEFF_FIX", None)
            for M in (6, 48):
                fired = {"n": 0}
                ns = make_env(lambda a, k, fired=fired: (
                    fired.__setitem__("saw", entry_ref[0][1]),
                    ("sentinel", False),
                )[1])
                def _fn(fired=fired):
                    fired["n"] += 1
                    return "fgta_coeff"
                ns["register_pending_mhc_coeff"](DEV, _fn)
                # Simulate try_fused_gate_topk_align already firing it.
                ns["fire_pending_mhc_coeff"](DEV)
                c.eq(fired["n"], 1, f"fgta pre-fire count at M={M}")
                entry_ref = [ns["_PENDING_MHC_COEFF"][(0, 777)]]
                res = call_try_run(ns, M, 384)
                c.eq(fired["n"], 1,
                     f"defer fix must be idempotent when pre-fired at M={M}")
                c.eq(fired["saw"], "fgta_coeff",
                     f"pre-fired coeff value reused before _try_run_v2 at M={M}")
                c.eq(res, ("sentinel", False),
                     f"try_run passthrough when pre-fired at M={M}")

        # 2c. VLLM_OPT_DEFER_COEFF_FIX=0 must NOT fire.
        with _env_guard(env_keys):
            os.environ["VLLM_OPT_DEFER_COEFF_FIX"] = "0"
            for E in (384, 128):
                fired = {"n": 0}
                ns = make_env(lambda a, k, fired=fired: (
                    fired.__setitem__("saw", entry_ref[0][1]),
                    ("sentinel", False),
                )[1])
                def _fn(fired=fired):
                    fired["n"] += 1
                    return "disabled_coeff"
                ns["register_pending_mhc_coeff"](DEV, _fn)
                entry_ref = [ns["_PENDING_MHC_COEFF"][(0, 777)]]
                res = call_try_run(ns, 128, E)
                c.eq(fired["n"], 0,
                     f"DEFER_COEFF_FIX=0 must not fire at E={E}")
                c.ok(fired["saw"] is None,
                     f"DEFER_COEFF_FIX=0 pending entry must stay unfired at E={E}")
                c.eq(res, ("sentinel", False),
                     f"DEFER_COEFF_FIX=0 try_run passthrough at E={E}")
                # Toggle back on and verify it does fire.
                os.environ["VLLM_OPT_DEFER_COEFF_FIX"] = "1"
                ns["fire_pending_mhc_coeff"](DEV)
                c.eq(fired["n"], 1,
                     f"manual fire after fix=0 should fire once at E={E}")
                os.environ["VLLM_OPT_DEFER_COEFF_FIX"] = "0"

        # 2d. Non-CUDA hidden_states must not fire and returns early.
        with _env_guard(env_keys):
            os.environ.pop("VLLM_OPT_DEFER_COEFF_FIX", None)
            fired = {"n": 0}
            ns = make_env(lambda a, k: ("sentinel", False))
            def _fn(fired=fired):
                fired["n"] += 1
                return "coeff_val"
            ns["register_pending_mhc_coeff"](DEV, _fn)
            res = call_try_run(ns, 64, 384, hidden_cuda=False)
            c.eq(fired["n"], 0, "non-CUDA hidden_states must not fire")
            c.eq(res, None, "non-CUDA hidden_states must early-return None")
            c.eq(len(ns["_calls"]), 0,
                 "non-CUDA hidden_states must not call _try_run_v2")
    finally:
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


# ---------------------------------------------------------------------------
# Behavioral: cold W13 cfg override + E128 threshold in hybrid block
# ---------------------------------------------------------------------------
def test_hybrid_knobs_behavior(c: Checks, dsv4_patched: str) -> None:
    print("\n== 3. Hybrid cold-bucket W13 cfg + E128 threshold knobs")
    m_blk = re.search(
        re.escape("# <<< OPT_TP4_HYBRID_MOE_BEGIN")
        + r".*?"
        + re.escape("# >>> OPT_TP4_HYBRID_MOE_END"),
        dsv4_patched,
        re.S,
    )
    if not c.ok(m_blk is not None, "could not extract hybrid block"):
        return
    m_w13 = re.search(
        r"(?ms)^(def _tp4_w13_cfg\(.*?)(?=^def _tp4_w2_cfg\()", dsv4_patched
    )
    if not c.ok(m_w13 is not None, "could not extract _tp4_w13_cfg"):
        return
    w13_ns = {"os": os}
    exec(m_w13.group(1), w13_ns)
    real_w13_cfg = w13_ns["_tp4_w13_cfg"]

    sim_src = (
        "def _sim(sorted_token_ids=None, expert_ids=None, num_tokens_post_padded=None):\n"
        + m_blk.group(0)
        + "\n"
    )

    class _DType:
        def __init__(self, name):
            self.name = name

        def __repr__(self):
            return self.name

    T_INT32 = _DType("int32")
    T_BF16 = _DType("bfloat16")
    T_F32 = _DType("float32")
    T_U8 = _DType("uint8")

    class _FakeTensor:
        def __init__(self, shape, dtype, ptr=1000, contiguous=True):
            self.shape = tuple(shape)
            self.dtype = dtype
            self._ptr = ptr
            self._contiguous = contiguous

        def size(self, dim=None):
            return self.shape if dim is None else self.shape[dim]

        def is_contiguous(self):
            return self._contiguous

        def data_ptr(self):
            return self._ptr

        def reshape(self, *shape):
            sh = tuple(shape)
            if sh == (-1,):
                n = 1
                for d in self.shape:
                    n *= d
                sh = (n,)
            return _FakeTensor(sh, self.dtype, self._ptr, self._contiguous)

        def view(self, *shape):
            if len(shape) == 1 and isinstance(shape[0], _DType):
                return _FakeTensor(self.shape, shape[0], self._ptr, self._contiguous)
            return _FakeTensor(tuple(shape), self.dtype, self._ptr, self._contiguous)

        def __getitem__(self, item):
            return self

    class _NullCtx:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def make_fake_torch(empty_calls):
        def _empty(*args, **kw):
            if len(args) == 1 and isinstance(args[0], int):
                shape = (args[0],)
            else:
                shape = tuple(a for a in args if isinstance(a, int))
            empty_calls.append(shape)
            return _FakeTensor(shape, kw.get("dtype", T_BF16))

        fake_cuda = types.SimpleNamespace(
            is_current_stream_capturing=lambda: False,
            device=lambda dev: _NullCtx(),
            current_stream=lambda dev: types.SimpleNamespace(cuda_stream=777),
            stream=lambda aux: _NullCtx(),
            get_device_capability=lambda dev: (8, 0),
        )
        return types.SimpleNamespace(
            int32=T_INT32,
            bfloat16=T_BF16,
            float32=T_F32,
            uint8=T_U8,
            empty=_empty,
            empty_like=lambda t: _FakeTensor(t.shape, t.dtype),
            cuda=fake_cuda,
        )

    class _FakeLib:
        def __init__(self):
            self.calls = []

        def sm80_align_hybrid_tp4(self, *a):
            self.calls.append(("align", a))
            return 0

        def opt_mxfp4_bf16tc_w13_swiglu(self, *a):
            self.calls.append(("w13", a))
            return 0

        def opt_mxfp4_bf16tc_w2(self, *a):
            self.calls.append(("w2", a))
            return 0

    def run_sim(E, M, env):
        empty_calls = []
        torch_obj = make_fake_torch(empty_calls)
        gemm_calls = []
        lib = _FakeLib()
        tr = types.SimpleNamespace(
            _opt_tp4_hybrid_lib=lib,
            _opt_tp4_hybrid_devs={0},
            _opt_tp4_hybrid_logged=set(),
            _opt_tp4_hybrid_lib_loaded=True,
        )
        topk = 6
        slots = M * topk
        g = {
            "os": os,
            "torch": torch_obj,
            "logger": types.SimpleNamespace(info=lambda *a, **k: None),
            "M": M,
            "topk": topk,
            "slots": slots,
            "ni": 576,
            "dev": types.SimpleNamespace(index=0),
            "dq": 0,
            "limit": 10.0,
            "expert_map": None,
            "global_e": E,
            "mul_topk_weights_in_gemm2": False,
            "fsum": False,
            "moe_sum": None,
            "output": None,
            "hidden_states": _FakeTensor((M, 5120), T_BF16),
            "w1": _FakeTensor((E, 320, 2304), T_INT32),
            "w2": _FakeTensor((E, 36, 10240), T_INT32),
            "w1_scale": _FakeTensor((E, 160, 1152), T_U8),
            "w2_scale": _FakeTensor((E, 18, 5120), T_U8),
            "topk_ids": _FakeTensor((M, 6), T_INT32),
            "topk_weights": _FakeTensor((M, 6), T_F32),
            "intermediate_cache2": _FakeTensor((slots * 576,), T_BF16),
            "intermediate_cache13": _FakeTensor((slots * 5120,), T_BF16),
            "ctr": object(),
            "sync": object(),
            "_max_tokens": lambda: 192,
            "_K": 5120,
            "_scales_ok": lambda t, m: True,
            "_tp4_w13_cfg": (lambda M_, dq_, fused_,
                             w13=real_w13_cfg: w13(M_, dq_, fused_)),
            "_tp4_w2_cfg": lambda M_: 12,
            "_hybrid_stream": lambda dev: None,
            "_try_run_v2": tr,
            "ops2": types.SimpleNamespace(
                gemm=lambda *a, **kw: gemm_calls.append(a)
            ),
        }
        exec(sim_src, g)
        keys = (
            "VLLM_OPT_TP4_HYBRID_MOE", "VLLM_OPT_TP4_HYBRID_MIN_M",
            "VLLM_OPT_TP4_HYBRID_MID_MIN_M", "VLLM_OPT_TP4_HYBRID_THRESH",
            "VLLM_OPT_TP4_HYBRID_MID_THRESH", "VLLM_OPT_TP4_HYBRID_BM",
            "VLLM_OPT_TP4_HYBRID_MID_BM", "VLLM_OPT_TP4_HYBRID_CONCURRENT",
            "VLLM_OPT_TP4_HYBRID_E128_THRESH",
            "VLLM_OPT_TP4_HYBRID_COLD_W13_CFG",
            "VLLM_DSV4_MXFP4_TP4_W13_CFG",
            "VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M",
        )
        with _env_guard(keys):
            for k in keys:
                os.environ.pop(k, None)
            os.environ["VLLM_OPT_TP4_HYBRID_MOE"] = "1"
            os.environ["VLLM_OPT_TP4_HYBRID_MIN_M"] = "64"
            os.environ["VLLM_OPT_TP4_HYBRID_MID_MIN_M"] = "0"
            os.environ["VLLM_OPT_TP4_HYBRID_CONCURRENT"] = "0"
            for k, v in env.items():
                os.environ[k] = str(v)
            res = g["_sim"](None, None, None)
        return res, gemm_calls, lib, empty_calls, slots

    def parse_cfg_ks(gemm_calls, lib, empty_calls, slots):
        if not gemm_calls:
            return None, None
        cfg = gemm_calls[0][12]
        # _h_part allocation is second-to-last torch.empty (before _h_dummy).
        part_shape = empty_calls[-2] if len(empty_calls) >= 2 else None
        if part_shape == (1,):
            ks = 1
        elif part_shape and part_shape[0] % (slots * 2 * 576) == 0:
            ks = part_shape[0] // (slots * 2 * 576)
        else:
            ks = None
        return cfg, ks

    # 3a. Cold-bucket W13 cfg override: "", c1, c11, c13, invalid fail-closed.
    cold_cases = (
        ("", None),
        ("c1", (1, 2)),
        ("c11", (11, 5)),
        ("c13", (13, 1)),
        (" C11 ", (11, 5)),
        ("bogus", None),
        ("c99", None),
    )
    with _env_guard(("VLLM_DSV4_MXFP4_TP4_W13_CFG", "VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M")):
        os.environ.pop("VLLM_DSV4_MXFP4_TP4_W13_CFG", None)
        os.environ.pop("VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M", None)
        for M in (96, 128):
            default_cfg = real_w13_cfg(M, 0, True)
            for raw, expected in cold_cases:
                want = expected if expected is not None else default_cfg
                res, gemm_calls, lib, empty_calls, slots = run_sim(
                    E=384, M=M,
                    env={"VLLM_OPT_TP4_HYBRID_COLD_W13_CFG": raw},
                )
                c.ok(isinstance(res, tuple) and len(res) == 2 and res[1] is False,
                     f"cold cfg={raw!r} M={M} must return (out, False)")
                c.eq([x[0] for x in lib.calls], ["align", "w13", "w2"],
                     f"cold cfg={raw!r} M={M} expected align+w13+w2")
                got = parse_cfg_ks(gemm_calls, lib, empty_calls, slots)
                c.eq(got, want,
                     f"cold cfg={raw!r} M={M} (cfg,ks) override/fail-closed")
                c.eq(len(gemm_calls), 2,
                     f"cold cfg={raw!r} M={M} expected 2 cold ops2.gemm calls")
                if len(gemm_calls) == 2:
                    c.eq(gemm_calls[1][6].shape, (0,),
                         f"cold cfg={raw!r} M={M} mul_tw=False expects empty tw")
                w2_hot = [a for n, a in lib.calls if n == "w2"]
                if w2_hot:
                    c.ok(w2_hot[0][7] == 0 and w2_hot[0][12] == 0,
                         f"cold cfg={raw!r} M={M} hot w2 must pass tw_ptr=0,mul_tw=0")

    # 3b. E128 threshold override + E=384 unaffected.
    e128_cases = (
        (128, 128, "", 8),
        (128, 128, "0", 8),
        (128, 128, "6", 6),
        (128, 128, "12", 12),
        (128, 128, "abc", 8),
        (128, 96, "10", 10),
        (384, 128, "", 8),
        (384, 128, "6", 8),
        (384, 128, "16", 8),
        (384, 96, "10", 8),
    )
    for E, M, raw, expected_th in e128_cases:
        env = {"VLLM_OPT_TP4_HYBRID_E128_THRESH": raw}
        res, gemm_calls, lib, empty_calls, slots = run_sim(E=E, M=M, env=env)
        c.ok(isinstance(res, tuple) and len(res) == 2 and res[1] is False,
             f"E128_THRESH={raw!r} E={E} M={M} must return (out, False)")
        align = [a for n, a in lib.calls if n == "align"]
        c.eq(len(align), 1,
             f"E128_THRESH={raw!r} E={E} M={M} expected one align call")
        if align:
            c.eq(align[0][3], expected_th,
                 f"E128_THRESH={raw!r} E={E} M={M} threshold mismatch")


# ---------------------------------------------------------------------------
# Behavioral: _scales_ok dual cache population + capture warning
# ---------------------------------------------------------------------------
def test_scales_ok_behavior(c: Checks, dsv4_patched: str) -> None:
    print("\n== 3b. _scales_ok eager dual-population + capture warning")
    m = re.search(
        re.escape("# <<< OPT_TP4_HYBRID_SCALES_OK_BEGIN")
        + r".*?"
        + re.escape("# >>> OPT_TP4_HYBRID_SCALES_OK_END"),
        dsv4_patched,
        re.S,
    )
    if not c.ok(m is not None, "could not extract _scales_ok block"):
        return

    class _ScaleTensor:
        def __init__(self, ptr, max_val):
            self._ptr = ptr
            self._max_val = max_val
            self.item_calls = 0

        def data_ptr(self):
            return self._ptr

        def view(self, dtype):
            return self

        def max(self):
            return self

        def item(self):
            self.item_calls += 1
            return self._max_val

    capturing = [False]
    warn_once_calls = []
    warn_calls = []
    fake_torch = types.SimpleNamespace(
        uint8="uint8",
        cuda=types.SimpleNamespace(is_current_stream_capturing=lambda: capturing[0]),
    )
    fake_logger = types.SimpleNamespace(
        warning=lambda *a, **k: warn_calls.append(a),
        warning_once=lambda *a, **k: warn_once_calls.append(a),
    )
    ns = {
        "torch": fake_torch,
        "logger": fake_logger,
        "os": os,
        "_SCALE_OK": {},
    }
    exec(m.group(0), ns)
    scales_ok = ns["_scales_ok"]

    with _env_guard(("VLLM_OPT_TP4_HYBRID_MOE",)):
        os.environ["VLLM_OPT_TP4_HYBRID_MOE"] = "1"
        s127 = _ScaleTensor(0x1000, 127)
        c.ok(scales_ok(s127, 254) is True,
             "_scales_ok(max=127,254) eager must return True")
        c.eq(s127.item_calls, 1,
             "_scales_ok(max=127,254) must perform one max sync")
        c.eq(ns["_SCALE_OK"].get((0x1000, 254)), True,
             "_scales_ok(127,254) must populate (ptr,254)=(True)")
        c.eq(ns["_SCALE_OK"].get(0x1000), True,
             "_scales_ok(127,254) must populate ptr=True")
        capturing[0] = True
        c.ok(scales_ok(s127, 128) is True and s127.item_calls == 1,
             "cached _scales_ok(127,128) under capture must return True")
        c.eq(len(warn_once_calls), 0,
             "cached _scales_ok under capture must not warn")

        capturing[0] = False
        s200 = _ScaleTensor(0x2000, 200)
        c.ok(scales_ok(s200, 254) is True,
             "_scales_ok(max=200,254) eager must return True")
        c.eq(s200.item_calls, 1,
             "_scales_ok(max=200,254) must perform one max sync")
        c.eq(ns["_SCALE_OK"].get((0x2000, 254)), True,
             "_scales_ok(200,254) must populate (ptr,254)=True")
        c.eq(ns["_SCALE_OK"].get(0x2000), False,
             "_scales_ok(200,254) must populate ptr=False")
        capturing[0] = True
        c.ok(scales_ok(s200, 128) is False and s200.item_calls == 1,
             "cached _scales_ok(200,128) under capture must return False")

        warn_once_calls.clear()
        s_miss = _ScaleTensor(0x3000, 10)
        c.ok(scales_ok(s_miss, 128) is None,
             "uncached _scales_ok(128) under capture must return None")
        c.eq(len(warn_once_calls), 1,
             "uncached capture miss with hybrid=1 must warning_once")
        if warn_once_calls:
            c.ok("missed cache" in str(warn_once_calls[0]),
                 "capture miss warning must mention missed cache")

        capturing[0] = False
        warn_calls.clear()
        s_bad = _ScaleTensor(0x4000, 300)
        c.ok(scales_ok(s_bad, 254) is False,
             "_scales_ok(max=300,254) must return False")
        c.ok(len(warn_calls) == 1 and "using fallback path" in str(warn_calls[0]),
             "scales over limit must warn with fallback path wording")


# ---------------------------------------------------------------------------
# Behavioral: PREFILL_AR_M0
# ---------------------------------------------------------------------------
def test_prefill_m0_behavior(c: Checks, model_patched: str) -> None:
    print("\n== 4. PREFILL_AR_M0 parsing/validation/fallback behavior")
    m = re.search(
        r"(?ms)^[ \t]*# <<< OPT_V080_PREFILL_M0_BEGIN.*?^[ \t]*# >>> OPT_V080_PREFILL_M0_END[^\n]*\n",
        model_patched,
    )
    if not c.ok(m is not None, "could not extract PREFILL_M0 block"):
        return
    block_exec = textwrap.dedent(m.group(0))

    def sim(raw, full):
        if raw is None:
            os.environ.pop("VLLM_DSV41_PREFILL_AR_M0", None)
        else:
            os.environ["VLLM_DSV41_PREFILL_AR_M0"] = raw
        logs = []
        ns = {
            "os": os,
            "logger": types.SimpleNamespace(
                info_once=lambda *a, **k: logs.append(a)
            ),
            "full_num_tokens": int(full),
        }
        exec(block_exec, ns)
        return ns["m0"], len(logs)

    with _env_guard(("VLLM_DSV41_PREFILL_AR_M0",)):
        # M0=0 -> 1344 @ 4096.
        os.environ["VLLM_DSV41_PREFILL_AR_M0"] = "0"
        got = sim("0", 4096)
        c.eq(got, (1344, 0), "M0=0 @4096 must give (1344, no log)")

        # M0=2560 -> 2560 @ 4096; 1536 alignment checks.
        c.eq(2560 & 255, 0, "2560 must be 256-byte aligned")
        c.eq(1536 & 255, 0, "1536 must be 256-byte aligned")
        got = sim("2560", 4096)
        c.eq(got, (2560, 1), "M0=2560 @4096 must give (2560, logged once)")
        got = sim("1536", 4096)
        c.eq(got, (1536, 1), "M0=1536 @4096 must give (1536, logged once)")
        got = sim(" 2560 ", 4096)
        c.eq(got, (2560, 1), "padded M0=2560 @4096 must give (2560, logged)")

        # Fallback to stock on smaller chunks.
        c.eq(sim("2560", 2048)[0], 640,
             "M0=2560 @2048 must fall back to stock 640")
        c.eq(sim("2560", 2048)[1], 0,
             "fallback @2048 must not log custom m0")
        c.eq(sim("2560", 1024)[0], 320,
             "M0=2560 @1024 must fall back to stock 320")
        c.eq(sim("2560", 1024)[1], 0,
             "fallback @1024 must not log custom m0")
        c.eq(sim("0", 2048)[0], 640, "M0=0 @2048 stock 640")
        c.eq(sim("0", 1024)[0], 320, "M0=0 @1024 stock 320")
        c.eq(sim("0", 512)[0], 128, "M0=0 @512 stock 128")

        # Invalid/malformed fail closed to stock.
        for raw in ("2500", "-256", "abc", "", "   ", "12x", "64", "4032",
                    "2560.0", "0x1000"):
            got = sim(raw, 4096)
            c.eq(got, (1344, 0),
                 f"invalid M0={raw!r} must fail closed to (1344, no log)")


def run_cpu_selftest() -> None:
    c = Checks()
    dsv4mod = _load_module("patch_tp4_hybrid_moe_v080verify", PATCH_TP4)
    m0mod = _load_module("patch_v080_prefill_m0_v080verify", PATCH_M0)

    dsv4_path = OVERLAYS / "dsv4_mxfp4_decode.py"
    model_path = OVERLAYS / "model.py"
    if not c.ok(dsv4_path.is_file(), f"missing {dsv4_path}"):
        c.finish("cpu-selftest")
    if not c.ok(model_path.is_file(), f"missing {model_path}"):
        c.finish("cpu-selftest")
    dsv4_real = dsv4_path.read_text(encoding="utf-8")
    model_real = model_path.read_text(encoding="utf-8")
    dsv4_sha = _sha256_text(dsv4_real)
    model_sha = _sha256_text(model_real)

    test_patcher_mechanics(c, dsv4mod, m0mod, dsv4_real, model_real)

    dsv4_clean, _ = _revert_all_dsv4(dsv4_real, dsv4mod)
    dsv4_patched, statuses = _apply_all_dsv4(dsv4_clean, dsv4mod)
    c.ok(dsv4_patched.count("# <<< OPT_DEFER_COEFF_FIX_BEGIN") == 1,
         "patched dsv4 must contain exactly one defer_coeff block")
    c.ok(dsv4_patched.count("# <<< OPT_TP4_HYBRID_MOE_BEGIN") == 1,
         "patched dsv4 must contain exactly one hybrid block")
    c.eq(statuses[-1] in ("apply", "upgrade"), True, "scales_ok block status")
    c.eq(statuses[-2] in ("apply", "upgrade"), True, "defer block status")
    ok_c, err_c = _tmp_compile_ok(dsv4_patched, "dsv4_patched_inmem")
    c.ok(ok_c, f"in-memory patched dsv4 compiles: {err_c}")

    model_clean, _ = m0mod.revert_block(model_real)
    if model_clean is None:
        model_clean = model_real
    model_patched, m0_status = m0mod.apply_block(model_clean, m0mod.render_block())
    c.ok(model_patched is not None, "in-memory patched model must not be None")

    test_defer_coeff_behavior(c, dsv4_patched)
    test_scales_ok_behavior(c, dsv4_patched)
    test_hybrid_knobs_behavior(c, dsv4_patched)
    test_prefill_m0_behavior(c, model_patched)

    # Ensure the real overlays never changed in place.
    c.eq(_sha256_text(dsv4_path.read_text(encoding="utf-8")), dsv4_sha,
         "overlays-1214/dsv4_mxfp4_decode.py must remain untouched")
    c.eq(_sha256_text(model_path.read_text(encoding="utf-8")), model_sha,
         "overlays-1214/model.py must remain untouched")

    c.finish("cpu-selftest")


def _tmp_compile_ok(text: str, tag: str) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="v080_compile_") as td:
        p = os.path.join(td, tag + ".py")
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
        try:
            py_compile.compile(p, cfile=os.path.join(td, tag + ".pyc"), doraise=True)
            return True, ""
        except Exception as exc:
            return False, str(exc)


# ---------------------------------------------------------------------------
# GPU-0 tests (for execution on an SM80 CUDA GPU)
# ---------------------------------------------------------------------------
def _median_ms_cold(torch, fn, flush, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        flush.zero_()
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        flush.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]


def _gpu_defer_coeff_test(ov, torch, device) -> None:
    print("\n== GPU-0: defer_coeff stream overlap timing/order")
    from vllm.scalar_type import scalar_types

    E, topk, H, NI, M = 2, 6, 5120, 576, 64
    dev_index = device.index
    main = torch.cuda.current_stream(device)
    stream_id = main.cuda_stream
    key = (dev_index, stream_id)

    hidden = (
        torch.randn((M, H), device=device, dtype=torch.float32)
        .to(torch.bfloat16)
        .contiguous()
    )
    w1 = torch.zeros((E, H // 16, 4 * NI), dtype=torch.int32, device=device)
    w2 = torch.zeros((E, NI // 16, 2 * H), dtype=torch.int32, device=device)
    w1s = torch.ones((E, H // 32, 2 * NI), dtype=torch.uint8, device=device)
    w2s = torch.ones((E, NI // 32, H), dtype=torch.uint8, device=device)
    tid = torch.zeros((M, topk), dtype=torch.int32, device=device)
    tw = torch.full((M, topk), 1.0 / topk, dtype=torch.float32, device=device)
    sorted_dummy = torch.zeros((1,), dtype=torch.int32, device=device)
    qt = scalar_types.float4_e2m1f
    act = types.SimpleNamespace(is_gated=True)

    # Single-CTA _sleep kernels on two streams: zero Python launch overhead and
    # zero SM/HBM contention, so concurrent execution achieves ~1.9x vs serial.
    aux = torch.cuda.Stream(device=device, priority=-1)
    SLEEP_CYCLES = 8_000_000

    orig_v2 = ov._try_run_v2
    orig_ops = ov._ops
    saved_pending = dict(ov._PENDING_MHC_COEFF)
    env_keys = ("VLLM_OPT_DEFER_COEFF_FIX", "VLLM_OPT_TP4_HYBRID_MOE")

    try:
        ov._ops = lambda: object()
        ov._PENDING_MHC_COEFF.clear()

        def run_flow(fix_on: bool):
            calls = {"n": 0, "saw_fired": None, "saw_val": None}
            coeff_runs = []
            start_ev = [None]
            entry_ref = [None]
            torch.cuda.synchronize()
            ov._PENDING_MHC_COEFF.clear()

            def coeff_fn():
                coeff_runs.append(True)
                with torch.cuda.stream(aux):
                    if start_ev[0] is not None:
                        aux.wait_event(start_ev[0])
                    torch.cuda._sleep(SLEEP_CYCLES)
                return "coeff_result"

            def fake_v2(*args, **kwargs):
                calls["n"] += 1
                calls["saw_fired"] = entry_ref[0][1] is not None
                calls["saw_val"] = entry_ref[0][1]
                torch.cuda._sleep(SLEEP_CYCLES)
                return ("fake_moe_out", False)

            ov._try_run_v2 = fake_v2
            ov.register_pending_mhc_coeff(device, coeff_fn)
            entry_ref[0] = ov._PENDING_MHC_COEFF[key]
            start_ev[0] = torch.cuda.Event(enable_timing=True)
            start_ev[0].record(main)

            def call_try():
                return ov.try_run(
                    hidden_states=hidden,
                    w1=w1,
                    w2=w2,
                    w1_scale=w1s,
                    w2_scale=w2s,
                    topk_weights=tw,
                    topk_ids=tid,
                    quant_type=qt,
                    bias1=None,
                    bias2=None,
                    global_scale1=None,
                    global_scale2=None,
                    activation=act,
                    sorted_token_ids=sorted_dummy,
                )

            res = call_try()
            end_main = torch.cuda.Event(enable_timing=True)
            end_aux = torch.cuda.Event(enable_timing=True)
            if fix_on:
                # Both streams already have work queued: mark both completions.
                end_main.record(main)
                end_aux.record(aux)
                torch.cuda.synchronize()
                unfired_after_moe = False
            else:
                # Old behavior: moe finishes serially before coeff is fired.
                end_main.record(main)
                torch.cuda.synchronize()
                unfired_after_moe = entry_ref[0][1] is None
                ov.finish_pending_mhc_coeff(device)
                end_aux.record(aux)
                torch.cuda.synchronize()
            t_main = start_ev[0].elapsed_time(end_main)
            t_aux = start_ev[0].elapsed_time(end_aux)
            total = max(t_main, t_aux)
            ov._PENDING_MHC_COEFF.clear()
            return {
                "res": res,
                "calls": calls,
                "coeff_runs": len(coeff_runs),
                "total": total,
                "t_main": t_main,
                "t_aux": t_aux,
                "unfired_after_moe": unfired_after_moe,
            }

        with _env_guard(env_keys):
            # Warm up _sleep kernel before timing fix=1 vs fix=0.
            torch.cuda._sleep(100_000)
            torch.cuda.synchronize()
            os.environ["VLLM_OPT_TP4_HYBRID_MOE"] = "0"
            os.environ["VLLM_OPT_DEFER_COEFF_FIX"] = "1"
            on = run_flow(True)
            print(
                f"  fix=1: order_fired_before_moe={on['calls']['saw_fired']} "
                f"coeff_runs={on['coeff_runs']} total={on['total']:.3f}ms "
                f"(main={on['t_main']:.3f}ms aux={on['t_aux']:.3f}ms)"
            )
            assert on["calls"]["n"] == 1, "fix=1 fake _try_run_v2 not called"
            assert on["calls"]["saw_fired"] is True, (
                "fix=1 pending coeff must fire BEFORE _try_run_v2/MoE"
            )
            assert on["calls"]["saw_val"] == "coeff_result"
            assert on["coeff_runs"] == 1, "fix=1 coeff fn must run exactly once"

            os.environ["VLLM_OPT_DEFER_COEFF_FIX"] = "0"
            off = run_flow(False)
            print(
                f"  fix=0: order_fired_before_moe={off['calls']['saw_fired']} "
                f"unfired_after_moe={off['unfired_after_moe']} "
                f"coeff_runs={off['coeff_runs']} total={off['total']:.3f}ms "
                f"(main={off['t_main']:.3f}ms aux={off['t_aux']:.3f}ms)"
            )
            assert off["calls"]["n"] == 1, "fix=0 fake _try_run_v2 not called"
            assert off["calls"]["saw_fired"] is False, (
                "fix=0 must not fire coeff before _try_run_v2/MoE"
            )
            assert off["unfired_after_moe"] is True, (
                "fix=0 pending coeff must remain unfired until finish"
            )
            assert off["coeff_runs"] == 1, "fix=0 serial finish must run once"

            speedup = off["total"] / max(on["total"], 1e-9)
            print(f"  overlap speedup vs serial: {speedup:.2f}x "
                  f"(fix=1 {on['total']:.3f}ms vs fix=0 {off['total']:.3f}ms)")
            assert on["total"] < off["total"], (
                "fix=1 overlapped timing must be faster than fix=0 serial"
            )
            assert on["total"] <= 0.92 * off["total"], (
                f"insufficient overlap: fix=1 {on['total']:.3f}ms vs "
                f"fix=0 {off['total']:.3f}ms"
            )
    finally:
        ov._try_run_v2 = orig_v2
        ov._ops = orig_ops
        ov._PENDING_MHC_COEFF.clear()
        ov._PENDING_MHC_COEFF.update(saved_pending)
    print("  [gpu-defer-coeff] PASS")


def _make_zipf_routing(torch, M, E, topk, device, seed, alpha=1.1):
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


def _gpu_hybrid_sweep(ov, torch, device, args, lib_path: str) -> None:
    print("\n== GPU-0: Cold-L2 hybrid threshold/cold_w13 sweep (mul_tw=False)")
    from vllm import _custom_ops as vops  # noqa: F401

    ops2 = ov._ops2()
    if ops2 is None:
        raise SystemExit("[FAIL] gpu sweep: ov._ops2() unavailable")
    ctr = ov._counters(device)
    sync = ov._sync(device)
    if ctr is None or sync is None:
        raise SystemExit("[FAIL] gpu sweep: dec2 counters/sync unavailable")

    E_list = [int(v) for v in args.gpu_e.split(",") if v.strip()]
    ms = [int(v) for v in args.gpu_ms.split(",") if v.strip()]
    threshs = [int(v) for v in args.gpu_threshs.split(",") if v.strip()]
    cfgs = [v.strip() for v in args.gpu_cold_cfgs.split(",") if v.strip()]
    topk, H, NI = 6, 5120, 576
    max_M = max(ms)
    max_slots = max_M * topk
    flush = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)

    print(f"  E={E_list} M={ms} THRESH={threshs} cold_cfg={cfgs} "
          f"warmup={args.gpu_warmup} iters={args.gpu_iters}")

    env_keys = (
        "VLLM_OPT_TP4_HYBRID_MOE", "VLLM_OPT_TP4_HYBRID_MIN_M",
        "VLLM_OPT_TP4_HYBRID_MID_MIN_M", "VLLM_OPT_TP4_HYBRID_THRESH",
        "VLLM_OPT_TP4_HYBRID_MID_THRESH", "VLLM_OPT_TP4_HYBRID_BM",
        "VLLM_OPT_TP4_HYBRID_MID_BM", "VLLM_OPT_TP4_HYBRID_CONCURRENT",
        "VLLM_OPT_TP4_HYBRID_E128_THRESH",
        "VLLM_OPT_TP4_HYBRID_COLD_W13_CFG",
        "VLLM_OPT_TP4_HYBRID_LIB", "VLLM_DSV4_MXFP4_TP4_W13_CFG",
    )
    with _env_guard(env_keys):
        os.environ["VLLM_OPT_TP4_HYBRID_MOE"] = "1"
        os.environ["VLLM_OPT_TP4_HYBRID_MIN_M"] = "64"
        os.environ["VLLM_OPT_TP4_HYBRID_MID_MIN_M"] = "0"
        os.environ["VLLM_OPT_TP4_HYBRID_BM"] = str(args.gpu_bm)
        os.environ["VLLM_OPT_TP4_HYBRID_CONCURRENT"] = "1"
        os.environ["VLLM_OPT_TP4_HYBRID_LIB"] = lib_path
        os.environ.pop("VLLM_DSV4_MXFP4_TP4_W13_CFG", None)

        # Reset lazy lib init state so the patched module loads lib_path fresh.
        ov._try_run_v2._opt_tp4_hybrid_lib = None
        ov._try_run_v2._opt_tp4_hybrid_devs = None
        ov._try_run_v2._opt_tp4_hybrid_logged = set()

        for E in E_list:
            g = torch.Generator(device=device).manual_seed(4242 + E)
            w1 = torch.randint(
                -2**31, 2**31 - 1, (E, H // 16, 4 * NI),
                dtype=torch.int32, device=device, generator=g,
            ).contiguous()
            w2 = torch.randint(
                -2**31, 2**31 - 1, (E, NI // 16, 2 * H),
                dtype=torch.int32, device=device, generator=g,
            ).contiguous()
            s1 = torch.randint(
                115, 128, (E, H // 32, 2 * NI),
                dtype=torch.uint8, device=device, generator=g,
            ).contiguous()
            s2 = torch.randint(
                115, 128, (E, NI // 32, H),
                dtype=torch.uint8, device=device, generator=g,
            ).contiguous()
            ic13 = torch.empty(
                (max_slots * max(2 * NI, H),), dtype=torch.bfloat16, device=device
            )
            ic2 = torch.empty(
                (max_slots * NI,), dtype=torch.bfloat16, device=device
            )
            act = types.SimpleNamespace(is_gated=True)
            rows = []
            for M in ms:
                slots = M * topk
                gen = torch.Generator(device=device).manual_seed(48000 + M)
                x = (
                    torch.randn((M, H), device=device, generator=gen,
                                dtype=torch.float32) * 0.25
                ).to(torch.bfloat16).contiguous()
                topk_ids, tw = _make_zipf_routing(
                    torch, M, E, topk, device, seed=47000 + M
                )
                tw = tw.view(-1).contiguous()
                for th in threshs:
                    os.environ["VLLM_OPT_TP4_HYBRID_THRESH"] = str(th)
                    # Exercise E128 override path for E=128; E=384 must ignore it.
                    os.environ["VLLM_OPT_TP4_HYBRID_E128_THRESH"] = str(th)
                    for cfg in cfgs:
                        os.environ["VLLM_OPT_TP4_HYBRID_COLD_W13_CFG"] = cfg

                        def fn(E=E, M=M, x=x, w1=w1, w2=w2, s1=s1, s2=s2,
                               tw=tw, topk_ids=topk_ids, ic13=ic13, ic2=ic2,
                               act=act, slots=slots):
                            res = ov._try_run_v2(
                                ops2, 0, 10.0, False, NI, False,
                                x, w1, w2, s1, s2, tw, topk_ids,
                                None, E, None, act, None, None,
                                None, None, None,
                                ic13, ic2, None, None,
                            )
                            if res is None:
                                raise RuntimeError(
                                    f"_try_run_v2 declined at E={E} M={M} "
                                    f"th={th} cfg={cfg}"
                                )
                            return res

                        res = fn()
                        torch.cuda.synchronize()
                        out = res[0]
                        assert res[1] is False, (
                            f"mul_tw=False must return (out, False) at "
                            f"E={E} M={M} th={th} cfg={cfg}"
                        )
                        assert out.shape == (slots, H), (
                            f"unexpected out shape {tuple(out.shape)}"
                        )
                        assert torch.isfinite(out).all() and not torch.isnan(out).any(), (
                            f"non-finite output at E={E} M={M} th={th} cfg={cfg}"
                        )
                        t_ms = _median_ms_cold(
                            torch, fn, flush, args.gpu_warmup, args.gpu_iters
                        )
                        rows.append((M, th, cfg, t_ms))
                        print(
                            f"  E={E:3d} M={M:3d} th={th:2d} cfg={cfg:<3s} "
                            f"| {t_ms:8.3f} ms"
                        )
            print(f"  --- E={E} best combos ---")
            for M in ms:
                mrows = [r for r in rows if r[0] == M]
                if not mrows:
                    continue
                best = min(mrows, key=lambda r: r[3])
                print(f"  E={E:3d} M={M:3d} best th={best[1]:2d} "
                      f"cfg={best[2]:<3s} {best[3]:8.3f} ms")
            del w1, w2, s1, s2, ic13, ic2, rows
            torch.cuda.empty_cache()
    print("  [gpu-hybrid-sweep] PASS")


def run_gpu_test(args) -> None:
    try:
        import torch
    except Exception as exc:
        raise SystemExit(f"[FAIL] --gpu-test requires torch: {exc}")
    if not torch.cuda.is_available():
        raise SystemExit("[FAIL] --gpu-test requires CUDA")
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    cap = torch.cuda.get_device_capability(device)
    if cap != (8, 0):
        raise SystemExit(f"[FAIL] --gpu-test requires SM80, got {cap}")

    lib_path = (
        args.gpu_lib
        or os.environ.get("VLLM_OPT_TP4_HYBRID_LIB")
        or os.environ.get("OPT_BF16TC_MOE_LIB")
        or os.environ.get("VLLM_OPT_BF16TC_MOE_LIB")
        or "/opt/opt20pct/libmxfp4_bf16tc.so"
    )
    if not os.path.isfile(lib_path):
        raise SystemExit(f"[FAIL] --gpu-test lib not found: {lib_path}")

    if "VLLM_DSV4_MXFP4_DECODE_LIB" not in os.environ:
        import vllm as _vllm_pkg

        _cand_so = os.path.join(
            os.path.dirname(os.path.abspath(_vllm_pkg.__file__)),
            "_dsv4_moe_C.abi3.so",
        )
        if os.path.isfile(_cand_so):
            os.environ["VLLM_DSV4_MXFP4_DECODE_LIB"] = _cand_so

    dsv4mod = _load_module("patch_tp4_hybrid_moe_gpuverify", PATCH_TP4)
    dsv4_real = (OVERLAYS / "dsv4_mxfp4_decode.py").read_text(encoding="utf-8")
    dsv4_clean, _ = _revert_all_dsv4(dsv4_real, dsv4mod)
    dsv4_patched, _ = _apply_all_dsv4(dsv4_clean, dsv4mod)

    with tempfile.TemporaryDirectory(prefix="v080_gpu_patched_") as td:
        patched_path = os.path.join(td, "dsv4_mxfp4_decode.py")
        with open(patched_path, "w", encoding="utf-8") as f:
            f.write(dsv4_patched)
        py_compile.compile(patched_path, cfile=os.path.join(td, "x.pyc"), doraise=True)
        spec = importlib.util.spec_from_file_location(
            "dsv4_mxfp4_decode_v080_gpu", patched_path
        )
        ov = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ov)

        _gpu_defer_coeff_test(ov, torch, device)
        _gpu_hybrid_sweep(ov, torch, device, args, lib_path)

    print("[gpu-test] PASS")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu-selftest", action="store_true")
    ap.add_argument("--gpu-test", action="store_true")
    ap.add_argument("--gpu-lib", default=None,
                    help="path to libmxfp4_bf16tc.so")
    ap.add_argument("--gpu-e", default="128,384",
                    help="comma-separated expert counts for hybrid sweep")
    ap.add_argument("--gpu-ms", default="80,96,112,128,160,192")
    ap.add_argument("--gpu-threshs", default="6,8,10,12,16")
    ap.add_argument("--gpu-cold-cfgs", default="c1,c11,c13")
    ap.add_argument("--gpu-bm", type=int, default=16)
    ap.add_argument("--gpu-warmup", type=int, default=2)
    ap.add_argument("--gpu-iters", type=int, default=5)
    args = ap.parse_args()

    if args.cpu_selftest or not args.gpu_test:
        run_cpu_selftest()
    if args.gpu_test:
        run_gpu_test(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
