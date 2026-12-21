#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track 4: Prefill asymmetric o_proj split m0 override patcher (model.py).

Replaces the stock prefill AR overlap split point

    m0 = ((full_num_tokens // 3) // 64) * 64

with an idempotent, marker-delimited, fail-closed block supporting
`VLLM_DSV41_PREFILL_AR_M0` (default "0" = stock split point):

  * Parsed safely as an integer (`try: int(raw.strip()) except: 0`).
  * When > 0, accepted only if `m0_env % 64 == 0` and
    `256 <= m0_env <= full_num_tokens - 256`; otherwise cleanly falls back
    to the stock `((full_num_tokens // 3) // 64) * 64` split so smaller
    prefill chunks (e.g. M=1024/2048) never break when an override tuned
    for M=4096 chunks (e.g. 2560) is set.
  * `logger.info_once(...)` logs when a custom m0 is actually used.

It also injects a second idempotent marked region
`OPT_V081_SPLIT_MOE_ADAPTIVE` replacing the
`VLLM_DSV41_PREFILL_AR_SPLIT_MOE` switch with adaptive semantics: value
`auto` disables the split-MoE AR overlap on large chunks where a custom
`M0` is active (`full_num_tokens >= 1024` and `m0 != stock_m0`) and keeps
it enabled on medium warm-prefill chunks where the stock split point is
used; `0`/`1` remain backward-compatible.

`--dst` copy symmetry applies to both apply and revert (even when the source
is already in the requested state) and existing destinations are read via
`with open(...)`.

Usage:
  python3 opt20pct/patch_v080_prefill_m0.py [--src model.py] [--dst model.py]
      [--dry-run] [--check] [--revert] [--cpu-selftest]
"""

from __future__ import annotations

import argparse
import os
import py_compile
import re
import shutil
import stat
import sys
import tempfile
import textwrap
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SRC = str(
    (
        Path(__file__).resolve().parent.parent / "overlays-1214" / "model.py"
        if (Path(__file__).resolve().parent.parent / "overlays-1214" / "model.py").is_file()
        else Path(__file__).resolve().parent.parent / "overlays" / "model.py"
    )
)

BEGIN_MARK = "# <<< OPT_V080_PREFILL_M0_BEGIN"
END_MARK = "# >>> OPT_V080_PREFILL_M0_END"
ANCHOR = "                    m0 = ((full_num_tokens // 3) // 64) * 64\n"
BLOCK = '''                    # <<< OPT_V080_PREFILL_M0_BEGIN
                    _v080_m0_env = 0
                    _v080_m0_raw = os.environ.get("VLLM_DSV41_PREFILL_AR_M0", "0")
                    try:
                        _v080_m0_env = int(_v080_m0_raw.strip())
                    except Exception:
                        _v080_m0_env = 0
                    m0 = ((full_num_tokens // 3) // 64) * 64
                    if (
                        _v080_m0_env > 0
                        and _v080_m0_env % 64 == 0
                        and 256 <= _v080_m0_env <= full_num_tokens - 256
                    ):
                        m0 = _v080_m0_env
                        logger.info_once(
                            "VLLM_DSV41_PREFILL_AR_M0: custom prefill AR split active (m0=%d)",
                            m0,
                        )
                    # >>> OPT_V080_PREFILL_M0_END
'''


SPLIT_MOE_BEGIN_MARK = "# <<< OPT_V081_SPLIT_MOE_ADAPTIVE_BEGIN"
SPLIT_MOE_END_MARK = "# >>> OPT_V081_SPLIT_MOE_ADAPTIVE_END"
SPLIT_MOE_ANCHOR = (
    "        split_moe_in_ar = (\n"
    '            os.environ.get("VLLM_DSV41_PREFILL_AR_SPLIT_MOE", "1") == "1"\n'
    "        )\n"
)
SPLIT_MOE_BLOCK = '''        # <<< OPT_V081_SPLIT_MOE_ADAPTIVE_BEGIN
        _v081_smoe_raw = (
            os.environ.get("VLLM_DSV41_PREFILL_AR_SPLIT_MOE", "1")
            .strip()
            .lower()
        )
        if _v081_smoe_raw == "auto":
            _v081_stock_m0 = ((full_num_tokens // 3) // 64) * 64
            split_moe_in_ar = (m0 == _v081_stock_m0) and (
                full_num_tokens >= 1024
            )
        else:
            split_moe_in_ar = _v081_smoe_raw == "1"
        # >>> OPT_V081_SPLIT_MOE_ADAPTIVE_END
'''


def render_block() -> str:
    return BLOCK


def render_split_moe_block() -> str:
    return SPLIT_MOE_BLOCK


def _apply_marked_region(
    text: str,
    begin_mark: str,
    end_mark: str,
    anchor: str,
    block: str,
    label: str,
) -> tuple[str | None, str]:
    nb = text.count(begin_mark)
    ne = text.count(end_mark)
    if nb == 0 and ne == 0:
        n = text.count(anchor)
        if n != 1:
            raise SystemExit(
                f"[FAIL] {label} anchor matched {n}x (expected 1)"
            )
        return text.replace(anchor, block, 1), "apply"
    if nb != 1 or ne != 1:
        raise SystemExit(f"[FAIL] malformed {label} markers")
    begin = text.find(begin_mark)
    end = text.find(end_mark)
    if end < begin:
        raise SystemExit(f"[FAIL] malformed {label} marker order")
    end_eol = text.find("\n", end)
    end_eol = len(text) if end_eol == -1 else end_eol + 1
    line_start = text.rfind("\n", 0, begin) + 1
    out = text[:line_start] + block + text[end_eol:]
    return (None if out == text else out), "upgrade"


def _revert_marked_region(
    text: str,
    begin_mark: str,
    end_mark: str,
    anchor: str,
    label: str,
) -> tuple[str | None, str]:
    nb = text.count(begin_mark)
    ne = text.count(end_mark)
    if nb == 0 and ne == 0:
        return None, "absent"
    if nb != 1 or ne != 1:
        raise SystemExit(f"[FAIL] malformed {label} markers")
    begin = text.find(begin_mark)
    end = text.find(end_mark)
    if end < begin:
        raise SystemExit(f"[FAIL] malformed {label} marker order")
    end_eol = text.find("\n", end)
    end_eol = len(text) if end_eol == -1 else end_eol + 1
    line_start = text.rfind("\n", 0, begin) + 1
    return text[:line_start] + anchor + text[end_eol:], "reverted"


def apply_block(text: str, block: str = BLOCK) -> tuple[str | None, str]:
    m0_text, m0_status = _apply_marked_region(
        text, BEGIN_MARK, END_MARK, ANCHOR, block, "OPT_V080_PREFILL_M0"
    )
    base = text if m0_text is None else m0_text
    smoe_text, smoe_status = _apply_marked_region(
        base,
        SPLIT_MOE_BEGIN_MARK,
        SPLIT_MOE_END_MARK,
        SPLIT_MOE_ANCHOR,
        render_split_moe_block(),
        "OPT_V081_SPLIT_MOE_ADAPTIVE",
    )
    final = base if smoe_text is None else smoe_text
    if m0_text is None and smoe_text is None:
        return None, m0_status
    if "apply" in (m0_status, smoe_status):
        return final, "apply"
    return final, "upgrade"


def revert_block(text: str) -> tuple[str | None, str]:
    m0_text, _ = _revert_marked_region(
        text, BEGIN_MARK, END_MARK, ANCHOR, "OPT_V080_PREFILL_M0"
    )
    base = text if m0_text is None else m0_text
    smoe_text, _ = _revert_marked_region(
        base,
        SPLIT_MOE_BEGIN_MARK,
        SPLIT_MOE_END_MARK,
        SPLIT_MOE_ANCHOR,
        "OPT_V081_SPLIT_MOE_ADAPTIVE",
    )
    final = base if smoe_text is None else smoe_text
    if m0_text is None and smoe_text is None:
        return None, "absent"
    return final, "reverted"


def _write_atomic(path: str, text: str, mode_src: str | None = None) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".v080m0_", dir=parent) as td:
        tmp = os.path.join(td, "model.py")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        py_compile.compile(tmp, cfile=os.path.join(td, "x.pyc"), doraise=True)
        src_for_mode = path if os.path.exists(path) else mode_src
        if src_for_mode and os.path.exists(src_for_mode):
            shutil.copymode(src_for_mode, tmp)
        os.replace(tmp, path)


def run_cpu_selftest(src: str = DEFAULT_SRC) -> None:
    errors: list[str] = []
    n_checks = 0

    def check(cond: bool, msg: str) -> None:
        nonlocal n_checks
        n_checks += 1
        if not cond:
            errors.append(msg)

    with open(src, "r", encoding="utf-8") as f:
        orig_raw = f.read()
    rev_init, _ = revert_block(orig_raw)
    orig = rev_init if rev_init is not None else orig_raw
    check(orig.count(ANCHOR) == 1, "clean source must contain exactly one m0 anchor")
    check(BEGIN_MARK not in orig and END_MARK not in orig,
          "clean source unexpectedly contains PREFILL_M0 markers")
    check(orig.count(SPLIT_MOE_ANCHOR) == 1,
          "clean source must contain exactly one split_moe anchor")
    check(SPLIT_MOE_BEGIN_MARK not in orig and SPLIT_MOE_END_MARK not in orig,
          "clean source unexpectedly contains SPLIT_MOE markers")

    # 1. Apply / check / idempotency / revert / mode / compile on a temp copy.
    import subprocess

    with tempfile.TemporaryDirectory(prefix="v080m0_test_") as td:
        path = os.path.join(td, "model.py")
        dst = os.path.join(td, "model_out.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(orig)
        os.chmod(path, 0o751)
        me = os.path.abspath(__file__)

        def run_cli(*extra, src_path=None):
            return subprocess.run(
                [sys.executable, me, "--src", src_path or path, *extra],
                capture_output=True, text=True, timeout=30,
            )

        # --dry-run/--check on clean copy: check fails, dry-run writes nothing.
        r = run_cli("--check")
        check(r.returncode == 1, "cli --check should fail before apply")
        r = run_cli("--dry-run")
        check(r.returncode == 0, f"cli --dry-run rc={r.returncode}: {r.stderr}")
        check(open(path, encoding="utf-8").read() == orig,
              "cli --dry-run modified source")
        r = run_cli("--dry-run", "--dst", dst)
        check(r.returncode == 0 and not os.path.exists(dst),
              "cli --dry-run --dst must not create destination")

        # Apply in place.
        r = run_cli()
        check(r.returncode == 0, f"cli apply rc={r.returncode}: {r.stderr}")
        patched = open(path, encoding="utf-8").read()
        check(BEGIN_MARK in patched and END_MARK in patched,
              "cli apply did not insert PREFILL_M0 markers")
        for tok in (
            "VLLM_DSV41_PREFILL_AR_M0",
            "try:",
            "int(_v080_m0_raw.strip())",
            "except Exception:",
            "_v080_m0_env % 64 == 0",
            "256 <= _v080_m0_env <= full_num_tokens - 256",
            "m0 = ((full_num_tokens // 3) // 64) * 64",
            "logger.info_once(",
            SPLIT_MOE_BEGIN_MARK,
            SPLIT_MOE_END_MARK,
            "VLLM_DSV41_PREFILL_AR_SPLIT_MOE",
            '_v081_smoe_raw == "auto"',
        ):
            check(tok in patched, f"patched model.py missing token: {tok}")
        check(stat.S_IMODE(os.stat(path).st_mode) == 0o751,
              "mode bits not preserved after apply")
        py_compile.compile(path, cfile=os.path.join(td, "m.pyc"), doraise=True)
        check(True, "patched model.py py_compile ok")

        # Idempotent second run.
        r = run_cli()
        check(r.returncode == 0 and "skip" in r.stdout,
              "cli rerun should be idempotent")
        check(open(path, encoding="utf-8").read() == patched,
              "second apply changed bytes")
        r = run_cli("--check")
        check(r.returncode == 0, "cli --check should pass after apply")

        # --dst path leaves src untouched (apply from a clean copy).
        clean_src = os.path.join(td, "model_clean.py")
        with open(clean_src, "w", encoding="utf-8") as f:
            f.write(orig)
        r = run_cli("--dst", dst, src_path=clean_src)
        check(r.returncode == 0, f"cli apply --dst rc={r.returncode}: {r.stderr}")
        check(open(clean_src, encoding="utf-8").read() == orig,
              "--dst apply modified src")
        check(open(dst, encoding="utf-8").read() == patched,
              "--dst output differs from in-place patched bytes")
        py_compile.compile(dst, cfile=os.path.join(td, "d.pyc"), doraise=True)

        # --dst from an already-patched source still writes the destination.
        dst_uptodate = os.path.join(td, "model_patched_dst.py")
        r = run_cli("--dst", dst_uptodate, src_path=path)
        check(r.returncode == 0,
              f"cli apply --dst from patched rc={r.returncode}: {r.stderr}")
        check(open(path, encoding="utf-8").read() == patched,
              "--dst from patched modified src")
        check(os.path.exists(dst_uptodate)
              and open(dst_uptodate, encoding="utf-8").read() == patched,
              "--dst from patched source did not write destination")
        py_compile.compile(dst_uptodate, cfile=os.path.join(td, "du.pyc"),
                           doraise=True)

        # Revert restores byte-identical original and mode bits.
        r = run_cli("--revert")
        check(r.returncode == 0, f"cli --revert rc={r.returncode}: {r.stderr}")
        check(open(path, encoding="utf-8").read() == orig,
              "cli --revert not byte-identical")
        check(stat.S_IMODE(os.stat(path).st_mode) == 0o751,
              "mode bits not preserved after revert")
        r = run_cli("--revert")
        check(r.returncode == 0 and "skip" in r.stdout,
              "second --revert should be a no-op skip")
        r = run_cli("--revert", "--check")
        check(r.returncode == 0, "revert --check should report absent")

        # --revert --dst from an already-clean source writes destination.
        rev_dst = os.path.join(td, "model_rev_dst.py")
        r = run_cli("--revert", "--dst", rev_dst)
        check(r.returncode == 0,
              f"cli revert --dst from clean rc={r.returncode}: {r.stderr}")
        check(open(path, encoding="utf-8").read() == orig,
              "--revert --dst modified clean src")
        check(os.path.exists(rev_dst)
              and open(rev_dst, encoding="utf-8").read() == orig,
              "--revert --dst from clean source did not write destination")

        # Stale-marker upgrade: old marker block body is replaced.
        stale = (
            orig.replace(
                ANCHOR,
                "                    # <<< OPT_V080_PREFILL_M0_BEGIN\n"
                "                    m0 = 4096  # stale old block\n"
                "                    # >>> OPT_V080_PREFILL_M0_END\n",
                1,
            )
            if ANCHOR in orig
            else orig
        )
        with open(path, "w", encoding="utf-8") as f:
            f.write(stale)
        os.chmod(path, 0o751)
        r = run_cli("--check")
        check(r.returncode == 1, "stale markers should fail --check")
        r = run_cli()
        check(r.returncode == 0, f"stale-marker upgrade failed: {r.stderr}")
        upgraded = open(path, encoding="utf-8").read()
        check(upgraded == patched, "stale-marker upgrade did not refresh block")
        check("m0 = 4096  # stale old block" not in upgraded,
              "stale-marker body survived upgrade")
        check(stat.S_IMODE(os.stat(path).st_mode) == 0o751,
              "mode bits not preserved after stale upgrade")
        py_compile.compile(path, cfile=os.path.join(td, "u.pyc"), doraise=True)
        rev, rstatus = revert_block(upgraded)
        check(rstatus == "reverted" and rev == orig,
              "stale-upgrade revert not byte-identical")

        # Malformed markers fail closed (non-zero exit, source untouched).
        malformed_cases = {
            "begin_without_end": orig.replace(
                ANCHOR, "                    " + BEGIN_MARK + "\n" + ANCHOR, 1
            ),
            "end_without_begin": orig.replace(
                ANCHOR, ANCHOR + "                    " + END_MARK + "\n", 1
            ),
            "duplicate_begin": orig.replace(
                ANCHOR,
                "                    " + BEGIN_MARK + "\n"
                "                    m0 = 1\n"
                "                    " + END_MARK + "\n"
                "                    " + BEGIN_MARK + "\n"
                "                    m0 = 2\n"
                "                    " + END_MARK + "\n",
                1,
            ),
        }
        for name, bad_text in malformed_cases.items():
            bad_path = os.path.join(td, f"bad_{name}.py")
            with open(bad_path, "w", encoding="utf-8") as f:
                f.write(bad_text)
            r = run_cli(src_path=bad_path)
            check(r.returncode != 0,
                  f"malformed markers {name} must be rejected")
            check(open(bad_path, encoding="utf-8").read() == bad_text,
                  f"malformed markers {name} modified source")
            r = run_cli("--revert", src_path=bad_path)
            check(r.returncode != 0,
                  f"malformed markers {name} must be rejected on revert")

    # 2. Behavioral simulation of the injected block (M0 parsing + fallback).
    with tempfile.TemporaryDirectory(prefix="v080m0_beh_") as td:
        path = os.path.join(td, "model.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(orig)
        patched_text, status = apply_block(orig, BLOCK)
        check(status == "apply" and patched_text is not None,
              "behavioral apply failed")
        with open(path, "w", encoding="utf-8") as f:
            f.write(patched_text)
        py_compile.compile(path, cfile=os.path.join(td, "b.pyc"), doraise=True)

        m = re.search(
            r"(?ms)^[ \t]*"
            + re.escape(BEGIN_MARK)
            + r".*?^[ \t]*"
            + re.escape(END_MARK)
            + r"[^\n]*\n",
            patched_text,
        )
        check(m is not None, "could not extract PREFILL_M0 block")
        block_exec = textwrap.dedent(m.group(0)) if m is not None else ""
        check("VLLM_DSV41_PREFILL_AR_M0" in block_exec,
              "extracted block missing env knob")

        import types

        saved_env = os.environ.get("VLLM_DSV41_PREFILL_AR_M0")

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

        try:
            # Default / M0=0 -> stock ((M // 3) // 64) * 64.
            check(sim(None, 4096) == (1344, 0), "M0 unset @4096 != 1344")
            check(sim("0", 4096) == (1344, 0), "M0=0 @4096 != 1344")
            check(sim("0", 2048) == (640, 0), "M0=0 @2048 != 640")
            check(sim("0", 1024) == (320, 0), "M0=0 @1024 != 320")
            check(sim("0", 512) == (128, 0), "M0=0 @512 != 128")

            # Valid custom overrides and 256-byte alignment sanity.
            check((2560 & 255) == 0 and (1536 & 255) == 0,
                  "2560/1536 must be 256-byte aligned")
            check(sim("2560", 4096) == (2560, 1),
                  "M0=2560 @4096 != 2560")
            check(sim(" 2560 ", 4096) == (2560, 1),
                  "padded M0=2560 @4096 != 2560")
            check(sim("1536", 4096) == (1536, 1),
                  "M0=1536 @4096 != 1536")
            check(sim("256", 4096) == (256, 1),
                  "M0=256 @4096 (min valid) != 256")
            check(sim("3840", 4096) == (3840, 1),
                  "M0=3840 @4096 (max valid) != 3840")

            # Smaller chunks must fall back cleanly to stock.
            check(sim("2560", 2048) == (640, 0),
                  "M0=2560 @2048 must fall back to stock 640")
            check(sim("2560", 1024) == (320, 0),
                  "M0=2560 @1024 must fall back to stock 320")
            check(sim("1536", 2048) == (1536, 1),
                  "M0=1536 @2048 is valid (<= 1792)")

            # Invalid / malformed inputs fail closed to stock.
            for raw in ("-256", "2500", "4032", "64", "abc", "", "   ",
                        "12x", "0x1000", "2560.0"):
                got = sim(raw, 4096)
                check(got == (1344, 0),
                      f"invalid M0={raw!r} must fall back to 1344, got {got}")
        finally:
            if saved_env is None:
                os.environ.pop("VLLM_DSV41_PREFILL_AR_M0", None)
            else:
                os.environ["VLLM_DSV41_PREFILL_AR_M0"] = saved_env

        # OPT_V081_SPLIT_MOE_ADAPTIVE behavioral matrix.
        m_smoe = re.search(
            r"(?ms)^[ \t]*"
            + re.escape(SPLIT_MOE_BEGIN_MARK)
            + r".*?^[ \t]*"
            + re.escape(SPLIT_MOE_END_MARK)
            + r"[^\n]*\n",
            patched_text,
        )
        check(m_smoe is not None, "could not extract SPLIT_MOE_ADAPTIVE block")
        smoe_exec = textwrap.dedent(m_smoe.group(0)) if m_smoe is not None else ""
        check("VLLM_DSV41_PREFILL_AR_SPLIT_MOE" in smoe_exec,
              "extracted split_moe block missing env knob")
        split_pairs = [
            (4096, 2560),
            (4096, 1344),
            (2048, 640),
            (1024, 320),
            (512, 128),
            (2816, 2560),
        ]
        saved_smoe = os.environ.get("VLLM_DSV41_PREFILL_AR_SPLIT_MOE")
        try:
            for raw in ("0", "1", "auto", "invalid"):
                os.environ["VLLM_DSV41_PREFILL_AR_SPLIT_MOE"] = raw
                for full, m0_val in split_pairs:
                    ns = {
                        "os": os,
                        "full_num_tokens": int(full),
                        "m0": int(m0_val),
                        "split_moe_in_ar": None,
                    }
                    exec(smoe_exec, ns)
                    stock_m0 = ((full // 3) // 64) * 64
                    if raw == "auto":
                        expected = (m0_val == stock_m0) and (full >= 1024)
                    elif raw == "1":
                        expected = True
                    else:
                        expected = False
                    check(
                        ns["split_moe_in_ar"] is expected,
                        f"SPLIT_MOE raw={raw!r} full={full} m0={m0_val}: "
                        f"got {ns['split_moe_in_ar']!r}, want {expected!r}",
                    )
        finally:
            if saved_smoe is None:
                os.environ.pop("VLLM_DSV41_PREFILL_AR_SPLIT_MOE", None)
            else:
                os.environ["VLLM_DSV41_PREFILL_AR_SPLIT_MOE"] = saved_smoe

    if errors:
        print("[cpu-selftest] FAIL")
        for e in errors:
            print("  - " + e)
        raise SystemExit(1)
    print(f"[cpu-selftest] PASS ({n_checks} checks)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--dst", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--cpu-selftest", action="store_true")
    args = ap.parse_args()

    if args.cpu_selftest:
        run_cpu_selftest(args.src)
        return 0

    with open(args.src, "r", encoding="utf-8") as f:
        text = f.read()
    out_path = args.dst or args.src

    def _copy_dst_if_needed(current_text: str) -> int | None:
        if os.path.abspath(out_path) == os.path.abspath(args.src):
            return None
        same = False
        if os.path.exists(out_path):
            with open(out_path, "r", encoding="utf-8") as _f:
                same = _f.read() == current_text
        if same:
            return None
        if args.dry_run:
            print(f"   copy     {out_path} (dry-run)")
            return 0
        _write_atomic(out_path, current_text, mode_src=args.src)
        print(f"   copy     v080-prefill-m0 -> {out_path}")
        return 0

    if args.revert:
        new_text, status = revert_block(text)
        if args.check:
            print(f"state={status}")
            return 0 if status == "absent" else 1
        if new_text is None:
            rc = _copy_dst_if_needed(text)
            if rc is not None:
                return rc
            print("   skip   v080-prefill-m0 (no block present)")
            return 0
        if args.dry_run:
            print(f"   reverted {out_path} (dry-run)")
            return 0
        _write_atomic(out_path, new_text, mode_src=args.src)
        print(f"   reverted v080-prefill-m0 -> {out_path}")
        return 0

    new_text, status = apply_block(text, render_block())
    if args.check:
        ok = new_text is None
        print("OK" if ok else f"NEEDS-UPDATE ({status})")
        return 0 if ok else 1
    if new_text is None:
        rc = _copy_dst_if_needed(text)
        if rc is not None:
            return rc
        print("   skip   v080-prefill-m0 (already current)")
        return 0
    if args.dry_run:
        print(f"   {status:<8} {out_path} (dry-run)")
        return 0
    _write_atomic(out_path, new_text, mode_src=args.src)
    print(f"   {status:<8} v080-prefill-m0 -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
