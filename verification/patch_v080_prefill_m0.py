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


def render_block() -> str:
    return BLOCK


def apply_block(text: str, block: str = BLOCK) -> tuple[str | None, str]:
    nb = text.count(BEGIN_MARK)
    ne = text.count(END_MARK)
    if nb == 0 and ne == 0:
        n = text.count(ANCHOR)
        if n != 1:
            raise SystemExit(
                f"[FAIL] PREFILL_AR_M0 anchor matched {n}x (expected 1)"
            )
        return text.replace(ANCHOR, block, 1), "apply"
    if nb != 1 or ne != 1:
        raise SystemExit("[FAIL] malformed OPT_V080_PREFILL_M0 markers")
    begin = text.find(BEGIN_MARK)
    end = text.find(END_MARK)
    if end < begin:
        raise SystemExit("[FAIL] malformed OPT_V080_PREFILL_M0 marker order")
    end_eol = text.find("\n", end)
    end_eol = len(text) if end_eol == -1 else end_eol + 1
    line_start = text.rfind("\n", 0, begin) + 1
    out = text[:line_start] + block + text[end_eol:]
    return (None if out == text else out), "upgrade"


def revert_block(text: str) -> tuple[str | None, str]:
    nb = text.count(BEGIN_MARK)
    ne = text.count(END_MARK)
    if nb == 0 and ne == 0:
        return None, "absent"
    if nb != 1 or ne != 1:
        raise SystemExit("[FAIL] malformed OPT_V080_PREFILL_M0 markers")
    begin = text.find(BEGIN_MARK)
    end = text.find(END_MARK)
    if end < begin:
        raise SystemExit("[FAIL] malformed OPT_V080_PREFILL_M0 marker order")
    end_eol = text.find("\n", end)
    end_eol = len(text) if end_eol == -1 else end_eol + 1
    line_start = text.rfind("\n", 0, begin) + 1
    return text[:line_start] + ANCHOR + text[end_eol:], "reverted"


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

    if args.revert:
        new_text, status = revert_block(text)
        if args.check:
            print(f"state={status}")
            return 0 if status == "absent" else 1
        if new_text is None:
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
        if os.path.abspath(out_path) != os.path.abspath(args.src) and (
            not os.path.exists(out_path)
            or open(out_path, encoding="utf-8").read() != text
        ):
            if args.dry_run:
                print(f"   copy     {out_path} (dry-run)")
                return 0
            _write_atomic(out_path, text, mode_src=args.src)
            print(f"   copy     v080-prefill-m0 -> {out_path}")
            return 0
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
