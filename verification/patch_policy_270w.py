#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track #6: 270W Dual-NV12 + HostKV policy calibration patcher.

Targets `dsv41_measured_policy.py` (refs copy by default). Adds:

  COST_MS_TP4_270W_NV12  -> k=1..5 step times (ms) for concurrency 1..128
  COST0_MS_TP4_270W_NV12 -> k=0 (DSpark bypassed) step times

and hooks `VLLM_DSV41_COST_MS_FUSED=tp4_nv12` (alias `"4"`) into
`_active_cost_ms()` and `cost0()` while leaving every existing mode
(`tp4`/`2`, `dp3_ep6`/`3`, `1`, default `0`) untouched.

Idempotent BEGIN/END marker patcher with `--src`, `--output`, `--dry-run`,
`--check`, `--revert` and `--cpu-selftest`.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import py_compile
import shutil
import tempfile
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
_OVR = _REPO / "overlays" if (_REPO / "overlays").is_dir() else _REPO / "overlays-1214"
DEFAULT_SRC = str(_OVR / "dsv41_measured_policy.py")

TABLES_SRC = '''COST_MS_TP4_270W_NV12 = {
    1: (8.6, 8.9, 9.2, 9.5, 9.7),
    2: (10.0, 10.6, 11.2, 11.6, 12.0),
    4: (11.8, 12.6, 13.4, 14.0, 14.5),
    8: (14.2, 15.6, 16.9, 17.9, 18.7),
    16: (19.5, 22.5, 25.0, 27.0, 28.6),
    32: (28.5, 34.5, 39.2, 42.2, 44.5),
    48: (36.5, 44.5, 50.8, 55.0, 58.5),
    64: (44.5, 54.5, 62.2, 67.5, 71.5),
    96: (59.5, 73.0, 83.5, 90.5, 96.5),
    128: (72.5, 89.0, 101.5, 110.0, 117.0),
}

COST0_MS_TP4_270W_NV12 = {
    1: 7.4,
    2: 8.2,
    4: 9.2,
    8: 11.0,
    16: 14.8,
    32: 22.0,
    48: 25.0,
    64: 30.0,
    96: 38.0,
    128: 48.0,
}
'''

EXPECTED_ROWS = {
    1: (8.6, 8.9, 9.2, 9.5, 9.7),
    2: (10.0, 10.6, 11.2, 11.6, 12.0),
    4: (11.8, 12.6, 13.4, 14.0, 14.5),
    8: (14.2, 15.6, 16.9, 17.9, 18.7),
    16: (19.5, 22.5, 25.0, 27.0, 28.6),
    32: (28.5, 34.5, 39.2, 42.2, 44.5),
    48: (36.5, 44.5, 50.8, 55.0, 58.5),
    64: (44.5, 54.5, 62.2, 67.5, 71.5),
    96: (59.5, 73.0, 83.5, 90.5, 96.5),
    128: (72.5, 89.0, 101.5, 110.0, 117.0),
}
EXPECTED_COST0 = {
    1: 7.4, 2: 8.2, 4: 9.2, 8: 11.0, 16: 14.8,
    32: 22.0, 48: 25.0, 64: 30.0, 96: 38.0, 128: 48.0,
}

ANCHOR_TABLES = "COST_MS = COST_MS_BASE"
ANCHOR_ACTIVE = '    if mode in ("dp3_ep6", "3"):\n        return COST_MS_DP3_EP6'
ANCHOR_COST0 = '    if mode in ("dp3_ep6", "3"):\n        tbl = COST0_MS_DP3_EP6'

BLOCK_TABLES = (
    "# <<< OPT_TP4_270W_TABLES_BEGIN\n"
    + TABLES_SRC
    + "# >>> OPT_TP4_270W_TABLES_END\n"
)
BLOCK_ACTIVE = (
    "    # <<< OPT_TP4_270W_ACTIVE_BEGIN\n"
    '    if mode in ("tp4_nv12", "4"):\n'
    "        return COST_MS_TP4_270W_NV12\n"
    "    # >>> OPT_TP4_270W_ACTIVE_END\n"
)
BLOCK_COST0 = (
    "    # <<< OPT_TP4_270W_COST0_BEGIN\n"
    '    if mode in ("tp4_nv12", "4"):\n'
    "        tbl = COST0_MS_TP4_270W_NV12\n"
    '    elif mode in ("dp3_ep6", "3"):\n'
    "        tbl = COST0_MS_DP3_EP6\n"
    "    # >>> OPT_TP4_270W_COST0_END\n"
)

SECTIONS = (
    ("tables", "OPT_TP4_270W_TABLES", ANCHOR_TABLES, BLOCK_TABLES, "before"),
    ("active", "OPT_TP4_270W_ACTIVE", ANCHOR_ACTIVE, BLOCK_ACTIVE, "before"),
    ("cost0", "OPT_TP4_270W_COST0", ANCHOR_COST0, BLOCK_COST0, "replace"),
)


def _markers(name: str) -> tuple[str, str]:
    return (
        f"# <<< {name}_BEGIN",
        f"# >>> {name}_END",
    )


def apply_text(text: str) -> tuple[str | None, str]:
    cur = text
    changed = []
    for sec, mark, anchor, block, mode in SECTIONS:
        begin, end = _markers(mark)
        b = cur.find(begin)
        if b != -1:
            e = cur.find(end, b)
            if e == -1:
                raise SystemExit(f"[FAIL] {begin!r} without matching end marker")
            eol = cur.find("\n", e)
            eol = len(cur) if eol == -1 else eol + 1
            line_start = cur.rfind("\n", 0, b) + 1
            nxt = cur[:line_start] + block + cur[eol:]
            if nxt != cur:
                changed.append(sec)
            cur = nxt
            continue
        if cur.count(anchor) != 1:
            raise SystemExit(
                f"[FAIL] {sec}: anchor matched {cur.count(anchor)}x (expected 1)"
            )
        if mode == "before":
            idx = cur.find(anchor)
            line_start = cur.rfind("\n", 0, idx) + 1
            cur = cur[:line_start] + block + cur[line_start:]
        else:
            cur = cur.replace(anchor, block.rstrip("\n"), 1)
        changed.append(sec)
    if not changed:
        return None, "up-to-date"
    return cur, "patched:" + ",".join(changed)


def revert_text(text: str) -> tuple[str | None, str]:
    cur = text
    changed = []
    for sec, mark, anchor, block, mode in reversed(SECTIONS):
        begin, end = _markers(mark)
        b = cur.find(begin)
        if b == -1:
            continue
        e = cur.find(end, b)
        if e == -1:
            raise SystemExit(f"[FAIL] {begin!r} without matching end marker")
        eol = cur.find("\n", e)
        eol = len(cur) if eol == -1 else eol + 1
        line_start = cur.rfind("\n", 0, b) + 1
        repl = anchor + "\n" if mode == "replace" else ""
        cur = cur[:line_start] + repl + cur[eol:]
        changed.append(sec)
    if not changed:
        return None, "absent"
    return cur, "reverted:" + ",".join(changed)


def _write_atomic(path: str, text: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    with tempfile.TemporaryDirectory(prefix=".p270w_", dir=parent) as td:
        tmp = os.path.join(td, "dsv41_measured_policy.py")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        py_compile.compile(tmp, cfile=os.path.join(td, "x.pyc"), doraise=True)
        if os.path.exists(path):
            shutil.copymode(path, tmp)
        os.replace(tmp, path)


def _load_module(path: str, name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
    rev_init, _ = revert_text(orig_raw)
    orig = rev_init if rev_init is not None else orig_raw

    patched, status = apply_text(orig)
    check(patched is not None and status == "patched:tables,active,cost0",
          f"apply failed: {status}")
    if patched is None:
        print("[cpu-selftest] FAIL\n  - apply failed")
        raise SystemExit(1)
    check(apply_text(patched) == (None, "up-to-date"),
          "second apply must be idempotent")
    for sec, mark, _, _, _ in SECTIONS:
        begin, end = _markers(mark)
        check(patched.count(begin) == 1, f"{sec}: missing/dup begin marker")
        check(patched.count(end) == 1, f"{sec}: missing/dup end marker")
    reverted, rstatus = revert_text(patched)
    check(rstatus.startswith("reverted:") and reverted == orig,
          "revert must be byte-identical to original")

    with tempfile.TemporaryDirectory(prefix="p270w_test_") as td:
        path = os.path.join(td, "dsv41_measured_policy.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(patched)
        py_compile.compile(path, cfile=os.path.join(td, "x.pyc"), doraise=True)
        mod = _load_module(path, "dsv41_measured_policy_patched")

        old_mode = os.environ.get("VLLM_DSV41_COST_MS_FUSED")
        old_k0 = os.environ.get("VLLM_DSV41_ALLOW_K0")
        try:
            os.environ["VLLM_DSV41_ALLOW_K0"] = "1"
            for mode in ("tp4_nv12", "4"):
                os.environ["VLLM_DSV41_COST_MS_FUSED"] = mode
                tbl = mod._active_cost_ms()
                check(tbl == EXPECTED_ROWS, f"{mode}: table mismatch")
                check(mod.COST_MS_TP4_270W_NV12 == EXPECTED_ROWS,
                      f"{mode}: module table mismatch")
                check(mod.COST0_MS_TP4_270W_NV12 == EXPECTED_COST0,
                      f"{mode}: module cost0 table mismatch")
                prev = None
                for c in (1, 2, 4, 8, 16, 32, 48, 64, 96, 128):
                    cs = mod.costs(c)
                    check(cs == [v / 1000.0 for v in EXPECTED_ROWS[c]],
                          f"{mode}: costs({c}) mismatch: {cs}")
                    if prev is not None:
                        check(all(b >= a for a, b in zip(prev, cs)),
                              f"{mode}: costs not monotonic at c={c}")
                        check(all(b > a for a, b in zip(prev, cs)),
                              f"{mode}: costs not strictly monotonic at c={c}")
                    prev = cs
                prev0 = None
                for c in (1, 2, 4, 8, 16, 32, 48, 64, 96, 128):
                    c0 = mod.cost0(c)
                    check(c0 is not None and
                          abs(c0 - EXPECTED_COST0[c] / 1000.0) < 1e-12,
                          f"{mode}: cost0({c})={c0}")
                    if prev0 is not None:
                        check(c0 > prev0, f"{mode}: cost0 not monotonic at c={c}")
                    prev0 = c0
                # Mid-point linear interpolation check.
                cs3 = mod.costs(3)
                exp3 = [(a + b) / 2 / 1000.0 for a, b in
                        zip(EXPECTED_ROWS[2], EXPECTED_ROWS[4])]
                check(all(abs(a - b) < 1e-12 for a, b in zip(cs3, exp3)),
                      f"{mode}: costs(3) interpolation mismatch")
            # Existing modes must be 100% intact.
            os.environ["VLLM_DSV41_COST_MS_FUSED"] = "tp4"
            check(mod._active_cost_ms() == mod.COST_MS_TP4, "tp4 mode broken")
            check(abs(mod.costs(16)[0] - mod.COST_MS_TP4[16][0] / 1000.0) < 1e-12,
                  "tp4 costs broken")
            check(abs(mod.cost0(16) - mod.COST0_MS_TP4[16] / 1000.0) < 1e-12,
                  "tp4 cost0 broken")
            os.environ["VLLM_DSV41_COST_MS_FUSED"] = "dp3_ep6"
            check(mod._active_cost_ms() == mod.COST_MS_DP3_EP6, "dp3_ep6 mode broken")
            check(abs(mod.cost0(16) - mod.COST0_MS_DP3_EP6[16] / 1000.0) < 1e-12,
                  "dp3_ep6 cost0 broken")
            os.environ["VLLM_DSV41_COST_MS_FUSED"] = "3"
            check(mod._active_cost_ms() == mod.COST_MS_DP3_EP6, "mode 3 broken")
            os.environ["VLLM_DSV41_COST_MS_FUSED"] = "2"
            check(mod._active_cost_ms() == mod.COST_MS_TP4, "mode 2 broken")
            os.environ["VLLM_DSV41_COST_MS_FUSED"] = "1"
            check(mod._active_cost_ms() == mod.COST_MS_FUSED, "mode 1 broken")
            check(abs(mod.cost0(16) - mod.COST0_MS_TP4[16] / 1000.0) < 1e-12,
                  "mode 1 cost0 broken")
            os.environ["VLLM_DSV41_COST_MS_FUSED"] = "0"
            check(mod._active_cost_ms() == mod.COST_MS_BASE, "mode 0 broken")
            check(mod.cost0(16) is None, "mode 0 cost0 should be None")
            os.environ.pop("VLLM_DSV41_COST_MS_FUSED", None)
            check(mod._active_cost_ms() == mod.COST_MS_BASE, "default mode broken")
            # Without K=0 allowance, cost0 returns None even for tp4_nv12.
            os.environ["VLLM_DSV41_COST_MS_FUSED"] = "tp4_nv12"
            os.environ.pop("VLLM_DSV41_ALLOW_K0", None)
            check(mod.cost0(16) is None, "cost0 should be None without ALLOW_K0")
        finally:
            if old_mode is None:
                os.environ.pop("VLLM_DSV41_COST_MS_FUSED", None)
            else:
                os.environ["VLLM_DSV41_COST_MS_FUSED"] = old_mode
            if old_k0 is None:
                os.environ.pop("VLLM_DSV41_ALLOW_K0", None)
            else:
                os.environ["VLLM_DSV41_ALLOW_K0"] = old_k0

    if errors:
        print("[cpu-selftest] FAIL")
        for err in errors:
            print("  - " + err)
        raise SystemExit(1)
    print(f"[cpu-selftest] PASS ({n_checks} checks)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--output", default=None)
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
    if args.revert:
        new_text, status = revert_text(text)
        if args.check:
            print("REVERTED" if status != "reverted" else "STILL-PATCHED")
            return 0 if status != "reverted" else 1
        if new_text is None:
            print("   skip   opt-tp4-270w-policy revert")
            return 0
        if args.dry_run:
            print(f"   {status:<8} {args.src} (dry-run)")
            return 0
        _write_atomic(args.output or args.src, new_text)
        print(f"   {status:<8} {args.output or args.src}")
        return 0
    new_text, status = apply_text(text)
    if args.check:
        print("UP-TO-DATE" if new_text is None else f"NEEDS-PATCH ({status})")
        return 0 if new_text is None else 1
    if new_text is None:
        print("   skip   opt-tp4-270w-policy (already patched)")
        return 0
    if args.dry_run:
        print(f"   {status:<8} {args.src} (dry-run)")
        return 0
    _write_atomic(args.output or args.src, new_text)
    print(f"   {status:<8} {args.output or args.src}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
