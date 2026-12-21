#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track W2 patcher: insert sweep-verified TP=4 wide split-K configs for
M = 65..192 into `dsv41_dense_mxfp8.py` behind `VLLM_OPT_TP4_SPLITK_WIDE`
(default 1, fail-closed).

Consumes the JSON emitted by `sweep_dense_splitk_wide.py`.  Only cells with an
int cfg in the six compiled wide ids `{82,84,122,124,162,164}`, an int split,
`cos >= 0.99998` and `speedup >= 1.015` are inserted; SwiGLU cells require
`split >= 2` because `try_apply_swiglu()` rejects `arg < 2`.  Everything else
is dropped (fail-closed).  All edits use idempotent BEGIN/END markers:

  * `OPT_TP4_SPLITK_WIDE_TABLE_*`  : lookup table + helpers, before `select()`
  * `OPT_TP4_SPLITK_WIDE_SELECT_*` : dispatch hook in `select()` right before
    the stock `SPLITK_WIDE_TIERS` lookup.  This covers `try_apply`,
    `try_apply_swiglu` and `try_apply_split` because all three call `select()`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import py_compile
import re
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OVERLAYS = (
    REPO / "overlays-1214"
    if (REPO / "overlays-1214").is_dir()
    else REPO / "overlays"
)
DEFAULT_SRC = str(DEFAULT_OVERLAYS / "dsv41_dense_mxfp8.py")

VALID_WIDE_CFGS = {82, 84, 122, 124, 162, 164}
VALID_WIDE_SPLITS = {1, 2, 3, 4, 5, 6, 8, 10}
TARGET_TIERS = {72, 80, 96, 112, 128, 144, 160, 176, 192}
NORMAL_SHAPES = {
    (5120, 1792), (1280, 8192), (2048, 5120), (6144, 6400), (576, 5120),
}
SPLIT_SHAPES = {(1280, 12288)}
SWIGLU_SHAPE = (5120, 1152)
MIN_COS = 0.99998
MIN_SPEEDUP = 1.015

BEGIN_TABLE = "# <<< OPT_TP4_SPLITK_WIDE_TABLE_BEGIN"
END_TABLE = "# >>> OPT_TP4_SPLITK_WIDE_TABLE_END"
BEGIN_SELECT = "    # <<< OPT_TP4_SPLITK_WIDE_SELECT_BEGIN"
END_SELECT = "    # >>> OPT_TP4_SPLITK_WIDE_SELECT_END"

TABLE_ANCHOR = "def select(M: int, K: int, N: int, sm_count: int = 0):"
SELECT_ANCHOR = (
    '    tab, kind = (_T.SPLITK_TIERS, "splitk") if M <= 64 else '
    '(_T.SPLITK_WIDE_TIERS, "splitk_wide")\n'
)

SELECT_BLOCK = "\n".join([
    BEGIN_SELECT,
    "    if M > 64 and _opt_tp4_splitk_wide_enabled():",
    "        _tp4_sw = _opt_tp4_splitk_wide_lookup(M, K, N)",
    "        if _tp4_sw is not None:",
    '            return ("splitk_wide", _tp4_sw[0], _tp4_sw[1])',
    END_SELECT,
]) + "\n"


def _parse_tier_key(key) -> int | None:
    s = str(key).strip()
    if s.startswith("M"):
        s = s[1:]
    if not s.isdigit():
        return None
    return int(s)


def sanitize_rows(blob: dict) -> tuple[dict, list[str]]:
    warnings: list[str] = []
    clean: dict[str, dict[int, dict[tuple[int, int], tuple[int, int]]]] = {
        "normal": {}, "split": {}, "swiglu": {},
    }
    if not isinstance(blob, dict):
        return clean, ["table JSON is not an object"]
    if blob.get("version") != 1:
        warnings.append("version != 1")
    if blob.get("kind") not in (None, "splitk_wide"):
        warnings.append("kind != splitk_wide")
    shape_sets = {
        "normal": NORMAL_SHAPES,
        "split": SPLIT_SHAPES,
        "swiglu": {SWIGLU_SHAPE},
    }
    for sec in ("normal", "split", "swiglu"):
        cells_by_tier = blob.get(sec)
        if not isinstance(cells_by_tier, dict):
            continue
        for tier_raw, cells in cells_by_tier.items():
            tier = _parse_tier_key(tier_raw)
            if tier is None or tier not in TARGET_TIERS:
                warnings.append(f"{sec}.{tier_raw}: unsupported tier")
                continue
            if not isinstance(cells, dict):
                warnings.append(f"{sec}.{tier_raw}: cells not dict")
                continue
            for sk, row in cells.items():
                if not isinstance(row, dict):
                    warnings.append(f"{sec}.{tier_raw}.{sk}: row not dict")
                    continue
                try:
                    k, n = (int(x) for x in str(sk).split(","))
                except Exception:
                    warnings.append(f"{sec}.{tier_raw}.{sk}: bad shape key")
                    continue
                if (k, n) not in shape_sets[sec]:
                    warnings.append(
                        f"{sec}.{tier_raw}.{sk}: shape not allowed for {sec}"
                    )
                    continue
                cfg = row.get("cfg")
                split = row.get("split")
                if not isinstance(cfg, int) or cfg not in VALID_WIDE_CFGS:
                    warnings.append(f"{sec}.{tier_raw}.{sk}: invalid cfg")
                    continue
                if not isinstance(split, int) or split not in VALID_WIDE_SPLITS:
                    warnings.append(f"{sec}.{tier_raw}.{sk}: invalid split")
                    continue
                if sec == "swiglu" and split < 2:
                    warnings.append(
                        f"{sec}.{tier_raw}.{sk}: swiglu split must be >= 2"
                    )
                    continue
                try:
                    cos = float(row.get("cos", 0.0))
                except Exception:
                    cos = 0.0
                if not math.isfinite(cos) or cos + 1e-12 < MIN_COS:
                    warnings.append(f"{sec}.{tier_raw}.{sk}: cos below {MIN_COS}")
                    continue
                try:
                    sp = float(row.get("speedup", 0.0))
                except Exception:
                    sp = 0.0
                if not math.isfinite(sp) or sp + 1e-9 < MIN_SPEEDUP:
                    warnings.append(
                        f"{sec}.{tier_raw}.{sk}: speedup below {MIN_SPEEDUP}"
                    )
                    continue
                ok_nums = True
                for fld in ("base_cfg", "base_split"):
                    if fld in row and not isinstance(row.get(fld), int):
                        warnings.append(f"{sec}.{tier_raw}.{sk}: {fld} not int")
                        ok_nums = False
                for fld in ("base_us", "best_us"):
                    if fld in row:
                        try:
                            v = float(row[fld])
                        except Exception:
                            v = float("nan")
                        if not math.isfinite(v) or v <= 0.0:
                            warnings.append(
                                f"{sec}.{tier_raw}.{sk}: bad {fld}"
                            )
                            ok_nums = False
                if not ok_nums:
                    continue
                clean[sec].setdefault(tier, {})[(k, n)] = (int(cfg), int(split))
    return clean, warnings


def _fmt_table(cfg: dict) -> str:
    sections = cfg or {}
    if not any(sections.get(s) for s in ("normal", "split", "swiglu")):
        return "{}"
    lines = ["{"]
    all_tiers = sorted({t for sec in sections.values() for t in sec})
    for tier in all_tiers:
        lines.append(f"    {tier}: {{")
        for sec in ("normal", "split", "swiglu"):
            cells = sections.get(sec, {}).get(tier, {})
            for (k, n), (c, s) in sorted(cells.items()):
                lines.append(f"        ({k}, {n}): ({int(c)}, {int(s)}),")
        lines.append("    },")
    lines.append("}")
    return "\n".join(lines)


def render_table(cfg: dict) -> str:
    table_src = _fmt_table(cfg)
    lines = [
        BEGIN_TABLE,
        "# Track W2: 122-SM / 270W wide split-K table (M = 65..192), fail-closed.",
        f"_OPT_TP4_SPLITK_WIDE: dict[int, dict[tuple[int, int], tuple[int, int]]] = {table_src}",
        "",
        "def _opt_tp4_splitk_wide_enabled() -> bool:",
        '    return os.environ.get("VLLM_OPT_TP4_SPLITK_WIDE", "1") == "1"',
        "",
        "def _opt_tp4_splitk_wide_lookup(M: int, K: int, N: int):",
        "    if not _opt_tp4_splitk_wide_enabled() or M <= 64 or M > 192:",
        "        return None",
        "    for _t in sorted(_OPT_TP4_SPLITK_WIDE):",
        "        if M <= _t:",
        "            _cells = _OPT_TP4_SPLITK_WIDE[_t]",
        "            _e = _cells.get((K, N))",
        "            if _e is None:",
        "                return None",
        "            _cfg, _arg = int(_e[0]), int(_e[1])",
        "            if (K, N) == (5120, 1152) and _arg < 2:",
        "                return None",
        "            if _arg != 1 and _arg * M * N > _T.SCRATCH_FLOATS:",
        "                return None",
        "            return (_cfg, _arg)",
        "    return None",
        END_TABLE,
    ]
    return "\n".join(lines) + "\n"


def _replace_or_insert(
    text: str, begin: str, end: str, anchor: str, block: str, before: bool = True
) -> tuple[str, bool]:
    b = text.find(begin)
    if b != -1:
        if text.count(begin) != 1 or text.count(end) != 1:
            raise SystemExit(f"[FAIL] malformed markers {begin!r} / {end!r}")
        e = text.find(end, b)
        if e == -1:
            raise SystemExit(f"[FAIL] {begin} without end marker")
        eol = text.find("\n", e)
        eol = len(text) if eol == -1 else eol + 1
        line_start = text.rfind("\n", 0, b) + 1
        out = text[:line_start] + block + text[eol:]
        return out, out != text
    if text.count(end) != 0:
        raise SystemExit(f"[FAIL] orphan {end!r} without begin marker")
    if text.count(anchor) != 1:
        raise SystemExit(
            f"[FAIL] anchor for {begin} found {text.count(anchor)}x (expected 1)"
        )
    idx = text.find(anchor)
    line_start = text.rfind("\n", 0, idx) + 1
    return text[:line_start] + block + text[line_start:], True


def apply_blocks(text: str, cfg: dict) -> tuple[str | None, str]:
    cur = text
    changed = []
    cur, changed_t = _replace_or_insert(
        cur, BEGIN_TABLE, END_TABLE, TABLE_ANCHOR, render_table(cfg), before=True
    )
    if changed_t:
        changed.append("tables")
    cur, changed_s = _replace_or_insert(
        cur, BEGIN_SELECT, END_SELECT, SELECT_ANCHOR, SELECT_BLOCK, before=True
    )
    if changed_s:
        changed.append("select")
    if not changed:
        return None, "up-to-date"
    return cur, "patched:" + ",".join(changed)


def revert_blocks(text: str) -> tuple[str | None, str]:
    cur = text
    removed = []
    for begin, end in ((BEGIN_TABLE, END_TABLE), (BEGIN_SELECT, END_SELECT)):
        if cur.count(begin) == 0 and cur.count(end) == 0:
            continue
        if cur.count(begin) != 1 or cur.count(end) != 1:
            raise SystemExit(f"[FAIL] malformed markers {begin!r} / {end!r}")
        b = cur.find(begin)
        e = cur.find(end, b)
        if e == -1:
            raise SystemExit(f"[FAIL] {begin} without end marker")
        eol = cur.find("\n", e)
        eol = len(cur) if eol == -1 else eol + 1
        line_start = cur.rfind("\n", 0, b) + 1
        cur = cur[:line_start] + cur[eol:]
        removed.append(begin)
    if not removed:
        return None, "absent"
    return cur, "reverted"


def _write_atomic(path: str, text: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    with tempfile.TemporaryDirectory(prefix=".tp4sw_", dir=parent) as td:
        tmp = os.path.join(td, "dsv41_dense_mxfp8.py")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        py_compile.compile(tmp, cfile=os.path.join(td, "m.pyc"), doraise=True)
        if os.path.exists(path):
            shutil.copymode(path, tmp)
        os.replace(tmp, path)


def _sample_cfg() -> dict:
    return {
        "normal": {
            72: {(5120, 1792): (124, 5), (576, 5120): (82, 1)},
            128: {(5120, 1792): (84, 6), (2048, 5120): (122, 4)},
            192: {(5120, 1792): (84, 6), (6144, 6400): (122, 6)},
        },
        "split": {
            128: {(1280, 12288): (122, 1)},
        },
        "swiglu": {
            96: {(5120, 1152): (82, 8)},
        },
    }


def _load_patched_module(name: str, text: str, td: str, dispatch_src: str):
    with open(os.path.join(td, "dispatch_table.py"), "w", encoding="utf-8") as f:
        f.write(dispatch_src)
    path = os.path.join(td, "dsv41_dense_mxfp8.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    if td not in sys.path:
        sys.path.insert(0, td)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(td)


def run_cpu_selftest(src: str) -> None:
    errors: list[str] = []
    n = [0]

    def check(cond, msg):
        n[0] += 1
        if not cond:
            errors.append(msg)

    with open(src, "r", encoding="utf-8") as f:
        orig_raw = f.read()
    rev_init, _ = revert_blocks(orig_raw)
    orig = rev_init if rev_init is not None else orig_raw
    cfg = _sample_cfg()
    patched, status = apply_blocks(orig, cfg)
    check(patched is not None and status.startswith("patched"), "apply failed")
    check("VLLM_OPT_TP4_SPLITK_WIDE" in patched, "env gate missing")
    check("_OPT_TP4_SPLITK_WIDE" in patched, "table symbol missing")
    check("_opt_tp4_splitk_wide_lookup" in patched, "lookup helper missing")
    check("M > 64" in patched and "SCRATCH_FLOATS" in patched,
          "lookup guard missing")
    check("(5120, 1152) and _arg < 2" in patched, "swiglu split guard missing")
    if patched is not None:
        again, status2 = apply_blocks(patched, cfg)
        check(again is None and status2 == "up-to-date", "not idempotent")
        upgraded = _sample_cfg()
        upgraded["normal"][72][(5120, 1792)] = (122, 4)
        up_text, up_status = apply_blocks(patched, upgraded)
        check(up_text is not None and "patched:tables" in up_status,
              "upgrade failed")
        if up_text is not None:
            check("(5120, 1792): (122, 4)" in up_text, "upgrade table missing")
        rev, rs = revert_blocks(patched)
        check(rev == orig, f"revert mismatch (status={rs})")
        for marker in (BEGIN_TABLE, END_TABLE, BEGIN_SELECT, END_SELECT):
            check(patched.count(marker) == 1, f"marker count {marker}")

        # SwiGLU split=1 must be dropped by sanitize.
        bad_blob = {
            "version": 1, "kind": "splitk_wide",
            "normal": {}, "split": {},
            "swiglu": {"M96": {"5120,1152": {
                "cfg": 82, "split": 1, "base_cfg": 82, "base_split": 8,
                "base_us": 20.0, "best_us": 15.0, "speedup": 1.3333,
                "cos": 0.99999}}},
        }
        clean_bad, warns = sanitize_rows(bad_blob)
        check(clean_bad["swiglu"] == {} and len(warns) > 0,
              "sanitize must drop swiglu split=1")

        # Malformed marker must fail closed.
        malformed = orig + "\n# <<< OPT_TP4_SPLITK_WIDE_TABLE_BEGIN\n"
        try:
            apply_blocks(malformed, cfg)
            check(False, "malformed marker did not fail closed")
        except SystemExit:
            check(True, "malformed marker rejected")

        # Mocked select() dispatch across M=64, 65, 72, 128, 160, 192, 193.
        fake_dispatch = (
            "RANGES = {(5120,1792): [(1,384)], (1280,8192): [(1,384)],"
            " (1280,12288): [(1,384)], (2048,5120): [(1,384)],"
            " (6144,6400): [(1,384)], (576,5120): [(1,384)],"
            " (5120,1152): [(1,384)]}\n"
            "SPLITK_TIERS = {}\n"
            "SPLITK_WIDE_TIERS = {384: {(5120,1792): (164,10),"
            " (6144,6400): (164,10), (5120,1152): (164,10)}}\n"
            "SCRATCH_FLOATS = 6553600\n"
        )
        with tempfile.TemporaryDirectory(prefix="tp4sw_mock_") as td:
            mod = _load_patched_module("tp4sw_dense_mock", patched, td,
                                       fake_dispatch)
            saved_env = os.environ.get("VLLM_OPT_TP4_SPLITK_WIDE")
            try:
                os.environ.pop("VLLM_OPT_TP4_SPLITK_WIDE", None)
                check(mod.select(64, 6144, 6400, 122) is None,
                      "M=64 must not hit wide hook")
                check(mod.select(64, 5120, 1792, 122) is None,
                      "M=64 wide hook inactive")
                check(mod.select(65, 5120, 1792, 122) == ("splitk_wide", 124, 5),
                      "M=65 first tier >=65 should select tier 72")
                check(mod.select(72, 5120, 1792, 122) == ("splitk_wide", 124, 5),
                      "M=72 select failed")
                check(mod.select(72, 576, 5120, 122) == ("splitk_wide", 82, 1),
                      "M=72 S=1 cell failed")
                check(mod.select(72, 1280, 12288, 122) is None,
                      "M=72 absent shape must NOT fall through to tier 128")
                check(mod.select(128, 5120, 1792, 122) == ("splitk_wide", 84, 6),
                      "M=128 select failed")
                check(mod.select(128, 1280, 12288, 122) == ("splitk_wide", 122, 1),
                      "M=128 split shape select failed")
                check(mod.select(96, 5120, 1152, 122) == ("splitk_wide", 82, 8),
                      "M=96 swiglu select failed")
                check(mod.select(192, 5120, 1792, 122) == ("splitk_wide", 84, 6),
                      "M=192 select failed")
                check(mod.select(193, 5120, 1792, 122) == ("splitk_wide", 164, 10),
                      "M=193 must fall back to stock splitk_wide")
                # Scratch guard: tier 192 split=6 fits at M=160 (6*160*6400)
                # but overflows at M=192 (6*192*6400 > 6553600) -> fall back.
                check(mod.select(160, 6144, 6400, 122) == ("splitk_wide", 122, 6),
                      "M=160 scratch fitting cell failed")
                check(mod.select(192, 6144, 6400, 122) == ("splitk_wide", 164, 10),
                      "M=192 scratch overflow must fail closed to stock")
                os.environ["VLLM_OPT_TP4_SPLITK_WIDE"] = "0"
                check(mod.select(72, 5120, 1792, 122) == ("splitk_wide", 164, 10),
                      "env gate off must fall back to stock")
                check(mod.select(192, 5120, 1792, 122) == ("splitk_wide", 164, 10),
                      "env gate off M=192 must fall back to stock")
            finally:
                if saved_env is None:
                    os.environ.pop("VLLM_OPT_TP4_SPLITK_WIDE", None)
                else:
                    os.environ["VLLM_OPT_TP4_SPLITK_WIDE"] = saved_env

    # CLI smoke test on temp copy: dry-run / check / apply / idempotent /
    # upgrade / revert / mode preservation / malformed.
    import subprocess
    with tempfile.TemporaryDirectory(prefix="tp4sw_cli_") as td:
        ov_dir = os.path.join(td, "overlays-1214")
        os.makedirs(ov_dir)
        src_copy = os.path.join(ov_dir, "dsv41_dense_mxfp8.py")
        with open(src_copy, "w", encoding="utf-8") as f:
            f.write(orig)
        os.chmod(src_copy, 0o640)
        cfg_path = os.path.join(td, "table.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump({
                "version": 1,
                "kind": "splitk_wide",
                "normal": {"M72": {"5120,1792": {
                    "cfg": 124, "split": 5, "base_cfg": 124, "base_split": 10,
                    "base_us": 25.0, "best_us": 20.0, "speedup": 1.25,
                    "cos": 0.99999}}},
                "split": {},
                "swiglu": {},
                "normal_rejected": {"M80": {"5120,1792": {
                    "cfg": 99, "split": 5, "base_cfg": 124, "base_split": 10,
                    "base_us": 20.0, "best_us": 20.0, "speedup": 1.0,
                    "cos": 0.99999}}},
            }, f)
        me = os.path.abspath(__file__)
        base = [sys.executable, me, "--overlays-dir", ov_dir,
                "--table-json", cfg_path]

        def _run(cli_args):
            return subprocess.run(base + cli_args, capture_output=True, text=True)

        r = _run(["--dry-run"])
        check(r.returncode == 0, f"cli dry-run rc={r.returncode}: {r.stderr}")
        check(open(src_copy, encoding="utf-8").read() == orig,
              "cli dry-run modified file")
        r = _run(["--check"])
        check(r.returncode == 1, "cli --check should report unpatched (rc=1)")
        r = _run([])
        check(r.returncode == 0, f"cli apply rc={r.returncode}: {r.stderr}")
        patched_cli = open(src_copy, encoding="utf-8").read()
        check(BEGIN_TABLE in patched_cli and BEGIN_SELECT in patched_cli,
              "cli apply missing markers")
        check("(5120, 1792): (124, 5)" in patched_cli,
              "cli apply missing cfg 124/5")
        check("(5120, 1792): (99," not in patched_cli,
              "cli apply inserted rejected slow cfg")
        check((os.stat(src_copy).st_mode & 0o777) == 0o640,
              "cli apply must preserve mode bits")
        r = _run(["--check"])
        check(r.returncode == 0, "cli --check should report patched (rc=0)")
        r = _run([])
        check(r.returncode == 0 and "skip" in r.stdout,
              "cli idempotent rerun did not skip")
        check(open(src_copy, encoding="utf-8").read() == patched_cli,
              "cli rerun modified file")
        # Upgrade via changed table.
        cfg2_path = os.path.join(td, "table2.json")
        with open(cfg2_path, "w", encoding="utf-8") as f:
            json.dump({
                "version": 1, "kind": "splitk_wide",
                "normal": {"M72": {"5120,1792": {
                    "cfg": 122, "split": 4, "base_cfg": 124, "base_split": 10,
                    "base_us": 25.0, "best_us": 19.0, "speedup": 1.3158,
                    "cos": 0.99999}}},
                "split": {}, "swiglu": {},
            }, f)
        r = subprocess.run(
            [sys.executable, me, "--overlays-dir", ov_dir,
             "--table-json", cfg2_path],
            capture_output=True, text=True,
        )
        check(r.returncode == 0 and "(5120, 1792): (122, 4)" in
              open(src_copy, encoding="utf-8").read(), "cli upgrade failed")
        r = _run(["--revert"])
        check(r.returncode == 0 and open(src_copy, encoding="utf-8").read() == orig,
              "cli revert did not restore original")
        check((os.stat(src_copy).st_mode & 0o777) == 0o640,
              "cli revert must preserve mode bits")
        r = _run(["--revert", "--check"])
        check(r.returncode == 0, "cli revert --check absent should return 0")
        # Malformed markers on CLI fail closed and leave source untouched.
        bad_path = os.path.join(ov_dir, "bad.py")
        bad_text = orig + "\n# <<< OPT_TP4_SPLITK_WIDE_TABLE_BEGIN\n"
        with open(bad_path, "w", encoding="utf-8") as f:
            f.write(bad_text)
        r = subprocess.run(
            [sys.executable, me, "--overlays-dir", ov_dir,
             "--table-json", cfg_path, "--src", bad_path],
            capture_output=True, text=True,
        )
        check(r.returncode != 0, "cli malformed marker should fail")
        check(open(bad_path, encoding="utf-8").read() == bad_text,
              "cli malformed marker modified source")

    if errors:
        print("[cpu-selftest] FAIL")
        for e in errors:
            print("  -", e)
        raise SystemExit(1)
    print(f"[cpu-selftest] PASS ({n[0]} checks)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--overlays-dir", default=str(DEFAULT_OVERLAYS))
    ap.add_argument("--src", default=None)
    ap.add_argument("--table-json", default="tp4_dense_splitk_wide.json")
    ap.add_argument("--output", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--cpu-selftest", action="store_true")
    args = ap.parse_args()

    src_path = args.src or os.path.join(args.overlays_dir, "dsv41_dense_mxfp8.py")
    if args.cpu_selftest:
        run_cpu_selftest(src_path)
        return 0
    with open(src_path, "r", encoding="utf-8") as f:
        text = f.read()
    if args.revert:
        new_text, status = revert_blocks(text)
        if args.check:
            print("REVERTED" if new_text is None else f"STILL-PATCHED ({status})")
            return 0 if new_text is None else 1
        if new_text is None:
            print("   skip   (already unpatched)")
            return 0
        if args.dry_run:
            print(f"   {status} (dry-run)")
            return 0
        _write_atomic(args.output or src_path, new_text)
        print(f"   {status}")
        return 0
    with open(args.table_json, "r", encoding="utf-8") as f:
        blob = json.load(f)
    clean, warnings = sanitize_rows(blob)
    for w in warnings:
        print("   warn  ", w)
    new_text, status = apply_blocks(text, clean)
    if args.check:
        print("OK" if new_text is None else f"NEEDS-PATCH ({status})")
        return 0 if new_text is None else 1
    if new_text is None:
        print("   skip   opt-tp4-splitk-wide (already current)")
        return 0
    if args.dry_run:
        print(f"   {status} (dry-run)")
        return 0
    _write_atomic(args.output or src_path, new_text)
    print(f"   {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
