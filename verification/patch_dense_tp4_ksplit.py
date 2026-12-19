#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track #2 patcher: insert sweep-verified TP=4 KSPLIT_NOBAR configs into
`dsv41_dense_mxfp8.py` behind `VLLM_OPT_TP4_KSPLIT_NOBAR` (default 1).

Consumes the JSON emitted by `sweep_dense_ksplit.py`. Only cells with an int
cfg, cos >= 0.99998 (and cos_ref when present) and speedup >= 1.015 are
inserted; everything else is dropped (fail-closed). Idempotent BEGIN/END
markers for `KSPLIT_NOBAR_M24/M32/M48/M64` lookup tables, the `select()` hook
and the `try_apply_swiglu` hook.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import py_compile
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OVERLAYS = REPO / "overlays" if (REPO / "overlays").is_dir() else REPO / "overlays-1214"
DEFAULT_SRC = str(DEFAULT_OVERLAYS / "dsv41_dense_mxfp8.py")
SPLIT_ONLY_SHAPES = {(1280, 12288): (8192, 4096)}
VALID_SPLIT_NOBAR_CFGS = {32, 38, 42, 48, 62, 82}
MIN_COS = 0.99998
MIN_SPEEDUP = 1.015

BEGIN_TABLES = "# <<< OPT_TP4_KSPLIT_TABLES_BEGIN"
END_TABLES = "# >>> OPT_TP4_KSPLIT_TABLES_END"
BEGIN_SELECT = "    # <<< OPT_TP4_KSPLIT_SELECT_BEGIN"
END_SELECT = "    # >>> OPT_TP4_KSPLIT_SELECT_END"
BEGIN_SWIGLU = "    # <<< OPT_TP4_KSPLIT_SWIGLU_BEGIN"
END_SWIGLU = "    # >>> OPT_TP4_KSPLIT_SWIGLU_END"

ANCHOR_TABLES = "def _sm_count(device: torch.device | None) -> int:"
ANCHOR_SELECT = '    if M <= 64 and os.environ.get("VLLM_DSV41_DENSE_KSPLIT_NOBAR", "0") == "1":'
ANCHOR_SWIGLU = "    half_n = size_n // 2"


def sanitize_rows(blob: dict) -> tuple[dict, list[str]]:
    warnings: list[str] = []
    normal = {"M24": {}, "M32": {}, "M48": {}, "M64": {}}
    for tier, cells in (blob.get("normal") or {}).items():
        if tier not in normal or not isinstance(cells, dict):
            continue
        for sk, row in cells.items():
            if not isinstance(row, dict):
                continue
            cfg = row.get("cfg")
            cos = float(row.get("cos", 0.0))
            cos_ref = float(row.get("cos_ref", cos))
            sp = float(row.get("speedup", 0.0))
            if not isinstance(cfg, int):
                warnings.append(f"normal {tier} {sk}: invalid cfg")
                continue
            if not (math.isfinite(cos) and math.isfinite(cos_ref)) or min(cos, cos_ref) < MIN_COS:
                warnings.append(f"normal {tier} {sk}: cos below {MIN_COS}")
                continue
            if sp < MIN_SPEEDUP:
                warnings.append(f"normal {tier} {sk}: speedup {sp} < {MIN_SPEEDUP}")
                continue
            try:
                k, n = (int(x) for x in str(sk).split(","))
            except Exception:
                warnings.append(f"normal {tier} {sk}: bad shape key")
                continue
            if (k, n) in SPLIT_ONLY_SHAPES and int(cfg) not in VALID_SPLIT_NOBAR_CFGS:
                warnings.append(
                    f"normal {tier} {sk}: cfg {cfg} not in VALID_SPLIT_NOBAR_CFGS"
                )
                continue
            normal[tier][(k, n)] = int(cfg)
    swiglu = blob.get("swiglu") or {}
    sw_out = {}
    for bucket, keys in {
        "8": ("M8", "M1", "M6"),
        "16": ("M16", "M12"),
        "24": ("M24",),
        "32": ("M32",),
        "48": ("M48",),
        "64": ("M64",),
    }.items():
        for key in keys:
            cells = swiglu.get(key) if isinstance(swiglu, dict) else None
            if not isinstance(cells, dict):
                continue
            row = cells.get("5120,1152")
            if not isinstance(row, dict):
                continue
            cfg = row.get("cfg")
            cos = float(row.get("cos", 0.0))
            sp = float(row.get("speedup", 0.0))
            if not isinstance(cfg, int):
                warnings.append(f"swiglu {key}: invalid cfg")
                continue
            if not math.isfinite(cos) or cos < MIN_COS:
                warnings.append(f"swiglu {key}: cos below {MIN_COS}")
                continue
            if sp < MIN_SPEEDUP:
                warnings.append(f"swiglu {key}: speedup {sp} < {MIN_SPEEDUP}")
                continue
            sw_out[int(bucket)] = int(cfg)
            break
    return {"normal": normal, "swiglu": sw_out}, warnings


def _fmt_dict(d: dict) -> str:
    if not d:
        return "{}"
    items = ", ".join(f"({k}, {n}): {c}" for (k, n), c in sorted(d.items()))
    return "{" + items + "}"


def render_tables(cfg: dict) -> str:
    n = cfg["normal"]
    sw_map = {int(k): int(v) for k, v in cfg["swiglu"].items()}
    lines = [
        BEGIN_TABLES,
        f"OPT_TP4_KSPLIT_M24 = {_fmt_dict(n['M24'])}",
        f"OPT_TP4_KSPLIT_M32 = {_fmt_dict(n['M32'])}",
        f"OPT_TP4_KSPLIT_M48 = {_fmt_dict(n['M48'])}",
        f"OPT_TP4_KSPLIT_M64 = {_fmt_dict(n['M64'])}",
        f"OPT_TP4_KSPLIT_SWIGLU = {sw_map!r}",
        "",
        "def _opt_tp4_ksplit_enabled() -> bool:",
        '    return os.environ.get("VLLM_OPT_TP4_KSPLIT_NOBAR", "1") == "1"',
        "",
        "def _opt_tp4_ksplit_lookup(M: int, K: int, N: int):",
        "    if not _opt_tp4_ksplit_enabled() or M <= 16 or M > 64:",
        "        return None",
        "    if M <= 24:",
        "        tbl = OPT_TP4_KSPLIT_M24",
        "    elif M <= 32:",
        "        tbl = OPT_TP4_KSPLIT_M32",
        "    elif M <= 48:",
        "        tbl = OPT_TP4_KSPLIT_M48",
        "    else:",
        "        tbl = OPT_TP4_KSPLIT_M64",
        "    return tbl.get((K, N))",
        "",
        "def _opt_tp4_ksplit_swiglu_lookup(M: int):",
        "    if not _opt_tp4_ksplit_enabled() or M < 1 or M > 64:",
        "        return None",
        "    if M <= 8:",
        "        bucket = 8",
        "    elif M <= 16:",
        "        bucket = 16",
        "    elif M <= 24:",
        "        bucket = 24",
        "    elif M <= 32:",
        "        bucket = 32",
        "    elif M <= 48:",
        "        bucket = 48",
        "    else:",
        "        bucket = 64",
        "    return OPT_TP4_KSPLIT_SWIGLU.get(bucket)",
        END_TABLES,
    ]
    return "\n".join(lines) + "\n"


SELECT_BLOCK = "\n".join([
    BEGIN_SELECT,
    "    if _opt_tp4_ksplit_enabled():",
    "        _tp4_kn = _opt_tp4_ksplit_lookup(M, K, N)",
    "        if _tp4_kn is not None and _ksplit_nobar_fits(_tp4_kn, N, sm_count):",
    '            return ("ksplit_nobar", _tp4_kn, 0)',
    END_SELECT,
]) + "\n"

SWIGLU_BLOCK = "\n".join([
    BEGIN_SWIGLU,
    "    if (",
    "        _opt_tp4_ksplit_enabled()",
    '        and size_k == 5120',
    '        and size_n == 1152',
    "    ):",
    "        _tp4_sw = _opt_tp4_ksplit_swiglu_lookup(M)",
    "        if (",
    "            _tp4_sw is not None",
    '            and hasattr(ops, "ksplit_nobarrier_swiglu")',
    "            and _ksplit_nobar_swiglu_fits(_tp4_sw, size_n, _sm_count(x2.device))",
    "        ):",
    "            _tp4_sw_out = torch.empty(M, size_n // 2, dtype=torch.bfloat16, device=x2.device)",
    '            ops.ksplit_nobarrier_swiglu(x2, w, s, _tp4_sw_out, part, _tp4_sw, float(limit))',
    "            return _tp4_sw_out.reshape(*x.shape[:-1], size_n // 2)",
    END_SWIGLU,
]) + "\n"


def _replace_or_insert(text: str, begin: str, end: str, anchor: str, block: str) -> tuple[str, bool]:
    b = text.find(begin)
    if b != -1:
        e = text.find(end, b)
        if e == -1:
            raise SystemExit(f"[FAIL] {begin} without end marker")
        eol = text.find("\n", e)
        eol = len(text) if eol == -1 else eol + 1
        line_start = text.rfind("\n", 0, b) + 1
        return text[:line_start] + block + text[eol:], (text[:line_start] + block + text[eol:]) != text
    if text.count(anchor) != 1:
        raise SystemExit(f"[FAIL] anchor for {begin} found {text.count(anchor)}x")
    idx = text.find(anchor)
    line_start = text.rfind("\n", 0, idx) + 1
    return text[:line_start] + block + text[line_start:], True


def apply_blocks(text: str, cfg: dict) -> tuple[str | None, str]:
    cur = text
    changed = []
    for name, (begin, end, anchor, block) in (
        ("tables", (BEGIN_TABLES, END_TABLES, ANCHOR_TABLES, render_tables(cfg))),
        ("select", (BEGIN_SELECT, END_SELECT, ANCHOR_SELECT, SELECT_BLOCK)),
        ("swiglu", (BEGIN_SWIGLU, END_SWIGLU, ANCHOR_SWIGLU, SWIGLU_BLOCK)),
    ):
        cur, ch = _replace_or_insert(cur, begin, end, anchor, block)
        if ch:
            changed.append(name)
    if not changed:
        return None, "up-to-date"
    return cur, "patched:" + ",".join(changed)


def revert_blocks(text: str) -> tuple[str | None, str]:
    cur = text
    removed = []
    for begin, end in ((BEGIN_TABLES, END_TABLES), (BEGIN_SELECT, END_SELECT),
                       (BEGIN_SWIGLU, END_SWIGLU)):
        b = cur.find(begin)
        if b == -1:
            continue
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
    with tempfile.TemporaryDirectory(prefix=".tp4ks_", dir=parent) as td:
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
            "M24": {(2048, 5120): 5, (576, 5120): 5},
            "M32": {(1280, 8192): 12},
            "M48": {(1280, 12288): 36},
            "M64": {(2048, 5120): 48, (5120, 1152): 39},
        },
        "swiglu": {8: 4, 16: 5, 24: 8, 32: 13},
    }


def run_cpu_selftest(src: str) -> None:
    errors = []
    n = [0]

    def check(cond, msg):
        n[0] += 1
        if not cond:
            errors.append(msg)

    with open(src, "r", encoding="utf-8") as f:
        orig_raw = f.read()
    # If overlays-1214/dsv41_dense_mxfp8.py is already patched (synced from live),
    # revert to the clean unpatched base before testing fresh apply + revert.
    rev_init, rev_init_st = revert_blocks(orig_raw)
    orig = rev_init if rev_init is not None else orig_raw
    cfg = _sample_cfg()
    patched, status = apply_blocks(orig, cfg)
    check(patched is not None and status.startswith("patched"), "apply failed")
    check("VLLM_OPT_TP4_KSPLIT_NOBAR" in patched, "env gate missing")
    if patched is not None:
        again, status2 = apply_blocks(patched, cfg)
        check(again is None and status2 == "up-to-date", "not idempotent")
        # Dry-run = apply to memory (no disk writes).
        rev, rs = revert_blocks(patched)
        check(rev == orig, f"revert mismatch (status={rs})")
        for marker in (BEGIN_TABLES, END_TABLES, BEGIN_SELECT, END_SELECT,
                       BEGIN_SWIGLU, END_SWIGLU):
            check(patched.count(marker) == 1, f"marker count {marker}")

        import torch
        with tempfile.TemporaryDirectory(prefix="tp4ks_test_") as td:
            # Minimal fake dispatch_table so the overlay imports standalone.
            with open(os.path.join(td, "dispatch_table.py"), "w") as f:
                f.write(
                    "RANGES = {(2048,5120): [(1,192)], (1280,8192): [(1,192)],"
                    " (1280,12288): [(1,192)], (576,5120): [(1,192)],"
                    " (5120,1152): [(1,192)]}\n"
                    "SPLITK_TIERS = {}\nSPLITK_WIDE_TIERS = {}\n"
                )
            p = os.path.join(td, "dsv41_dense_mxfp8.py")
            with open(p, "w") as f:
                f.write(patched)
            sys.path.insert(0, td)
            try:
                spec = importlib.util.spec_from_file_location("tp4ks_dense", p)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
            finally:
                sys.path.remove(td)
            os.environ.pop("VLLM_OPT_TP4_KSPLIT_NOBAR", None)
            check(mod.select(24, 2048, 5120, 122) == ("ksplit_nobar", 5, 0),
                  "select default-on M24 failed")
            check(mod.select(48, 1280, 12288, 122) == ("ksplit_nobar", 36, 0),
                  "select M48 failed")
            check(mod.select(16, 1280, 8192, 122) is None,
                  "M<=16 must pass through")
            os.environ["VLLM_OPT_TP4_KSPLIT_NOBAR"] = "0"
            check(mod.select(24, 2048, 5120, 122) is None,
                  "env gate off should disable")
            os.environ.pop("VLLM_OPT_TP4_KSPLIT_NOBAR", None)
            # SwiGLU hook with stubbed ops/scratch.
            seen = {}

            class FakeOps:
                def ksplit_nobarrier_swiglu(self, x, w, s, out, part, cfg, limit):
                    seen["cfg"] = cfg
                    seen["shape"] = tuple(out.shape)
                    return 0

            mod._ops = lambda: FakeOps()
            mod.scratch = lambda dev: (
                torch_empty(), torch_empty(), torch_empty()
            )
            layer = type("L", (), {})()
            layer._dense_mxfp8_ok = True
            layer.bias = None
            layer.gather_output = False
            layer.input_size_per_partition = 5120
            layer.output_size_per_partition = 1152
            layer.weight = torch_empty((320, 4608), torch.int32)
            layer.weight_scale = torch_empty((160, 1152), torch.uint8)
            x = torch_empty((24, 5120), torch.bfloat16)
            out = mod.try_apply_swiglu(x, layer, 0.0)
            check(seen.get("cfg") == 8 and seen.get("shape") == (24, 576),
                  f"swiglu hook failed: {seen}")
            out8 = mod.try_apply_swiglu(x[:8], layer, 0.0)
            check(seen.get("cfg") == 4 and seen.get("shape") == (8, 576),
                  f"swiglu M8 hook failed: {seen}")
            os.environ["VLLM_OPT_TP4_KSPLIT_NOBAR"] = "0"
            seen.clear()
            out2 = mod.try_apply_swiglu(x[:8], layer, 0.0)
            check(seen.get("cfg") == 0,
                  f"swiglu env gate off must keep baseline cfg 0: {seen}")

    # CLI smoke test on temp copy: dry-run / check / apply / idempotent / revert.
    import subprocess
    with tempfile.TemporaryDirectory(prefix="tp4ks_cli_") as td:
        src_copy = os.path.join(td, "dsv41_dense_mxfp8.py")
        with open(src_copy, "w", encoding="utf-8") as f:
            f.write(orig)
        cfg_path = os.path.join(td, "cfg.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump({
                "version": 1,
                "normal": {"M24": {"2048,5120": {
                    "cfg": 5, "us": 10.0, "base_us": 12.0,
                    "speedup": 1.2, "cos": 0.99999, "cos_ref": 0.99999}}},
                "swiglu": {},
                "rejected": {"normal": {"M32": {"1280,8192": {
                    "cfg": 99, "us": 12.0, "base_us": 12.0,
                    "speedup": 1.0, "cos": 0.99999, "cos_ref": 0.99999}}}},
            }, f)
        me = os.path.abspath(__file__)
        base = [sys.executable, me, "--src", src_copy, "--config-json", cfg_path]

        def _run(cli_args):
            return subprocess.run(base + cli_args, capture_output=True, text=True)

        r = _run(["--dry-run"])
        check(r.returncode == 0, f"cli dry-run rc={r.returncode}: {r.stderr}")
        check(open(src_copy).read() == orig, "cli dry-run modified file")
        r = _run(["--check"])
        check(r.returncode == 1, "cli --check should report unpatched (rc=1)")
        r = _run([])
        check(r.returncode == 0, f"cli apply rc={r.returncode}: {r.stderr}")
        patched_cli = open(src_copy).read()
        check(BEGIN_TABLES in patched_cli and BEGIN_SELECT in patched_cli and
              BEGIN_SWIGLU in patched_cli, "cli apply missing markers")
        check("(2048, 5120): 5" in patched_cli, "cli apply missing cfg 5")
        check("(1280, 8192): 99" not in patched_cli,
              "cli apply inserted rejected slow cfg")
        r = _run(["--check"])
        check(r.returncode == 0, "cli --check should report patched (rc=0)")
        r = _run([])
        check(r.returncode == 0 and "skip" in r.stdout,
              "cli idempotent rerun did not skip")
        check(open(src_copy).read() == patched_cli, "cli rerun modified file")
        r = _run(["--revert"])
        check(r.returncode == 0 and open(src_copy).read() == orig,
              "cli revert did not restore original")

    if errors:
        print("[cpu-selftest] FAIL")
        for e in errors:
            print("  -", e)
        raise SystemExit(1)
    print(f"[cpu-selftest] PASS ({n[0]} checks)")


def torch_empty(shape=None, dtype=None):
    import torch
    if shape is None:
        return torch.empty(1024, dtype=torch.float32)
    return torch.empty(shape, dtype=dtype)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config-json", default="tp4_dense_ksplit.json")
    ap.add_argument("--src", default=str(DEFAULT_OVERLAYS / "dsv41_dense_mxfp8.py"))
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
        _write_atomic(args.output or args.src, new_text)
        print(f"   {status}")
        return 0
    with open(args.config_json, "r", encoding="utf-8") as f:
        blob = json.load(f)
    clean, warnings = sanitize_rows(blob)
    for w in warnings:
        print("   warn  ", w)
    new_text, status = apply_blocks(text, clean)
    if args.check:
        print("OK" if new_text is None else f"NEEDS-PATCH ({status})")
        return 0 if new_text is None else 1
    if new_text is None:
        print("   skip   opt-tp4-ksplit (already current)")
        return 0
    if args.dry_run:
        print(f"   {status} (dry-run)")
        return 0
    _write_atomic(args.output or args.src, new_text)
    print(f"   {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
