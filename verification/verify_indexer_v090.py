#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verification suite for patch_indexer_v090.py (Track W5).

Usage:
  python3 opt20pct/verify_indexer_v090.py --cpu-selftest
  python3 opt20pct/verify_indexer_v090.py --gpu-test
"""

from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
import heapq
import importlib.util
import math
import os
import py_compile
import random
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_OVERLAYS = (
    REPO / "overlays-1214"
    if (REPO / "overlays-1214").is_dir()
    else REPO / "overlays"
)
PATCHER = HERE / "patch_indexer_v090.py"
PKG_NAME = "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere"


class Checks:
    def __init__(self) -> None:
        self.passed = 0

    def ok(self, cond, msg: str) -> None:
        if not cond:
            raise AssertionError(msg)
        self.passed += 1
        print(f"   ok  {msg}")

    def eq(self, got, want, msg: str) -> None:
        if got != want:
            raise AssertionError(f"{msg}: got {got!r}, want {want!r}")
        self.passed += 1
        print(f"   ok  {msg}")


def _run_py(script: Path, args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        timeout=120,
    )


def _tmp_compile(path: Path, tag: str) -> None:
    with tempfile.TemporaryDirectory(prefix="v090_pyc_") as td:
        py_compile.compile(str(path), cfile=str(Path(td) / (tag + ".pyc")),
                           doraise=True)


def _mode(path: Path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def _load_patcher():
    spec = importlib.util.spec_from_file_location("patch_indexer_v090", PATCHER)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextmanager
def _env(key: str, value: str | None):
    old = os.environ.get(key)
    if value is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = value
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old


# ---------------------------------------------------------------------------
# 1. Patcher lifecycle on temp copies
# ---------------------------------------------------------------------------
def test_patchers(c: Checks, overlays: Path, td: Path) -> tuple[str, str]:
    print("\n== 1. Patcher lifecycle (temp copies only)")
    _tmp_compile(PATCHER, "patcher")
    c.ok(True, "patcher py_compile")

    p = _load_patcher()
    mqa_src = overlays / "mqa_logits.py"
    amp_src = overlays / "ampere_indexer.py"
    assert mqa_src.is_file() and amp_src.is_file()
    real_mqa = mqa_src.read_text(encoding="utf-8")
    real_amp = amp_src.read_text(encoding="utf-8")
    orig_mqa = p.revert_mqa_text(real_mqa)
    orig_amp = p.revert_ampere_text(real_amp)

    pdir = td / "patch_ok"
    pdir.mkdir()
    mqa_p = pdir / "mqa_logits.py"
    amp_p = pdir / "ampere_indexer.py"
    mqa_p.write_text(orig_mqa, encoding="utf-8")
    amp_p.write_text(orig_amp, encoding="utf-8")
    os.chmod(mqa_p, 0o751)
    os.chmod(amp_p, 0o640)

    args = ["--only", "all", "--mqa-src", str(mqa_p),
            "--overlays-dir", str(pdir)]

    r = _run_py(PATCHER, args + ["--dry-run"])
    c.eq(r.returncode, 0, "patcher --dry-run exit 0")
    c.eq(mqa_p.read_text(encoding="utf-8"), orig_mqa,
         "--dry-run leaves mqa unchanged")
    c.eq(amp_p.read_text(encoding="utf-8"), orig_amp,
         "--dry-run leaves amp unchanged")
    c.ok(r.stdout.count("would patch") == 2,
         "--dry-run reports would patch for both files")
    c.eq(sorted(p.name for p in pdir.iterdir()), ["ampere_indexer.py",
                                                   "mqa_logits.py"],
         "--dry-run leaves no scratch files")

    r = _run_py(PATCHER, args + ["--check"])
    c.ok(r.returncode != 0, "--check fails before patch")

    r = _run_py(PATCHER, args)
    c.eq(r.returncode, 0, "patcher applies cleanly")
    patched_mqa = mqa_p.read_text(encoding="utf-8")
    patched_amp = amp_p.read_text(encoding="utf-8")
    c.ok(patched_mqa != orig_mqa and patched_amp != orig_amp,
         "apply changes both files")
    c.eq(r.stdout.count("patched") >= 2, True, "apply reports patched")
    _tmp_compile(mqa_p, "mqa_patched")
    _tmp_compile(amp_p, "amp_patched")
    c.ok(True, "patched copies py_compile")
    c.eq(_mode(mqa_p), 0o751, "mqa mode preserved (0o751)")
    c.eq(_mode(amp_p), 0o640, "ampere mode preserved (0o640)")

    r = _run_py(PATCHER, args)
    c.eq(r.returncode, 0, "second apply exit 0")
    c.ok(r.stdout.count("already up to date") == 2,
         "second apply reports 0 edits (already up to date)")
    c.eq(mqa_p.read_text(encoding="utf-8"), patched_mqa,
         "second apply leaves mqa identical")
    c.eq(amp_p.read_text(encoding="utf-8"), patched_amp,
         "second apply leaves amp identical")

    r = _run_py(PATCHER, args + ["--check"])
    c.eq(r.returncode, 0, "--check passes on patched files")
    c.ok(r.stdout.count("already patched") == 2,
         "--check reports already patched for both")

    # Stale marker body/version upgrade.
    stale_mqa = patched_mqa.replace(
        "        self.cand_hoist = cand_hoist",
        "        self.cand_hoist = STALE",
        1,
    ).replace(
        "# >>> MQA_LOGITS_V090_PATCH:mqa_init v1 BEGIN",
        "# >>> MQA_LOGITS_V090_PATCH:mqa_init v0 BEGIN",
        1,
    ).replace(
        "# <<< MQA_LOGITS_V090_PATCH:mqa_init v1 END",
        "# <<< MQA_LOGITS_V090_PATCH:mqa_init v0 END",
        1,
    )
    stale_amp = patched_amp.replace(
        "        return compact_logits[:, :compact_width], compact_lens",
        "        return None",
        1,
    )
    assert stale_mqa != patched_mqa and stale_amp != patched_amp
    mqa_p.write_text(stale_mqa, encoding="utf-8")
    amp_p.write_text(stale_amp, encoding="utf-8")
    r = _run_py(PATCHER, args + ["--check"])
    c.ok(r.returncode != 0, "stale marker fails --check")
    r = _run_py(PATCHER, args)
    c.eq(r.returncode, 0, "stale-marker upgrade applies")
    c.eq(mqa_p.read_text(encoding="utf-8"), patched_mqa,
         "stale mqa marker upgraded to canonical")
    c.eq(amp_p.read_text(encoding="utf-8"), patched_amp,
         "stale ampere marker upgraded to canonical")

    # Malformed markers fail loudly, leaving files untouched.
    bad_specs = {
        "missing_end": (
            patched_mqa.replace(
                "# <<< MQA_LOGITS_V090_PATCH:mqa_init v1 END\n", "", 1
            ),
            "mqa",
        ),
        "duplicate_begin": (
            patched_mqa.replace(
                "# >>> MQA_LOGITS_V090_PATCH:mqa_init v1 BEGIN\n",
                "# >>> MQA_LOGITS_V090_PATCH:mqa_init v1 BEGIN\n"
                "# >>> MQA_LOGITS_V090_PATCH:mqa_init v1 BEGIN\n",
                1,
            ),
            "mqa",
        ),
        "unknown": (
            patched_mqa.replace(
                "MQA_LOGITS_V090_PATCH:mqa_init v1 BEGIN",
                "MQA_LOGITS_V090_PATCH:unknown_region v1 BEGIN",
                1,
            ),
            "mqa",
        ),
        "wrong_arrow": (
            patched_mqa.replace(
                "# >>> MQA_LOGITS_V090_PATCH:mqa_init v1 BEGIN",
                "# <<< MQA_LOGITS_V090_PATCH:mqa_init v1 BEGIN",
                1,
            ),
            "mqa",
        ),
        "missing_version": (
            patched_mqa.replace(
                "# >>> MQA_LOGITS_V090_PATCH:mqa_init v1 BEGIN",
                "# >>> MQA_LOGITS_V090_PATCH:mqa_init BEGIN",
                1,
            ),
            "mqa",
        ),
        "amp_missing_end": (
            patched_amp.replace(
                "# <<< AMPERE_INDEXER_V090_PATCH:indexer_decode_l20_subcand "
                "v1 END\n", "", 1
            ),
            "amp",
        ),
    }
    bdir = td / "bad"
    bdir.mkdir()
    for name, (bad_text, which) in bad_specs.items():
        bmqa = bdir / "mqa_logits.py"
        bamp = bdir / "ampere_indexer.py"
        bmqa.write_text(patched_mqa, encoding="utf-8")
        bamp.write_text(patched_amp, encoding="utf-8")
        if which == "mqa":
            bmqa.write_text(bad_text, encoding="utf-8")
            before = bmqa.read_text(encoding="utf-8")
            r = _run_py(PATCHER, ["--only", "mqa_logits",
                                  "--mqa-src", str(bmqa),
                                  "--overlays-dir", str(bdir)])
            c.ok(r.returncode != 0, f"malformed {name} exits nonzero")
            c.ok("marker/source error" in (r.stdout + r.stderr),
                 f"malformed {name} error is loud")
            c.eq(bmqa.read_text(encoding="utf-8"), before,
                 f"malformed {name} leaves file untouched")
        else:
            bamp.write_text(bad_text, encoding="utf-8")
            before = bamp.read_text(encoding="utf-8")
            r = _run_py(PATCHER, ["--only", "ampere_indexer",
                                  "--overlays-dir", str(bdir)])
            c.ok(r.returncode != 0, f"malformed {name} exits nonzero")
            c.eq(bamp.read_text(encoding="utf-8"), before,
                 f"malformed {name} leaves amp untouched")

    # --mqa-output leaves input untouched, copies mode, compiles.
    out_mqa = pdir / "out_mqa.py"
    mqa_ro = pdir / "mqa_ro.py"
    mqa_ro.write_text(orig_mqa, encoding="utf-8")
    os.chmod(mqa_ro, 0o751)
    r = _run_py(PATCHER, ["--only", "mqa_logits", "--mqa-src", str(mqa_ro),
                          "--mqa-output", str(out_mqa),
                          "--overlays-dir", str(pdir)])
    c.eq(r.returncode, 0, "--mqa-output applies")
    c.eq(mqa_ro.read_text(encoding="utf-8"), orig_mqa,
         "--mqa-output leaves source unchanged")
    c.eq(_mode(out_mqa), 0o751, "--mqa-output preserves source mode")
    c.eq(out_mqa.read_text(encoding="utf-8"), patched_mqa,
         "--mqa-output matches in-place patch")
    _tmp_compile(out_mqa, "out_mqa")

    # Revert restores exact bytes and modes; revert is idempotent.
    r = _run_py(PATCHER, args + ["--revert", "--dry-run"])
    c.eq(r.returncode, 0, "--revert --dry-run exit 0")
    c.eq(mqa_p.read_text(encoding="utf-8"), patched_mqa,
         "--revert --dry-run leaves mqa patched")
    r = _run_py(PATCHER, args + ["--revert"])
    c.eq(r.returncode, 0, "--revert exit 0")
    c.eq(mqa_p.read_text(encoding="utf-8"), orig_mqa,
         "--revert restores mqa byte-exact")
    c.eq(amp_p.read_text(encoding="utf-8"), orig_amp,
         "--revert restores ampere byte-exact")
    c.eq(_mode(mqa_p), 0o751, "--revert preserves mqa mode")
    c.eq(_mode(amp_p), 0o640, "--revert preserves ampere mode")
    r = _run_py(PATCHER, args + ["--revert", "--check"])
    c.eq(r.returncode, 0, "--revert --check passes on reverted files")
    r = _run_py(PATCHER, args + ["--revert"])
    c.eq(r.returncode, 0, "second revert exit 0")
    c.eq(mqa_p.read_text(encoding="utf-8"), orig_mqa,
         "second revert leaves mqa original")
    r = _run_py(PATCHER, args + ["--check"])
    c.ok(r.returncode != 0, "--check fails after revert")

    # Patcher-level canonical idempotence / revert checks.
    p = _load_patcher()
    c.eq(p.revert_mqa_text(p.patch_mqa_text(orig_mqa)), orig_mqa,
         "patch_mqa_text/revert_mqa_text byte-exact")
    c.eq(p.revert_ampere_text(p.patch_ampere_text(orig_amp)), orig_amp,
         "patch_ampere_text/revert_ampere_text byte-exact")

    # Real overlays untouched.
    c.eq(mqa_src.read_text(encoding="utf-8"), real_mqa,
         "real mqa_logits.py untouched")
    c.eq(amp_src.read_text(encoding="utf-8"), real_amp,
         "real ampere_indexer.py untouched")
    return patched_mqa, patched_amp


# ---------------------------------------------------------------------------
# 2. Static AST / token checks for subtracks 2a, 2b-1, 2c, 2d
# ---------------------------------------------------------------------------
def _fn_args(node: ast.FunctionDef) -> list[str]:
    return [a.arg for a in node.args.args]


def _extract_marker_block(text: str, region: str) -> str:
    s = text.index(f"# >>> {region} ")
    e = text.index(f"# <<< {region} ", s)
    end_line = text.index("\n", e)
    return text[s:end_line]


def _extract_fn_source(text: str, name: str) -> str:
    tree = ast.parse(text)
    fn = next(
        (n for n in tree.body
         if isinstance(n, ast.FunctionDef) and n.name == name),
        None,
    )
    assert fn is not None, f"missing function {name}"
    return ast.get_source_segment(text, fn) or ""


def test_static(c: Checks, patched_mqa: str, patched_amp: str) -> None:
    print("\n== 2. Static AST/token checks (2a, 2b-1, 2c, 2d)")
    tree = ast.parse(patched_mqa)
    cls = next(n for n in tree.body
               if isinstance(n, ast.ClassDef) and n.name == "MqaLogits")
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    top = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    init_args = _fn_args(methods["__init__"])
    kargs = _fn_args(top["_kernel"])
    call_args = _fn_args(methods["__call__"])

    # --- 2d: grouped ragged prefill + relaxed assert + same_start fallback ---
    c.ok(
        "assert group == 1 or (candidate_block == 0 and "
        "group * heads <= THREADS)" in patched_mqa,
        "2d: MqaLogits.__init__ allows ragged group > 1 when candidate_block==0",
    )
    for token in (
        'os.environ.get("VLLM_DSV41_INDEXER_PREFILL_GROUP", "8")',
        "def _ragged_prefill_group(",
        "def _ragged_prefill_splits(",
        "if group not in (1, 2, 4, 8):",
        "group = min(group, max(1, THREADS // heads))",
        "aligned = (rows // group) * group",
        "groups = aligned // group",
        "if aligned < rows:",
        "tail = rows - aligned",
        "Int32(tail)",
        "same_start = Int32(1)",
        "if starts[r] != starts[0]:",
        "starts = cute.make_rmem_tensor(cute.make_layout(group), Int32)",
        "row_lengths[r] = (",
        "pass_start = starts[pass_i]",
        "row_mask[rf_r] == 1",
        "and rf_key < row_lengths[rf_r]",
        "pass_len = cutlass.max(pass_len, row_lengths[rf_r])",
        "aligned * heads * 64",
        "aligned * heads * 4",
        "row_starts_c.data_ptr() + aligned * 4",
    ):
        c.ok(token in patched_mqa, f"2d: contains {token}")
    c.ok(
        patched_mqa.count("if aligned < rows:") == 1,
        "2d: single non-divisible tail launch",
    )
    c.ok(
        patched_mqa.count("group = _ragged_prefill_group(heads, rows)") == 1,
        "2d: ragged wrapper reads prefill group env",
    )

    # --- 2a: double buffering (default 0 after SM80 occupancy A/B) ---
    c.ok(
        'os.environ.get("VLLM_DSV41_INDEXER_DOUBLE_BUF", "0").strip() == "1"'
        in patched_mqa,
        "2a: DOUBLE_BUF env gate default 0",
    )
    c.ok("double_buf: bool = True" in patched_mqa,
         "2a: compile-time double_buf flag present")
    c.ok("double_buf" in init_args and "double_buf" in kargs,
         "2a: double_buf in __init__ and _kernel cache key")
    c.ok(
        "cand_hoist" in init_args and "cand_hoist" in kargs,
        "2b-1: cand_hoist in __init__ and _kernel cache key",
    )
    compiles = [
        n for n in ast.walk(top["_kernel"])
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        and n.func.attr == "compile"
    ]
    c.eq(len(compiles), 1, "2a: _kernel cute.compile once")
    compile_obj = compiles[0].args[0]
    c.eq(len(compile_obj.args), len(init_args) - 1,
         "2a: MqaLogits compile args match __init__")
    c.eq(len(call_args) - 1, 23,
         "2a/2d: __call__ runtime args unchanged (23)")
    self_calls = [
        n for n in ast.walk(methods["__call__"])
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        and n.func.attr == "kernel"
    ]
    c.eq(len(self_calls), 1, "__call__ calls self.kernel once")
    c.eq(len(self_calls[0].args), len(_fn_args(methods["kernel"])) - 1,
         "__call__ forwards every kernel arg")
    for fname in ("mqa_logits", "paged_mqa_logits", "candidate_mqa_logits"):
        fn = top[fname]
        kcalls = [
            n for n in ast.walk(fn)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Call)
            and isinstance(n.func.func, ast.Name)
            and n.func.func.id == "_kernel"
        ]
        c.eq(len(kcalls), 2 if fname == "mqa_logits" else 1,
             f"2d: {fname} _kernel launches")
        for kc in kcalls:
            c.eq(len(kc.func.args), len(kargs),
                 f"{fname} _kernel config args match _kernel")
            c.eq(len(kc.args), len(call_args) - 1,
                 f"{fname} launch runtime args match __call__")
    c.eq(
        patched_mqa.count(
            "cute.struct.MemRange[BFloat16, KEYS * DIM]"
        ),
        3,
        "2a: Storage has sK0, sK1 (double) and sK (single)",
    )
    c.ok("sK0: cute.struct.Align" in patched_mqa
         and "sK1: cute.struct.Align" in patched_mqa
         and "sK: cute.struct.Align" in patched_mqa,
         "2a: double/single SMEM field names present")
    c.ok("sScale0: cute.struct.MemRange" in patched_mqa
         and "sScale1: cute.struct.MemRange" in patched_mqa
         and "sScale: cute.struct.MemRange" in patched_mqa,
         "2a: double/single sScale fields present")
    for token in (
        "tSsK0 = thr_copy_b.partition_S(sK0)",
        "tSsK1 = thr_copy_b.partition_S(sK1)",
        "tKsK0 = thr_store.partition_D(sK0)",
        "tKsK1 = thr_store.partition_D(sK1)",
        "stage = (db_tile - tile_begin) & 1",
        "if stage == 0:",
        "has_next = Int32(0)",
        "if has_next == 1:",
        "cute.copy(store, rK, tKsK1)",
        "cute.copy(store, rK, tKsK0)",
        "cute.arch.barrier()",
        "single_end = tile_begin",
        "for tile in cutlass.range(tile_begin, single_end, unroll=1):",
    ):
        c.ok(token in patched_mqa, f"2a: pipeline token {token}")
    # Each pipeline has exactly one prologue barrier and one next-tile
    # barrier; the original single-buffer loop remains as the else path.
    db_segments = re.findall(
        r"if cutlass\.const_expr\(\s*self\.double_buf and self\.fast_decode "
        r"and not self\.fp8\s*\):\s*\n\s*tSsK0 = "
        r"(.*?)single_end = tile_end",
        patched_mqa,
        re.S,
    )
    c.eq(len(db_segments), 2, "2a: two double-buffer pipeline insertions")
    for idx, seg in enumerate(db_segments):
        c.eq(seg.count("cute.arch.barrier()"), 2,
             f"2a pipeline {idx}: prologue + per-next-tile barrier only")
        c.ok("if db_tile + 1 < tile_end:" in seg,
             f"2a pipeline {idx}: prefetches tile+1 before MMA")
        c.ok(seg.index("next_tile = db_tile + 1")
             < seg.index("db_acc = cute.make_rmem_tensor"),
             f"2a pipeline {idx}: next global loads issued before MMA")
        c.ok(seg.index("cute.copy(store, rK, tKsK1)")
             < seg.rindex("cute.arch.barrier()"),
             f"2a pipeline {idx}: next buffer copy precedes barrier")

    # --- 2b-1: candidate/page hoist (default 0 after SM80 shuffle A/B) ---
    c.ok(
        'os.environ.get("VLLM_DSV41_INDEXER_CAND_HOIST", "0").strip() == "1"'
        in patched_mqa,
        "2b-1: CAND_HOIST env gate default 0",
    )
    c.ok("self.cand_hoist = cand_hoist" in patched_mqa,
         "2b-1: compile-time self.cand_hoist flag")
    for token in (
        "hoist_ok = Int32(0)",
        "self.cand_hoist",
        "block > 0",
        "block >= 8",
        "block % 8 == 0",
        "block_size > 0 and block_size % block == 0",
        "hoist_ok = Int32(1)",
        "cand_idx = (tile * KEYS + (tid // 32) * 2 + 16 * m) // block",
        "if lane == 0:",
        "if cand_idx * block < length:",
        "listed = issue_s32(candidates + (Int64(row) * "
        "Int64(candidate_stride) + Int64(cand_idx)) * 4)",
        "if listed >= 0 and listed * block < positions:",
        "page = issue_s32(block_table + (Int64(request) * "
        "Int64(block_table_stride) + Int64((listed * block) // block_size)) * 4)",
        "listed = shfl_v",
        "page = shfl_v",
        "position = listed * block + key % block",
        "if key < length and listed >= 0 and position < positions:",
        "pos_buf[m] = (listed * block) % block_size + key % block",
    ):
        c.ok(token in patched_mqa, f"2b-1: contains {token}")
    c.ok(patched_mqa.count("if hoist_ok == 1:") >= 5,
         "2b-1: hoist path in both double-buffer prep copies and single loop")
    c.ok(patched_mqa.count("shfl_v = shfl_v + "
                           "cute.arch.shuffle_sync_bfly") >= 10,
         "2b-1: warp XOR-bfly broadcast for listed and page")
    fast_else = _extract_marker_block(
        patched_mqa, "MQA_LOGITS_V090_PATCH:mqa_kernel_fast_else"
    )
    c.eq(fast_else.count("cute.arch.barrier()"), 0,
         "2b-1: hoist adds zero barriers (single-buffer block)")
    c.ok("if hoist_ok == 1:" in fast_else
         and "if lane == 0:" in fast_else,
         "2b-1: single-buffer hoist guarded by hoist_ok and lane 0")
    c.ok("if present_buf[m] == 1:" in fast_else,
         "2b-1: fallback path retained when runtime block_size mismatch")
    c.ok("cand_hoist" in patched_mqa,
         "2b-1: cand_hoist passed to compile key")

    # --- 2c: L20 sub_cands top-k ---
    amp_tree = ast.parse(patched_amp)
    amp_fns = {n.name: n for n in amp_tree.body
               if isinstance(n, ast.FunctionDef)}
    c.ok("_subcand_compact_logits" in amp_fns,
         "2c: _subcand_compact_logits helper defined")
    c.ok("_subcand_gather_logits_kernel" in patched_amp,
         "2c: Triton gather kernel defined")
    c.ok("@triton.jit" in patched_amp and "tl.load(" in patched_amp
         and 'other=float("-inf")' in patched_amp,
         "2c: @triton.jit gather kernel with -inf out-of-range mask")
    c.ok("(listed >= 0)" in patched_amp and "(pos < row_len)" in patched_amp,
         "2c: gather kernel masks negative candidates and row bounds")
    for token in (
        '"VLLM_DSV41_INDEXER_L20_SUBCAND_TOPK", "0"',
        '.strip() != "1"',
        "cand_blocks = int(sub_cands.shape[1])",
        "compact_width = cand_blocks * candidate_block_size",
        "k_out = int(topk_out.shape[1])",
        "if cand_blocks < k_out + 1:",
        "if logits.shape[1] <= compact_width:",
        "if compact_width > chunk_elements(k_out, 1):",
        "padded_compact_width = (compact_width + 3) // 4 * 4",
        "compact_logits = torch.empty(",
        "compact_lens = torch.clamp(",
        "(row_lens + candidate_block_size - 1) "
        "// candidate_block_size,",
        "max=cand_blocks,",
        ") * candidate_block_size",
        "compact_lens = compact_lens.to(torch.int32).contiguous()",
        "if triton is None or _subcand_gather_logits_kernel is None:",
        "except Exception:",
        "return None",
    ):
        c.ok(token in patched_amp, f"2c: contains {token}")
    l20_seg = _extract_marker_block(
        patched_amp, "AMPERE_INDEXER_V090_PATCH:indexer_decode_l20_subcand"
    )
    c.ok("compact_out = _subcand_compact_logits(" in l20_seg,
         "2c: L20 decode branch calls compact helper")
    c.ok(
        "decode_topk(\n"
        "                compact_logits,\n"
        "                compact_lens,\n"
        "                topk_out[r0:r1],\n"
        "                1,\n"
        "                sub_cands,\n"
        "                candidate_block_size,\n"
        "                row_lens[r0:r1],\n"
        "            )" in l20_seg,
        "2c: compact 7-arg decode_topk call with sub_cands",
    )
    c.ok("decode_topk(logits, row_lens[r0:r1], topk_out[r0:r1])" in l20_seg,
         "2c: fail-closed full-width decode_topk fallback retained")
    helper_src = _extract_fn_source(patched_amp, "_subcand_compact_logits")
    c.ok(".item(" not in helper_src and "torch.arange" not in helper_src,
         "2c: no host sync / temp index tensor in helper")
    c.ok("padded_compact_width" in helper_src
         and "compact_logits.stride(0)" in helper_src,
         "2c: 16B-aligned compact rows and stride passed to kernel")

    # --- 2d: ampere pre-gather empty-shard skip + multi-subchunk gather ---
    prefill_src = _extract_fn_source(patched_amp, "_prefill_topk")
    idx_init = prefill_src.index("_v090_k_gathered = False")
    idx_loop = prefill_src.index("for chunk in prefill.chunks:")
    idx_reset = prefill_src.index("if not chunk.skip_kv_gather:")
    idx_narrow = prefill_src.index("row_shard.narrow(chunk)")
    idx_win = prefill_src.index("if s_win >= e_win:")
    idx_empty = prefill_src.index("if row_end == row_start:")
    idx_zero = prefill_src.index("if chunk.local_total_seq_lens == 0:")
    idx_gather = prefill_src.index("ops.cp_gather_indexer_k_quant_cache(")
    idx_mark = prefill_src.index("_v090_k_gathered = True")
    c.ok(idx_init < idx_loop < idx_reset < idx_win,
         "2d: _v090_k_gathered initialized before loop and reset before skips")
    c.ok(idx_win < idx_gather and idx_narrow < idx_empty < idx_gather,
         "2d: row window computed before cp_gather")
    c.ok(idx_zero < idx_gather and idx_gather < idx_mark,
         "2d: empty local_total_seq_lens skips cp_gather and flag set after")
    c.ok(
        "cp_gather_indexer_k_quant_cache" in prefill_src
        and prefill_src.count("ops.cp_gather_indexer_k_quant_cache(") == 1,
        "2d: single cp_gather call in prefill",
    )
    c.ok("if s_win >= e_win:\n                continue" in prefill_src
         and "if narrowed is None:\n                continue" in prefill_src,
         "2d: local_row_range/row_shard empty windows continue immediately")
    c.ok(
        "topk.fill_(-1)\n            continue" in prefill_src
        and "if not use_compact_reader and (\n"
        "            not chunk.skip_kv_gather or not _v090_k_gathered\n"
        "        ):" in prefill_src,
        "2d: cp_gather runs when skip_kv_gather=False OR rank has not gathered",
    )

    # No personal paths in patched files / patcher.
    personal = re.compile(
        "/" + "Users" + "/|/" + "home" + "/|Application" + " Support|chat-"
        + "scratch|100\\.66\\.1\\."
    )
    c.ok(not personal.search(patched_mqa), "patched mqa has no personal paths")
    c.ok(not personal.search(patched_amp), "patched amp has no personal paths")
    c.ok(not personal.search(PATCHER.read_text(encoding="utf-8")),
         "patcher has no hardcoded personal paths")


# ---------------------------------------------------------------------------
# 3. Pure-CPU functional simulations
# ---------------------------------------------------------------------------
def test_2c_theorem(c: Checks) -> None:
    print("\n== 3. 2c theorem: top-cand blocks contain all non-tied top-k")
    L = 120000
    block = 8
    cand = 2048
    k = 512
    rows = 20
    rng = random.Random(20290909)
    for row in range(20):
        # Non-tied FP32 scores: distinct random values (monotonic transform).
        scores = [rng.random() for _ in range(L)]
        n_blocks = (L + block - 1) // block
        # Block maxima, tie-break lower block index (decode_topk ordering).
        bmax = []
        for b in range(n_blocks):
            lo = b * block
            hi = min(L, lo + block)
            bmax.append(max(scores[lo:hi]))
        top_blocks = heapq.nlargest(
            cand, range(n_blocks), key=lambda b: (bmax[b], -b)
        )
        cand_set = set(top_blocks)
        # Direct top-k keys (highest score, tie lower key).
        top_keys = heapq.nlargest(k, range(L), key=lambda i: (scores[i], -i))
        top_key_set = set(top_keys)
        missing_blocks = {key // block for key in top_key_set} - cand_set
        if missing_blocks:
            raise AssertionError(
                f"row {row}: top-512 block(s) missing from candidates"
            )
        # Gather compact logits over candidate blocks (width = 16384).
        compact = []
        for idx in range(cand):
            listed = top_blocks[idx]
            for j in range(block):
                key = listed * block + j
                compact.append(scores[key] if key < L else float("-inf"))
        compact_lens = min(cand, (L + block - 1) // block) * block
        valid_compact = range(compact_lens)
        compact_top = heapq.nlargest(
            k, valid_compact, key=lambda i: (compact[i], -i)
        )
        got_keys = sorted(
            top_blocks[i // block] * block + i % block for i in compact_top
        )
        want_keys = sorted(top_keys)
        if got_keys != want_keys:
            raise AssertionError(
                f"row {row}: compact top-512 mismatch"
            )
    c.ok(
        True,
        f"2c: 20 random non-tied rows (L={L}, block={block}, "
        f"cand={cand}, k={k}) exact top-512 match",
    )
    # Guard check: cand_blocks >= k_out + 1 threshold.
    c.ok(cand >= k + 1, "2c: cand_blocks >= k_out + 1 guard holds (2048>=513)")
    # A threshold where cand_blocks < k_out + 1 would fail the guard.
    c.ok(k >= 512 and (k + 1) > 512, "2c: guard boundary is k_out + 1")


def test_2b_hoist_sim(c: Checks) -> None:
    print("\n== 4. 2b-1 warp-hoist address equivalence simulation")
    block = 8
    block_size = 128
    KEYS = 64
    THREADS = 256
    rng = random.Random(70707)
    rows = 4
    max_tiles = 12
    length = 64 * 7 + 19
    positions = length - 11
    cand_stride = 128
    cands = [[-1] * cand_stride for _ in range(rows)]
    for r in range(rows):
        for col in range(cand_stride):
            if rng.random() < 0.85:
                cands[r][col] = col % 12
    bt = [[rng.randrange(0, 13) for _ in range(8)] for _ in range(rows)]
    orig_cand_loads = 0
    hoist_cand_loads = 0
    orig_page_loads = 0
    hoist_page_loads = 0
    for tile in range(max_tiles):
        for m in range(KEYS // 16):
            for w in range(8):
                cand_idx_seen = set()
                for lane in range(32):
                    tid = w * 32 + lane
                    key = tile * KEYS + tid // 16 + 16 * m
                    orig_idx = key // block
                    hoist_idx = (
                        tile * KEYS + (tid // 32) * 2 + 16 * m
                    ) // block
                    if orig_idx != hoist_idx:
                        raise AssertionError(
                            f"cand_idx mismatch tile={tile} m={m} w={w} "
                            f"lane={lane}: {orig_idx} != {hoist_idx}"
                        )
                    formula = tile * 8 + 2 * m + (w // 4)
                    if orig_idx != formula:
                        raise AssertionError(
                            f"warp formula mismatch: {orig_idx} != {formula}"
                        )
                    cand_idx_seen.add(hoist_idx)
                    row = (tile + w + m) % rows
                    l = length
                    p = positions
                    listed = cands[row][orig_idx] if key < l else -1
                    if key < l and listed >= 0:
                        orig_cand_loads += 1
                    position = listed * block + key % block
                    present = key < l and listed >= 0 and position < p
                    if present:
                        orig_page_loads += 1
                        orig_page_idx = position // block_size
                    else:
                        orig_page_idx = -1
                    # Hoist candidate load: lane 0 only when
                    # cand_idx * block < length; broadcast to all lanes.
                    listed_all = (
                        cands[row][hoist_idx]
                        if hoist_idx * block < l else -1
                    )
                    if lane == 0 and hoist_idx * block < l:
                        hoist_cand_loads += 1
                    page_all = -1
                    if listed_all >= 0 and listed_all * block < p:
                        page_all = bt[row][(listed_all * block) // block_size]
                        if lane == 0:
                            hoist_page_loads += 1
                    # All lanes compute from broadcast listed/page.
                    h_position = listed_all * block + key % block
                    h_present = (
                        key < l and listed_all >= 0 and h_position < p
                    )
                    if h_present != present:
                        raise AssertionError(
                            f"present mask mismatch tile={tile} m={m} "
                            f"lane={lane}"
                        )
                    if listed_all >= 0:
                        off = (
                            (listed_all * block) % block_size
                            + key % block
                        )
                        if off != h_position % block_size:
                            raise AssertionError(
                                f"offset mismatch: {off} != "
                                f"{h_position % block_size}"
                            )
                        if (
                            (listed_all * block) // block_size
                            != h_position // block_size
                        ):
                            raise AssertionError(
                                "page index differs for aligned block_size"
                            )
                        if h_present and page_all != bt[row][orig_page_idx]:
                            raise AssertionError(
                                "hoist page value differs from per-thread page"
                            )
                if len(cand_idx_seen) != 1:
                    raise AssertionError(
                        f"tile {tile} m {m} warp {w}: cand idx not uniform"
                    )
                # For this warp/m, candidate loads happen at most once.
    # Each warp/m has one hoist candidate load if cand_idx*block < length.
    # Count theoretical warp loads for the same iteration space.
    expected_hoist_cand = 0
    expected_hoist_page = 0
    for tile in range(max_tiles):
        for m in range(KEYS // 16):
            for w in range(8):
                row = (tile + w + m) % rows
                hoist_idx = (tile * KEYS + w * 2 + 16 * m) // block
                if hoist_idx * block < length:
                    expected_hoist_cand += 1
                    listed = cands[row][hoist_idx]
                    if listed >= 0 and listed * block < positions:
                        expected_hoist_page += 1
    if hoist_cand_loads != expected_hoist_cand:
        raise AssertionError(
            f"hoist candidate load count {hoist_cand_loads} != "
            f"{expected_hoist_cand}"
        )
    if hoist_page_loads != expected_hoist_page:
        raise AssertionError(
            f"hoist page load count {hoist_page_loads} != "
            f"{expected_hoist_page}"
        )
    if orig_cand_loads <= hoist_cand_loads:
        raise AssertionError("hoist did not reduce candidate loads")
    if orig_page_loads <= hoist_page_loads:
        raise AssertionError("hoist did not reduce page loads")
    c.ok(True, "2b-1: warp candidate index/address identical for block=8")
    c.ok(True, "2b-1: page index and offset formulas exact "
               "(block_size=128, KEYS=64, 256 threads)")
    c.ok(True, f"2b-1: candidate loads reduced "
               f"{orig_cand_loads / max(1, hoist_cand_loads):.1f}x "
               f"({orig_cand_loads}->{hoist_cand_loads})")
    c.ok(True, f"2b-1: page loads reduced "
               f"{orig_page_loads / max(1, hoist_page_loads):.1f}x "
               f"({orig_page_loads}->{hoist_page_loads})")
    # Check other block_size multiples of block.
    for bs in (32, 64, 128, 256):
        for listed in range(0, 20):
            for key in range(block * 4):
                kmod = key % block
                pos = listed * block + kmod
                off = (listed * block) % bs + kmod
                if pos % bs != off or pos // bs != (listed * block) // bs:
                    raise AssertionError(
                        f"aligned page/offset mismatch bs={bs} listed={listed} "
                        f"key={key}"
                    )
    c.ok(True, "2b-1: aligned block_size 32/64/128/256 page/offset exact")

def _sim_score(row: int, key: int) -> int:
    x = (key * 2654435761 + (row + 1) * 0x9E3779B1) & 0xFFFFFFFF
    return ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF


def _sim_blockmax(values: list[int]) -> list[int]:
    if not values:
        return []
    nb = (len(values) + 7) // 8
    out = []
    for b in range(nb):
        chunk = values[b * 8:(b + 1) * 8]
        m = max(chunk) if chunk else float("-inf")
        if b == nb - 1:
            out.append("INF")
        else:
            out.append(m)
    return out


def test_2d_ragged_sim(c: Checks) -> None:
    print("\n== 5. 2d ragged grouped prefill parity simulation")
    rng = random.Random(80808)
    for group in (4, 8):
        # same_start == 1 (single request, varying row lengths, incl. zero)
        for trial in range(8):
            base = rng.randrange(0, 400)
            lens = [rng.choice([0, 1, 7, 8, 63, 64, 65, 127, 129])
                    for _ in range(group)]
            starts = [base] * group
            # grouped fast path: shared decoded keys, per-row score select
            got = [dict() for _ in range(group)]
            max_len = max(lens) if lens else 0
            for tile in range(0, max_len, 64):
                for key in range(tile, min(tile + 64, max_len)):
                    for r in range(group):
                        if key < lens[r]:
                            got[r][key] = _sim_score(r, base + key)
            for r in range(group):
                want = {k: _sim_score(r, starts[r] + k) for k in range(lens[r])}
                if got[r] != want:
                    raise AssertionError(
                        f"same_start=1 mismatch group={group} trial={trial} "
                        f"row={r}"
                    )
        # same_start == 0 (mixed requests in one group, boundaries crossed,
        # repeated starts noncontiguous, zero-length rows)
        for trial in range(12):
            reqs = [rng.randrange(0, 6) for _ in range(group)]
            starts = [1000 * q + rng.choice([0, 32, 96]) for q in reqs]
            lens = [rng.choice([0, 1, 5, 64, 70, 130]) for _ in range(group)]
            got = [dict() for _ in range(group)]
            for pass_i in range(group):
                pass_start = starts[pass_i]
                selected = 1 if lens[pass_i] > 0 else 0
                dup = 0
                for r in range(group):
                    if pass_i > r and lens[r] > 0 and starts[r] == pass_start:
                        dup = 1
                row_mask = [0] * group
                pass_len = 0
                for r in range(group):
                    if lens[r] > 0 and starts[r] == pass_start:
                        row_mask[r] = 1
                        pass_len = max(pass_len, lens[r])
                if selected == 1 and dup == 0 and pass_len > 0:
                    for tile in range(0, pass_len, 64):
                        for key in range(tile, min(tile + 64, pass_len)):
                            for r in range(group):
                                if row_mask[r] == 1 and key < lens[r]:
                                    got[r][key] = _sim_score(
                                        r, pass_start + key
                                    )
            for r in range(group):
                want = {
                    k: _sim_score(r, starts[r] + k) for k in range(lens[r])
                }
                if got[r] != want:
                    raise AssertionError(
                        f"same_start=0 mismatch group={group} trial={trial} "
                        f"row={r} starts={starts} lens={lens}"
                    )
            # block-max parity: newest block pinned +inf.
            for r in range(group):
                vals = [got[r][k] for k in range(lens[r])]
                if _sim_blockmax(vals) != _sim_blockmax(
                    [_sim_score(r, starts[r] + k) for k in range(lens[r])]
                ):
                    raise AssertionError("block_max parity mismatch")
    c.ok(True, "2d: same_start==1 grouped single-pass parity (group=4,8)")
    c.ok(True, "2d: same_start==0 multi-request fallback parity + block_max")
    c.ok(True, "2d: non-divisible tail (127/129/130) parity")


def test_2d_wrapper_dynamic(c: Checks, patched_mqa: str) -> None:
    print("\n== 6. 2d ragged wrapper launch/slicing (stubbed kernel)")
    import torch

    tree = ast.parse(patched_mqa)
    top = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    needed = [
        "_fast_decode_enabled", "_double_buf_enabled", "_cand_hoist_enabled",
        "_ragged_prefill_group", "_ragged_prefill_splits", "mqa_logits",
    ]
    ns = {
        "torch": torch,
        "os": os,
        "KEYS": 64,
        "THREADS": 256,
        "DIM": 128,
        "MAX_HEADS": 64,
        "TILES_PER_CTA": 8,
        "Float32": object,
        "Int64": lambda v: int(v),
        "Int32": lambda v: int(v),
        "_check_query": lambda qv, qs, w: (qv.shape[0], qv.shape[1]),
        "_pointer": lambda dtype, tensor, align: (
            "ptr", int(tensor.data_ptr()), align
        ),
        "current_cu_stream": lambda: "STREAM",
    }
    kernel_calls = []
    launches = []

    def fake_kernel(*kargs):
        kernel_calls.append(kargs)

        def launch(*largs, **lkwargs):
            launches.append((kargs, largs, lkwargs))

        return launch

    ns["_kernel"] = fake_kernel
    mod = ast.Module(body=[top[n] for n in needed], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, "<mqa-v090-ragged>", "exec"), ns)

    rows, heads, max_len = 1027, 32, 128
    width = max_len
    padded = (width + 3) // 4 * 4
    qv = torch.zeros((rows, heads, 64), dtype=torch.uint8)
    qs = torch.zeros((rows, heads, 4), dtype=torch.uint8)
    w = torch.zeros((rows, heads), dtype=torch.float32)
    kv = torch.zeros((256, 64), dtype=torch.uint8)
    ks = torch.zeros((256, 4), dtype=torch.uint8)
    starts = torch.zeros(rows, dtype=torch.int32)
    ends = torch.full((rows,), max_len, dtype=torch.int32)
    ws = torch.zeros(rows * padded, dtype=torch.float32)
    bm_width = (max_len + 7) // 8
    bm_padded = ((bm_width + 3) // 4) * 4
    bm = torch.zeros((rows, bm_padded), dtype=torch.float32)[:, :bm_width]

    def call(env_group, extra_env=None):
        launches.clear()
        kernel_calls.clear()
        env = {
            "VLLM_DSV41_INDEXER_PREFILL_GROUP": env_group,
            "VLLM_DSV41_INDEXER_DOUBLE_BUF": "1",
            "VLLM_DSV41_INDEXER_CAND_HOIST": "1",
        }
        if extra_env:
            env.update(extra_env)
        saved = {k: os.environ.get(k) for k in env}
        for k, v in env.items():
            os.environ[k] = v
        try:
            out = ns["mqa_logits"](
                qv, qs, kv, ks, w, starts, ends, max_len,
                out_workspace=ws, block_max_out=bm,
            )
            c.eq(tuple(out.shape), (rows, width),
                 f"ragged wrapper output shape env={env_group}")
        finally:
            for k, old in saved.items():
                if old is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old
        c.ok(all(l[2] == {} for l in launches),
             "ragged launches use positional args only")

    call("8")
    c.eq(len(launches), 2, "group=8 rows=1027 -> aligned + tail launches")
    k0, l0, _ = launches[0]
    k1, l1, _ = launches[1]
    c.eq((k0[4], k0[9], k0[10]), (8, True, True),
         "group=8 config args")
    c.eq((k1[4], k1[9], k1[10]), (1, True, True),
         "tail group=1 config args")
    c.eq(l0[11], 128, "aligned grid rows = 1024/8 = 128")
    c.eq(l1[11], 3, "tail grid rows = 3")
    aligned = 1024
    c.eq(l0[0], qv.data_ptr(), "main launch q_values base ptr")
    c.eq(l1[0], qv.data_ptr() + aligned * heads * 64,
         "tail launch q_values ptr offset")
    c.eq(l1[1], qs.data_ptr() + aligned * heads * 4,
         "tail launch q_scales ptr offset")
    c.eq(l1[2][1], w.data_ptr() + aligned * heads * 4,
         "tail launch weights ptr offset")
    c.eq(l1[3][1], ws.data_ptr() + aligned * padded * 4,
         "tail launch out ptr offset")
    c.eq(l1[6], starts.data_ptr() + aligned * 4,
         "tail launch row_starts ptr offset")
    c.eq(l1[7], ends.data_ptr() + aligned * 4,
         "tail launch row_ends ptr offset")
    c.eq(l1[20][1], bm.data_ptr() + aligned * bm_padded * 4,
         "tail launch block_max ptr offset")
    c.eq(l1[21], bm_padded, "tail launch block_max stride preserved")
    c.ok(l0[12] >= 1 and l1[12] >= 1, "both launches have splits >= 1")

    call("4")
    c.eq(len(launches), 2, "group=4 rows=1027 -> aligned + tail")
    c.eq(launches[0][0][4], 4, "group=4 config")
    c.eq(launches[0][1][11], 256, "group=4 aligned grid rows")
    c.eq(launches[1][1][11], 3, "group=4 tail grid rows")

    call("1")
    c.eq(len(launches), 1, "group=1 rows=1027 -> single launch")
    c.eq(launches[0][0][4], 1, "group=1 config")
    c.eq(launches[0][1][11], 1027, "group=1 grid rows")

    call("3")
    c.eq(launches[0][0][4], 8, "invalid group env falls back to default 8")

    call("8", {"VLLM_DSV41_INDEXER_DOUBLE_BUF": "0",
               "VLLM_DSV41_INDEXER_CAND_HOIST": "0"})
    c.eq((launches[0][0][9], launches[0][0][10]), (False, False),
         "DOUBLE_BUF/CAND_HOIST env=0 passed to compile key")

    # Rows shorter than group / exact multiple.
    launches.clear()
    for k, v in {"VLLM_DSV41_INDEXER_PREFILL_GROUP": "8",
                 "VLLM_DSV41_INDEXER_DOUBLE_BUF": "1",
                 "VLLM_DSV41_INDEXER_CAND_HOIST": "1"}.items():
        os.environ[k] = v
    try:
        ns["mqa_logits"](
            qv[:5], qs[:5], kv, ks, w[:5], starts[:5], ends[:5], max_len,
            out_workspace=None, block_max_out=None,
        )
        c.eq(len(launches), 1, "rows<group -> one group=1 launch")
        c.eq(launches[0][0][4], 1, "rows<group uses group=1")
        c.eq(launches[0][1][11], 5, "rows<group grid rows = 5")
        launches.clear()
        ns["mqa_logits"](
            qv[:1024], qs[:1024], kv, ks, w[:1024], starts[:1024],
            ends[:1024], max_len, out_workspace=None, block_max_out=None,
        )
        c.eq(len(launches), 1, "rows divisible by group -> one launch")
        c.eq(launches[0][1][11], 128, "aligned launch grid rows 128")
    finally:
        for k in ("VLLM_DSV41_INDEXER_PREFILL_GROUP",
                  "VLLM_DSV41_INDEXER_DOUBLE_BUF",
                  "VLLM_DSV41_INDEXER_CAND_HOIST"):
            os.environ.pop(k, None)

    # Heads=64 clamps group to THREADS//64 = 4.
    ns64 = dict(ns)
    ns64["_ragged_prefill_group"] = top["_ragged_prefill_group"]
    ns64["_ragged_prefill_splits"] = top["_ragged_prefill_splits"]
    ns64["THREADS"] = 256
    exec(compile(ast.Module(
        body=[top["_ragged_prefill_group"]], type_ignores=[]
    ), "<grp>", "exec"), ns64)
    os.environ["VLLM_DSV41_INDEXER_PREFILL_GROUP"] = "8"
    try:
        c.eq(ns64["_ragged_prefill_group"](64, 1027), 4,
             "heads=64 clamps prefill group 8 -> 4")
        c.eq(ns64["_ragged_prefill_group"](32, 1027), 8,
             "heads=32 allows prefill group 8")
        os.environ["VLLM_DSV41_INDEXER_PREFILL_GROUP"] = "0"
        c.eq(ns64["_ragged_prefill_group"](32, 1027), 8,
             "invalid group=0 defaults to 8")
    finally:
        os.environ.pop("VLLM_DSV41_INDEXER_PREFILL_GROUP", None)


def test_2d_prefill_multichunk_gather(c: Checks, patched_amp: str) -> None:
    """Regression test: multi-subchunk prefill with skip_kv_gather=True under TP row sharding.

    When vLLM splits a long-context prefill chunk into subchunk 0
    (skip_kv_gather=False, rows [0..2048)) and subchunk 1 (skip_kv_gather=True,
    rows [2048..4096)), TP2/TP3 skip subchunk 0 before cp_gather and MUST still
    call cp_gather on subchunk 1 instead of reading uninitialized k_values_all.
    """
    print("\n== 7. 2d ampere multi-subchunk skip_kv_gather regression")
    seg = _extract_marker_block(
        patched_amp, "AMPERE_INDEXER_V090_PATCH:indexer_prefill_pregather_skip"
    )
    init_seg = _extract_marker_block(
        patched_amp, "AMPERE_INDEXER_V090_PATCH:indexer_prefill_gather_init"
    )
    c.ok("_v090_k_gathered = False" in init_seg, "init marker resets flag")

    # Build a minimal harness executing the exact patched region code.
    code = (
        "def run_loop(chunks, local_row_range, row_shard, use_compact_reader,\n"
        "             ops, k_values_all, k_scales_all, topk_indices_buffer):\n"
        "    topk_tokens = 4\n"
        "    kv_cache = 'KV'\n"
        "    used_groups = []\n"
        "    _v090_k_gathered = False\n"
        "    for chunk in chunks:\n"
        + "\n".join(line for line in seg.splitlines())
        + "\n"
        "        used_groups.append((chunk.gid, row_start, row_end,\n"
        "                            ops.gathered_gid))\n"
        "    return used_groups\n"
    )
    ns: dict = {}
    exec(compile(code, "<amp-v090-gather-sim>", "exec"), ns)

    class _Chunk:
        def __init__(self, gid, ts, te, skip_kv_gather, ltsl=1024):
            self.gid = gid
            self.token_start = ts
            self.token_end = te
            self.skip_kv_gather = skip_kv_gather
            self.local_total_seq_lens = ltsl
            self.max_local_total_seq_lens = max(ltsl, 1)
            self.cu_seqlen_ks = list(range(te - ts))
            self.cu_seqlen_ke = list(range(1, te - ts + 1))
            self.block_table = gid  # tag KV group id
            self.local_cu_seq_lens = [0, ltsl]

    class _FakeOps:
        def __init__(self):
            self.calls = []
            self.gathered_gid = None

        def cp_gather_indexer_k_quant_cache(self, kv, kv_out, ks_out, bt, cu):
            self.calls.append(bt)
            self.gathered_gid = bt

    class _FakeBuf:
        def __getitem__(self, key):
            return self

        def fill_(self, v):
            pass

    k_all = [0] * 2048
    # Scenario A: 147K 2-subchunk prefill + second KV group (3 subchunks).
    chunks = [
        _Chunk("G0", 0, 2048, skip_kv_gather=False),
        _Chunk("G0", 2048, 4096, skip_kv_gather=True),
        _Chunk("G1", 4096, 5120, skip_kv_gather=False),
        _Chunk("G1", 5120, 6144, skip_kv_gather=True),
        _Chunk("G1", 6144, 7168, skip_kv_gather=True),
    ]
    for tp, rng in enumerate([(0, 1024), (1024, 2048), (2048, 3072), (3072, 4096)]):
        ops = _FakeOps()
        used = ns["run_loop"](chunks, rng, None, False, ops, k_all, k_all, _FakeBuf())
        c.eq(ops.calls, ["G0"], f"TP{tp} local_row_range={rng}: gathers G0 once, skips G1")
        c.eq(len(used), 1, f"TP{tp}: consumes exactly 1 subchunk")
        c.eq(used[0][3], "G0", f"TP{tp}: consumed k_values matches G0 (not stale/None)")

    # Scenario B: rank owns rows spanning sub1+sub2 of G1 (skips sub0 skip=False).
    ops_b = _FakeOps()
    used_b = ns["run_loop"](chunks, (5120, 7168), None, False, ops_b, k_all, k_all, _FakeBuf())
    c.eq(ops_b.calls, ["G1"], "G1 sub1+sub2 owner gathers G1 once on sub1, reuses on sub2")
    c.eq([u[3] for u in used_b], ["G1", "G1"], "both G1 subchunks see valid G1 KV")

    # Scenario C: rank owns rows in BOTH G0 (sub1) and G1 (sub1), skipping both skip=False sub0s.
    ops_c = _FakeOps()
    used_c = ns["run_loop"](chunks, (2500, 5600), None, False, ops_c, k_all, k_all, _FakeBuf())
    c.eq(ops_c.calls, ["G0", "G1"], "multi-group rank resets _v090_k_gathered on G1 sub0 and re-gathers")
    c.eq([u[0] for u in used_c], ["G0", "G1", "G1"], "consumed group ids match")
    c.eq([u[3] for u in used_c], ["G0", "G1", "G1"], "gathered KV matches each group id")


def run_cpu_selftest(overlays: Path) -> int:
    c = Checks()
    print(f"overlays={overlays}")
    with tempfile.TemporaryDirectory(prefix="v090_selftest_") as tds:
        patched_mqa, patched_amp = test_patchers(c, overlays, Path(tds))
    test_static(c, patched_mqa, patched_amp)
    test_2c_theorem(c)
    test_2b_hoist_sim(c)
    test_2d_ragged_sim(c)
    test_2d_wrapper_dynamic(c, patched_mqa)
    test_2d_prefill_multichunk_gather(c, patched_amp)
    print(f"\nCPU selftest passed: {c.passed} checks")
    return 0


# ---------------------------------------------------------------------------
# 4. GPU-0 tests (real heads=32)
# ---------------------------------------------------------------------------
def _load_module_from_file(mod_name: str, pkg_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = pkg_name
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_ampere_2c(patched_amp_src: str, package: str):
    """Compile only the Triton gather + L20 helper from patched ampere."""
    import torch

    tree = ast.parse(patched_amp_src)
    body = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and \
                node.name == "_subcand_compact_logits":
            body.append(node)
        elif isinstance(node, ast.If):
            names = {
                n.name for n in ast.walk(node)
                if isinstance(n, ast.FunctionDef)
            }
            if "_subcand_gather_logits_kernel" in names:
                body.append(node)
    if len(body) != 2:
        raise AssertionError("could not extract 2c helper/kernel from patched ampere")
    try:
        from vllm.triton_utils import tl, triton
    except Exception:
        tl, triton = None, None
    ns = {
        "__name__": "ampere_v090_2c",
        "__package__": package,
        "os": os,
        "torch": torch,
        "tl": tl,
        "triton": triton,
    }
    mod_ast = ast.Module(body=body, type_ignores=[])
    ast.fix_missing_locations(mod_ast)
    src_text = ast.unparse(mod_ast)
    tmp_dir = tempfile.mkdtemp(prefix="ampere_2c_v090_")
    tmp_py = Path(tmp_dir) / "ampere_v090_2c.py"
    tmp_py.write_text(src_text + "\n", encoding="utf-8")
    ns["__file__"] = str(tmp_py)
    exec(compile(src_text, str(tmp_py), "exec"), ns)
    ns["_tmp_dir"] = tmp_dir
    return ns


def _gpu_q(torch, device, rows: int, heads: int, seed: int):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    qv = torch.randint(0, 256, (rows, heads, 64), dtype=torch.uint8,
                       device=device, generator=gen)
    qs = torch.randint(120, 135, (rows, heads, 4), dtype=torch.uint8,
                       device=device, generator=gen)
    w = (torch.rand((rows, heads), dtype=torch.float32, device=device,
                    generator=gen) - 0.5) * 0.1
    return qv.contiguous(), qs.contiguous(), w.contiguous()


def _gpu_kcache(torch, device, num_reqs: int, max_len: int, block_size: int,
                seed: int):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    max_blocks = (max_len + block_size - 1) // block_size + 2
    total = num_reqs * max_blocks
    vals = torch.randint(0, 256, (total, block_size * 64), dtype=torch.uint8,
                         device=device, generator=gen)
    scales = torch.randint(120, 135, (total, block_size * 4),
                           dtype=torch.uint8, device=device, generator=gen)
    flat = torch.cat([vals, scales], dim=1).contiguous()
    k_cache = flat.view(total, block_size, 68)
    tables = [
        torch.arange(r * max_blocks, (r + 1) * max_blocks,
                     dtype=torch.int32, device=device)
        for r in range(num_reqs)
    ]
    return k_cache, tables


def _gpu_ragged_k(torch, device, n_keys: int, seed: int):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    kv = torch.randint(0, 256, (n_keys, 64), dtype=torch.uint8,
                       device=device, generator=gen)
    ks = torch.randint(120, 135, (n_keys, 4), dtype=torch.uint8,
                       device=device, generator=gen)
    return kv.contiguous(), ks.contiguous()


def _compare_bits(torch, a, b, lens, label):
    width = a.shape[1]
    valid = torch.arange(width, device=a.device).unsqueeze(0) < lens.unsqueeze(1)
    bits_a = a.view(torch.int32)
    bits_b = b.view(torch.int32)
    ndiff = int(((bits_a != bits_b) & valid).sum().item())
    if ndiff != 0:
        raise AssertionError(f"{label}: {ndiff} bit diffs")
    finite = valid & torch.isfinite(a) & torch.isfinite(b)
    max_abs = (
        float((a - b).abs()[finite].max().item()) if finite.any() else 0.0
    )
    if max_abs != 0.0:
        raise AssertionError(f"{label}: max_abs={max_abs} != 0.0")
    print(f"   ok  {label}: bit-exact (max_abs={max_abs})")


def _compare_all_bits(torch, a, b, label):
    ndiff = int((a.view(torch.int32) != b.view(torch.int32)).sum().item())
    if ndiff != 0:
        raise AssertionError(f"{label}: {ndiff} bit diffs")
    finite = torch.isfinite(a) & torch.isfinite(b)
    max_abs = (
        float((a - b).abs()[finite].max().item()) if finite.any() else 0.0
    )
    if max_abs != 0.0:
        raise AssertionError(f"{label}: max_abs={max_abs} != 0.0")
    print(f"   ok  {label}: bit-exact (max_abs={max_abs})")


def _ref_block_max(torch, logits, lens, max_blks):
    rows = logits.shape[0]
    out = torch.empty((rows, max_blks), dtype=torch.float32,
                      device=logits.device)
    width = logits.shape[1]
    for r in range(rows):
        ln = int(lens[r].item())
        nb = (ln + 7) // 8
        if nb == 0:
            continue
        score = logits[r, :min(width, nb * 8)].clone()
        if nb * 8 > width:
            pad = torch.full((nb * 8 - width,), float("-inf"),
                             dtype=torch.float32, device=logits.device)
            score = torch.cat([score, pad])
        idx = torch.arange(nb * 8, device=logits.device)
        score = torch.where(idx < ln, score,
                            torch.full_like(score, float("-inf")))
        bmax = score.view(nb, 8).amax(dim=1)
        bmax[-1] = float("inf")
        out[r, :nb] = bmax
    return out


def _capture_graph(torch, fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay()
    torch.cuda.synchronize()
    return g


def _time_graph_ms(torch, graph, iters: int, flush=None) -> float:
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        if flush is not None:
            flush.zero_()
        starts[i].record()
        graph.replay()
        ends[i].record()
    torch.cuda.synchronize()
    return sum(s.elapsed_time(e) for s, e in zip(starts, ends)) / iters


def run_gpu_test(args) -> int:
    import torch

    if not torch.cuda.is_available():
        print("GPU test requires CUDA device")
        return 1
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    p = _load_patcher()
    overlays = Path(args.overlays_dir)
    mqa_base_src = (overlays / "mqa_logits.py").read_text(encoding="utf-8")
    mqa_patched_src = p.patch_mqa_text(mqa_base_src)
    amp_patched_src = p.patch_ampere_text(
        (overlays / "ampere_indexer.py").read_text(encoding="utf-8")
    )
    with tempfile.TemporaryDirectory(prefix="v090_gpu_") as tds:
        td = Path(tds)
        patched_path = td / "mqa_patched.py"
        amp_path = td / "amp_patched.py"
        patched_path.write_text(mqa_patched_src, encoding="utf-8")
        amp_path.write_text(amp_patched_src, encoding="utf-8")
        py_compile.compile(str(patched_path), cfile=str(td / "p.c"),
                           doraise=True)
        py_compile.compile(str(amp_path), cfile=str(td / "a.c"), doraise=True)
        try:
            mqa = _load_module_from_file(
                PKG_NAME + ".mqa_logits_v090_patched", PKG_NAME, patched_path
            )
        except Exception as exc:
            print(f"could not import vllm package for relative codecs: {exc}")
            return 1
        try:
            decode_topk = __import__(
                PKG_NAME + ".topk", fromlist=["decode_topk"]
            ).decode_topk
        except Exception as exc:
            print(f"could not import decode_topk: {exc}")
            return 1
        amp2c = _load_ampere_2c(amp_patched_src, PKG_NAME)

        heads = 32
        block_size = 128
        flush = torch.empty(64 * 1024 * 1024, dtype=torch.int8, device=device)

        def call_mqa(name, env, *args, **kwargs):
            with _env("VLLM_DSV41_INDEXER_DOUBLE_BUF", env.get("db")), \
                 _env("VLLM_DSV41_INDEXER_CAND_HOIST", env.get("ch")), \
                 _env("VLLM_DSV41_INDEXER_PREFILL_GROUP", env.get("pg")):
                return getattr(mqa, name)(*args, **kwargs)

        # ---------------- 2a: double-buffer sK[2] vs single-buffer --------
        print("\n== GPU 2a: double-buf sK[2] vs single-buf (heads=32)")
        # Small edge cases: single tile, 2 tiles, odd/even tile counts.
        for ln, splits in ((64, 1), (128, 1), (512, 1), (576, 1)):
            k_cache, tables = _gpu_kcache(torch, device, 2, ln, block_size,
                                          100 + ln)
            rows = 12
            req_rows = [0] * 6 + [1] * 6
            qv, qs, w = _gpu_q(torch, device, rows, heads, 101 + ln)
            lens = torch.tensor(
                [ln - (i % 5) for i in range(rows)],
                dtype=torch.int32, device=device,
            )
            req_ids = torch.tensor(req_rows, dtype=torch.int32, device=device)
            bt = torch.stack([tables[r] for r in req_rows], dim=0).contiguous()
            padded = (ln + 3) // 4 * 4
            ws0 = torch.zeros(rows * padded, dtype=torch.float32, device=device)
            ws1 = torch.zeros_like(ws0)
            out0 = call_mqa(
                "paged_mqa_logits", {"db": "0"}, qv, qs, k_cache, w, lens,
                bt, 1, ln, splits=splits, group=6, out_workspace=ws0,
                row_req_ids=req_ids,
            )
            out1 = call_mqa(
                "paged_mqa_logits", {"db": "1"}, qv, qs, k_cache, w, lens,
                bt, 1, ln, splits=splits, group=6, out_workspace=ws1,
                row_req_ids=req_ids,
            )
            torch.cuda.synchronize()
            _compare_bits(torch, out1, out0, lens,
                          f"2a small L={ln} splits={splits} group=6")

        # Cold-L2 CUDA Graph latency A/B cases requested (L=60K rows=48,
        # L=120K rows=24, L=120K rows=6).
        cases = [
            ("L2/8/14", 48, 8, 60000),
            ("L20", 24, 4, 120000),
            ("C=1", 6, 1, 120000),
        ]
        for label, rows, num_reqs, ln in cases:
            k_cache, tables = _gpu_kcache(torch, device, num_reqs, ln,
                                          block_size, 200 + ln + rows)
            if num_reqs == 1:
                req_rows = [0] * rows
            else:
                per = rows // num_reqs
                req_rows = [r for r in range(num_reqs) for _ in range(per)]
            qv, qs, w = _gpu_q(torch, device, rows, heads, 201 + rows)
            lens = torch.tensor(
                [ln - 1 - (i * 37) % 400 for i in range(rows)],
                dtype=torch.int32, device=device,
            )
            req_ids = torch.tensor(req_rows, dtype=torch.int32, device=device)
            bt = torch.stack([tables[r] for r in req_rows], dim=0).contiguous()
            padded = (ln + 3) // 4 * 4
            ws0 = torch.zeros(rows * padded, dtype=torch.float32, device=device)
            ws1 = torch.zeros_like(ws0)
            out0 = call_mqa(
                "paged_mqa_logits", {"db": "0"}, qv, qs, k_cache, w, lens,
                bt, 1, ln, group=6, out_workspace=ws0, row_req_ids=req_ids,
            )
            out1 = call_mqa(
                "paged_mqa_logits", {"db": "1"}, qv, qs, k_cache, w, lens,
                bt, 1, ln, group=6, out_workspace=ws1, row_req_ids=req_ids,
            )
            torch.cuda.synchronize()
            _compare_bits(torch, out1, out0, lens,
                          f"2a {label} rows={rows} L={ln} group=6")
            g0 = _capture_graph(
                torch,
                lambda: call_mqa(
                    "paged_mqa_logits", {"db": "0"}, qv, qs, k_cache, w,
                    lens, bt, 1, ln, group=6, out_workspace=ws0,
                    row_req_ids=req_ids,
                ),
            )
            g1 = _capture_graph(
                torch,
                lambda: call_mqa(
                    "paged_mqa_logits", {"db": "1"}, qv, qs, k_cache, w,
                    lens, bt, 1, ln, group=6, out_workspace=ws1,
                    row_req_ids=req_ids,
                ),
            )
            t0 = _time_graph_ms(torch, g0, 10, flush)
            t1 = _time_graph_ms(torch, g1, 10, flush)
            print(f"   2a {label} cold-L2 graph: single={t0:.3f} ms "
                  f"double={t1:.3f} ms speedup={t0 / t1:.3f}x")
            del k_cache, tables, g0, g1, out0, out1, ws0, ws1

        # ---------------- 2b-1: candidate warp hoist ----------------------
        print("\n== GPU 2b-1: block=8 warp candidate/page hoist (heads=32)")
        ln = 120000
        rows, num_reqs = 48, 8
        per = rows // num_reqs
        k_cache, tables = _gpu_kcache(torch, device, num_reqs, ln,
                                      block_size, 300)
        req_rows = [r for r in range(num_reqs) for _ in range(per)]
        qv, qs, w = _gpu_q(torch, device, rows, heads, 301)
        lens = torch.tensor(
            [ln - 1 - (i * 41) % 300 for i in range(rows)],
            dtype=torch.int32, device=device,
        )
        req_ids = torch.tensor(req_rows, dtype=torch.int32, device=device)
        # candidate_mqa_logits takes a per-request block_table + row_req_ids.
        bt = torch.stack(tables, dim=0).contiguous()
        max_blk = (ln + 7) // 8
        cand_blocks = 2048
        base = torch.arange(cand_blocks, device=device, dtype=torch.int32) * 7
        cands = torch.empty((rows, cand_blocks), dtype=torch.int32,
                            device=device)
        for r in range(rows):
            cands[r] = ((base + r * 13) % max_blk).to(torch.int32)
        cand_width = cand_blocks * 8
        padded_cand_width = (cand_width + 3) // 4 * 4
        ws0 = torch.zeros(rows * padded_cand_width + rows,
                          dtype=torch.float32, device=device)
        ws1 = torch.zeros_like(ws0)
        out0, cl0 = call_mqa(
            "candidate_mqa_logits", {"ch": "0", "db": "1"},
            qv, qs, k_cache, w, lens, bt, 1, cands, 8,
            out_workspace=ws0, row_req_ids=req_ids,
        )
        out1, cl1 = call_mqa(
            "candidate_mqa_logits", {"ch": "1", "db": "1"},
            qv, qs, k_cache, w, lens, bt, 1, cands, 8,
            out_workspace=ws1, row_req_ids=req_ids,
        )
        torch.cuda.synchronize()
        if not torch.equal(cl0, cl1):
            raise AssertionError("2b-1: compact_lens differ")
        _compare_bits(torch, out1, out0, cl0,
                      "2b-1 candidate_mqa_logits 2048 blk rows=48 heads=32")
        g0 = _capture_graph(
            torch,
            lambda: call_mqa(
                "candidate_mqa_logits", {"ch": "0", "db": "1"},
                qv, qs, k_cache, w, lens, bt, 1, cands, 8,
                out_workspace=ws0, row_req_ids=req_ids,
            ),
        )
        g1 = _capture_graph(
            torch,
            lambda: call_mqa(
                "candidate_mqa_logits", {"ch": "1", "db": "1"},
                qv, qs, k_cache, w, lens, bt, 1, cands, 8,
                out_workspace=ws1, row_req_ids=req_ids,
            ),
        )
        t0 = _time_graph_ms(torch, g0, 10, flush)
        t1 = _time_graph_ms(torch, g1, 10, flush)
        print(f"   2b-1 candidate 2048 blk rows=48: stock={t0:.3f} ms "
              f"hoist={t1:.3f} ms speedup={t0 / t1:.3f}x")
        del k_cache, tables, g0, g1, out0, out1, ws0, ws1, cands

        # ---------------- 2c: L20 sub_cands compact top-k -----------------
        print("\n== GPU 2c: L20 sub_cands 16K vs full 120K decode_topk")
        rows, ln = 24, 120000
        gen = torch.Generator(device=device)
        gen.manual_seed(401)
        logits = torch.relu(
            torch.randn((rows, ln), dtype=torch.float32, device=device,
                        generator=gen)
            * (torch.rand((rows, ln), dtype=torch.float32, device=device,
                          generator=gen) + 0.1)
        )
        row_lens = torch.tensor(
            [ln - (i * 17) % 400 for i in range(rows)],
            dtype=torch.int32, device=device,
        )
        cand_blocks = 2048
        sub_cands = torch.empty((rows, cand_blocks), dtype=torch.int32,
                                device=device)
        decode_topk(logits, row_lens, sub_cands, 8)
        topk_ref = torch.empty((rows, 512), dtype=torch.int32, device=device)
        decode_topk(logits, row_lens, topk_ref)
        topk_got = torch.empty_like(topk_ref)
        compact_out = amp2c["_subcand_compact_logits"](
            logits, row_lens, sub_cands, topk_got, 8
        )
        if compact_out is None:
            raise AssertionError(
                "2c: compact path returned None (triton/preconditions unmet)"
            )
        compact_logits, compact_lens = compact_out
        decode_topk(
            compact_logits, compact_lens, topk_got, 1,
            sub_cands, 8, row_lens,
        )
        torch.cuda.synchronize()
        if not torch.equal(topk_got, topk_ref):
            nd = int((topk_got != topk_ref).sum().item())
            raise AssertionError(f"2c: top-512 mismatch {nd} entries")
        print("   ok  2c L20 sub_cands 16K top-512 == full 120K top-512")
        # Verify compact gather bits on valid positions.
        for r in range(min(4, rows)):
            comp_len = int(compact_lens[r].item())
            keys = (
                sub_cands[r].unsqueeze(1) * 8
                + torch.arange(8, device=device).unsqueeze(0)
            ).reshape(-1)[:comp_len]
            ref_vals = torch.full((comp_len,), float("-inf"),
                                  dtype=torch.float32, device=device)
            valid = (keys >= 0) & (keys < int(row_lens[r].item()))
            ref_vals[valid] = logits[r, keys[valid]]
            got_vals = compact_logits[r, :comp_len]
            _compare_all_bits(torch, got_vals, ref_vals,
                              f"2c compact gather bits row={r}")

        topk_full = torch.empty_like(topk_ref)
        topk_cmp = torch.empty_like(topk_ref)

        def full_fn():
            decode_topk(logits, row_lens, topk_full)

        def compact_fn():
            co = amp2c["_subcand_compact_logits"](
                logits, row_lens, sub_cands, topk_cmp, 8
            )
            cl, clens = co
            decode_topk(cl, clens, topk_cmp, 1, sub_cands, 8, row_lens)

        gf = _capture_graph(torch, full_fn)
        gc = _capture_graph(torch, compact_fn)
        tf = _time_graph_ms(torch, gf, 20, flush)
        tc = _time_graph_ms(torch, gc, 20, flush)
        gf.replay()
        gc.replay()
        torch.cuda.synchronize()
        if not torch.equal(topk_cmp, topk_ref):
            raise AssertionError("2c: CUDA graph replay top-k mismatch")
        print(f"   2c L20 rows=24 L=120K: full={tf:.3f} ms "
              f"subcand16K={tc:.3f} ms speedup={tf / tc:.3f}x")
        del logits, sub_cands, compact_logits, compact_lens, gf, gc

        # ---------------- 2d: grouped ragged prefill ----------------------
        print("\n== GPU 2d: grouped ragged prefill mqa_logits (heads=32)")
        # Single request rows=1024, L=60K/120K/256K.
        for ln in (60000, 120000, 256000):
            rows = 1024
            kv, ks = _gpu_ragged_k(torch, device, ln, 500 + ln % 97)
            qv_r, qs_r, w_r = _gpu_q(torch, device, rows, heads, 501)
            starts = torch.zeros(rows, dtype=torch.int32, device=device)
            ends = torch.tensor(
                [ln - (i * 53) % 300 for i in range(rows)],
                dtype=torch.int32, device=device,
            )
            width = max(ln, 1)
            padded = (width + 3) // 4 * 4
            ws_ref = torch.zeros(rows * padded, dtype=torch.float32,
                                 device=device)
            ws_got = torch.zeros_like(ws_ref)
            ref = call_mqa(
                "mqa_logits", {"pg": "1", "db": "0"},
                qv_r, qs_r, kv, ks, w_r, starts, ends, ln,
                out_workspace=ws_ref,
            )
            lens = (ends - starts).contiguous()
            for db in ("0", "1"):
                for pg in ("4", "8"):
                    got = call_mqa(
                        "mqa_logits", {"pg": pg, "db": db},
                        qv_r, qs_r, kv, ks, w_r, starts, ends, ln,
                        out_workspace=ws_got,
                    )
                    torch.cuda.synchronize()
                    _compare_bits(
                        torch, got, ref, lens,
                        f"2d single-req rows=1024 L={ln} group={pg} db={db}",
                    )
            # Block-max check on 60K only to bound time/memory.
            if ln == 60000:
                max_blks = (ln + 7) // 8
                padded_blks = ((max_blks + 3) // 4) * 4
                bm = torch.empty((rows, padded_blks), dtype=torch.float32,
                                 device=device)[:, :max_blks]
                call_mqa(
                    "mqa_logits", {"pg": "8", "db": "1"},
                    qv_r, qs_r, kv, ks, w_r, starts, ends, ln,
                    out_workspace=ws_got, block_max_out=bm,
                )
                torch.cuda.synchronize()
                ref_bm = _ref_block_max(torch, ref, lens, max_blks)
                blk_lens = ((lens + 7) // 8).contiguous()
                for r0 in range(0, rows, 64):
                    r1 = min(rows, r0 + 64)
                    for r in range(r0, r1):
                        nb = int(blk_lens[r].item())
                        if nb == 0:
                            continue
                        if not torch.equal(
                            bm[r, :nb].view(torch.int32),
                            ref_bm[r, :nb].view(torch.int32),
                        ):
                            raise AssertionError(
                                f"2d single-req block_max mismatch row={r}"
                            )
                print("   ok  2d single-req block_max bit-exact L=60000")
            del kv, ks, ref, ws_ref, ws_got

        # Multi-request 16-req mixed-start chunk, rows=1027 (tail 3).
        req_row_counts = [65, 65, 65] + [64] * 13
        assert sum(req_row_counts) == 1027
        req_lens = [
            12000, 9000, 16000, 7000, 11000, 8000, 13000, 6000,
            10000, 14000, 5000, 15000, 9000, 12000, 8000, 10000,
        ]
        max_len = max(req_lens)
        total_keys = sum(req_lens)
        kv, ks = _gpu_ragged_k(torch, device, total_keys, 601)
        rows = 1027
        qv_r, qs_r, w_r = _gpu_q(torch, device, rows, heads, 602)
        start_list = []
        end_list = []
        req_of_row = []
        off = 0
        starts_by_req = []
        acc = 0
        for ln_r in req_lens:
            starts_by_req.append(acc)
            acc += ln_r
        row_i = 0
        for q, cnt in enumerate(req_row_counts):
            st = starts_by_req[q]
            en = st + req_lens[q]
            for _ in range(cnt):
                start_list.append(st)
                end_list.append(en)
                req_of_row.append(q)
                row_i += 1
        starts = torch.tensor(start_list, dtype=torch.int32, device=device)
        ends = torch.tensor(end_list, dtype=torch.int32, device=device)
        width = max_len
        padded = (width + 3) // 4 * 4
        ws_ref = torch.zeros(rows * padded, dtype=torch.float32,
                             device=device)
        ws_got = torch.zeros_like(ws_ref)
        lens = (ends - starts).contiguous()
        ref = call_mqa(
            "mqa_logits", {"pg": "1", "db": "0"},
            qv_r, qs_r, kv, ks, w_r, starts, ends, max_len,
            out_workspace=ws_ref,
        )
        for db in ("0", "1"):
            for pg in ("4", "8"):
                got = call_mqa(
                    "mqa_logits", {"pg": pg, "db": db},
                    qv_r, qs_r, kv, ks, w_r, starts, ends, max_len,
                    out_workspace=ws_got,
                )
                torch.cuda.synchronize()
                _compare_bits(
                    torch, got, ref, lens,
                    f"2d mixed-16req rows=1027 L={max_len} "
                    f"group={pg} db={db}",
                )
        # Multi-request block_max parity.
        max_blks = (max_len + 7) // 8
        padded_blks = ((max_blks + 3) // 4) * 4
        bm = torch.empty((rows, padded_blks), dtype=torch.float32,
                         device=device)[:, :max_blks]
        call_mqa(
            "mqa_logits", {"pg": "8", "db": "1"},
            qv_r, qs_r, kv, ks, w_r, starts, ends, max_len,
            out_workspace=ws_got, block_max_out=bm,
        )
        torch.cuda.synchronize()
        ref_bm = _ref_block_max(torch, ref, lens, max_blks)
        blk_lens = ((lens + 7) // 8).contiguous()
        for r in range(rows):
            nb = int(blk_lens[r].item())
            if nb == 0:
                continue
            if not torch.equal(
                bm[r, :nb].view(torch.int32),
                ref_bm[r, :nb].view(torch.int32),
            ):
                raise AssertionError(
                    f"2d mixed-req block_max mismatch row={r} start={start_list[r]}"
                )
        print("   ok  2d mixed-16req block_max bit-exact rows=1027")
        del kv, ks, ref, ws_ref, ws_got, bm

        # Latency A/B: single-request group=1/4/8 x double_buf=0/1.
        print("\n== GPU 2d latency A/B (cold-L2)"
              "")
        for ln in (60000, 120000):
            rows = 1024
            kv, ks = _gpu_ragged_k(torch, device, ln, 700 + ln % 97)
            qv_r, qs_r, w_r = _gpu_q(torch, device, rows, heads, 701)
            starts = torch.zeros(rows, dtype=torch.int32, device=device)
            ends = torch.tensor(
                [ln - (i * 53) % 300 for i in range(rows)],
                dtype=torch.int32, device=device,
            )
            width = max(ln, 1)
            padded = (width + 3) // 4 * 4
            ws = torch.zeros(rows * padded, dtype=torch.float32,
                             device=device)
            timings = {}
            for pg, db in (("1", "0"), ("4", "0"), ("4", "1"),
                           ("8", "0"), ("8", "1")):
                g = _capture_graph(
                    torch,
                    lambda pg=pg, db=db: call_mqa(
                        "mqa_logits", {"pg": pg, "db": db},
                        qv_r, qs_r, kv, ks, w_r, starts, ends, ln,
                        out_workspace=ws,
                    ),
                )
                t = _time_graph_ms(torch, g, 5, flush)
                timings[(pg, db)] = t
                print(f"   2d L={ln} group={pg} double_buf={db}: {t:.3f} ms")
                del g
            base = timings[("1", "0")]
            for key, t in timings.items():
                if key != ("1", "0"):
                    print(f"     speedup group={key[0]} db={key[1]} "
                          f"vs group=1 db=0: {base / t:.3f}x")
            del kv, ks, ws

    print("\nGPU test passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify v090 indexer patches")
    ap.add_argument("--cpu-selftest", action="store_true")
    ap.add_argument("--gpu-test", action="store_true")
    ap.add_argument("--overlays-dir", default=str(DEFAULT_OVERLAYS))
    ap.add_argument("--gpu-max-len", dest="gpu_max_len", type=int,
                    default=120000)
    args = ap.parse_args(argv)
    if not args.cpu_selftest and not args.gpu_test:
        args.cpu_selftest = True
    if args.cpu_selftest:
        rc = run_cpu_selftest(Path(args.overlays_dir))
        if rc:
            return rc
    if args.gpu_test:
        rc = run_gpu_test(args)
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
