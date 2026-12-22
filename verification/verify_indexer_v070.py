#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verification suite for patch_indexer_v070.py.

Usage:
  python3 opt20pct/verify_indexer_v070.py --cpu-selftest
  python3 opt20pct/verify_indexer_v070.py --gpu-test
"""

from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
import importlib.util
import math
import os
import py_compile
import random
import re
import shutil
import stat
import struct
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
PATCHER = HERE / "patch_indexer_v070.py"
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
        [sys.executable, str(script), *args], capture_output=True, text=True
    )


def _tmp_compile(path: Path, tag: str) -> None:
    with tempfile.TemporaryDirectory(prefix="v070_pyc_") as td:
        py_compile.compile(
            str(path), cfile=str(Path(td) / (tag + ".pyc")), doraise=True
        )


def _load_patcher():
    spec = importlib.util.spec_from_file_location("patch_indexer_v070", PATCHER)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_sibling_patcher(mod_name: str, file_name: str):
    path = HERE / file_name
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _strip_v092_patches(mqa_text: str, amp_text: str) -> tuple[str, str]:
    """Revert later v0.9.2 patches on temp copies so v0.7.0 lifecycle runs
    against its own canonical baseline (and v0.9.2 additions cannot skew
    static token counts)."""
    if "MQA_LOGITS_V092_PATCH" in mqa_text:
        mod = _load_sibling_patcher(
            "patch_v092_mqa_prefill", "patch_v092_mqa_prefill.py"
        )
        if mod is not None and hasattr(mod, "revert_mqa_text"):
            mqa_text = mod.revert_mqa_text(mqa_text)
    if "AMPERE_INDEXER_V092_PATCH" in amp_text:
        mod = _load_sibling_patcher(
            "patch_v092_prefill_indexer", "patch_v092_prefill_indexer.py"
        )
        if mod is not None and hasattr(mod, "revert_ampere_text"):
            amp_text = mod.revert_ampere_text(amp_text)
    return mqa_text, amp_text


# ---------------------------------------------------------------------------
# 1. Patcher tests on temp copies of overlays-1214
# ---------------------------------------------------------------------------
def test_patchers(c: Checks, overlays: Path) -> tuple[str, str]:
    print("\n== 1. Patcher tests (temp copies only)")
    _tmp_compile(PATCHER, "patcher")
    c.ok(True, "patcher py_compile")

    mqa_src = overlays / "mqa_logits.py"
    amp_src = overlays / "ampere_indexer.py"
    assert mqa_src.is_file() and amp_src.is_file()

    with tempfile.TemporaryDirectory(prefix="v070_patcher_") as tds:
        td = Path(tds)
        mqa_p = td / "mqa_logits.py"
        amp_p = td / "ampere_indexer.py"
        shutil.copyfile(mqa_src, mqa_p)
        shutil.copyfile(amp_src, amp_p)
        os.chmod(mqa_p, 0o751)
        os.chmod(amp_p, 0o640)
        mqa_cur = mqa_p.read_text()
        amp_cur = amp_p.read_text()
        mqa_stripped, amp_stripped = _strip_v092_patches(mqa_cur, amp_cur)
        if mqa_stripped != mqa_cur:
            mqa_p.write_text(mqa_stripped)
        if amp_stripped != amp_cur:
            amp_p.write_text(amp_stripped)
        orig = {mqa_p: mqa_p.read_text(), amp_p: amp_p.read_text()}

        args = ["--only", "all", "--mqa-src", str(mqa_p),
                "--overlays-dir", str(td)]

        orig_patched = (
            "MQA_LOGITS_V070_PATCH:" in orig[mqa_p]
            or "AMPERE_INDEXER_V070_PATCH:" in orig[amp_p]
        )
        r_pre = _run_py(PATCHER, args + ["--check"])
        orig_canonical = r_pre.returncode == 0

        r = _run_py(PATCHER, args + ["--dry-run"])
        c.eq(r.returncode, 0, "patcher --dry-run exit 0")
        c.eq(mqa_p.read_text(), orig[mqa_p], "--dry-run leaves mqa unchanged")
        c.eq(amp_p.read_text(), orig[amp_p], "--dry-run leaves amp unchanged")
        if orig_canonical:
            c.ok(r.stdout.count("already up to date") == 2,
                 "--dry-run reports already up to date on canonical overlays")
        else:
            c.ok("would patch" in r.stdout, "--dry-run reports would patch")

        r = _run_py(PATCHER, args)
        c.eq(r.returncode, 0, "patcher applies cleanly")
        patched_mqa = mqa_p.read_text()
        patched_amp = amp_p.read_text()
        if orig_canonical:
            c.ok(r.stdout.count("already up to date") == 2,
                 "apply reports already up to date on canonical overlays")
            c.eq(patched_mqa, orig[mqa_p], "mqa canonical unchanged")
            c.eq(patched_amp, orig[amp_p], "ampere canonical unchanged")
        else:
            c.ok("patched" in r.stdout, "apply reports patched")
            c.ok(patched_mqa != orig[mqa_p] or orig_patched,
                 "mqa content changed or already v070-patched")
            c.ok(patched_amp != orig[amp_p] or orig_patched,
                 "ampere content changed or already v070-patched")
        _tmp_compile(mqa_p, "mqa_patched")
        _tmp_compile(amp_p, "amp_patched")
        c.ok(True, "patched copies py_compile")
        c.eq(stat.S_IMODE(os.stat(mqa_p).st_mode), 0o751,
             "mqa mode preserved (0o751)")
        c.eq(stat.S_IMODE(os.stat(amp_p).st_mode), 0o640,
             "ampere mode preserved (0o640)")

        r = _run_py(PATCHER, args)
        c.eq(r.returncode, 0, "second apply exit 0")
        c.ok(r.stdout.count("already up to date") == 2,
             "second apply reports 0 edits (already up to date)")
        c.eq(mqa_p.read_text(), patched_mqa, "second apply leaves mqa identical")
        c.eq(amp_p.read_text(), patched_amp, "second apply leaves amp identical")

        r = _run_py(PATCHER, args + ["--check"])
        c.eq(r.returncode, 0, "--check passes on patched files")
        c.ok(r.stdout.count("already patched") == 2,
             "--check reports already patched for both")

        # Stale marker upgrade: mutate version and body of a v070 region.
        stale_mqa = patched_mqa.replace(
            "# >>> MQA_LOGITS_V070_PATCH:mqa_init v1 BEGIN\n",
            "# >>> MQA_LOGITS_V070_PATCH:mqa_init v0 BEGIN\n"
            "# stale body line\n",
        )
        stale_mqa = stale_mqa.replace(
            "# <<< MQA_LOGITS_V070_PATCH:mqa_init v1 END",
            "# <<< MQA_LOGITS_V070_PATCH:mqa_init v0 END",
        )
        stale_amp = patched_amp.replace(
            "# >>> AMPERE_INDEXER_V070_PATCH:indexer_block_max_helper v1 BEGIN\n",
            "# >>> AMPERE_INDEXER_V070_PATCH:indexer_block_max_helper v0 BEGIN\n"
            "# stale body line\n",
        )
        stale_amp = stale_amp.replace(
            "# <<< AMPERE_INDEXER_V070_PATCH:indexer_block_max_helper v1 END",
            "# <<< AMPERE_INDEXER_V070_PATCH:indexer_block_max_helper v0 END",
        )
        assert stale_mqa != patched_mqa and stale_amp != patched_amp
        mqa_p.write_text(stale_mqa)
        amp_p.write_text(stale_amp)
        r = _run_py(PATCHER, args)
        c.eq(r.returncode, 0, "stale-marker upgrade applies")
        c.eq(mqa_p.read_text(), patched_mqa, "stale mqa marker upgraded to canonical")
        c.eq(amp_p.read_text(), patched_amp,
             "stale ampere marker upgraded to canonical")
        c.ok("stale body line" not in mqa_p.read_text() and
             "stale body line" not in amp_p.read_text(),
             "stale marker bodies removed")

        # Orphaned V060 END marker after the V070 block is cleaned on upgrade.
        orphan_end = "# <<< AMPERE_INDEXER_V060_PATCH:indexer_paged_call v1 END\n"
        v070_end = (
            "# <<< AMPERE_INDEXER_V070_PATCH:"
            "indexer_decode_paged_call v1 END\n"
        )
        c.ok(v070_end in patched_amp,
             "ampere v070 decode paged_call marker present")
        c.ok(orphan_end not in patched_amp,
             "canonical ampere has no orphaned V060 paged_call END marker")
        orphan_dir = td / "orphan"
        orphan_dir.mkdir()
        orphan_amp = orphan_dir / "ampere_indexer.py"
        orphan_amp.write_text(
            patched_amp.replace(v070_end, v070_end + orphan_end, 1)
        )
        assert orphan_end in orphan_amp.read_text()
        r = _run_py(PATCHER, ["--only", "ampere_indexer",
                              "--overlays-dir", str(orphan_dir), "--check"])
        c.ok(r.returncode != 0,
             "--check rejects orphaned V060 paged_call END marker")
        r = _run_py(PATCHER, ["--only", "ampere_indexer",
                              "--overlays-dir", str(orphan_dir)])
        c.eq(r.returncode, 0, "orphaned V060 END upgrade exits 0")
        c.eq(orphan_amp.read_text(), patched_amp,
             "orphaned V060 END removed cleanly on upgrade")
        _tmp_compile(orphan_amp, "orphan_amp")

        # Malformed markers fail loudly, leaving the file untouched.
        bad_dir = td / "bad"
        bad_dir.mkdir()
        bad_mqa = bad_dir / "mqa_logits.py"
        shutil.copyfile(mqa_src, bad_mqa)
        bad_amp = bad_dir / "ampere_indexer.py"
        shutil.copyfile(amp_src, bad_amp)
        bad_text = bad_mqa.read_text().replace(
            "# >>> MQA_LOGITS_V070_PATCH:mqa_init v1 BEGIN\n", ""
        )
        # inject one orphan BEGIN to trigger malformed marker detection
        bad_text += "\n# >>> MQA_LOGITS_V070_PATCH:mqa_init v1 BEGIN\n"
        bad_mqa.write_text(bad_text)
        before_bad = bad_mqa.read_text()
        r = _run_py(PATCHER, ["--only", "mqa_logits", "--mqa-src", str(bad_mqa),
                              "--overlays-dir", str(bad_dir)])
        c.ok(r.returncode != 0, "malformed marker exits nonzero")
        c.ok("marker/source error" in (r.stdout + r.stderr),
             "malformed marker error is loud")
        c.eq(bad_mqa.read_text(), before_bad,
             "malformed marker leaves file untouched")
        r = _run_py(PATCHER, ["--only", "ampere_indexer",
                              "--overlays-dir", str(bad_dir)])
        c.eq(r.returncode, 0, "ampere patches independently in bad dir")
        _tmp_compile(bad_amp, "bad_amp_patched")

        # --mqa-output leaves input untouched
        out_mqa = td / "out_mqa.py"
        mqa_ro = td / "mqa_ro.py"
        shutil.copyfile(mqa_src, mqa_ro)
        os.chmod(mqa_ro, 0o751)
        r = _run_py(PATCHER, ["--only", "mqa_logits", "--mqa-src", str(mqa_ro),
                              "--mqa-output", str(out_mqa),
                              "--overlays-dir", str(td)])
        c.eq(r.returncode, 0, "--mqa-output applies")
        c.eq(mqa_ro.read_text(), mqa_src.read_text(),
             "--mqa-output leaves source unchanged")
        c.eq(stat.S_IMODE(os.stat(out_mqa).st_mode), 0o751,
             "--mqa-output preserves source mode")
        _tmp_compile(out_mqa, "out_mqa")

    return patched_mqa, patched_amp


# ---------------------------------------------------------------------------
# 2. AST / static checks
# ---------------------------------------------------------------------------
def _fn_args(node: ast.FunctionDef) -> list[str]:
    return [a.arg for a in node.args.args]


def _expand_runtime_args(args: list[ast.expr]) -> int:
    total = 0
    for a in args:
        if isinstance(a, ast.Starred) and isinstance(a.value, ast.BinOp):
            b = a.value
            if (isinstance(b.op, ast.Mult) and isinstance(b.right, ast.Constant)
                    and isinstance(b.left, ast.Tuple)):
                ok_elts = all(
                    isinstance(e, ast.Call)
                    and isinstance(e.func, ast.Name)
                    and e.func.id in ("Int64", "Int32")
                    and len(e.args) == 1
                    for e in b.left.elts
                )
                if ok_elts:
                    total += len(b.left.elts) * int(b.right.value)
                    continue
            raise AssertionError(f"unsupported starred argument: {ast.dump(a)}")
        total += 1
    return total


def test_static(c: Checks, patched_mqa: str, patched_amp: str) -> None:
    print("\n== 2. AST / static checks")
    tree = ast.parse(patched_mqa)
    top = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    cls = next(n for n in tree.body
               if isinstance(n, ast.ClassDef) and n.name == "MqaLogits")
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}

    init_args = _fn_args(methods["__init__"])
    c.eq(init_args, [
        "self", "paged", "heads", "candidate_block", "group", "fp8",
        "has_row_req_ids", "fast_decode", "emit_block_max",
    ], "MqaLogits.__init__ argument list")
    c.ok("self.emit_block_max = emit_block_max" in patched_mqa,
         "MqaLogits stores emit_block_max")
    c.ok("assert not emit_block_max or candidate_block == 0" in patched_mqa,
         "emit_block_max only allowed for dense rows (block == 0)")

    call_args = _fn_args(methods["__call__"])
    kernel_args = _fn_args(methods["kernel"])
    c.eq(len(call_args) - 1, 23, "MqaLogits.__call__ has 23 positional params")
    forwarded_call_args = call_args[1:12] + call_args[14:23]
    c.eq(kernel_args[1:21], forwarded_call_args,
         "__call__ forwarded args and kernel runtime args match 1:1")
    c.eq(call_args[12:14], ["rows", "splits"],
         "__call__ grid dims rows/splits are derived in kernel")
    c.eq(call_args[23], "stream", "__call__ trailing stream param")
    c.eq(kernel_args[21:], [
        "q_layout", "k_layout", "store", "tiled_mma", "Storage",
    ], "kernel trailing CuTe compile params")
    self_kernel_calls = [
        n for n in ast.walk(methods["__call__"])
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        and n.func.attr == "kernel" and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "self"
    ]
    c.eq(len(self_kernel_calls), 1, "__call__ calls self.kernel once")
    c.eq(len(self_kernel_calls[0].args), len(kernel_args) - 1,
         "__call__ forwards every kernel argument")
    c.eq(self_kernel_calls[0].keywords, [],
         "__call__ forwards kernel args positionally")

    kfn = top["_kernel"]
    kargs = _fn_args(kfn)
    c.eq(kargs, [
        "device_index", "paged", "heads", "candidate_block", "group", "fp8",
        "has_row_req_ids", "fast_decode", "emit_block_max",
    ], "_kernel config argument list")
    compiles = [
        n for n in ast.walk(kfn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        and n.func.attr == "compile"
    ]
    c.eq(len(compiles), 1, "_kernel calls cute.compile once")
    comp = compiles[0]
    c.ok(isinstance(comp.args[0], ast.Call)
         and isinstance(comp.args[0].func, ast.Name)
         and comp.args[0].func.id == "MqaLogits",
         "cute.compile builds MqaLogits")
    c.eq(len(comp.args[0].args), len(init_args) - 1,
         "MqaLogits(...) compile args match __init__")
    c.eq(comp.args[0].keywords, [], "MqaLogits compile args positional")
    c.eq(_expand_runtime_args(list(comp.args[1:])), len(call_args) - 1,
         "cute.compile runtime args match __call__ 1:1 (23)")

    for fname in ("mqa_logits", "paged_mqa_logits", "candidate_mqa_logits"):
        fn = top[fname]
        kernel_calls = []
        for n in ast.walk(fn):
            if (isinstance(n, ast.Call) and isinstance(n.func, ast.Call)
                    and isinstance(n.func.func, ast.Name)
                    and n.func.func.id == "_kernel"):
                kernel_calls.append(n)
        c.eq(len(kernel_calls), 1, f"{fname} invokes _kernel once")
        outer = kernel_calls[0]
        c.eq(len(outer.func.args), len(kargs),
             f"{fname} _kernel(...) config args match _kernel (9)")
        c.eq(outer.func.keywords, [], f"{fname} _kernel config args positional")
        c.eq(len(outer.args), len(call_args) - 1,
             f"{fname} compiled kernel launch args match __call__ (23)")
        c.eq(outer.keywords, [], f"{fname} launch args positional")

    c.ok("VLLM_DSV41_MQA_FAST_DECODE" in patched_mqa,
         "fast decode env gate present")
    c.ok(
        'os.environ.get("VLLM_DSV41_MQA_FAST_DECODE", "1").strip() != "0"'
        in patched_mqa,
        "fast decode env gate strips trailing whitespace",
    )
    c.eq(patched_mqa.count(".contiguous().data_ptr()"), 0,
         "patched mqa has zero inline .contiguous().data_ptr() temporaries")
    c.ok("e2m1x2_bf16(" in patched_mqa and "ue8m0_bf16x2(" in patched_mqa,
         "exact BF16x2 codecs used")
    c.ok("issue_u32(" in patched_mqa and "issue_s32(" in patched_mqa,
         "batched issue_u32/issue_s32 prefetch used")
    c.eq(patched_mqa.count("block_size % KEYS == 0"), 3,
         "single-page tile hoist present in all 3 kernel branches")
    c.eq(patched_mqa.count("block_size > 0 and block_size % KEYS == 0"), 3,
         "single-page tile hoist guards block_size > 0 in all 3 branches")
    c.eq(
        patched_mqa.count(
            "_pointer(Float32, block_max_out if emit_block_max else out, 4)"
        ),
        2,
        "block_max_out pointer alignment is 4 in ragged and paged wrappers",
    )
    c.ok(
        "_pointer(Float32, out, 4)" in patched_mqa
        and "_pointer(Float32, out, 16)" not in patched_mqa
        and "_pointer(Float32, block_max_out if emit_block_max else out, 16)"
        not in patched_mqa
        and "_fake(Float32, 16)" not in patched_mqa,
        "no 16-byte block_max_out dummy/live pointer alignment remains",
    )
    c.ok(patched_mqa.count("tile_page_offset") >= 9,
         "page hoist uses(m) single page per tile")

    c.eq(patched_mqa.count("gBlockMax[r, blk] = mval"), 3,
         "emit_block_max stores in all 3 kernel branches")
    c.eq(patched_mqa.count("shuffle_sync_bfly(mval, offset=1)"), 3,
         "block-max shuffle offset 1 in all 3 branches")
    c.eq(patched_mqa.count("shuffle_sync_bfly(mval, offset=2)"), 3,
         "block-max shuffle offset 2 in all 3 branches")
    c.ok(patched_mqa.count('blk == num_blks - 1') == 3
         and patched_mqa.count('Float32(float("inf"))') >= 3,
         "newest block pinned to +inf in all 3 branches")
    c.ok(patched_mqa.count("tile * 8 + tid // 32") == 3,
         "block index tile*8 + warp in all 3 branches")
    c.ok(patched_mqa.count("(row_lengths[r] + 7) // 8") == 3,
         "num_blks = ceil(row_length / 8) in all 3 branches")
    varlen_start = patched_mqa.index("                    row_mask = cute.make_rmem_tensor(")
    varlen_end = patched_mqa.index(
        "        else:\n            tiles = (length + KEYS - 1) // KEYS",
        varlen_start,
    )
    varlen = patched_mqa[varlen_start:varlen_end]
    c.ok(varlen.count("gBlockMax[r, blk] = mval") == 1,
         "varlen branch writes block maxima")
    c.ok("and row_mask[r] == 1" in varlen and "lane == 0" in varlen,
         "varlen block-max store guarded by row_mask and lane 0")

    for cond in (
        "block_max_out.dtype == torch.float32",
        "block_max_out.stride(1) == 1",
        "block_max_out.stride(0) % 4 == 0",
        "block_max_out.data_ptr() % 16 == 0",
        "block_max_out.shape[0] >= rows",
        "block_max_out.shape[1] >= (max_len + 7) // 8",
    ):
        c.ok(patched_mqa.count(cond) == 2,
             f"block_max alignment assertion in both wrappers: {cond}")

    # ampere_indexer static checks
    amp_tree = ast.parse(patched_amp)
    amp_defs = {n.name: n for n in amp_tree.body
                if isinstance(n, ast.FunctionDef)}
    c.ok("_indexer_logits_supports_block_max" in amp_defs,
         "_indexer_logits_supports_block_max helper defined")
    c.eq(patched_amp.count("VLLM_DSV41_INDEXER_FUSED_BLKMAX"), 2,
         "fused block-max env gate in prefill and decode")
    c.eq(
        patched_amp.count(
            'os.environ.get("VLLM_DSV41_INDEXER_FUSED_BLKMAX", "0") == "1"'
        ),
        2,
        "fused block-max defaults off at both prefill and decode sites",
    )
    c.ok(
        'VLLM_DSV41_INDEXER_FUSED_BLKMAX (default "0")' in PATCHER.read_text(),
        "patcher docstring documents fused block-max default off",
    )
    c.eq(
        patched_amp.count(
            "# <<< AMPERE_INDEXER_V060_PATCH:indexer_paged_call v1 END"
        ),
        0,
        "patched ampere has zero orphaned V060 paged_call END markers",
    )
    c.eq(patched_amp.count("and _indexer_logits_supports_block_max()"), 2,
         "fused block-max fails closed behind support check")
    c.eq(patched_amp.count("block_max_out"), 5,
         "block_max_out wired into mqa_logits callers")
    for s in (
        "max_blks = (eff_max_len + 7) // 8",
        "max_blks = (chunk.max_seqlen_k + 7) // 8",
        "padded_blks = ((max_blks + 3) // 4) * 4",
        "block_max = torch.empty(",
        "[:, :max_blks]",
        'paged_kwargs["block_max_out"] = block_max',
        'mqa_kwargs["block_max_out"] = block_max',
        "blk_lens = ((row_lens[r0:r1] + 7) // 8).to(torch.int32).contiguous()",
        "blk_lens = ((row_ends_c + 7) // 8).contiguous()",
        "decode_topk(block_max, blk_lens, sub_cands, 1)",
        "decode_topk(block_max, blk_lens, candidate_blocks[tokens], 1)",
        "decode_topk(logits, row_lens[r0:r1], topk_out[r0:r1])",
    ):
        c.ok(s in patched_amp, f"ampere patch contains: {s}")

    personal = re.compile(
        "/" + "Users" + "/|/" + "home" + "/|Application" + " Support|chat-"
        + "scratch|100\\.66\\.1\\."
    )
    c.ok(not personal.search(patched_mqa), "patched mqa has no personal paths")
    c.ok(not personal.search(patched_amp), "patched ampere has no personal paths")
    c.ok(not personal.search(PATCHER.read_text()),
         "patcher has no hardcoded personal paths")

    # Dynamic launcher tests with stubbed kernels.
    import torch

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
        "_decode_splits_target": lambda dev, group: 8,
        "_pointer": lambda dtype, tensor, align: (
            "ptr", tensor.data_ptr(), align
        ),
        "current_cu_stream": lambda: "STREAM",
    }
    kernel_calls = []
    launch_calls = []

    def fake_kernel(*kargs):
        kernel_calls.append(kargs)

        def launch(*largs, **lkwargs):
            launch_calls.append((kargs, largs, lkwargs))
            return None

        return launch

    ns["_kernel"] = fake_kernel
    wanted = ["_fast_decode_enabled", "mqa_logits", "paged_mqa_logits",
              "candidate_mqa_logits"]
    mod_body = [top[n] for n in wanted]
    mod_ast = ast.Module(body=mod_body, type_ignores=[])
    exec(compile(mod_ast, "<mqa-v070-launchers>", "exec"), ns)

    rows, heads, block_size = 6, 16, 64
    qv = torch.zeros((rows, heads, 64), dtype=torch.uint8)
    qs = torch.zeros((rows, heads, 4), dtype=torch.uint8)
    w = torch.zeros((rows, heads), dtype=torch.float32)
    lens = torch.full((rows,), 64, dtype=torch.int32)
    bt = torch.zeros((rows, 8), dtype=torch.int32)
    req_ids = torch.zeros((rows,), dtype=torch.int32)
    k_cache = torch.zeros((4, block_size, 68), dtype=torch.uint8)
    row_starts = torch.zeros(rows, dtype=torch.int32)
    row_ends = lens.clone()
    k_values = torch.zeros((128, 64), dtype=torch.uint8)
    k_scales = torch.zeros((128, 4), dtype=torch.uint8)
    max_len = 128
    max_blks = (max_len + 7) // 8
    padded_blks = ((max_blks + 3) // 4) * 4

    # env gating
    old_env = os.environ.get("VLLM_DSV41_MQA_FAST_DECODE")
    try:
        os.environ.pop("VLLM_DSV41_MQA_FAST_DECODE", None)
        bm = torch.zeros((rows, padded_blks), dtype=torch.float32)[:, :max_blks]
        ns["paged_mqa_logits"](qv, qs, k_cache, w, lens, bt, 1, max_len,
                               splits=1, group=6, row_req_ids=req_ids,
                               block_max_out=bm)
        kargs, largs, kwargs = launch_calls[-1]
        c.eq(len(kargs), 9, "paged _kernel receives 9 config args")
        c.eq(kargs[7], True, "fast_decode defaults on (env default 1)")
        c.eq(kargs[8], True, "emit_block_max forwarded True")
        c.eq(len(largs), 23, "paged launch has 23 runtime args")
        c.eq(kwargs, {}, "paged launch has no keyword args")
        c.ok(isinstance(largs[20], tuple)
             and largs[20][0] == "ptr"
             and largs[20][1] == bm.data_ptr()
             and largs[20][2] == 4,
             "paged launches block_max_out pointer (4-byte align)")
        c.eq(largs[21], bm.stride(0),
             "paged launches block_max stride")
        c.eq(largs[11], rows // 6, "paged passes group count as rows to grid")
        os.environ["VLLM_DSV41_MQA_FAST_DECODE"] = "0"
        ns["paged_mqa_logits"](qv, qs, k_cache, w, lens, bt, 1, max_len,
                               splits=1, group=1)
        kargs, largs, _ = launch_calls[-1]
        c.eq(kargs[7], False, "fast_decode disabled when env=0")
        c.eq(kargs[8], False, "emit_block_max defaults False")
        c.eq(largs[21], 0, "dummy block_max stride is 0")
        c.ok(isinstance(largs[20], tuple) and largs[20][2] == 4,
             "dummy block_max pointer is 4-aligned out pointer")
    finally:
        if old_env is None:
            os.environ.pop("VLLM_DSV41_MQA_FAST_DECODE", None)
        else:
            os.environ["VLLM_DSV41_MQA_FAST_DECODE"] = old_env

    # ragged wrapper forwards block_max_out
    bm2 = torch.zeros((rows, padded_blks), dtype=torch.float32)[:, :max_blks]
    out = ns["mqa_logits"](qv, qs, k_values, k_scales, w, row_starts, row_ends,
                           max_len, block_max_out=bm2)
    kargs, largs, _ = launch_calls[-1]
    c.eq(len(kargs), 9, "ragged _kernel receives 9 config args")
    c.eq(kargs[1], False, "ragged paged flag False")
    c.eq(kargs[8], True, "ragged emit_block_max True")
    c.eq(len(largs), 23, "ragged launch has 23 runtime args")
    c.ok(isinstance(largs[20], tuple)
         and largs[20][1] == bm2.data_ptr() and largs[20][2] == 4,
         "ragged launches block_max_out pointer")
    c.eq(largs[21], bm2.stride(0), "ragged launches block_max stride")

    # candidate wrapper forwards dummy pointer, emit False
    cands = torch.zeros((rows, 8), dtype=torch.int32)
    ns["candidate_mqa_logits"](qv, qs, k_cache, w, lens, bt, 1, cands, 8,
                               splits=1, row_req_ids=req_ids)
    kargs, largs, _ = launch_calls[-1]
    c.eq(len(kargs), 9, "candidate _kernel receives 9 config args")
    c.eq(kargs[3], 8, "candidate candidate_block arg 8")
    c.eq(kargs[8], False, "candidate emit_block_max False")
    c.eq(len(largs), 23, "candidate launch has 23 runtime args")
    c.eq(largs[21], 0, "candidate dummy block_max stride 0")
    c.ok(isinstance(largs[20], tuple) and largs[20][2] == 4,
         "candidate dummy block_max pointer is 4-aligned out pointer")

    # invalid block_max assertions
    def expect_assert(fn, label):
        try:
            fn()
        except AssertionError:
            c.ok(True, label)
            return
        raise AssertionError(f"expected AssertionError: {label}")

    base_arg = [qv, qs, k_cache, w, lens, bt, 1, max_len]
    expect_assert(
        lambda: ns["paged_mqa_logits"](
            *base_arg, splits=1, block_max_out=bm.to(torch.int32)),
        "rejects non-FP32 block_max_out",
    )
    expect_assert(
        lambda: ns["paged_mqa_logits"](
            *base_arg, splits=1,
            block_max_out=torch.zeros((rows, padded_blks * 2),
                                      dtype=torch.float32)[:, ::2]),
        "rejects block_max_out stride(1) != 1",
    )
    bad_stride = torch.zeros((rows, 17), dtype=torch.float32)[:, :max_blks]
    expect_assert(
        lambda: ns["paged_mqa_logits"](
            *base_arg, splits=1, block_max_out=bad_stride),
        "rejects block_max_out stride(0) % 4 != 0",
    )
    flat_mis = torch.zeros(rows * padded_blks + 4, dtype=torch.float32)
    misaligned = flat_mis[1:1 + rows * padded_blks].view(
        rows, padded_blks)[:, :max_blks]
    expect_assert(
        lambda: ns["paged_mqa_logits"](
            *base_arg, splits=1, block_max_out=misaligned),
        "rejects block_max_out data_ptr % 16 != 0",
    )
    expect_assert(
        lambda: ns["paged_mqa_logits"](
            *base_arg, splits=1,
            block_max_out=torch.zeros((rows - 1, padded_blks),
                                      dtype=torch.float32)[:, :max_blks]),
        "rejects too few block_max_out rows",
    )
    narrow = torch.zeros((rows, padded_blks),
                         dtype=torch.float32)[:, :max_blks - 1]
    expect_assert(
        lambda: ns["paged_mqa_logits"](
            *base_arg, splits=1, block_max_out=narrow),
        "rejects too narrow block_max_out",
    )

    # ampere support helper dynamic test
    helper_fn = amp_defs["_indexer_logits_supports_block_max"]
    helper_mod = ast.Module(
        body=[
            ast.Assign(
                targets=[ast.Name(id="_INDEXER_BLOCK_MAX_SUPPORT", ctx=ast.Store())],
                value=ast.Constant(value=None),
            ),
            helper_fn,
        ],
        type_ignores=[],
    )

    class _LK:
        @staticmethod
        def mqa_logits(q, qs, k, ks, w, a, b, c, out_workspace=None,
                       block_max_out=None):
            pass

        @staticmethod
        def paged_mqa_logits(q, qs, k, w, l, bt, n, ml, splits=None, group=1,
                             out_workspace=None, row_req_ids=None,
                             block_max_out=None):
            pass

    ns_h = {"logits_kernels": _LK}
    ast.fix_missing_locations(helper_mod)
    exec(compile(helper_mod, "<amp-helper-v070>", "exec"), ns_h)
    c.eq(ns_h["_indexer_logits_supports_block_max"](), True,
         "block_max support helper detects block_max_out signatures")
    ns_h["_INDEXER_BLOCK_MAX_SUPPORT"] = None

    class _LKOld:
        @staticmethod
        def mqa_logits(q, qs, k, ks, w, a, b, c, out_workspace=None):
            pass

        @staticmethod
        def paged_mqa_logits(q, qs, k, w, l, bt, n, ml, splits=None, group=1,
                             out_workspace=None, row_req_ids=None):
            pass

    ns_h["logits_kernels"] = _LKOld
    c.eq(ns_h["_indexer_logits_supports_block_max"](), False,
         "block_max support helper fails closed without block_max_out")


# ---------------------------------------------------------------------------
# 3. Exact CPU reference simulations
# ---------------------------------------------------------------------------
F32_MAX = 3.4028234663852886e38
NEG_INF_BITS = 0xFF800000
POS_INF_BITS = 0x7F800000
PINNED = 0xFFFFFFFF


def _f32_bits(x: float) -> int:
    sign = 0x80000000 if math.copysign(1.0, x) < 0.0 else 0
    if x == 0.0:
        return sign
    a = abs(x)
    if a > F32_MAX:
        return sign | 0x7F800000
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _f32_from_bits(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _f32bits_to_bf16_bits(u: int) -> int:
    if (u & 0x7F800000) == 0x7F800000 and (u & 0x007FFFFF) != 0:
        return ((u >> 16) | 0x0040) & 0xFFFF
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def _bf16_to_double(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def _double_to_bf16_bits(x: float) -> int:
    return _f32bits_to_bf16_bits(_f32_bits(x))


def _fma_bf16x2_sim(a: int, b: int, c: int) -> int:
    res = 0
    for shift in (0, 16):
        af = _bf16_to_double((a >> shift) & 0xFFFF)
        bf = _bf16_to_double((b >> shift) & 0xFFFF)
        cf = _bf16_to_double((c >> shift) & 0xFFFF)
        r = af * bf + cf
        res |= _double_to_bf16_bits(r) << shift
    return res & 0xFFFFFFFF


def _sim_ue8m0_bf16x2(code: int) -> int:
    return (code * 0x00800080) & 0xFFFFFFFF


def _sim_e2m1x2_bf16(word: int, byte: int, scale: int) -> int:
    x = (word >> (8 * byte)) & 0xFF
    x = (x * 4097) & 0xFFFFFFFF
    x = (((x << 12) & 0x80008000) | ((x << 6) & 0x01C001C0)) & 0xFFFFFFFF
    y = _fma_bf16x2_sim(x, 0x7E807E80, 0x80008000)
    return _fma_bf16x2_sim(y, scale, 0x80008000)


_E2M1_MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _scalar_mxfp4_bf16(code: int, scale_byte: int) -> int:
    mag = _E2M1_MAG[code & 0x7]
    neg = bool(code & 0x8)
    if scale_byte == 0:
        val = -0.0 if neg else 0.0
    else:
        val = mag * (2.0 ** (scale_byte - 127))
        if neg:
            val = -val
    return _double_to_bf16_bits(val)


def test_codec_sim(c: Checks) -> None:
    print("\n== 3. Exact CPU codec simulation")
    # ue8m0_bf16x2 covers all 256 byte values; 0xFF is the special
    # non-finite scale and maps to BF16 +inf (0x7F80) in both halves.
    for code in range(256):
        want = (code << 7) & 0xFFFF
        got = _sim_ue8m0_bf16x2(code)
        if (got & 0xFFFF) != want or ((got >> 16) & 0xFFFF) != want:
            raise AssertionError(f"ue8m0_bf16x2({code}) = {got:#x}, want {want:#x}")
    c.ok(True, "ue8m0_bf16x2 matches scalar ue8m0->BF16 for codes 0..255")
    c.eq(_sim_ue8m0_bf16x2(255), 0x7F807F80,
         "ue8m0_bf16x2(255) encodes BF16 +inf in both halves")

    # e2m1x2_bf16 vs scalar e2m1 * ue8m0 -> BF16 over all codes and scales
    ncases = 0
    for code in range(16):
        for scale_byte in range(255):
            sf = _sim_ue8m0_bf16x2(scale_byte)
            for byte in range(4):
                word = (code & 0xF) << (8 * byte)
                got = _sim_e2m1x2_bf16(word, byte, sf)
                want = _scalar_mxfp4_bf16(code, scale_byte)
                if (got & 0xFFFF) != want:
                    raise AssertionError(
                        f"e2m1x2 low mismatch code={code} scale={scale_byte} "
                        f"byte={byte}: got={got & 0xFFFF:#x} want={want:#x}"
                    )
                ncases += 1
                word = (code & 0xF) << (8 * byte + 4)
                got = _sim_e2m1x2_bf16(word, byte, sf)
                if ((got >> 16) & 0xFFFF) != want:
                    raise AssertionError(
                        f"e2m1x2 high mismatch code={code} scale={scale_byte} "
                        f"byte={byte}: got={(got >> 16) & 0xFFFF:#x} want={want:#x}"
                    )
                ncases += 1
    c.ok(True, f"e2m1x2_bf16 == scalar decode over 16 codes x 255 scales "
               f"({ncases} nibble cases across all 4 byte slots)")


def _order_key(bits: int) -> int:
    bits &= 0xFFFFFFFF
    sign = 0xFFFFFFFF if (bits & 0x80000000) else 0
    return (bits ^ (sign | 0x80000000)) & 0xFFFFFFFF


def _fmax_bits(a: int, b: int) -> int:
    return a if _order_key(a) >= _order_key(b) else b


def _select_topk(keys: list[int], k: int) -> list[int]:
    n = len(keys)
    out = [-1] * k
    if n <= k:
        for i in range(n):
            out[i] = i
        return out
    chosen = sorted(range(n), key=lambda i: (-keys[i], i))[:k]
    chosen.sort()
    return chosen + [-1] * (k - len(chosen))


def _pattern_scores(pattern: str, n_pos: int, rng: random.Random) -> list[int]:
    bits = []
    if pattern == "mixed":
        choices = [-3.5, -1.0, -0.0, 0.0, 0.5, 1.0, 2.0, 4.0]
        for i in range(n_pos):
            bits.append(_f32_bits(rng.choice(choices)))
    elif pattern == "negative":
        for i in range(n_pos):
            bits.append(_f32_bits(-0.001 - rng.random() * 9.0))
    elif pattern == "ties":
        choices = [-1.0, 0.0, 1.0, 1.0, 2.0, -0.0, 0.0]
        for i in range(n_pos):
            bits.append(_f32_bits(rng.choice(choices)))
    elif pattern == "signed_zero":
        choices = [-0.0, 0.0, -0.0, 0.0, 1.0, -1.0, 0.0, -0.0]
        for i in range(n_pos):
            bits.append(_f32_bits(rng.choice(choices)))
    elif pattern == "pinned":
        # Strictly decreasing by block: newest block is the smallest score,
        # so only the newest-block pin can select it.
        for i in range(n_pos):
            bits.append(_f32_bits(100000.0 - (i // 8) * 0.25 - (i % 8) * 1e-3))
    else:
        raise AssertionError(pattern)
    return bits


def test_fused_blockmax_sim(c: Checks) -> None:
    print("\n== 4. Exact CPU fused block-max + top-k simulation")
    edge_lengths = [0, 1, 7, 8, 9, 63, 64, 65, 2049, 16384, 16385, 120003]
    patterns = ["mixed", "negative", "ties", "signed_zero", "pinned"]
    k = 16
    rng = random.Random(20270707)
    cases = 0
    for length in edge_lengths:
        n_blks = (length + 7) // 8
        pats = ["mixed"] if length == 0 else patterns
        for pattern in pats:
            score_bits = _pattern_scores(pattern, length, rng)
            old_keys: list[int] = []
            fused_keys: list[int] = []
            for b in range(n_blks):
                if b == n_blks - 1:
                    old_keys.append(PINNED)
                    fused_keys.append(_order_key(POS_INF_BITS))
                else:
                    best_old = 0
                    best_max = NEG_INF_BITS
                    for j in range(8):
                        sb = score_bits[b * 8 + j]
                        ok = _order_key(sb)
                        if ok > best_old:
                            best_old = ok
                        best_max = _fmax_bits(best_max, sb)
                    old_keys.append(best_old)
                    fk = _order_key(best_max)
                    if fk != best_old:
                        raise AssertionError(
                            f"L={length} {pattern} blk={b}: block max key "
                            f"{fk:#x} != topk group-8 key {best_old:#x}"
                        )
                    fused_keys.append(fk)
            if n_blks >= 2:
                max_finite = max(old_keys[:-1])
                if fused_keys[-1] <= max_finite:
                    raise AssertionError(
                        f"L={length} {pattern}: pinned block key not above finite"
                    )
            old_out = _select_topk(old_keys, k)
            new_out = _select_topk(fused_keys, k)
            if old_out != new_out:
                raise AssertionError(
                    f"L={length} {pattern}: selection mismatch old={old_out} "
                    f"new={new_out}"
                )
            if n_blks > k:
                if (n_blks - 1) not in old_out or -1 in old_out:
                    raise AssertionError(
                        f"L={length} {pattern}: newest block not selected"
                    )
            cases += 1
    c.ok(True, f"fused block_max + decode_topk(group=1) == "
               f"decode_topk(group=8) over {len(edge_lengths)} edge lengths x "
               f"{len(patterns)} patterns ({cases} rows)")

    # Explicit tie-to-lowest-position check with equal block maxima.
    scores = [_f32_bits(1.0)] * 800
    n = len(scores) // 8
    old_keys = []
    fused_keys = []
    for b in range(n):
        if b == n - 1:
            old_keys.append(PINNED)
            fused_keys.append(_order_key(POS_INF_BITS))
        else:
            best_old = max(_order_key(s) for s in scores[b * 8:b * 8 + 8])
            best_max = NEG_INF_BITS
            for s in scores[b * 8:b * 8 + 8]:
                best_max = _fmax_bits(best_max, s)
            old_keys.append(best_old)
            fused_keys.append(_order_key(best_max))
    c.eq(_select_topk(old_keys, 4), [0, 1, 2, 99],
         "tied block maxima pick lowest finite positions + pinned newest (old)")
    c.eq(_select_topk(fused_keys, 4), [0, 1, 2, 99],
         "tied block maxima pick lowest finite positions + pinned newest (fused)")
    neg_key = _order_key(_f32_bits(-5.0))
    c.eq(_select_topk([neg_key] * 7 + [PINNED], 4), [0, 1, 2, 7],
         "all-negative tied blocks pick lowest positions + pinned newest")
    c.eq(_select_topk([], 8), [-1] * 8, "zero-length row yields -1 padding")


def run_cpu_selftest(overlays: Path) -> int:
    c = Checks()
    print(f"overlays={overlays}")
    patched_mqa, patched_amp = test_patchers(c, overlays)
    test_static(c, patched_mqa, patched_amp)
    test_codec_sim(c)
    test_fused_blockmax_sim(c)
    print(f"\nCPU selftest passed: {c.passed} checks")
    return 0


# ---------------------------------------------------------------------------
# 5. GPU test: exactness vs unpatched overlay baseline, microbench A/B,
#    and CUDA Graph capture/replay.
# ---------------------------------------------------------------------------
def _load_module_from_file(mod_name: str, pkg_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = pkg_name
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _gpu_q(torch, device, rows: int, heads: int, seed: int,
           scale_values=None):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    qv = torch.randint(0, 256, (rows, heads, 64), dtype=torch.uint8,
                       device=device, generator=gen)
    if scale_values is None:
        qs = torch.randint(120, 135, (rows, heads, 4), dtype=torch.uint8,
                           device=device, generator=gen)
    else:
        scale_tensor = torch.tensor(scale_values, dtype=torch.uint8,
                                    device=device)
        idx = torch.randint(0, len(scale_values), (rows, heads, 4),
                            device=device, generator=gen)
        qs = scale_tensor[idx]
    w = (torch.rand((rows, heads), dtype=torch.float32, device=device,
                    generator=gen) - 0.5) * 0.1
    return qv.contiguous(), qs.contiguous(), w.contiguous()


def _gpu_kcache(torch, device, num_reqs: int, max_len: int, block_size: int,
                seed: int, scale_values=None):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    max_blocks = (max_len + block_size - 1) // block_size + 2
    total = num_reqs * max_blocks
    vals = torch.randint(0, 256, (total, block_size * 64), dtype=torch.uint8,
                         device=device, generator=gen)
    if scale_values is None:
        scales = torch.randint(120, 135, (total, block_size * 4),
                               dtype=torch.uint8, device=device, generator=gen)
    else:
        scale_tensor = torch.tensor(scale_values, dtype=torch.uint8,
                                    device=device)
        idx = torch.randint(0, len(scale_values),
                            (total, block_size * 4),
                            device=device, generator=gen)
        scales = scale_tensor[idx]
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
    max_abs = float((a - b).abs()[valid].max().item()) if valid.any() else 0.0
    assert ndiff == 0, f"{label}: {ndiff} bit diffs (max_abs={max_abs})"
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
        # Columns at or past `ln` are -inf (as topk group=8 ignores them).
        idx = torch.arange(nb * 8, device=logits.device)
        score = torch.where(idx < ln, score, torch.full_like(score, float("-inf")))
        bmax = score.view(nb, 8).amax(dim=1)
        bmax[-1] = float("inf")
        out[r, :nb] = bmax
    return out


@contextmanager
def _fast_decode_env(value: str):
    old = os.environ.get("VLLM_DSV41_MQA_FAST_DECODE")
    os.environ["VLLM_DSV41_MQA_FAST_DECODE"] = value
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("VLLM_DSV41_MQA_FAST_DECODE", None)
        else:
            os.environ["VLLM_DSV41_MQA_FAST_DECODE"] = old


def run_gpu_test(args) -> int:
    import torch

    if not torch.cuda.is_available():
        print("GPU test requires CUDA device")
        return 1
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    p = _load_patcher()
    overlays = Path(args.overlays_dir)
    base_src_path = (
        Path(args.base_mqa_src)
        if getattr(args, "base_mqa_src", None)
        else overlays / "mqa_logits.py"
    )
    print(f"base_mqa_src={base_src_path}")
    mqa_base_src = base_src_path.read_text()
    mqa_patched_src = p.patch_mqa_text(mqa_base_src)
    amp_patched_src = p.patch_ampere_text(
        (overlays / "ampere_indexer.py").read_text()
    )
    with tempfile.TemporaryDirectory(prefix="v070_gpu_") as tds:
        td = Path(tds)
        base_path = td / "mqa_base.py"
        patched_path = td / "mqa_patched.py"
        amp_path = td / "ampere_patched.py"
        base_path.write_text(mqa_base_src)
        patched_path.write_text(mqa_patched_src)
        amp_path.write_text(amp_patched_src)
        py_compile.compile(str(patched_path),
                           cfile=str(td / "patched.pyc"), doraise=True)
        py_compile.compile(str(amp_path),
                           cfile=str(td / "amp.pyc"), doraise=True)
        try:
            base = _load_module_from_file(
                PKG_NAME + ".mqa_logits_v070_base", PKG_NAME, base_path
            )
            patched = _load_module_from_file(
                PKG_NAME + ".mqa_logits_v070_patched", PKG_NAME, patched_path
            )
        except Exception as exc:
            print(f"could not import vllm package for relative codecs: {exc}")
            return 1
        def call_base(name, *cargs, **ckwargs):
            with _fast_decode_env("0"):
                return getattr(base, name)(*cargs, **ckwargs)

        def call_patched(name, *cargs, **ckwargs):
            with _fast_decode_env("1"):
                return getattr(patched, name)(*cargs, **ckwargs)

        try:
            topk_mod = __import__(PKG_NAME + ".topk", fromlist=["decode_topk"])
            decode_topk = topk_mod.decode_topk
        except Exception:
            decode_topk = None

        heads = 16
        max_len = int(args.gpu_max_len)
        block_size = 128
        # ---- exactness: paged decode, block_size=64/128 and fallback 32 ----
        print("\n== GPU exactness: paged_mqa_logits")
        for bs, ln in ((32, 4096), (64, 120000), (128, 120000)):
            k_cache, tables = _gpu_kcache(torch, device, 8, ln, bs, 11 + bs)
            req_rows = [r for r in range(8) for _ in range(6)]
            rows = len(req_rows)
            qv, qs, w = _gpu_q(torch, device, rows, heads, 12 + bs)
            lens_list = [max(0, ln - 1 - (i * 37) % 400) for i in range(rows)]
            lens = torch.tensor(lens_list, dtype=torch.int32, device=device)
            req_ids = torch.tensor(req_rows, dtype=torch.int32, device=device)
            bt = torch.stack([tables[r] for r in req_rows], dim=0).contiguous()
            padded = (ln + 3) // 4 * 4
            ws_b = torch.zeros(rows * padded, dtype=torch.float32, device=device)
            ws_p = torch.zeros(rows * padded, dtype=torch.float32, device=device)
            max_blks = (ln + 7) // 8
            padded_blks = ((max_blks + 3) // 4) * 4
            bm = torch.empty((rows, padded_blks), dtype=torch.float32,
                             device=device)[:, :max_blks]
            out_b = call_base(
                "paged_mqa_logits",
                qv, qs, k_cache, w, lens, bt, 1, ln, group=6,
                out_workspace=ws_b, row_req_ids=req_ids,
            )
            out_p = call_patched(
                "paged_mqa_logits",
                qv, qs, k_cache, w, lens, bt, 1, ln, group=6,
                out_workspace=ws_p, row_req_ids=req_ids, block_max_out=bm,
            )
            torch.cuda.synchronize()
            _compare_bits(torch, out_p, out_b, lens,
                          f"paged group=6 varlen block_size={bs} max_len={ln}")
            ref_bm = _ref_block_max(torch, out_b, lens, max_blks)
            blk_lens = ((lens + 7) // 8).to(torch.int32).contiguous()
            nb = blk_lens
            for r in range(rows):
                n_r = int(nb[r].item())
                if n_r == 0:
                    continue
                got = bm[r, :n_r]
                want = ref_bm[r, :n_r]
                assert torch.equal(got.view(torch.int32),
                                   want.view(torch.int32)), (
                    f"block_max mismatch bs={bs} row={r} len={lens_list[r]}"
                )
            print(f"   ok  block_max bit-exact vs reference (bs={bs}, rows={rows})")
            if decode_topk is not None and bs == 128:
                k_blocks = 16
                cand_b = torch.empty((rows, k_blocks), dtype=torch.int32,
                                     device=device)
                cand_p = torch.empty((rows, k_blocks), dtype=torch.int32,
                                     device=device)
                decode_topk(out_b, lens, cand_b, 8)
                decode_topk(bm, blk_lens, cand_p, 1)
                torch.cuda.synchronize()
                assert torch.equal(cand_b, cand_p), (
                    "fused decode_topk(block_max, group=1) != "
                    "decode_topk(logits, group=8)"
                )
                print(f"   ok  fused decode_topk selection matches group=8")
            del k_cache, tables, out_b, out_p, bm

        # ---- exactness: mixed-request group=6 (same_req == 0 fallback) ----
        print("\n== GPU exactness: paged mixed-request group=6 (same_req=0)")
        ln = 8192
        bs = 64
        mixed_req_rows = [
            0, 0, 0, 1, 1, 1,
            2, 2, -1, 3, 3, 3,
        ]
        mixed_lens_list = [
            ln - 11, ln - 77, ln - 123,
            ln - 200, ln - 350, ln - 500,
            ln - 33, ln - 409, 0,
            ln - 88, ln - 199, ln - 250,
        ]
        rows = len(mixed_req_rows)
        k_cache, tables = _gpu_kcache(torch, device, 4, ln, bs, 101)
        qv, qs, w = _gpu_q(torch, device, rows, heads, 102)
        lens = torch.tensor(mixed_lens_list, dtype=torch.int32, device=device)
        req_ids = torch.tensor(mixed_req_rows, dtype=torch.int32,
                               device=device)
        bt = torch.stack(
            [tables[r if r >= 0 else 0] for r in mixed_req_rows], dim=0
        ).contiguous()
        padded = (ln + 3) // 4 * 4
        ws_b = torch.zeros(rows * padded, dtype=torch.float32, device=device)
        ws_p = torch.zeros(rows * padded, dtype=torch.float32, device=device)
        max_blks = (ln + 7) // 8
        padded_blks = ((max_blks + 3) // 4) * 4
        bm = torch.empty((rows, padded_blks), dtype=torch.float32,
                         device=device)[:, :max_blks]
        out_b = call_base(
            "paged_mqa_logits",
            qv, qs, k_cache, w, lens, bt, 1, ln, group=6,
            out_workspace=ws_b, row_req_ids=req_ids,
        )
        out_p = call_patched(
            "paged_mqa_logits",
            qv, qs, k_cache, w, lens, bt, 1, ln, group=6,
            out_workspace=ws_p, row_req_ids=req_ids, block_max_out=bm,
        )
        torch.cuda.synchronize()
        _compare_bits(
            torch, out_p, out_b, lens,
            "paged mixed-req group=6 (same_req=0) + req=-1 padding",
        )
        ref_bm = _ref_block_max(torch, out_b, lens, max_blks)
        blk_lens = ((lens + 7) // 8).to(torch.int32).contiguous()
        for r in range(rows):
            n_r = int(blk_lens[r].item())
            if n_r == 0:
                continue
            assert torch.equal(
                bm[r, :n_r].view(torch.int32),
                ref_bm[r, :n_r].view(torch.int32),
            ), f"mixed-request block_max mismatch row={r}"
        print("   ok  mixed-request block_max bit-exact vs reference")
        del k_cache, tables, out_b, out_p, bm

        # ---- exactness: extreme UE8M0 scales ----
        print("\n== GPU exactness: extreme UE8M0 scales")
        extreme_scales = [0, 1, 127, 128, 253, 254]
        ln = 4096
        bs = 128
        rows = 12
        mixed_req_rows = [0] * 6 + [1] * 6
        k_cache, tables = _gpu_kcache(
            torch, device, 2, ln, bs, 111, scale_values=extreme_scales
        )
        qv, qs, w = _gpu_q(
            torch, device, rows, heads, 112, scale_values=extreme_scales
        )
        lens = torch.tensor(
            [ln - 7 - i * 13 for i in range(rows)],
            dtype=torch.int32, device=device,
        )
        req_ids = torch.tensor(mixed_req_rows, dtype=torch.int32,
                               device=device)
        bt = torch.stack([tables[r] for r in mixed_req_rows], dim=0).contiguous()
        padded = (ln + 3) // 4 * 4
        ws_b = torch.zeros(rows * padded, dtype=torch.float32, device=device)
        ws_p = torch.zeros(rows * padded, dtype=torch.float32, device=device)
        max_blks = (ln + 7) // 8
        padded_blks = ((max_blks + 3) // 4) * 4
        bm = torch.empty((rows, padded_blks), dtype=torch.float32,
                         device=device)[:, :max_blks]
        out_b = call_base(
            "paged_mqa_logits",
            qv, qs, k_cache, w, lens, bt, 1, ln, group=6,
            out_workspace=ws_b, row_req_ids=req_ids,
        )
        out_p = call_patched(
            "paged_mqa_logits",
            qv, qs, k_cache, w, lens, bt, 1, ln, group=6,
            out_workspace=ws_p, row_req_ids=req_ids, block_max_out=bm,
        )
        torch.cuda.synchronize()
        _compare_bits(
            torch, out_p, out_b, lens,
            f"paged extreme UE8M0 scales {extreme_scales}",
        )
        del k_cache, tables, out_b, out_p, bm

        # group=1 standard branch and env=0 scalar path
        ln = 4096
        k_cache, tables = _gpu_kcache(torch, device, 2, ln, 64, 31)
        qv, qs, w = _gpu_q(torch, device, 2, heads, 32)
        lens = torch.tensor([ln - 5, ln - 77], dtype=torch.int32, device=device)
        bt = torch.stack([tables[0], tables[0]], dim=0).contiguous()
        padded = (ln + 3) // 4 * 4
        ws_b = torch.zeros(2 * padded, dtype=torch.float32, device=device)
        ws_p = torch.zeros(2 * padded, dtype=torch.float32, device=device)
        out_b = call_base(
            "paged_mqa_logits",
            qv, qs, k_cache, w, lens, bt, 1, ln, group=1, out_workspace=ws_b
        )
        out_p = call_patched(
            "paged_mqa_logits",
            qv, qs, k_cache, w, lens, bt, 1, ln, group=1, out_workspace=ws_p
        )
        torch.cuda.synchronize()
        _compare_bits(torch, out_p, out_b, lens, "paged group=1 standard branch")
        patched._kernel.cache_clear()
        try:
            with _fast_decode_env("0"):
                out_s = patched.paged_mqa_logits(
                    qv, qs, k_cache, w, lens, bt, 1, ln, group=1,
                    out_workspace=ws_p,
                )
                torch.cuda.synchronize()
                _compare_bits(torch, out_s, out_b, lens,
                              "paged fast_decode=0 scalar")
                if decode_topk is not None:
                    cands = torch.zeros((2, 8), dtype=torch.int32,
                                        device=device)
                    decode_topk(out_b, lens, cands, 8)
                    cands2 = torch.zeros((2, 8), dtype=torch.int32,
                                         device=device)
                    decode_topk(out_s, lens, cands2, 8)
                    assert torch.equal(cands, cands2)
        finally:
            patched._kernel.cache_clear()
        del k_cache, tables, out_b, out_p, out_s

        # ---- exactness: ragged prefill (mqa_logits) ----
        print("\n== GPU exactness: ragged mqa_logits (prefill)")
        for ln in (120000, 256000):
            rows = 8
            n_keys = ln
            kv, ks = _gpu_ragged_k(torch, device, n_keys, 41 + ln % 97)
            qv, qs, w = _gpu_q(torch, device, rows, heads, 42)
            starts = torch.tensor([max(0, i * 31) for i in range(rows)],
                                  dtype=torch.int32, device=device)
            ends = torch.tensor(
                [max(1, ln - (i * 53) % 300) for i in range(8)],
                dtype=torch.int32, device=device,
            )
            out_b = call_base(
                "mqa_logits",
                qv, qs, kv, ks, w, starts, ends, ln, out_workspace=None
            )
            max_blks = (ln + 7) // 8
            padded_blks = ((max_blks + 3) // 4) * 4
            bm = torch.empty((rows, padded_blks), dtype=torch.float32,
                             device=device)[:, :max_blks]
            out_p = call_patched(
                "mqa_logits",
                qv, qs, kv, ks, w, starts, ends, ln, block_max_out=bm
            )
            torch.cuda.synchronize()
            lens = (ends - starts).contiguous()
            _compare_bits(torch, out_p, out_b, lens,
                          f"ragged prefill max_len={ln}")
            ref_bm = _ref_block_max(torch, out_b, lens, max_blks)
            blk_lens = ((lens + 7) // 8).to(torch.int32).contiguous()
            for r in range(rows):
                n_r = int(blk_lens[r].item())
                if n_r == 0:
                    continue
                assert torch.equal(
                    bm[r, :n_r].view(torch.int32),
                    ref_bm[r, :n_r].view(torch.int32),
                ), f"prefill block_max mismatch max_len={ln} row={r}"
            print(f"   ok  prefill block_max bit-exact vs reference (max_len={ln})")
            if decode_topk is not None and ln == 120000:
                k_blocks = 16
                cand_b = torch.empty((rows, k_blocks), dtype=torch.int32,
                                     device=device)
                cand_p = torch.empty_like(cand_b)
                decode_topk(out_b, lens, cand_b, 8)
                decode_topk(bm, blk_lens, cand_p, 1)
                torch.cuda.synchronize()
                assert torch.equal(cand_b, cand_p), (
                    "prefill fused decode_topk mismatch"
                )
                print(f"   ok  prefill fused decode_topk matches group=8")
            del kv, ks, out_b, out_p, bm

        # ---- exactness: candidate_mqa_logits ----
        print("\n== GPU exactness: candidate_mqa_logits")
        ln = 4096
        bs = 64
        k_cache, tables = _gpu_kcache(torch, device, 4, ln, bs, 51)
        rows = 8
        req_list = [r for r in range(4) for _ in range(2)]
        qv, qs, w = _gpu_q(torch, device, rows, heads, 52)
        lens = torch.tensor([ln - 11 * i for i in range(rows)],
                            dtype=torch.int32, device=device)
        bt = torch.stack([tables[r] for r in req_list], dim=0).contiguous()
        cands = torch.arange(8, dtype=torch.int32, device=device)
        cands = cands.unsqueeze(0).expand(rows, 8).contiguous()
        out_b, cl_b = call_base(
            "candidate_mqa_logits",
            qv, qs, k_cache, w, lens, bt, 1, cands, 8, splits=1
        )
        out_p, cl_p = call_patched(
            "candidate_mqa_logits",
            qv, qs, k_cache, w, lens, bt, 1, cands, 8, splits=1
        )
        torch.cuda.synchronize()
        assert torch.equal(cl_b, cl_p), "candidate compact_lens differ"
        _compare_bits(torch, out_p, out_b,
                      torch.full_like(lens, out_b.shape[1]),
                      "candidate_mqa_logits MXFP4 block=8")
        del k_cache, tables, out_b, out_p

        # ---- CUDA Graph capture/replay (paged grouped varlen + block max) ----
        print("\n== CUDA Graph capture/replay")
        ln = 120000
        bs = 128
        k_cache, tables = _gpu_kcache(torch, device, 8, ln, bs, 61)
        rows = 48
        req_rows = [r for r in range(8) for _ in range(6)]
        lens_list = [ln - 1 - (i * 37) % 400 for i in range(rows)]
        qv, qs, w = _gpu_q(torch, device, rows, heads, 62)
        lens = torch.tensor(lens_list, dtype=torch.int32, device=device)
        req_ids = torch.tensor(req_rows, dtype=torch.int32, device=device)
        bt = torch.stack([tables[r] for r in req_rows], dim=0).contiguous()
        padded = (ln + 3) // 4 * 4
        ws = torch.zeros(rows * padded, dtype=torch.float32, device=device)
        max_blks = (ln + 7) // 8
        padded_blks = ((max_blks + 3) // 4) * 4
        bm = torch.empty((rows, padded_blks), dtype=torch.float32,
                         device=device)[:, :max_blks]
        for _ in range(2):
            call_patched(
                "paged_mqa_logits",
                qv, qs, k_cache, w, lens, bt, 1, ln, group=6,
                out_workspace=ws, row_req_ids=req_ids, block_max_out=bm,
            )
        torch.cuda.synchronize()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            call_patched(
                "paged_mqa_logits",
                qv, qs, k_cache, w, lens, bt, 1, ln, group=6,
                out_workspace=ws, row_req_ids=req_ids, block_max_out=bm,
            )
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gout = call_patched(
                "paged_mqa_logits",
                qv, qs, k_cache, w, lens, bt, 1, ln, group=6,
                out_workspace=ws, row_req_ids=req_ids, block_max_out=bm,
            )
        graph.replay()
        torch.cuda.synchronize()
        ref_ws = torch.zeros(rows * padded, dtype=torch.float32, device=device)
        ref = call_base(
            "paged_mqa_logits",
            qv, qs, k_cache, w, lens, bt, 1, ln, group=6,
            out_workspace=ref_ws, row_req_ids=req_ids,
        )
        torch.cuda.synchronize()
        _compare_bits(torch, gout, ref, lens, "CUDA graph replay grouped varlen")
        ref_bm = _ref_block_max(torch, ref, lens, max_blks)
        blk_lens = ((lens + 7) // 8).to(torch.int32).contiguous()
        for r in range(rows):
            n_r = int(blk_lens[r].item())
            if n_r == 0:
                continue
            assert torch.equal(
                bm[r, :n_r].view(torch.int32),
                ref_bm[r, :n_r].view(torch.int32),
            ), f"CUDA graph block_max mismatch row={r}"
        print("   ok  CUDA graph replay block_max bit-exact")
        del k_cache, tables, gout, ref, bm

        # ---- microbench A/B at 120K and 256K ----
        print("\n== GPU microbench A/B")

        def timed(fn, iters):
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                fn()
            end.record()
            torch.cuda.synchronize()
            return start.elapsed_time(end) / iters

        for ln in (120000, 256000):
            bs = 128
            k_cache, tables = _gpu_kcache(torch, device, 8, ln, bs, 71 + ln)
            rows = 48
            req_rows = [r for r in range(8) for _ in range(6)]
            qv, qs, w = _gpu_q(torch, device, rows, heads, 72)
            lens = torch.tensor(
                [ln - 1 - (i * 37) % 400 for i in range(rows)],
                dtype=torch.int32, device=device,
            )
            req_ids = torch.tensor(req_rows, dtype=torch.int32, device=device)
            bt = torch.stack([tables[r] for r in req_rows], dim=0).contiguous()
            padded = (ln + 3) // 4 * 4
            ws_b = torch.zeros(rows * padded, dtype=torch.float32, device=device)
            ws_p = torch.zeros_like(ws_b)
            max_blks = (ln + 7) // 8
            padded_blks = ((max_blks + 3) // 4) * 4
            bm = torch.empty((rows, padded_blks), dtype=torch.float32,
                             device=device)[:, :max_blks]
            t_base = timed(
                lambda: call_base(
                    "paged_mqa_logits",
                    qv, qs, k_cache, w, lens, bt, 1, ln, group=6,
                    out_workspace=ws_b, row_req_ids=req_ids,
                ), 10,
            )
            t_new = timed(
                lambda: call_patched(
                    "paged_mqa_logits",
                    qv, qs, k_cache, w, lens, bt, 1, ln, group=6,
                    out_workspace=ws_p, row_req_ids=req_ids,
                    block_max_out=bm,
                ), 10,
            )
            print(f"   decode {ln}: baseline={t_base:.3f} ms "
                  f"patched={t_new:.3f} ms speedup={t_base / t_new:.2f}x")
            del k_cache, tables

            rows = 8
            kv, ks = _gpu_ragged_k(torch, device, ln, 81 + ln)
            qv_r, qs_r, w_r = _gpu_q(torch, device, rows, heads, 82)
            starts = torch.tensor([i * 31 for i in range(rows)],
                                  dtype=torch.int32, device=device)
            ends = torch.tensor(
                [ln - (i * 53) % 300 for i in range(rows)],
                dtype=torch.int32, device=device,
            )
            max_blks = (ln + 7) // 8
            padded_blks = ((max_blks + 3) // 4) * 4
            bm_r = torch.empty((rows, padded_blks), dtype=torch.float32,
                               device=device)[:, :max_blks]
            t_base_p = timed(
                lambda: call_base(
                    "mqa_logits",
                    qv_r, qs_r, kv, ks, w_r, starts, ends, ln
                ), 5,
            )
            t_new_p = timed(
                lambda: call_patched(
                    "mqa_logits",
                    qv_r, qs_r, kv, ks, w_r, starts, ends, ln,
                    block_max_out=bm_r,
                ), 5,
            )
            print(f"   prefill {ln}: baseline={t_base_p:.3f} ms "
                  f"patched={t_new_p:.3f} ms speedup={t_base_p / t_new_p:.2f}x")
            del kv, ks, bm_r

    print("\nGPU test passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify v070 indexer patches")
    ap.add_argument("--cpu-selftest", action="store_true")
    ap.add_argument("--gpu-test", action="store_true")
    ap.add_argument("--overlays-dir", default=str(DEFAULT_OVERLAYS))
    ap.add_argument("--base-mqa-src", default=None,
                    help="optional baseline mqa_logits.py for --gpu-test")
    ap.add_argument("--gpu-max-len", dest="gpu_max_len", type=int, default=120000)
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
