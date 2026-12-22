#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU selftest + GPU-0 verifier for v0.9.2 Track C MQA prefill.

CPU selftest covers:
  * patch lifecycle on temporary copies only (dry-run/apply/check/idempotent
    re-apply/py_compile/revert/mode preservation/malformed-marker rejection,
    plus legacy crossed-qload revert/upgrade compatibility)
  * stack-based V070/V090/V092 marker nesting audit (zero crossed markers)
  * static AST/token audit of patched mqa_logits.py, including P0-1 db-guard
    placement and db_index nesting inside `if tile_begin < tile_end:`
  * pure-Python proofs of the (4,2,1) coordinate bijection, warp ownership,
    register weight mapping and FP32 summation equivalence
  * _ragged_prefill_splits target-CTA behavior and clamping
  * all 6 combinations of DOUBLE_BUF x PREFILL_DOUBLE_BUF env isolation

GPU-0 test (SM80 CMP 170HX) covers:
  * Tier-1 exactness MMA_4X2=0 vs 1 across lengths, rows, single/multi-request
    ragged batches, double_buf/emit_block_max/target_ctas variants, P0-1
    regressions (non-monotonic starts, row_lengths[0]==0, same_start==1 with
    non-zero start, pure tails), and extreme UE8M0 scales (bitwise identical
    logits and block_max_out)
  * production env isolation: DOUBLE_BUF=0 + PREFILL_DOUBLE_BUF=1 +
    PREFILL_MMA_4X2=1 uses prefill_db=True for mqa_logits while
    paged_mqa_logits/candidate_mqa_logits keep double_buf=False
  * Cold-L2 latency A/B for rows=1024 across 96 MiB and 256 MiB workspaces,
    including the production 4x2+T976+db1 variant

Usage:
  python3 opt20pct/verify_v092_mqa_prefill.py --cpu-selftest
  python3 opt20pct/verify_v092_mqa_prefill.py --gpu-test \
      --mqa-src /path/to/patched_mqa_logits.py --max-seq-len 1048576 \
      --json-out benchmarks/results/v092_mqa_prefill_gpu0.json
"""

from __future__ import annotations

import argparse
import ast
import ctypes
import importlib
import importlib.util
import json
import os
import random
import re
import statistics
import struct
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_OVERLAYS = (
    REPO / "overlays-1214"
    if (REPO / "overlays-1214").is_dir()
    else REPO / "overlays"
)
DEFAULT_TARGET = DEFAULT_OVERLAYS / "mqa_logits.py"
PKG_NAME = "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere"

HEADS = 32
HEAD_DIM = 128
FLUSH_BYTES = 64 * 1024 * 1024

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import patch_v092_mqa_prefill as patcher  # noqa: E402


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


# ---------------------------------------------------------------------------
# CPU 1 - patcher lifecycle
# ---------------------------------------------------------------------------
def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(HERE / "patch_v092_mqa_prefill.py"), *args],
        capture_output=True,
        text=True,
        timeout=60,
    )


def _test_patcher_lifecycle(c: Checks, source_path: Path) -> str:
    print("\n== CPU 1. Patcher lifecycle (temporary copy only)")
    raw_source = source_path.read_text(encoding="utf-8")
    had_legacy_crossed = bool(re.search(
        r"# >>> MQA_LOGITS_V092_PATCH:mqa_kernel_qload v1 BEGIN\n"
        r"[ \t]*# <<< MQA_LOGITS_V090_PATCH:mqa_kernel_setup_main v1 END",
        raw_source,
    ))
    original = raw_source
    if f"# >>> {patcher.MQA_TAG}:" in original:
        original = patcher.revert_mqa_text(original)
    original_bytes = original.encode("utf-8")
    original_mode = os.stat(source_path).st_mode & 0o7777
    with tempfile.TemporaryDirectory(prefix=".v092_verify_") as td:
        copy = Path(td) / "mqa_logits.py"
        copy.write_bytes(original_bytes)
        test_mode = 0o640
        os.chmod(copy, test_mode)

        r = _run_cli("--target", str(copy), "--check")
        c.ok(r.returncode == 1 and "patch needed" in r.stdout,
             "CLI --check reports patch needed before apply")
        c.ok(copy.read_bytes() == original_bytes,
             "--check does not modify target")

        r = _run_cli("--target", str(copy), "--dry-run")
        c.ok(r.returncode == 0 and "would patch" in r.stdout,
             "CLI --dry-run reports would patch")
        c.ok(copy.read_bytes() == original_bytes,
             "--dry-run leaves target byte-identical")
        c.ok((os.stat(copy).st_mode & 0o7777) == test_mode,
             "mode preserved after dry-run")

        r = _run_cli("--target", str(copy), "--apply")
        c.ok(r.returncode == 0 and "patched" in r.stdout,
             "CLI --apply patches target")
        patched_bytes = copy.read_bytes()
        patched = patched_bytes.decode("utf-8")
        c.ok(patched_bytes != original_bytes, "patched bytes differ")
        c.ok((os.stat(copy).st_mode & 0o7777) == test_mode,
             "mode bits preserved after apply")
        patcher._compile_text(patched, str(copy))
        c.ok(True, "patched source passes py_compile")

        r = _run_cli("--target", str(copy), "--check")
        c.ok(r.returncode == 0 and "already patched" in r.stdout,
             "CLI --check reports already patched")
        r = _run_cli("--target", str(copy), "--apply")
        c.ok(r.returncode == 0 and "already up to date" in r.stdout,
             "CLI re-apply is a no-op")
        c.ok(copy.read_bytes() == patched_bytes,
             "re-apply is byte-identical (idempotent)")
        c.ok(patcher.patch_mqa_text(patched) == patched,
             "patch_mqa_text is idempotent at text level")

        # Existing V070/V090 markers are not deleted or duplicated.
        for tag in ("MQA_LOGITS_V070_PATCH", "MQA_LOGITS_V090_PATCH"):
            c.eq(patched.count(f"# >>> {tag}:"),
                 original.count(f"# >>> {tag}:"),
                 f"{tag} BEGIN marker count preserved")
            c.eq(patched.count(f"# <<< {tag}:"),
                 original.count(f"# <<< {tag}:"),
                 f"{tag} END marker count preserved")
        c.eq(patched.count("# >>> MQA_LOGITS_V092_PATCH:"),
             len(patcher.MQA_REGIONS),
             "all V092 BEGIN markers present")
        c.eq(patched.count("# <<< MQA_LOGITS_V092_PATCH:"),
             len(patcher.MQA_REGIONS),
             "all V092 END markers present")

        # fail-closed on malformed / unpaired / unknown markers
        bad_cases = {
            "unpaired BEGIN": original + (
                "\n# >>> MQA_LOGITS_V092_PATCH:mqa_helpers v1 BEGIN\n"
            ),
            "unpaired END": original + (
                "\n# <<< MQA_LOGITS_V092_PATCH:mqa_helpers v1 END\n"
            ),
            "arrow/kind mismatch": original + (
                "\n# >>> MQA_LOGITS_V092_PATCH:mqa_helpers v1 END\n"
            ),
            "unknown region": original + (
                "\n# >>> MQA_LOGITS_V092_PATCH:bogus v1 BEGIN\n"
                "# <<< MQA_LOGITS_V092_PATCH:bogus v1 END\n"
            ),
            "malformed marker": original + (
                "\n# >>> MQA_LOGITS_V092_PATCH:mqa_helpers v1 NOPE\n"
            ),
        }
        for name, bad in bad_cases.items():
            try:
                patcher.patch_mqa_text(bad)
                raise AssertionError(f"accepted malformed {name}")
            except patcher.PatchError:
                c.ok(True, f"rejects malformed marker: {name}")

        # Reversed markers fail closed.
        rev = original + (
            "\n# <<< MQA_LOGITS_V092_PATCH:mqa_helpers v1 END\n"
            "# >>> MQA_LOGITS_V092_PATCH:mqa_helpers v1 BEGIN\n"
        )
        try:
            patcher.patch_mqa_text(rev)
            raise AssertionError("accepted reversed markers")
        except patcher.PatchError:
            c.ok(True, "rejects reversed BEGIN/END markers")

        # Atomic failure leaves target unchanged on malformed input.
        bad_path = Path(td) / "bad.py"
        bad_path.write_text(bad_cases["unpaired BEGIN"], encoding="utf-8")
        before_bad = bad_path.read_bytes()
        ok, _msg = patcher.apply_patch(str(bad_path))
        c.ok(not ok, "apply_patch fails closed on malformed markers")
        c.ok(bad_path.read_bytes() == before_bad,
             "malformed target remains byte-identical after failed apply")

        r = _run_cli("--target", str(copy), "--revert")
        c.ok(r.returncode == 0 and "reverted" in r.stdout,
             "CLI --revert reverts target")
        c.ok(copy.read_bytes() == original_bytes,
             "--revert restores exact pre-patch bytes")
        c.ok((os.stat(copy).st_mode & 0o7777) == test_mode,
             "mode preserved after revert")
        r = _run_cli("--target", str(copy), "--check", "--revert")
        c.ok(r.returncode == 0 and "already reverted" in r.stdout,
             "CLI --check --revert reports already reverted")

        if had_legacy_crossed:
            legacy = Path(td) / "legacy_mqa.py"
            legacy.write_text(raw_source, encoding="utf-8")
            r = _run_cli("--target", str(legacy), "--revert")
            c.ok(r.returncode == 0 and "reverted" in r.stdout,
                 "legacy crossed-qload CLI --revert succeeds")
            c.ok(legacy.read_bytes() == original_bytes,
                 "legacy crossed-qload --revert restores exact pre-v0.9.2 bytes")
            legacy.write_text(raw_source, encoding="utf-8")
            r = _run_cli("--target", str(legacy), "--apply")
            c.ok(r.returncode == 0 and "patched" in r.stdout,
                 "legacy crossed-qload CLI --apply upgrades cleanly")
            upgraded = legacy.read_text(encoding="utf-8")
            c.ok(not re.search(
                r"# >>> MQA_LOGITS_V092_PATCH:mqa_kernel_qload v1 BEGIN\n"
                r"[ \t]*# <<< MQA_LOGITS_V090_PATCH:mqa_kernel_setup_main v1 END",
                upgraded,
            ), "legacy upgrade un-crosses qload from V090 setup_main")
            c.ok(upgraded == patched,
                 "legacy upgrade output matches clean apply byte-for-byte")

        os.chmod(copy, original_mode)
    c.ok(True, "temporary patcher copies cleaned up")
    return patched


# ---------------------------------------------------------------------------
# CPU 2 - static AST / token audit
# ---------------------------------------------------------------------------
def _find_func(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"function {name} not found")


def _func_source(text: str, name: str) -> str:
    tree = ast.parse(text)
    node = _find_func(tree, name)
    seg = ast.get_source_segment(text, node)
    assert seg is not None
    return seg


_MARKER_TAGS = (
    "MQA_LOGITS_V070_PATCH",
    "MQA_LOGITS_V090_PATCH",
    "MQA_LOGITS_V092_PATCH",
)
_MARKER_RE = re.compile(
    r"^(?P<indent>[ \t]*)#[ \t]*(?P<arrow>>>>|<<<)[ \t]*"
    r"(?P<tag>MQA_LOGITS_V0(?:70|90|92)_PATCH):(?P<name>[A-Za-z0-9_]+) "
    r"v(?P<ver>[0-9]+) (?P<kind>BEGIN|END)[ \t]*$"
)


def _test_marker_nesting(c: Checks, text: str) -> None:
    stack: list[tuple[str, str, int]] = []
    seen = 0
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.rstrip()
        if not any(tag in stripped for tag in _MARKER_TAGS):
            continue
        m = _MARKER_RE.match(stripped)
        if m is None:
            raise AssertionError(
                f"malformed marker line {lineno}: {stripped!r}"
            )
        tag, name, kind, arrow = (
            m.group("tag"), m.group("name"), m.group("kind"),
            m.group("arrow"),
        )
        if (arrow == ">>>") != (kind == "BEGIN"):
            raise AssertionError(
                f"arrow/kind mismatch line {lineno}: {stripped!r}"
            )
        if kind == "BEGIN":
            stack.append((tag, name, lineno))
        else:
            if not stack:
                raise AssertionError(
                    f"unmatched END line {lineno}: {tag}:{name}"
                )
            open_tag, open_name, open_line = stack.pop()
            if (open_tag, open_name) != (tag, name):
                raise AssertionError(
                    f"crossed markers: line {lineno} END {tag}:{name} "
                    f"closes {open_tag}:{open_name} opened line {open_line}"
                )
        seen += 1
    if stack:
        raise AssertionError(f"unclosed markers: {stack}")
    c.ok(seen > 0,
         f"marker stack audit: {seen} markers properly nested, zero crossed")


def _test_static(c: Checks, original: str, patched: str) -> None:
    print("\n== CPU 2. Static AST / token audit")
    _test_marker_nesting(c, patched)
    tree = ast.parse(patched)

    for name in ("_prefill_mma_4x2_enabled", "_prefill_double_buf_enabled",
                 "_prefill_target_ctas", "_ragged_prefill_splits"):
        c.ok(any(isinstance(n, ast.FunctionDef) and n.name == name
                 for n in tree.body), f"helper {name} exists")

    c.ok('os.environ.get("VLLM_DSV41_INDEXER_PREFILL_MMA_4X2", "0")'
         in patched, "MMA_4X2 env defaults to 0")
    c.ok('os.environ.get("VLLM_DSV41_INDEXER_PREFILL_DOUBLE_BUF", "")'
         in patched, "PREFILL_DOUBLE_BUF env override exists")
    c.ok("prefill_db = _prefill_double_buf_enabled() if mma_4x2 else double_buf"
         in patched, "prefill_db isolates double_buf to mma_4x2 prefill")
    c.ok('os.environ.get("VLLM_DSV41_INDEXER_PREFILL_TARGET_CTAS", "0")'
         in patched, "TARGET_CTAS env defaults to 0")
    c.ok("min(65536, max(128, value))" in patched,
         "TARGET_CTAS positive clamp is [128, 65536]")

    # MqaLogits.__init__ and _kernel take mma_4x2 as last arg, default False.
    init = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "MqaLogits":
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and sub.name == "__init__":
                    init = sub
                    break
    c.ok(init is not None, "MqaLogits.__init__ found")
    assert init is not None
    args = init.args.args
    c.eq(args[-1].arg, "mma_4x2", "__init__ last parameter is mma_4x2")
    c.ok(isinstance(init.args.defaults[-1], ast.Constant)
         and init.args.defaults[-1].value is False,
         "__init__ mma_4x2 default is False")

    kernel_launch = _find_func(tree, "_kernel")
    c.eq(kernel_launch.args.args[-1].arg, "mma_4x2",
         "_kernel last parameter is mma_4x2")
    c.ok(isinstance(kernel_launch.args.defaults[-1], ast.Constant)
         and kernel_launch.args.defaults[-1].value is False,
         "_kernel mma_4x2 default is False")

    init_attr = None
    for node in ast.walk(init):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Attribute) and target.attr == "mma_4x2":
                    init_attr = ast.unparse(node.value)
    c.ok(init_attr is not None, "self.mma_4x2 assignment exists")
    for tok in ("mma_4x2", "not paged", "candidate_block == 0",
                "group == 8", "heads == 32", "fast_decode", "not fp8"):
        c.ok(tok in init_attr, f"mma_4x2 fail-closed condition contains {tok!r}")

    call_fn = _find_func(tree, "__call__")
    call_src = ast.unparse(call_fn)
    c.ok("if cutlass.const_expr(self.mma_4x2):" in patched
         and "(4, 2, 1)" in call_src and "make_tiled_mma" in call_src,
         "__call__ selects (4, 2, 1) make_tiled_mma under mma_4x2")
    c.ok("(1, WARPS, 1)" in call_src,
         "__call__ preserves stock (1, WARPS, 1) tiled_mma")

    kernel_fn = _find_func(tree, "kernel")
    ksrc = ast.unparse(kernel_fn)
    for tok in (
        "r_perm", "half_perm", "Int64(row + r_perm) * 32",
        "warp_m = warp_id % 4", "warp_n = warp_id // 4",
        "w_reg = cute.make_rmem_tensor(cute.make_layout(8), Float32)",
        "w_reg[wi * 2]", "w_reg[wi * 2 + 1]", "w_reg[w_idx]",
        "my_len0", "my_len1", "my_mask0", "my_mask1",
        "m_iter = (i // 4) % 4",
        "n_iter = i // 16",
        "h_sub = (i % 4) // 2",
        "j = i % 2",
        "local_r = m_iter // 2",
        "w_idx = m_iter * 2 + h_sub",
        "s_idx = local_r * 8 + n_iter * 2 + j",
        "sums[s_idx] = sums[s_idx] + score",
        "n_blk = n_iter * 2 + warp_n",
        "(lane % 4) * 2 + j", "gOut[real_r, key]",
        "blk == num_blks - 1", "Float32(float('inf'))",
        "gBlockMax[real_r, blk]",
    ):
        c.ok(tok.replace("'", '"') in patched or tok in patched,
             f"kernel contains {tok!r}")
    c.ok(ksrc.count("if cutlass.const_expr(self.mma_4x2):") >= 5,
         "kernel has mma_4x2 branches for Q, weights, multi, db and single")
    c.ok(patched.count("w_reg[w_idx]") == 3,
         "all three ragged tile loops reduce through w_reg")
    c.ok("head_slot, column = tScS[i]" not in patched,
         "no runtime tScS[i] head_slot/column derivation remains")
    for formula in (
        "m_iter = (i // 4) % 4",
        "n_iter = i // 16",
        "h_sub = (i % 4) // 2",
        "j = i % 2",
        "local_r = m_iter // 2",
        "w_idx = m_iter * 2 + h_sub",
        "s_idx = local_r * 8 + n_iter * 2 + j",
    ):
        c.eq(patched.count(formula), 3,
             f"compile-time formula present in all 3 ragged loops: {formula}")
    c.ok(
        patched.count("for rf_r in cutlass.range_constexpr(8):") >= 1
        and patched.count("for r in cutlass.range_constexpr(8):") >= 1,
        "row-length/mask extraction uses compile-time 8-row loops",
    )
    c.ok("if same_start == 0:" in patched,
         "multi-request same_start == 0 path retained")
    c.ok("for db_tile in cutlass.range" in patched
         and "for tile in cutlass.range(tile_begin, single_end" in patched
         and "for rf_tile in cutlass.range(rf_tile_begin" in patched,
         "single, double-buffer and multi-request tile loops present")

    # P0-1: double-buffer tile-0 prologue guard (AST-verified nesting).
    c.ok("# >>> MQA_LOGITS_V092_PATCH:mqa_kernel_db_guard v1 BEGIN" in patched,
         "MQA_LOGITS_V092_PATCH:mqa_kernel_db_guard marker exists")
    ksrc = _func_source(patched, "kernel")
    i_tk = ksrc.rindex("tKsK1 = thr_store.partition_D(sK1)")
    i_guard = ksrc.index("if tile_begin < tile_end:", i_tk)
    i_db_for = ksrc.index(
        "for db_tile in cutlass.range(tile_begin, tile_end, unroll=1):",
        i_tk,
    )
    c.ok(i_tk < i_guard < i_db_for,
         "if tile_begin < tile_end sits between tKsK1 and db_tile loop")
    for decl in ("present_buf", "listed_buf", "pos_buf", "page_buf",
                 "codes_buf", "scales_buf", "rK"):
        c.ok(f"{decl} =" in ksrc[:i_guard],
             f"{decl} declared before db-guard prologue")

    parent = {}
    for node in ast.walk(kernel_fn):
        for child in ast.iter_child_nodes(node):
            parent[child] = node
    db_for = None
    guard_if = None
    for node in ast.walk(kernel_fn):
        if not (
            isinstance(node, ast.For)
            and isinstance(node.target, ast.Name)
            and node.target.id == "db_tile"
            and isinstance(node.iter, ast.Call)
            and ast.unparse(node.iter).startswith(
                "cutlass.range(tile_begin, tile_end"
            )
        ):
            continue
        par = parent[node]
        siblings = getattr(par, "body", [])
        idx = siblings.index(node) if node in siblings else -1
        prev = siblings[idx - 1] if idx > 0 else None
        if (
            isinstance(prev, ast.If)
            and ast.unparse(prev.test) == "tile_begin < tile_end"
        ):
            db_for = node
            guard_if = prev
            break
    c.ok(db_for is not None, "AST finds db_tile loop over tile_begin..tile_end")
    assert db_for is not None
    c.ok(
        isinstance(guard_if, ast.If)
        and ast.unparse(guard_if.test) == "tile_begin < tile_end",
        "AST: db_tile loop is immediately preceded by sibling "
        "`if tile_begin < tile_end:` guard",
    )
    assert isinstance(guard_if, ast.If)
    c.ok(guard_if.lineno < db_for.lineno,
         "AST: guard terminates before db_tile loop starts")

    has_db_index = False
    has_prologue_copy = False
    has_prologue_barrier = False
    has_prologue_init = False
    for node in ast.walk(guard_if):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "db_index":
                    if "Int64(start + db_key)" in ast.unparse(node.value):
                        has_db_index = True
                if isinstance(target, ast.Name) and target.id == "db_tile_page_ok":
                    if "Int32(0)" in ast.unparse(node.value):
                        has_prologue_init = True
        if isinstance(node, ast.Call):
            call_src = ast.unparse(node)
            func_src = ast.unparse(node.func)
            if func_src == "cute.copy" and "tKsK0" in call_src and "rK" in call_src:
                has_prologue_copy = True
            if func_src == "cute.arch.barrier":
                has_prologue_barrier = True
    c.ok(has_prologue_init,
         "AST: db_tile_page_ok = Int32(0) nested inside guard")
    c.ok(has_prologue_copy and has_prologue_barrier,
         "AST: prologue cute.copy(..., tKsK0) + barrier nested inside guard")
    c.ok(has_db_index,
         "AST: db_index = Int64(start + db_key) nested inside guard "
         "(not just substring match)")

    # Paged and candidate kernels remain untouched, source-identical.
    for name in ("paged_mqa_logits", "candidate_mqa_logits"):
        c.ok(_func_source(original, name) == _func_source(patched, name),
             f"{name} is source-identical (untouched)")
        c.ok("mma_4x2" not in _func_source(patched, name),
             f"{name} does not reference mma_4x2")

    # Ragged host wiring: gate and aligned/tail calls.
    ragged_fn = _find_func(tree, "mqa_logits")
    ragged_src = ast.unparse(ragged_fn)
    gate = None
    for node in ast.walk(ragged_fn):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "mma_4x2":
                    gate = ast.unparse(node.value)
    c.ok(gate is not None, "mqa_logits computes host mma_4x2 gate")
    for tok in ("aligned > 0", "_prefill_mma_4x2_enabled()",
                "group == 8", "heads == 32", "fast_decode"):
        c.ok(tok in gate, f"ragged gate checks {tok!r}")

    launch_calls = []
    for node in ast.walk(ragged_fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id == "_kernel":
            launch_calls.append(node)
    c.eq(len(launch_calls), 2, "ragged prefill has aligned + tail _kernel calls")
    aligned_call, tail_call = launch_calls
    c.ok(isinstance(aligned_call.args[-1], ast.Name)
         and aligned_call.args[-1].id == "mma_4x2",
         "aligned branch passes mma_4x2")
    c.ok(isinstance(tail_call.args[-1], ast.Constant)
         and tail_call.args[-1].value is False,
         "tail branch passes mma_4x2=False")


# ---------------------------------------------------------------------------
# CPU 3 - pure-Python geometry / FP32 simulation
# ---------------------------------------------------------------------------
def _f32(x: float) -> float:
    return ctypes.c_float(x).value


def _f32_bits(x: float) -> bytes:
    return struct.pack("<f", x)


def _sim_butterfly(vals: list[float]) -> list[float]:
    out = list(vals)
    for off in (4, 8, 16):
        bit = off // 4
        out = [_f32(out[g] + out[g ^ bit]) for g in range(8)]
    return out


def _test_geometry_and_reduction(c: Checks) -> None:
    print("\n== CPU 3. (4,2,1) geometry and FP32 summation simulation")

    # 3.1 slot permutation bijection
    slots = []
    for m in range(16):
        r = (m // 8) * 4 + (m % 4)
        half = (m // 4) % 2
        slots.append((r, half))
    c.eq(sorted(slots),
         sorted((r, h) for r in range(8) for h in range(2)),
         "(r_perm, half_perm) <-> slot_m is a bijection on 0..15")

    def slot_of_coord(head_slot: int):
        m = head_slot // 16
        t = head_slot % 16
        r = (m // 8) * 4 + (m % 4)
        half = (m // 4) % 2
        return r, half * 16 + t

    # 3.2 warp ownership and coverage
    all_pairs = set()
    warp_pairs = {}
    for wid in range(8):
        warp_m = wid % 4
        warp_n = wid // 4
        wpairs = set()
        heads_by_row = {0: set(), 1: set()}
        blocks = set()
        for sub_tid in range(32):
            tid = wid * 32 + sub_tid
            lane = tid % 32
            g = lane // 4
            t = lane % 4
            for c_idx in range(4):
                local_r = c_idx // 2
                half_w = c_idx % 2
                row = local_r * 4 + warp_m
                for h_sub in range(2):
                    head = half_w * 16 + g + 8 * h_sub
                    heads_by_row[local_r].add(head)
                    for n_iter in range(4):
                        n_blk = n_iter * 2 + warp_n
                        blocks.add(n_blk)
                        for j in range(2):
                            key = n_blk * 8 + 2 * t + j
                            wpairs.add((row, head, key))
        warp_pairs[wid] = wpairs
        c.ok(heads_by_row[0] == set(range(32))
             and heads_by_row[1] == set(range(32)),
             f"warp {wid} owns all 32 heads of both its rows")
        c.ok(blocks == {warp_n, 2 + warp_n, 4 + warp_n, 6 + warp_n},
             f"warp {wid} owns 4 complete 8-key blocks")
        c.eq(len(wpairs), 2 * 32 * 32,
             f"warp {wid} covers 2 rows x 32 heads x 32 keys")
        c.ok(not (all_pairs & wpairs),
             f"warp {wid} pairs do not overlap earlier warps")
        all_pairs |= wpairs
    c.eq(len(all_pairs), 8 * 32 * 64,
         "8 warps cover all 8x32x64 (row,head,key) triples exactly once")
    for row in range(8):
        for blk in range(8):
            owners = []
            for wid in range(8):
                warp_m = wid % 4
                warp_n = wid // 4
                if warp_m != row % 4:
                    continue
                if blk % 2 == warp_n:
                    owners.append(wid)
            c.eq(len(owners), 1,
                 f"row {row} block {blk} is wholly inside one warp")
        # Every row's 32 heads live in one warp per key parity; each such
        # warp owns all 32 heads (verified above).
        parity_warps = [wid for wid in range(8)
                        if wid % 4 == row % 4]
        c.eq(len(parity_warps), 2,
             f"row {row} is handled by two warps (key parity 0/1)")

    # 3.3 weight register mapping for every thread x every acc element
    weight_bank = list(range(256))
    mismatches = 0
    covered = set()
    for tid in range(256):
        warp_id = tid // 32
        warp_m = warp_id % 4
        warp_n = warp_id // 4
        lane = tid % 32
        g = lane // 4
        t = lane % 4
        w_reg = [None] * 8
        for local_r in range(2):
            real_r = local_r * 4 + warp_m
            for half_w in range(2):
                wi = local_r * 2 + half_w
                w_reg[wi * 2] = weight_bank[
                    real_r * 32 + half_w * 16 + g
                ]
                w_reg[wi * 2 + 1] = weight_bank[
                    real_r * 32 + half_w * 16 + g + 8
                ]
        for c_idx in range(4):
            for h_sub in range(2):
                head_slot = 64 * c_idx + 16 * warp_m + g + 8 * h_sub
                row, head = slot_of_coord(head_slot)
                local_r = head_slot // 128
                half_w = (head_slot // 64) % 2
                wi = local_r * 2 + half_w
                for n_iter in range(4):
                    for j in range(2):
                        column = 16 * n_iter + 8 * warp_n + 2 * t + j
                        w_idx = ((head_slot // 64) * 2
                                 + ((head_slot % 16) // 8))
                        if w_idx != wi * 2 + h_sub:
                            mismatches += 1
                        if w_reg[w_idx] != row * 32 + head:
                            mismatches += 1
                        covered.add((head_slot, column))
    c.eq(mismatches, 0,
         "w_idx matches w_reg[wi*2+h_sub] for all 256 threads x 64 acc elements")
    c.eq(len(covered), 256 * 64,
         "thread acc coordinates cover all 256x64 logical (head,key) pairs")

    # Exact CUTLASS tScS layout on the container:
    #   ((2,2),4,4):((1@1,8@0),64@0,16@1)
    # Each mode entry is (size, (basis0, basis1)) with basis0 = head_slot
    # (M) coordinate and basis1 = column (N) coordinate.  Nested shape
    # (2,2) flattens colexicographically (first submode fastest).
    layout_modes = (
        ((2, (0, 1)), (2, (8, 0))),
        ((4, (64, 0)),),
        ((4, (0, 16)),),
    )

    def eval_tscs_layout(idx: int) -> tuple[int, int]:
        rem = idx
        comp = [0, 0]
        for mode in layout_modes:
            for size, basis in mode:
                coord = rem % size
                rem //= size
                comp[0] += basis[0] * coord
                comp[1] += basis[1] * coord
        assert rem == 0
        return comp[0], comp[1]

    layout_mismatches = 0
    layout_points = 0
    for tid in range(256):
        warp_id = tid // 32
        warp_m = warp_id % 4
        warp_n = warp_id // 4
        lane = tid % 32
        g = lane // 4
        tl = lane % 4
        base_m = 16 * warp_m + g
        base_n = 8 * warp_n + 2 * tl
        for i in range(64):
            off_m, off_n = eval_tscs_layout(i)
            m_iter = (i // 4) % 4
            n_iter = i // 16
            h_sub = (i % 4) // 2
            j = i % 2
            head_slot, column = off_m + base_m, off_n + base_n
            if (off_m, off_n) != (64 * m_iter + 8 * h_sub,
                                  16 * n_iter + j):
                layout_mismatches += 1
            if (head_slot, column) != (
                64 * m_iter + 16 * warp_m + g + 8 * h_sub,
                16 * n_iter + 8 * warp_n + 2 * tl + j,
            ):
                layout_mismatches += 1
            local_r_formula = m_iter // 2
            if local_r_formula != head_slot // 128:
                layout_mismatches += 1
            if m_iter * 2 + h_sub != (
                (head_slot // 64) * 2 + ((head_slot % 16) // 8)
            ):
                layout_mismatches += 1
            if (local_r_formula * 8 + n_iter * 2 + j) != (
                local_r_formula * 8 + (column // 16) * 2 + (column % 2)
            ):
                layout_mismatches += 1
            if (m_iter, n_iter, h_sub, j) != (
                (i // 4) % 4, i // 16, (i % 4) // 2, i % 2
            ):
                layout_mismatches += 1
            layout_points += 1
    c.eq(layout_mismatches, 0,
         "compile-time formulas match CUTLASS tScS layout "
         "((2,2),4,4):((1@1,8@0),64@0,16@1) for all 256 threads x 64 elements")
    c.eq(layout_points, 256 * 64,
         "layout verified over all 16384 thread x acc coordinates")

    # 3.4 FP32 exact summation equivalence
    rng = random.Random(20261214)

    def make_scores(mode: str, n_keys: int = 128):
        scores = [
            [[0.0] * n_keys for _ in range(HEADS)]
            for _ in range(8)
        ]
        weights = [[0.0] * HEADS for _ in range(8)]
        for r in range(8):
            for h in range(HEADS):
                weights[r][h] = _f32((rng.random() - 0.5) * 0.4)
                for k in range(n_keys):
                    if mode == "random":
                        scores[r][h][k] = _f32(rng.uniform(-4.0, 4.0))
                    else:
                        # Adversarial cancellation / rounding stress.
                        pat = (1.0e8, 1.0, -1.0e8, 1.0, 1.0e-3, 1.0e8)
                        scale = pat[(h + k + r) % len(pat)]
                        if (h + k) % 2:
                            scale = -scale
                        scores[r][h][k] = _f32(scale)
        return scores, weights

    def head_term(scores, weights, r, h, k):
        relu = scores[r][h][k] if scores[r][h][k] > 0.0 else _f32(0.0)
        return _f32(relu * weights[r][h])

    def sim_1x8(scores, weights, r, k):
        vals = []
        for g in range(8):
            s = _f32(0.0)
            for h in (g, g + 8, 16 + g, 16 + g + 8):
                s = _f32(s + head_term(scores, weights, r, h, k))
            vals.append(s)
        red = _sim_butterfly(vals)
        assert all(_f32_bits(v) == _f32_bits(red[0]) for v in red)
        return red[0]

    def sim_4x2(scores, weights, r, k, abs_k=None):
        if abs_k is None:
            abs_k = k
        warp_m = r % 4
        local_r = r // 4
        n_blk = k // 8
        warp_n = n_blk % 2
        n_iter_key = k // 16
        t = (k % 8) // 2
        j_key = k % 2
        lane_group = {}
        for g in range(8):
            sums = [_f32(0.0)] * 16
            for i in range(64):
                # Pure compile-time formulas from the verified tScS layout.
                m_iter = (i // 4) % 4
                n_iter = i // 16
                h_sub = (i % 4) // 2
                j = i % 2
                head_slot = 64 * m_iter + 16 * warp_m + g + 8 * h_sub
                column = 16 * n_iter + 8 * warp_n + 2 * t + j
                lr = m_iter // 2
                w_idx = m_iter * 2 + h_sub
                s_idx = lr * 8 + n_iter * 2 + j
                assert w_idx == (head_slot // 64) * 2 + ((head_slot % 16) // 8)
                assert s_idx == lr * 8 + (column // 16) * 2 + (column % 2)
                r_w, h_w = slot_of_coord(head_slot)
                score = _f32(
                    head_term(scores, weights, r_w, h_w, abs_k)
                )
                sums[s_idx] = _f32(sums[s_idx] + score)
            lane_group[g] = sums[local_r * 8 + n_iter_key * 2 + j_key]
        red = _sim_butterfly([lane_group[g] for g in range(8)])
        assert all(_f32_bits(v) == _f32_bits(red[0]) for v in red)
        return red[0]

    for mode in ("random", "adversarial"):
        scores, weights = make_scores(mode, 128)
        max_diff = 0.0
        for r in range(8):
            for k in range(64):
                a = sim_1x8(scores, weights, r, k)
                b = sim_4x2(scores, weights, r, k)
                diff = abs(_f32(a) - _f32(b))
                max_diff = max(max_diff, diff)
                if _f32_bits(a) != _f32_bits(b):
                    raise AssertionError(
                        f"{mode} r={r} k={k}: 1x8={a} 4x2={b}"
                    )
        c.eq(max_diff, 0.0,
             f"FP32 reduction exact vs (1,8,1) on {mode} values")

    # 3.5 multi-request ragged simulation + block_max + newest-block pin
    starts = [0, 0, 16, 16, 20, 20, 7, 7]
    lens = [13, 37, 5, 64, 17, 29, 41, 8]
    scores, weights = make_scores("random", 128)
    mask_modes = {"single": [1] * 8}

    def row_block_max(totals, ln):
        nb = (ln + 7) // 8
        out = []
        for b in range(nb):
            vals = [
                totals[k] for k in range(b * 8, min(ln, (b + 1) * 8))
            ]
            m = max(vals)
            if b == nb - 1:
                m = float("inf")
            out.append(m)
        return out

    def check_row_values(tag, out_vals, out_bm):
        for r in range(8):
            ln = lens[r]
            totals_1 = []
            totals_4 = []
            for local_k in range(ln):
                abs_k = starts[r] + local_k
                totals_1.append(sim_1x8(scores, weights, r, abs_k))
                totals_4.append(sim_4x2(scores, weights, r, local_k, abs_k))
            if out_vals[r][:ln] != totals_4:
                raise AssertionError(f"{tag} row {r} logits differ from 4x2")
            if any(_f32_bits(a) != _f32_bits(b)
                   for a, b in zip(totals_1, totals_4)):
                raise AssertionError(f"{tag} row {r} 1x8 vs 4x2 not exact")
            bm = row_block_max(totals_4, ln)
            if out_bm[r] != bm:
                raise AssertionError(f"{tag} row {r} block_max mismatch")
        c.ok(True, f"{tag}: logits + emit_block_max bit-exact multi-req")

    # Single-request (same_start == 1) semantics on same rows.
    single_vals = {}
    single_bm = {}
    for r in range(8):
        single_vals[r] = [
            sim_4x2(scores, weights, r, k, starts[r] + k)
            for k in range(lens[r])
        ]
        single_bm[r] = row_block_max(single_vals[r], lens[r])
    check_row_values("same_start==1", single_vals, single_bm)

    # Multi-request same_start == 0 passes: unique starts, row_mask gates.
    multi_vals = {r: [] for r in range(8)}
    multi_bm = {r: [] for r in range(8)}
    for pass_i in range(8):
        pass_start = starts[pass_i]
        if lens[pass_i] == 0:
            continue
        if any(pass_i > r and lens[r] > 0 and starts[r] == pass_start
               for r in range(8)):
            continue
        row_mask = [
            1 if (lens[r] > 0 and starts[r] == pass_start) else 0
            for r in range(8)
        ]
        pass_len = max(
            (lens[r] if row_mask[r] else 0) for r in range(8)
        )
        if pass_len <= 0:
            continue
        for r in range(8):
            if not row_mask[r]:
                continue
            vals = [
                sim_4x2(scores, weights, r, k, pass_start + k)
                for k in range(lens[r])
            ]
            multi_vals[r] = vals
            multi_bm[r] = row_block_max(vals, lens[r])
    check_row_values("same_start==0", multi_vals, multi_bm)

    # 3.6 splits formula tests using the actual patched helper source
    patched = patcher.patch_mqa_text(
        DEFAULT_TARGET.read_text(encoding="utf-8")
    )
    ptree = ast.parse(patched)
    wanted = {
        "_double_buf_enabled",
        "_prefill_mma_4x2_enabled",
        "_prefill_double_buf_enabled",
        "_prefill_target_ctas",
        "_ragged_prefill_splits",
    }
    body = [
        n for n in ptree.body
        if isinstance(n, ast.FunctionDef) and n.name in wanted
    ]
    ns: dict = {"os": os, "KEYS": 64, "TILES_PER_CTA": 8}
    exec(compile(ast.Module(body=body, type_ignores=[]),
                 "<v092_helpers>", "exec"), ns)
    splits_fn = ns["_ragged_prefill_splits"]
    mma_fn = ns["_prefill_mma_4x2_enabled"]
    prefill_db_fn = ns["_prefill_double_buf_enabled"]
    old_env = {
        k: os.environ.get(k)
        for k in (
            "VLLM_DSV41_INDEXER_DOUBLE_BUF",
            "VLLM_DSV41_INDEXER_PREFILL_DOUBLE_BUF",
            "VLLM_DSV41_INDEXER_PREFILL_MMA_4X2",
            "VLLM_DSV41_INDEXER_PREFILL_TARGET_CTAS",
        )
    }
    try:
        os.environ.pop("VLLM_DSV41_INDEXER_PREFILL_MMA_4X2", None)
        c.eq(mma_fn(), False, "MMA_4X2 default is disabled")
        os.environ["VLLM_DSV41_INDEXER_PREFILL_MMA_4X2"] = "1"
        c.eq(mma_fn(), True, "MMA_4X2=1 enables gate")
        os.environ["VLLM_DSV41_INDEXER_PREFILL_MMA_4X2"] = "0"
        c.eq(mma_fn(), False, "MMA_4X2=0 disables gate")

        # All 6 DOUBLE_BUF x PREFILL_DOUBLE_BUF env combinations.
        for global_raw in (None, "0", "1"):
            for prefill_raw in (None, "0", "1"):
                for key in ("VLLM_DSV41_INDEXER_DOUBLE_BUF",
                            "VLLM_DSV41_INDEXER_PREFILL_DOUBLE_BUF"):
                    os.environ.pop(key, None)
                if global_raw is not None:
                    os.environ["VLLM_DSV41_INDEXER_DOUBLE_BUF"] = global_raw
                if prefill_raw is not None:
                    os.environ[
                        "VLLM_DSV41_INDEXER_PREFILL_DOUBLE_BUF"
                    ] = prefill_raw
                if prefill_raw is None:
                    expected = global_raw == "1"
                else:
                    expected = prefill_raw == "1"
                c.eq(
                    prefill_db_fn(), expected,
                    f"PREFILL_DOUBLE_BUF global={global_raw!r} "
                    f"prefill={prefill_raw!r}",
                )
        for key in ("VLLM_DSV41_INDEXER_DOUBLE_BUF",
                    "VLLM_DSV41_INDEXER_PREFILL_DOUBLE_BUF"):
            os.environ.pop(key, None)

        def expected_stock(n, g):
            tiles = (n + 63) // 64
            return min(tiles, max(1, (n + 511) // 512,
                                  (128 + max(g, 1) - 1) // max(g, 1)))

        def expected_target(n, g, t):
            tiles = (n + 63) // 64
            return min(tiles, max(1, (t + max(g, 1) - 1) // max(g, 1)))

        os.environ["VLLM_DSV41_INDEXER_PREFILL_TARGET_CTAS"] = "0"
        for n in (64, 129, 4096, 65536, 1048576):
            for g in (1, 3, 8, 128):
                c.eq(splits_fn(n, g), expected_stock(n, g),
                     f"TARGET_CTAS=0 stock splits n={n} g={g}")
        for raw in ("abc", "", "-5", "0", "1.5"):
            os.environ["VLLM_DSV41_INDEXER_PREFILL_TARGET_CTAS"] = raw
            for n, g in ((64, 8), (65536, 8), (1048576, 1)):
                c.eq(splits_fn(n, g), expected_stock(n, g),
                     f"invalid TARGET_CTAS={raw!r} falls back to stock "
                     f"n={n} g={g}")
        for target in (244, 488, 976):
            os.environ["VLLM_DSV41_INDEXER_PREFILL_TARGET_CTAS"] = str(target)
            for n in (64, 4096, 65536, 1048576):
                for g in (1, 3, 8, 128):
                    c.eq(splits_fn(n, g), expected_target(n, g, target),
                         f"TARGET_CTAS={target} splits n={n} g={g}")
        os.environ["VLLM_DSV41_INDEXER_PREFILL_TARGET_CTAS"] = "1"
        c.eq(splits_fn(1048576, 8), expected_target(1048576, 8, 128),
             "positive TARGET_CTAS clamps low to 128")
        os.environ["VLLM_DSV41_INDEXER_PREFILL_TARGET_CTAS"] = "999999999"
        c.eq(splits_fn(1048576, 8), expected_target(1048576, 8, 65536),
             "positive TARGET_CTAS clamps high to 65536")
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def run_cpu_selftest(target: Path) -> int:
    c = Checks()
    print(f"target={target}")
    patched = _test_patcher_lifecycle(c, target)
    _test_static(c, target.read_text(encoding="utf-8"), patched)
    _test_geometry_and_reduction(c)
    print(f"\nCPU selftest passed: {c.passed} checks")
    return 0


# ---------------------------------------------------------------------------
# GPU helpers
# ---------------------------------------------------------------------------
@contextmanager
def _env(**kwargs):
    keys = set(kwargs) | {"VLLM_DSV41_INDEXER_PREFILL_DOUBLE_BUF"}
    old = {k: os.environ.get(k) for k in keys}
    try:
        for k in keys:
            if k == "VLLM_DSV41_INDEXER_PREFILL_DOUBLE_BUF":
                # Default explicit empty string so ambient shell env can never
                # silently override DOUBLE_BUF-based tests.
                os.environ[k] = str(kwargs.get(k, ""))
            else:
                os.environ[k] = str(kwargs[k])
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _load_mqa_module(mqa_src: str | None):
    if not mqa_src:
        return importlib.import_module(PKG_NAME + ".mqa_logits")
    importlib.import_module(PKG_NAME)
    importlib.import_module(PKG_NAME + ".codecs")
    path = Path(mqa_src).resolve()
    name = PKG_NAME + ".mqa_logits_v092_custom"
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load mqa module from {path}")
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = PKG_NAME
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _gpu_q(torch, device, rows: int, seed: int, scale_mode: str = "normal"):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    qv = torch.randint(0, 256, (rows, HEADS, 64),
                       dtype=torch.uint8, device=device, generator=gen)
    if scale_mode == "normal":
        qs = torch.randint(120, 135, (rows, HEADS, 4),
                           dtype=torch.uint8, device=device, generator=gen)
    elif scale_mode == "extreme":
        vals = torch.tensor([1, 127, 250], dtype=torch.uint8, device=device)
        idx = torch.randint(0, 3, (rows, HEADS, 4),
                            device=device, generator=gen)
        qs = vals[idx]
    elif scale_mode == "ones":
        qs = torch.ones((rows, HEADS, 4),
                        dtype=torch.uint8, device=device)
    else:
        raise ValueError(scale_mode)
    w = (torch.rand((rows, HEADS), dtype=torch.float32,
                    device=device, generator=gen) - 0.5) * 0.2
    return qv.contiguous(), qs.contiguous(), w.contiguous()


def _gpu_k(torch, device, n_keys: int, seed: int,
           scale_mode: str = "normal"):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    kv = torch.randint(0, 256, (n_keys, 64),
                       dtype=torch.uint8, device=device, generator=gen)
    if scale_mode == "normal":
        ks = torch.randint(120, 135, (n_keys, 4),
                           dtype=torch.uint8, device=device, generator=gen)
    elif scale_mode == "extreme":
        vals = torch.tensor([1, 127, 250], dtype=torch.uint8, device=device)
        idx = torch.randint(0, 3, (n_keys, 4),
                            device=device, generator=gen)
        ks = vals[idx]
    elif scale_mode == "ones":
        ks = torch.ones((n_keys, 4), dtype=torch.uint8, device=device)
    else:
        raise ValueError(scale_mode)
    return kv.contiguous(), ks.contiguous()


def _make_ragged(torch, device, rows: int, n_keys: int, multi: bool):
    starts = [0] * rows
    lens = [0] * rows
    if not multi:
        for i in range(rows):
            if i % 5 == 0:
                ln = max(1, n_keys // 5 - (i * 3) % max(1, n_keys // 8))
            else:
                ln = n_keys - ((i * 13) % max(1, n_keys // 2 + 1))
            lens[i] = max(1, min(n_keys, ln))
    else:
        n_req = 4
        bounds = [0]
        for q in range(1, n_req):
            bounds.append(max(1, (n_keys * q) // n_req))
        bounds.append(n_keys)
        for i in range(rows):
            req = i % n_req
            req_start = bounds[req]
            req_len = max(1, bounds[req + 1] - req_start)
            ln = req_len - ((i * 5) % max(1, req_len // 2 + 1))
            ln = max(1, min(req_len, ln))
            starts[i] = req_start
            lens[i] = ln
    return (
        torch.tensor(starts, dtype=torch.int32, device=device),
        torch.tensor([starts[i] + lens[i] for i in range(rows)],
                     dtype=torch.int32, device=device),
    )


def _assert_exact_slice(torch, a, b, label: str) -> float:
    if a.numel() == 0:
        return 0.0
    bit_equal = torch.equal(
        a.contiguous().view(torch.int32),
        b.contiguous().view(torch.int32),
    )
    if bit_equal:
        return 0.0
    finite = torch.isfinite(a) & torch.isfinite(b)
    diff = float((a[finite] - b[finite]).abs().max().item()) if finite.any() else float("inf")
    raise AssertionError(
        f"{label}: bit_equal={bit_equal} max_abs_diff={diff}"
    )


def _compare_exact(torch, mod, device, qv, qs, w, kv, ks,
                   starts, ends, max_len, db: int, emit: bool,
                   target_ctas: int, label: str,
                   prefill_db: str | None = None) -> tuple[int, float]:
    rows = int(qv.shape[0])
    padded = (max_len + 3) // 4 * 4
    ws_ref = torch.empty(rows * padded, dtype=torch.float32, device=device)
    ws_got = torch.empty(rows * padded, dtype=torch.float32, device=device)
    if emit:
        nb_max = (max_len + 7) // 8
        bm_cols = ((nb_max + 3) // 4) * 4
        bm_ref = torch.empty((rows, bm_cols), dtype=torch.float32,
                             device=device)
        bm_got = torch.empty((rows, bm_cols), dtype=torch.float32,
                             device=device)
    else:
        bm_ref = None
        bm_got = None
    pref_env = "" if prefill_db is None else str(prefill_db)
    with _env(
        VLLM_DSV41_INDEXER_PREFILL_MMA_4X2="0",
        VLLM_DSV41_INDEXER_PREFILL_TARGET_CTAS=str(target_ctas),
        VLLM_DSV41_INDEXER_DOUBLE_BUF=str(db),
        VLLM_DSV41_INDEXER_PREFILL_DOUBLE_BUF=pref_env,
    ):
        logits_ref = mod.mqa_logits(
            qv, qs, kv, ks, w, starts, ends, max_len,
            out_workspace=ws_ref, block_max_out=bm_ref,
        )
    with _env(
        VLLM_DSV41_INDEXER_PREFILL_MMA_4X2="1",
        VLLM_DSV41_INDEXER_PREFILL_TARGET_CTAS=str(target_ctas),
        VLLM_DSV41_INDEXER_DOUBLE_BUF=str(db),
        VLLM_DSV41_INDEXER_PREFILL_DOUBLE_BUF=pref_env,
    ):
        logits_got = mod.mqa_logits(
            qv, qs, kv, ks, w, starts, ends, max_len,
            out_workspace=ws_got, block_max_out=bm_got,
        )
    torch.cuda.synchronize()
    starts_cpu = starts.detach().cpu().tolist()
    ends_cpu = ends.detach().cpu().tolist()
    elems = 0
    max_diff = 0.0
    for r in range(rows):
        ln = int(ends_cpu[r]) - int(starts_cpu[r])
        if ln <= 0:
            continue
        max_diff = max(max_diff, _assert_exact_slice(
            torch, logits_ref[r, :ln], logits_got[r, :ln],
            f"{label} logits row={r} len={ln}",
        ))
        elems += ln
        if emit:
            nb = (ln + 7) // 8
            bm_ref_r = bm_ref[r, :nb].clone()
            bm_got_r = bm_got[r, :nb].clone()
            max_diff = max(max_diff, _assert_exact_slice(
                torch, bm_ref_r, bm_got_r,
                f"{label} block_max row={r} nb={nb}",
            ))
            elems += nb
    return elems, max_diff


def _capture_kernel_args(mod, fn):
    calls = []
    orig = mod._kernel

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return lambda *launch_args, **launch_kwargs: None

    mod._kernel = spy
    try:
        fn()
    finally:
        mod._kernel = orig
    return calls


def _test_prefill_db_isolation(torch, mod, device, max_seq_len: int):
    print("\n== GPU Tier-1 env isolation: DOUBLE_BUF vs PREFILL_DOUBLE_BUF")
    rows = 8
    n = min(max_seq_len, 256)
    qv, qs, w = _gpu_q(torch, device, rows, 8100)
    kv, ks = _gpu_k(torch, device, n, 8200)
    starts = torch.zeros(rows, dtype=torch.int32, device=device)
    ends = torch.full((rows,), n, dtype=torch.int32, device=device)

    blocks = 2
    block_size = 64
    k_cache = torch.zeros(
        (blocks, block_size, 68), dtype=torch.uint8, device=device
    )
    block_table = torch.zeros((rows, 2), dtype=torch.int32, device=device)
    lens = torch.full((rows,), block_size, dtype=torch.int32, device=device)
    candidates = torch.zeros((rows, 2), dtype=torch.int32, device=device)

    def capture_all():
        calls_mqa = _capture_kernel_args(
            mod,
            lambda: mod.mqa_logits(
                qv, qs, kv, ks, w, starts, ends, n,
            ),
        )
        calls_paged = _capture_kernel_args(
            mod,
            lambda: mod.paged_mqa_logits(
                qv, qs, k_cache, w, lens, block_table,
                next_n=1, max_len=block_size, splits=1,
            ),
        )
        calls_cand = _capture_kernel_args(
            mod,
            lambda: mod.candidate_mqa_logits(
                qv, qs, k_cache, w, lens, block_table,
                next_n=1, candidates=candidates,
                candidate_block_size=64, splits=1,
            ),
        )
        assert calls_mqa and calls_paged and calls_cand
        return calls_mqa[0][0], calls_paged[0][0], calls_cand[0][0]

    cases = [
        ("production DOUBLE_BUF=0 PREFILL_DOUBLE_BUF=1",
         "0", "1", True, False),
        ("override DOUBLE_BUF=1 PREFILL_DOUBLE_BUF=0",
         "1", "0", False, True),
        ("fallback DOUBLE_BUF=0 PREFILL_DOUBLE_BUF unset",
         "0", "", False, False),
        ("fallback DOUBLE_BUF=1 PREFILL_DOUBLE_BUF unset",
         "1", "", True, True),
    ]
    summary = {}
    for label, global_db, prefill_db, want_mqa, want_decode in cases:
        with _env(
            VLLM_DSV41_INDEXER_PREFILL_MMA_4X2="1",
            VLLM_DSV41_INDEXER_PREFILL_TARGET_CTAS="976",
            VLLM_DSV41_INDEXER_DOUBLE_BUF=global_db,
            VLLM_DSV41_INDEXER_PREFILL_DOUBLE_BUF=prefill_db,
        ):
            mqa_args, paged_args, cand_args = capture_all()
        mqa_db = bool(mqa_args[9])
        paged_db = bool(paged_args[9])
        cand_db = bool(cand_args[9])
        assert mqa_db == want_mqa, (label, "mqa_logits", mqa_db)
        assert paged_db == want_decode, (label, "paged_mqa_logits", paged_db)
        assert cand_db == want_decode, (label, "candidate_mqa_logits", cand_db)
        summary[label] = {
            "mqa_prefill_db": mqa_db,
            "paged_double_buf": paged_db,
            "candidate_double_buf": cand_db,
        }
        print(
            f"   ok  {label}: mqa_logits prefill_db={mqa_db} "
            f"paged_db={paged_db} candidate_db={cand_db}"
        )
    return summary


def _exactness_suite(torch, mod, device, max_seq_len: int):
    print("\n== GPU Tier-1 exactness: MMA_4X2=0 vs 1 (bitwise)")
    ns = [n for n in (64, 129, 4096, 32768, 65536, 262144, 524288)
          if n <= max_seq_len]
    if not ns:
        ns = [max(64, max_seq_len)]
    rows_list = (8, 24, 31, 48, 64)
    variants = [
        (0, False, 0),
        (1, False, 0),
        (0, True, 0),
        (0, False, 488),
        (1, True, 488),
    ]
    total_elems = 0
    max_diff = 0.0
    cases = 0
    for n in ns:
        kv, ks = _gpu_k(torch, device, n, 1200 + n % 991)
        for rows in rows_list:
            qv, qs, w = _gpu_q(torch, device, rows, 1100 + rows * 7 + n % 997)
            for multi in (False, True):
                starts, ends = _make_ragged(
                    torch, device, rows, n, multi
                )
                for db, emit, target in variants:
                    label = (
                        f"N={n} rows={rows} multi={int(multi)} db={db} "
                        f"emit={int(emit)} target={target}"
                    )
                    e, d = _compare_exact(
                        torch, mod, device, qv, qs, w, kv, ks,
                        starts, ends, n, db, emit, target, label,
                    )
                    total_elems += e
                    max_diff = max(max_diff, d)
                    cases += 1
            if n >= 65536 and rows >= 48:
                torch.cuda.empty_cache()
        torch.cuda.empty_cache()
        print(f"   ok  N={n} complete ({cases} configs so far)")

    # Extreme UE8M0 scales: {1, 127, 250}; keep products finite by putting
    # the extreme side on one operand and all-1 scales on the other.
    for n, rows in ((4096, 8), (4096, 24), (129, 31)):
        if n > max_seq_len:
            continue
        for extreme_side in ("q", "k"):
            if extreme_side == "q":
                qv, qs, w = _gpu_q(torch, device, rows, 5100 + n,
                                   scale_mode="extreme")
                kv, ks = _gpu_k(torch, device, n, 5200 + n,
                                scale_mode="ones")
            else:
                qv, qs, w = _gpu_q(torch, device, rows, 5300 + n,
                                   scale_mode="ones")
                kv, ks = _gpu_k(torch, device, n, 5400 + n,
                                scale_mode="extreme")
            for multi in (False, True):
                starts, ends = _make_ragged(torch, device, rows, n, multi)
                for db, emit, target in ((0, False, 0), (1, True, 488)):
                    label = (
                        f"extreme-{extreme_side} N={n} rows={rows} "
                        f"multi={int(multi)} db={db} emit={int(emit)} "
                        f"target={target}"
                    )
                    e, d = _compare_exact(
                        torch, mod, device, qv, qs, w, kv, ks,
                        starts, ends, n, db, emit, target, label,
                    )
                    total_elems += e
                    max_diff = max(max_diff, d)
                    cases += 1
    # P0-1 regression cases under production prefill double-buffer env:
    # DOUBLE_BUF=0 + PREFILL_DOUBLE_BUF=1 + PREFILL_MMA_4X2=1.
    def add_p01(label, n, rows, start_list, end_list, max_len):
        nonlocal total_elems, max_diff, cases
        assert len(start_list) == rows and len(end_list) == rows
        qv, qs, w = _gpu_q(torch, device, rows, 9100 + rows * 7 + n % 997)
        kv, ks = _gpu_k(torch, device, n, 9200 + n % 991)
        st = torch.tensor(start_list, dtype=torch.int32, device=device)
        en = torch.tensor(end_list, dtype=torch.int32, device=device)
        for emit in (False, True):
            tag = f"P0-1 {label} emit={int(emit)}"
            e, d = _compare_exact(
                torch, mod, device, qv, qs, w, kv, ks,
                st, en, max_len, db=0, emit=emit,
                target_ctas=976, label=tag, prefill_db="1",
            )
            total_elems += e
            max_diff = max(max_diff, d)
            cases += 1
        print(f"   ok  {label}: bit-exact under pref_db=1 db=0")

    # Non-monotonic row_starts with n_req=3 and n_req=5 (not dividing group=8).
    for n_req in (3, 5):
        n = 4096
        rows = 8
        seg = n // n_req
        start_list = []
        end_list = []
        for i in range(rows):
            req = i % n_req
            st = req * seg
            req_len = seg if req < n_req - 1 else n - req * seg
            ln = max(1, req_len - (i * 17) % max(1, req_len // 3))
            start_list.append(st)
            end_list.append(st + ln)
        add_p01(f"nonmonotonic n_req={n_req}", n, rows,
                start_list, end_list, n)

    # Explicit reversed starts: starts[0] + max_len = 1800 > N=1000.
    add_p01(
        "reversed starts N=1000", 1000, 8,
        [900, 0, 0, 0, 0, 0, 0, 0],
        [1000, 900, 900, 900, 900, 900, 900, 900],
        900,
    )

    # row_lengths[0] == 0 with starts[0] == N inside an 8-row group.
    add_p01(
        "row0 len0 at N", 1000, 8,
        [1000, 0, 0, 0, 0, 0, 0, 0],
        [1000, 512, 512, 512, 512, 512, 512, 512],
        1000,
    )

    # same_start == 1 with non-zero shared row_starts.
    lens_shared = [512 + i * 32 for i in range(8)]
    add_p01(
        "same_start shared start=256", 2000, 8,
        [256] * 8,
        [256 + ln for ln in lens_shared],
        1024,
    )

    # Pure tails rows < group (1, 5, 13).
    for rows in (1, 5, 13):
        n = 2048
        start_list = []
        end_list = []
        for i in range(rows):
            st = (i * 257) % 1024
            ln = 64 + i * 17
            start_list.append(st)
            end_list.append(st + ln)
        add_p01(f"tail rows={rows}", n, rows, start_list, end_list, n)

    # Empty rows=0 smoke check under production env.
    qv0 = torch.empty((0, HEADS, 64), dtype=torch.uint8, device=device)
    qs0 = torch.empty((0, HEADS, 4), dtype=torch.uint8, device=device)
    w0 = torch.empty((0, HEADS), dtype=torch.float32, device=device)
    st0 = torch.empty((0,), dtype=torch.int32, device=device)
    en0 = torch.empty((0,), dtype=torch.int32, device=device)
    kv0, ks0 = _gpu_k(torch, device, 128, 9300)
    with _env(
        VLLM_DSV41_INDEXER_PREFILL_MMA_4X2="1",
        VLLM_DSV41_INDEXER_PREFILL_TARGET_CTAS="976",
        VLLM_DSV41_INDEXER_DOUBLE_BUF="0",
        VLLM_DSV41_INDEXER_PREFILL_DOUBLE_BUF="1",
    ):
        out0 = mod.mqa_logits(qv0, qs0, kv0, ks0, w0, st0, en0, 128)
    assert out0.shape[0] == 0, out0.shape
    print("   ok  P0-1 empty rows=0 returns empty output")

    isolation = _test_prefill_db_isolation(torch, mod, device, max_seq_len)
    print(
        f"   ok  exactness: {cases} configs, {total_elems} elements, "
        f"max_abs_diff={max_diff}"
    )
    return {
        "configs": cases,
        "elements": total_elems,
        "max_abs_diff": max_diff,
        "prefill_db_isolation": isolation,
    }


def _time_ms(torch, fn, flush, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        flush.zero_()
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        flush.zero_()
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    return float(statistics.median(times))


def _bench_variants():
    # (name, mma_4x2, target_ctas, double_buf, emit_block_max, prefill_db)
    return [
        ("stock (1x8,T=8,db=0)", 0, 0, 0, False, None),
        ("1x8+T244", 0, 244, 0, False, None),
        ("1x8+T488", 0, 488, 0, False, None),
        ("1x8+T976", 0, 976, 0, False, None),
        ("4x2+T8", 1, 0, 0, False, None),
        ("4x2+T244", 1, 244, 0, False, None),
        ("4x2+T488", 1, 488, 0, False, None),
        ("4x2+T976", 1, 976, 0, False, None),
        ("4x2+T488+db1", 1, 488, 1, False, None),
        ("4x2+T488+emit", 1, 488, 0, False, None),
        ("4x2+T976+db1", 1, 976, 0, False, "1"),
    ]


def _bench_suite(torch, mod, device, args):
    print("\n== GPU Cold-L2 latency A/B (rows=%d)" % args.rows)
    lengths = [n for n in (65536, 131072, 262144, 524288, 1048576)
               if n <= args.max_seq_len]
    if not lengths:
        lengths = [max(65536, args.max_seq_len)]
    variants = _bench_variants()
    rows = args.rows
    flush = torch.empty(FLUSH_BYTES, dtype=torch.uint8, device=device)
    results = []
    for n in lengths:
        qv, qs, w = _gpu_q(torch, device, rows, 3100 + n % 997)
        kv, ks = _gpu_k(torch, device, n, 3200 + n % 991)
        row_starts = torch.zeros(rows, dtype=torch.int32, device=device)
        row_ends = torch.arange(
            n - rows + 1, n + 1, dtype=torch.int32, device=device
        )
        padded = (n + 3) // 4 * 4
        for ws_mb in (96, 256):
            cap_elems = (ws_mb * 1024 * 1024) // 4
            step = min(rows, max(1, cap_elems // padded))
            ws = torch.empty(
                max(cap_elems, step * padded) + rows + 64,
                dtype=torch.float32, device=device,
            )
            bm_cols = ((((n + 7) // 8) + 3) // 4) * 4
            bm = torch.empty((rows, bm_cols), dtype=torch.float32,
                             device=device)
            stock_ms = None
            header = (
                f"{'seq_len':>9} {'ws_mb':>6} {'step':>5} "
                f"{'variant':>22} {'ms':>9} {'speedup':>8}"
            )
            print(header)
            print("-" * len(header))
            for name, mma, target, db, emit, pref_db in variants:
                with _env(
                    VLLM_DSV41_INDEXER_PREFILL_MMA_4X2=str(mma),
                    VLLM_DSV41_INDEXER_PREFILL_TARGET_CTAS=str(target),
                    VLLM_DSV41_INDEXER_DOUBLE_BUF=str(db),
                    VLLM_DSV41_INDEXER_PREFILL_DOUBLE_BUF=(
                        "" if pref_db is None else str(pref_db)
                    ),
                ):
                    def run():
                        for r0 in range(0, rows, step):
                            r1 = min(rows, r0 + step)
                            mod.mqa_logits(
                                qv[r0:r1], qs[r0:r1], kv, ks, w[r0:r1],
                                row_starts[r0:r1], row_ends[r0:r1], n,
                                out_workspace=ws,
                                block_max_out=(bm[r0:r1] if emit else None),
                            )
                    ms = _time_ms(
                        torch, run, flush, args.warmup, args.iters
                    )
                if stock_ms is None:
                    stock_ms = ms
                speedup = stock_ms / ms if ms > 0 else 0.0
                print(
                    f"{n:9d} {ws_mb:6d} {step:5d} {name:>22} "
                    f"{ms:9.3f} {speedup:7.3f}x"
                )
                results.append({
                    "seq_len": n,
                    "workspace_mb": ws_mb,
                    "step": step,
                    "variant": name,
                    "mma_4x2": mma,
                    "target_ctas": target,
                    "double_buf": db,
                    "prefill_double_buf": pref_db,
                    "emit_block_max": emit,
                    "ms": ms,
                    "speedup": speedup,
                    "runs": len(range(0, rows, step)),
                })
            del bm
            del ws
            torch.cuda.empty_cache()
        del qv, qs, w, kv, ks, row_starts, row_ends
        torch.cuda.empty_cache()
    return results


def run_gpu_test(args) -> int:
    import torch

    if not torch.cuda.is_available():
        print("GPU test requires a CUDA device", file=sys.stderr)
        return 1
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    mod = _load_mqa_module(args.mqa_src)
    if not hasattr(mod, "_prefill_mma_4x2_enabled"):
        print("mqa-src is not the v0.9.2 patched mqa_logits.py", file=sys.stderr)
        return 1
    print(
        f"GPU={torch.cuda.get_device_name(0)} "
        f"max_seq_len={args.max_seq_len} rows={args.rows} "
        f"mqa_src={args.mqa_src or 'installed package'}"
    )
    exactness = _exactness_suite(torch, mod, device, args.max_seq_len)
    glove = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if glove < 30 and args.max_seq_len > 524288:
        print("warning: low VRAM, benchmark may OOM", file=sys.stderr)
    bench = _bench_suite(torch, mod, device, args)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        summary = {
            "gpu": torch.cuda.get_device_name(0),
            "gpu_total_gb": round(glove, 2),
            "mqa_src": args.mqa_src,
            "max_seq_len": args.max_seq_len,
            "rows": args.rows,
            "exactness": exactness,
            "benchmarks": bench,
        }
        out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"JSON summary written to {out}")
    print("\nGPU test passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Verify v0.9.2 Track C MQA prefill (4,2,1) MMA + splits"
    )
    ap.add_argument("--cpu-selftest", action="store_true")
    ap.add_argument("--gpu-test", action="store_true")
    ap.add_argument("--target", default=str(DEFAULT_TARGET),
                    help="mqa_logits.py used by CPU selftest")
    ap.add_argument("--mqa-src", default=None,
                    help="patched mqa_logits.py for GPU test")
    ap.add_argument("--max-seq-len", dest="max_seq_len", type=int,
                    default=1048576)
    ap.add_argument("--rows", type=int, default=1024)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)
    if args.max_seq_len <= 0:
        print("--max-seq-len must be positive", file=sys.stderr)
        return 2
    if args.rows <= 0:
        print("--rows must be positive", file=sys.stderr)
        return 2
    if args.iters <= 0:
        print("--iters must be positive", file=sys.stderr)
        return 2
    if not args.cpu_selftest and not args.gpu_test:
        args.cpu_selftest = True
    if args.cpu_selftest:
        rc = run_cpu_selftest(Path(args.target))
        if rc:
            return rc
    if args.gpu_test:
        rc = run_gpu_test(args)
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
