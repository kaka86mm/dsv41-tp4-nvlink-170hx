#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verification suite for v0.9.2 prefill indexer Tracks A/B/D.

Covers:
  * Patcher lifecycle on temporary copies (dry-run/apply/check/idempotence/
    revert/malformed-marker rejection/mode preservation)
  * Static AST audit: V060/V070/V090 markers preserved, new env knobs,
    `_subcand_compact_logits(..., enabled: bool | None = None)`, and the
    HostKV 256 MiB staging clamp
  * Mocked end-to-end `_prefill_topk` CPU tests: compact-reader chunk
    coalescing happy paths / row shard / local row range / all split
    conditions / multi-req row_req_ids; L20 prefill fused block-max and
    sub-candidate top-k gating, fail-closed fallback, decode independence;
    HostKV staging cap values
  * GPU-0 exactness suites and Cold-L2 A/B benchmarks (when available)

Usage:
  python3 opt20pct/verify_v092_prefill_indexer.py --cpu-selftest
  python3 opt20pct/verify_v092_prefill_indexer.py --gpu-test \
      --indexer-src overlays-1214/ampere_indexer.py \
      --mqa-src overlays-1214/mqa_logits.py \
      --max-seq-len 1048576 --json-out /path/results.json
"""

from __future__ import annotations

import argparse
import ast
import importlib
import importlib.util
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import types
from contextlib import contextmanager
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_OVERLAYS = (
    REPO / "overlays-1214"
    if (REPO / "overlays-1214").is_dir()
    else REPO / "overlays"
)
DEFAULT_INDEXER_SRC = DEFAULT_OVERLAYS / "ampere_indexer.py"
DEFAULT_HOSTKV_SRC = DEFAULT_OVERLAYS / "host_kv_offload.py"
DEFAULT_MQA_SRC = DEFAULT_OVERLAYS / "mqa_logits.py"
PATCHER = HERE / "patch_v092_prefill_indexer.py"
PKG_NAME = "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere"

HEADS = 32
HEAD_DIM = 128
TOPK = 512
CAND_BLOCK_SIZE = 8
CAND_TOPK_BLOCKS = 2048
KV_BLOCK_SIZE = 1024
LOGITS_MAX_MB = 256
FLUSH_BYTES = 64 * 1024 * 1024

ENV_KEYS = (
    "VLLM_DSV41_INDEXER_WRITER_FAST",
    "VLLM_DSV41_INDEXER_READER_COMPACT",
    "VLLM_DSV41_INDEXER_READER_COMPACT_MULTIREQ",
    "VLLM_DSV41_INDEXER_READER_MIN_N",
    "VLLM_DSV41_INDEXER_READER_COALESCE",
    "VLLM_DSV41_INDEXER_FUSED_BLKMAX",
    "VLLM_DSV41_INDEXER_PREFILL_FUSED_BLKMAX",
    "VLLM_DSV41_INDEXER_PREFILL_BLKMAX_MIN_N",
    "VLLM_DSV41_INDEXER_L20_SUBCAND_TOPK",
    "VLLM_DSV41_INDEXER_PREFILL_L20_SUBCAND_TOPK",
    "VLLM_DSV41_INDEXER_PREFILL_SUBCAND_MIN_N",
    "VLLM_DSV41_HOST_KV_NV12_STAGING_MB",
)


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


@contextmanager
def _with_env(**vals):
    old = {k: os.environ.get(k) for k in ENV_KEYS}
    try:
        for k in ENV_KEYS:
            os.environ.pop(k, None)
        for k, v in vals.items():
            if k not in ENV_KEYS:
                raise KeyError(k)
            os.environ[k] = str(v)
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---------------------------------------------------------------------------
# AST helpers
# ---------------------------------------------------------------------------
def _find_func(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in getattr(tree, "body", ast.walk(tree)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"function {name} not found")


def _assignment_expr(func: ast.AST, name: str) -> ast.expr:
    for node in ast.walk(func):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return node.value
        elif isinstance(node, ast.AnnAssign):
            target = node.target
            if isinstance(target, ast.Name) and target.id == name and node.value:
                return node.value
    raise AssertionError(f"assignment {name}=... not found")


def _old_marker_lines(src: str) -> list[str]:
    pat = re.compile(
        r"^\s*#\s*(?:>>>|<<<)\s+"
        r"(?:AMPERE_INDEXER_V060_PATCH|AMPERE_INDEXER_V070_PATCH|"
        r"AMPERE_INDEXER_V090_PATCH):"
    )
    return [ln.strip() for ln in src.splitlines() if pat.match(ln)]


def _all_v092_markers(src: str, tag: str) -> list[str]:
    pat = re.compile(
        rf"^\s*#\s*(?:>>>|<<<)\s+{re.escape(tag)}:[A-Za-z0-9_]+"
        r"\s+v[0-9]+\s+(?:BEGIN|END)\s*$"
    )
    return [ln.strip() for ln in src.splitlines() if pat.match(ln)]


def _check_marker_nesting(src: str, label: str) -> int:
    tags = (
        "AMPERE_INDEXER_V060_PATCH",
        "AMPERE_INDEXER_V070_PATCH",
        "AMPERE_INDEXER_V090_PATCH",
        "AMPERE_INDEXER_V092_PATCH",
        "HIER_V9_EXT",
        "HOSTKV_DUALNV12_PATCH",
        "HOSTKV_V092_PATCH",
    )
    tag_alt = "|".join(re.escape(t) for t in tags)
    pat = re.compile(
        rf"^\s*#\s*(?P<arrow>>>>|<<<)\s+"
        rf"(?P<tag>{tag_alt}):(?P<name>[A-Za-z0-9_]+)"
        rf"(?:\s+v(?P<ver>[0-9]+))?\s+(?P<kind>BEGIN|END)\s*$"
    )
    stack: list[tuple[str, str, str, int]] = []
    total = 0
    for lineno, line in enumerate(src.splitlines(), 1):
        m = pat.match(line)
        if m is None:
            continue
        total += 1
        arrow = m.group("arrow")
        tag = m.group("tag")
        name = m.group("name")
        ver = m.group("ver") or ""
        kind = m.group("kind")
        if kind == "BEGIN":
            if arrow != ">>>":
                raise AssertionError(
                    f"{label}: malformed BEGIN marker line {lineno}: {line}"
                )
            stack.append((tag, name, ver, lineno))
        else:
            if arrow != "<<<":
                raise AssertionError(
                    f"{label}: malformed END marker line {lineno}: {line}"
                )
            if not stack:
                raise AssertionError(
                    f"{label}: END without BEGIN line {lineno}: {line}"
                )
            top_tag, top_name, top_ver, top_line = stack[-1]
            if (
                top_tag != tag
                or top_name != name
                or (top_ver and ver and top_ver != ver)
            ):
                raise AssertionError(
                    f"{label}: crossed markers line {lineno} "
                    f"{tag}:{name} closes {top_tag}:{top_name} "
                    f"(opened line {top_line})"
                )
            stack.pop()
    if stack:
        raise AssertionError(f"{label}: unclosed markers: {stack!r}")
    return total


def _extract_region(src: str, tag: str, name: str) -> str:
    lines = src.splitlines()
    begin = re.compile(
        rf"^\s*#\s*>>>\s+{re.escape(tag)}:{re.escape(name)}"
        r"\s+v[0-9]+\s+BEGIN\s*$"
    )
    end = re.compile(
        rf"^\s*#\s*<<<\s+{re.escape(tag)}:{re.escape(name)}"
        r"\s+v[0-9]+\s+END\s*$"
    )
    start = next((i for i, ln in enumerate(lines) if begin.match(ln)), None)
    if start is None:
        raise AssertionError(f"missing region {tag}:{name}")
    stop = next(
        (i for i in range(start + 1, len(lines)) if end.match(lines[i])),
        None,
    )
    if stop is None:
        raise AssertionError(f"missing region end {tag}:{name}")
    return "\n".join(lines[start + 1:stop])


# ---------------------------------------------------------------------------
# CPU Part 1 - patcher lifecycle
# ---------------------------------------------------------------------------
def _run_patcher(idx: Path, hkv: Path, *flags: str) -> tuple[int, str]:
    cp = subprocess.run(
        [
            sys.executable,
            str(PATCHER),
            "--indexer-target", str(idx),
            "--hostkv-target", str(hkv),
            *flags,
        ],
        capture_output=True,
        text=True,
        timeout=90,
    )
    return cp.returncode, (cp.stdout or "") + (cp.stderr or "")


def test_patcher_lifecycle(
    c: Checks, indexer_src: Path, hostkv_src: Path, td: Path
) -> tuple[str, str]:
    print("\n== CPU 1. Patcher lifecycle on temporary copies")
    idx = td / "ampere_indexer.py"
    hkv = td / "host_kv_offload.py"
    shutil.copy2(indexer_src, idx)
    shutil.copy2(hostkv_src, hkv)
    _run_patcher(idx, hkv, "--revert")
    os.chmod(idx, 0o640)
    os.chmod(hkv, 0o640)
    idx_orig = idx.read_bytes()
    hkv_orig = hkv.read_bytes()

    rc, out = _run_patcher(idx, hkv, "--dry-run")
    c.eq(rc, 0, "patcher --dry-run exits 0")
    c.ok(idx.read_bytes() == idx_orig and hkv.read_bytes() == hkv_orig,
         "dry-run leaves both targets byte-identical")

    rc, out = _run_patcher(idx, hkv, "--apply")
    c.eq(rc, 0, f"patcher --apply exits 0 ({out.strip().splitlines()[:1]})")
    idx_patched = idx.read_bytes()
    hkv_patched = hkv.read_bytes()
    c.ok(idx_patched != idx_orig, "apply changes indexer bytes")
    c.ok(hkv_patched != hkv_orig, "apply changes hostkv bytes")

    rc, out = _run_patcher(idx, hkv, "--check")
    c.eq(rc, 0, "patcher --check reports already patched")
    c.ok("already patched" in out, "check output says already patched")

    # Upgrade path: directly applying to the provided (possibly legacy crossed
    # V092) overlays must yield canonical un-crossed markers and revert to the
    # same bytes as reverting the provided source directly.
    up_dir = td / "upgrade"
    ref_dir = td / "revert_ref"
    up_dir.mkdir()
    ref_dir.mkdir()
    up_idx = up_dir / "ampere_indexer.py"
    up_hkv = up_dir / "host_kv_offload.py"
    ref_idx = ref_dir / "ampere_indexer.py"
    ref_hkv = ref_dir / "host_kv_offload.py"
    shutil.copy2(indexer_src, up_idx)
    shutil.copy2(hostkv_src, up_hkv)
    shutil.copy2(indexer_src, ref_idx)
    shutil.copy2(hostkv_src, ref_hkv)
    rc, out = _run_patcher(up_idx, up_hkv, "--apply")
    c.eq(rc, 0, "direct apply on provided overlays exits 0")
    _check_marker_nesting(up_idx.read_text(encoding="utf-8"), "upgraded ampere")
    _check_marker_nesting(up_hkv.read_text(encoding="utf-8"), "upgraded hostkv")
    c.ok(True, "direct apply/upgrade leaves zero crossed markers across all tags")
    rc, out = _run_patcher(up_idx, up_hkv, "--check")
    c.eq(rc, 0, "upgraded overlays pass --check")
    rc, _ = _run_patcher(ref_idx, ref_hkv, "--revert")
    c.eq(rc, 0, "direct revert reference exits 0")
    rc, _ = _run_patcher(up_idx, up_hkv, "--revert")
    c.eq(rc, 0, "revert after direct upgrade exits 0")
    c.ok(
        up_idx.read_bytes() == ref_idx.read_bytes()
        and up_hkv.read_bytes() == ref_hkv.read_bytes(),
        "upgrade + revert matches direct revert byte-for-byte",
    )

    rc, out = _run_patcher(idx, hkv, "--apply")
    c.eq(rc, 0, "second apply exits 0")
    c.ok(idx.read_bytes() == idx_patched and hkv.read_bytes() == hkv_patched,
         "second apply is byte-idempotent")

    import py_compile

    py_compile.compile(str(idx), cfile=str(idx) + "c", doraise=True)
    py_compile.compile(str(hkv), cfile=str(hkv) + "c", doraise=True)
    c.ok(True, "patched targets py_compile cleanly")
    c.ok((os.stat(idx).st_mode & 0o777) == 0o640,
         "indexer mode preserved across apply")
    c.ok((os.stat(hkv).st_mode & 0o777) == 0o640,
         "hostkv mode preserved across apply")

    rc, out = _run_patcher(idx, hkv, "--revert")
    c.eq(rc, 0, "patcher --revert exits 0")
    c.ok(idx.read_bytes() == idx_orig, "revert restores exact indexer bytes")
    c.ok(hkv.read_bytes() == hkv_orig, "revert restores exact hostkv bytes")
    c.ok((os.stat(idx).st_mode & 0o777) == 0o640,
         "indexer mode preserved across revert")
    c.ok((os.stat(hkv).st_mode & 0o777) == 0o640,
         "hostkv mode preserved across revert")

    # Malformed marker rejection on unpatched source.
    bad = idx_orig.decode("utf-8").replace(
        "    for chunk in prefill.chunks:",
        "    # >>> AMPERE_INDEXER_V092_PATCH:prefill_loop_head v1 OOPS\n"
        "    for chunk in prefill.chunks:",
        1,
    )
    idx.write_text(bad, encoding="utf-8")
    rc, out = _run_patcher(idx, hkv, "--only", "indexer", "--apply")
    c.ok(rc != 0, "malformed V092 marker rejected (nonzero exit)")
    c.ok(idx.read_text(encoding="utf-8") == bad,
         "malformed marker target left untouched")

    # Corrupted/unpaired marker after apply must also fail closed.
    corrupt = idx_patched.decode("utf-8").replace(
        "# <<< AMPERE_INDEXER_V092_PATCH:prefill_flags v1 END",
        "# <<< AMPERE_INDEXER_V092_PATCH:prefill_flags v1 BOGUS",
        1,
    )
    c.ok(corrupt != idx_patched.decode("utf-8"), "corruption test mutated text")
    idx.write_text(corrupt, encoding="utf-8")
    rc, out = _run_patcher(idx, hkv, "--only", "indexer", "--revert")
    c.ok(rc != 0, "malformed/corrupt marker rejected on revert")
    c.ok(idx.read_text(encoding="utf-8") == corrupt,
         "corrupt marker target left untouched")

    # Restore patched copies for static/mock tests.
    idx.write_bytes(idx_patched)
    hkv.write_bytes(hkv_patched)
    return idx_patched.decode("utf-8"), hkv_patched.decode("utf-8")


# ---------------------------------------------------------------------------
# CPU Part 2 - static audit
# ---------------------------------------------------------------------------
def test_static(
    c: Checks, amp_src: str, hkv_src: str, amp_orig: str, hkv_orig: str
) -> None:
    print("\n== CPU 2. Static & AST audit")

    old_markers = _old_marker_lines(amp_orig)
    c.ok(len(old_markers) > 0, "original ampere source has V060/V070/V090 markers")
    amp_lines = {ln.strip() for ln in amp_src.splitlines()}
    missing = [m for m in old_markers if m not in amp_lines]
    c.ok(not missing, f"all {len(old_markers)} V060/V070/V090 markers preserved")
    old_hkv_marker_lines = [
        ln.strip() for ln in hkv_orig.splitlines()
        if "HOSTKV_DUALNV12_PATCH:" in ln
    ]
    hkv_lines = {ln.strip() for ln in hkv_src.splitlines()}
    c.ok(
        all(m in hkv_lines for m in old_hkv_marker_lines),
        "all existing HOSTKV_DUALNV12 markers preserved",
    )

    v092_amp = _all_v092_markers(amp_src, "AMPERE_INDEXER_V092_PATCH")
    c.ok(
        len(v092_amp) == 22,
        f"ampere has 22 balanced V092 marker lines (got {len(v092_amp)})",
    )
    v092_hkv = _all_v092_markers(hkv_src, "HOSTKV_V092_PATCH")
    c.ok(len(v092_hkv) == 8,
         f"hostkv has 8 balanced V092 marker lines (got {len(v092_hkv)})")
    amp_marker_count = _check_marker_nesting(amp_src, "patched ampere")
    c.ok(amp_marker_count > 0,
         f"patched ampere markers stack-nest with zero crossings "
         f"({amp_marker_count} markers)")
    hkv_marker_count = _check_marker_nesting(hkv_src, "patched hostkv")
    c.ok(hkv_marker_count > 0,
         f"patched hostkv markers stack-nest with zero crossings "
         f"({hkv_marker_count} markers)")
    c.ok(
        amp_src.index("indexer_prefill_fused_flags v1 END")
        < amp_src.index("# >>> AMPERE_INDEXER_V092_PATCH:prefill_flags")
        and amp_src.count("AMPERE_INDEXER_V092_PATCH:prefill_flags") == 2,
        "V092 prefill_flags marker un-crossed from V070 fused flags",
    )

    for key in (
        "VLLM_DSV41_INDEXER_READER_COALESCE",
        "VLLM_DSV41_INDEXER_PREFILL_FUSED_BLKMAX",
        "VLLM_DSV41_INDEXER_PREFILL_BLKMAX_MIN_N",
        "VLLM_DSV41_INDEXER_PREFILL_L20_SUBCAND_TOPK",
        "VLLM_DSV41_INDEXER_PREFILL_SUBCAND_MIN_N",
        "VLLM_DSV41_INDEXER_FUSED_BLKMAX",
        "VLLM_DSV41_INDEXER_L20_SUBCAND_TOPK",
    ):
        c.ok(f'"{key}"' in amp_src, f"ampere wires env var {key}")
    for token in (
        "def _safe_env_int",
        "def _narrow_chunk",
        "def _chunk_use_compact_reader",
        "use_prefill_subcand",
        "prefill_subcand_min_n",
        "prefill_blkmax_min_n",
        "enabled=True",
        "_padded_cw = ((_cw + 3) // 4) * 4",
        "_padded_cw + 1",
        "logits.ndim == 2",
        "sub_cands.ndim == 2",
        "row_lens.ndim == 1",
        "logits.stride(1) == 1",
        "sub_cands.stride(1) == 1",
        "row_lens.is_contiguous()",
        "min=0, max=cand_blocks",
        "nxt.block_table.stride()",
    ):
        c.ok(token in amp_src, f"ampere patch contains {token!r}")

    amp_tree = ast.parse(amp_src)
    hkv_tree = ast.parse(hkv_src)
    helper = _find_func(amp_tree, "_subcand_compact_logits")
    args = helper.args.args
    c.ok(args[-1].arg == "enabled", "_subcand_compact_logits last arg is enabled")
    ann = ast.unparse(args[-1].annotation) if args[-1].annotation else ""
    c.ok("bool" in ann and "None" in ann,
         f"_subcand_compact_logits enabled annotation is bool | None ({ann!r})")
    c.ok(
        len(helper.args.defaults) >= 1
        and isinstance(helper.args.defaults[-1], ast.Constant)
        and helper.args.defaults[-1].value is None,
        "_subcand_compact_logits enabled default is None",
    )
    prefill = _find_func(amp_tree, "_prefill_topk")
    c.ok(
        any(isinstance(n, ast.While) for n in ast.walk(prefill)),
        "_prefill_topk uses indexed while loop for coalescing",
    )
    reader_coalesce_expr = ast.unparse(_assignment_expr(prefill, "reader_coalesce"))
    c.ok(
        "VLLM_DSV41_INDEXER_READER_COALESCE" in reader_coalesce_expr
        and "'1'" in reader_coalesce_expr,
        "reader_coalesce defaults to enabled ('1')",
    )
    pf_blk_expr = ast.unparse(
        _assignment_expr(prefill, "prefill_fused_blkmax_env")
    )
    c.ok(
        "VLLM_DSV41_INDEXER_PREFILL_FUSED_BLKMAX" in pf_blk_expr
        and "VLLM_DSV41_INDEXER_FUSED_BLKMAX" in pf_blk_expr,
        "prefill_fused_blkmax_env honors new + legacy FUSED_BLKMAX",
    )
    pf_sub_expr = ast.unparse(
        _assignment_expr(prefill, "prefill_l20_subcand")
    )
    c.ok(
        "VLLM_DSV41_INDEXER_PREFILL_L20_SUBCAND_TOPK" in pf_sub_expr,
        "prefill_l20_subcand wired to new env knob",
    )

    c.ok("min(256, _raw_stg_mb)" in hkv_src,
         "hostkv contains min(256, _raw_stg_mb)")
    setup = _find_func(hkv_tree, "_setup_nv12_ipc")
    stg_expr = _assignment_expr(setup, "_nv12_stg_mb")
    c.eq(
        ast.unparse(stg_expr),
        "max(16, min(256, _raw_stg_mb))",
        "hostkv _nv12_stg_mb expression raised to 256 MiB cap",
    )
    c.ok(
        'os.environ.get(\n                            "VLLM_DSV41_HOST_KV_NV12_STAGING_MB", "48"'
        in hkv_src,
        "hostkv staging default remains 48 MiB",
    )
    reserve_body = _extract_region(
        hkv_src, "HOSTKV_V092_PATCH", "staging_reserve"
    )
    c.ok(
        "VLLM_DSV41_HOST_KV_NV12_STAGING_MB" in reserve_body
        and "max(16, min(256, _est_stg_mb))" in reserve_body
        and "total += _est_stg_mb * 1024 * 1024" in reserve_body,
        "hostkv estimate reserve uses clamped dynamic staging env",
    )
    local_body = _extract_region(
        hkv_src, "HOSTKV_V092_PATCH", "staging_ipc_local"
    )
    c.ok(
        '"staging_rows":' in local_body
        and "_prefill_staging_rows" in local_body,
        "hostkv IPC local payload publishes staging_rows",
    )
    check_body = _extract_region(
        hkv_src, "HOSTKV_V092_PATCH", "staging_ipc_check"
    )
    c.ok(
        '_peer.get("staging_rows") not in (None, _local["staging_rows"])'
        in check_body
        and "_prefill_ok = False" in check_body
        and "logger.warning(" in check_body,
        "hostkv IPC fails closed on staging_rows partner mismatch",
    )


# ---------------------------------------------------------------------------
# CPU Part 3 - mocked _prefill_topk harness
# ---------------------------------------------------------------------------
class _FakeRowShard:
    def __init__(self, lo: int, hi: int):
        self.lo = lo
        self.hi = hi

    @classmethod
    def from_metadata(cls, prefill, num_decode_tokens):
        lo, hi = getattr(prefill, "row_shard_window", (0, 1 << 60))
        return cls(int(lo), int(hi))

    def narrow(self, chunk):
        s = max(chunk.token_start, self.lo)
        e = min(chunk.token_end, self.hi)
        if s >= e:
            return None
        lo = s - chunk.token_start
        hi = e - chunk.token_start
        return s, e, chunk.cu_seqlen_ks[lo:hi], chunk.cu_seqlen_ke[lo:hi]

    def exchange_topk(self, buf, topk_tokens):
        return None


class _FakeWM:
    def __init__(self):
        self.calls = 0

    def is_locked(self):
        return False

    def fits(self, *specs):
        return True

    def get_simultaneous(self, *specs):
        import torch

        out = []
        for shape, dtype in specs:
            numel = 1
            for d in shape:
                numel *= int(d)
            if numel <= 1_000_000:
                out.append(torch.empty(shape, dtype=dtype))
            else:
                out.append(torch.empty((1,), dtype=dtype))
        return tuple(out)


def _extract_prefill_functions(amp_src: str) -> str:
    tree = ast.parse(amp_src)
    wanted = (
        "_subcand_compact_logits",
        "_indexer_logits_supports_row_req_ids",
        "_indexer_logits_supports_block_max",
        "_prefill_topk",
    )
    parts = ["from __future__ import annotations"]
    for name in wanted:
        node = _find_func(tree, name)
        seg = ast.get_source_segment(amp_src, node)
        if seg is None:
            raise AssertionError(f"cannot extract source for {name}")
        parts.append(seg)
    return "\n\n".join(parts)


class MockPrefillHarness:
    def __init__(self, amp_src: str):
        import torch

        self.torch = torch
        self.candidate_calls: list[dict] = []
        self.mqa_calls: list[dict] = []
        self.decode_calls: list[dict] = []
        self.gather_calls: list[dict] = []
        self.select_calls: list[dict] = []
        self.top_k_prefill_calls: list[dict] = []
        self.subcand_calls: list[dict] = []
        self.kv_view_calls = 0
        self.subcand_mode = "return"
        self.wm = _FakeWM()

        harness = self

        def candidate_mqa_logits(
            q_values,
            q_scales,
            k_quant_view,
            weights,
            row_ends,
            block_table,
            next_n,
            candidate_blocks,
            candidate_block_size,
            out_workspace=None,
            row_req_ids=None,
            **kwargs,
        ):
            rows = int(q_values.shape[0])
            harness.candidate_calls.append({
                "rows": rows,
                "row_ends": row_ends.detach().clone(),
                "next_n": int(next_n),
                "candidate_rows": int(candidate_blocks.shape[0]),
                "candidate_blocks": int(candidate_blocks.shape[1]),
                "candidate_block_size": int(candidate_block_size),
                "row_req_ids": (
                    None if row_req_ids is None
                    else row_req_ids.detach().clone()
                ),
                "out_workspace": out_workspace,
                "block_table": block_table,
                "q_values_ptr": q_values.data_ptr(),
            })
            return (
                torch.zeros((rows, 8), dtype=torch.float32),
                row_ends.to(torch.int32).clone(),
            )

        def paged_mqa_logits(
            q_values,
            q_scales,
            k_cache,
            weights,
            lens,
            block_table,
            next_n,
            out_workspace=None,
            block_max_out=None,
            row_req_ids=None,
            **kwargs,
        ):
            return torch.zeros((int(q_values.shape[0]), 8), dtype=torch.float32)

        def mqa_logits(
            q_values,
            q_scales,
            k_values,
            k_scales,
            weights,
            row_starts,
            row_ends,
            max_len,
            out_workspace=None,
            block_max_out=None,
            **kwargs,
        ):
            rows = int(q_values.shape[0])
            harness.mqa_calls.append({
                "rows": rows,
                "max_len": int(max_len),
                "has_block_max": block_max_out is not None,
                "block_max_shape": (
                    None if block_max_out is None else tuple(block_max_out.shape)
                ),
                "row_starts": row_starts.detach().clone(),
                "row_ends": row_ends.detach().clone(),
                "out_workspace": out_workspace,
            })
            if block_max_out is not None:
                block_max_out.fill_(0.5)
            return torch.zeros((rows, 8), dtype=torch.float32)

        def decode_topk(logits, lens, out, *args):
            rows = int(out.shape[0])
            n = int(out.shape[1])
            rec = {
                "logits_shape": tuple(int(x) for x in logits.shape),
                "rows": rows,
                "out_cols": n,
                "out_ptr": out.data_ptr(),
                "args": list(args),
            }
            harness.decode_calls.append(rec)
            lc = (
                lens.detach().cpu().tolist()
                if torch.is_tensor(lens)
                else lens
            )
            if not isinstance(lc, list):
                lc = [int(lc)] * rows
            if len(lc) == 1 and rows > 1:
                lc = lc * rows
            base = torch.arange(n, dtype=out.dtype)
            for i in range(rows):
                lv = int(lc[i]) if i < len(lc) else 0
                out[i].copy_(base + lv)

        def cp_gather(kv_cache, k_values, k_scales, block_table, cu_seq_lens):
            harness.gather_calls.append({
                "k_rows": int(k_values.shape[0]),
                "s_rows": int(k_scales.shape[0]),
                "block_table_rows": int(block_table.shape[0]),
                "cu_seq_lens": cu_seq_lens.detach().clone(),
            })

        def top_k_per_row_prefill(
            logits, row_starts, row_ends, out, num_rows,
            stride0, stride1, topk_tokens
        ):
            harness.top_k_prefill_calls.append({
                "rows": int(num_rows),
                "topk": int(topk_tokens),
                "out_ptr": out.data_ptr(),
            })
            if int(num_rows) > 0 and int(topk_tokens) > 0:
                out[: int(num_rows), : int(topk_tokens)].fill_(7)

        def select_candidate_stub(
            logits, row_ends, candidate_blocks,
            candidate_block_size, candidate_write, topk_backend
        ):
            harness.select_calls.append({
                "rows": int(logits.shape[0]),
                "candidate_blocks": (
                    None if candidate_blocks is None
                    else int(candidate_blocks.shape[1])
                ),
                "candidate_write": bool(candidate_write),
                "topk_backend": topk_backend,
            })

        def kv_cache_as_quant_view(kv_cache, head_dim, flag):
            harness.kv_view_calls += 1
            return ("k_view", int(head_dim), bool(flag))

        def dense_logits_rows(max_len):
            return 64

        logits_kernels = types.SimpleNamespace(
            candidate_mqa_logits=candidate_mqa_logits,
            paged_mqa_logits=paged_mqa_logits,
            mqa_logits=mqa_logits,
        )
        ops = types.SimpleNamespace(
            cp_gather_indexer_k_quant_cache=cp_gather,
            top_k_per_row_prefill=top_k_per_row_prefill,
        )

        self.ns = {
            "__name__": "v092_mock_ampere",
            "torch": torch,
            "os": os,
            "envs": types.SimpleNamespace(
                VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=LOGITS_MAX_MB
            ),
            "ops": ops,
            "logits_kernels": logits_kernels,
            "decode_topk": decode_topk,
            "_select": select_candidate_stub,
            "PrefillRowShard": _FakeRowShard,
            "kv_cache_as_quant_view": kv_cache_as_quant_view,
            "dense_logits_rows": dense_logits_rows,
            "current_workspace_manager": lambda: self.wm,
            "_INDEXER_ROW_REQ_IDS_SUPPORT": None,
            "_INDEXER_BLOCK_MAX_SUPPORT": None,
            "_VALUE_BYTES": 64,
            "_SCALE_BYTES": 4,
            "triton": None,
            "tl": None,
            "_subcand_gather_logits_kernel": None,
        }
        src = _extract_prefill_functions(amp_src)
        exec(compile(src, "<v092_mock_ampere>", "exec"), self.ns)
        self.actual_subcand = self.ns["_subcand_compact_logits"]
        self.ns["_subcand_compact_logits"] = self._subcand_recorder

    def _subcand_recorder(
        self, logits, row_lens, sub_cands, topk_out,
        candidate_block_size, enabled=None
    ):
        self.subcand_calls.append({
            "rows": int(logits.shape[0]),
            "logits_shape": tuple(int(x) for x in logits.shape),
            "row_lens": row_lens.detach().clone(),
            "sub_cands_shape": tuple(int(x) for x in sub_cands.shape),
            "topk_rows": int(topk_out.shape[0]),
            "topk_cols": int(topk_out.shape[1]),
            "candidate_block_size": int(candidate_block_size),
            "enabled": enabled,
        })
        if self.subcand_mode is None:
            return None
        return (
            self.torch.zeros(
                (int(logits.shape[0]), 16), dtype=self.torch.float32
            ),
            row_lens.to(self.torch.int32).clone(),
        )


def _make_chunk(
    token_start: int,
    token_end: int,
    max_seqlen_k: int,
    block_table,
    *,
    ks=None,
    ke=None,
    cu_seq_lens=None,
    local_total_seq_lens: int = 1024,
    max_local_total_seq_lens: int | None = None,
    skip_kv_gather: bool = False,
    req_start: int = 0,
    num_reqs: int = 1,
    local_cu_seq_lens=None,
):
    import torch

    n = token_end - token_start
    if ks is None:
        ks = torch.arange(token_start, token_end, dtype=torch.int32)
    elif not torch.is_tensor(ks):
        ks = torch.tensor(ks, dtype=torch.int32)
    if ke is None:
        ke = (ks + 64 + (ks % 11)).to(torch.int32)
    elif not torch.is_tensor(ke):
        ke = torch.tensor(ke, dtype=torch.int32)
    if cu_seq_lens is None:
        cu_seq_lens = torch.tensor(
            [0, max(1, int(local_total_seq_lens))], dtype=torch.int32
        )
    elif not torch.is_tensor(cu_seq_lens):
        cu_seq_lens = torch.tensor(cu_seq_lens, dtype=torch.int32)
    if local_cu_seq_lens is None:
        local_cu_seq_lens = torch.tensor(
            [0, max(1, int(local_total_seq_lens))], dtype=torch.int32
        )
    elif not torch.is_tensor(local_cu_seq_lens):
        local_cu_seq_lens = torch.tensor(
            local_cu_seq_lens, dtype=torch.int32
        )
    if max_local_total_seq_lens is None:
        max_local_total_seq_lens = max(1, int(local_total_seq_lens))
    return types.SimpleNamespace(
        token_start=int(token_start),
        token_end=int(token_end),
        cu_seqlen_ks=ks.to(torch.int32),
        cu_seqlen_ke=ke.to(torch.int32),
        max_seqlen_k=int(max_seqlen_k),
        block_table=block_table,
        cu_seq_lens=cu_seq_lens,
        local_cu_seq_lens=local_cu_seq_lens,
        local_total_seq_lens=int(local_total_seq_lens),
        max_local_total_seq_lens=int(max_local_total_seq_lens),
        skip_kv_gather=bool(skip_kv_gather),
        req_start=int(req_start),
        num_reqs=int(num_reqs),
    )


def _run_prefill(
    h: MockPrefillHarness,
    chunks,
    total_tokens: int,
    *,
    candidate_write: bool = False,
    candidate_blocks=None,
    local_row_range=None,
    max_seq_len: int = 1048576,
    q_rows: int | None = None,
    topk_tokens: int = TOPK,
    row_shard_window=None,
):
    import torch

    prefill = types.SimpleNamespace(chunks=list(chunks))
    if row_shard_window is not None:
        prefill.row_shard_window = tuple(row_shard_window)
    metadata = types.SimpleNamespace(
        prefill=prefill, num_decode_tokens=0, max_seq_len=max_seq_len
    )
    n_q = int(q_rows) if q_rows is not None else int(total_tokens)
    qv = torch.zeros((n_q, HEADS, 64), dtype=torch.uint8)
    qs = torch.zeros((n_q, HEADS, 4), dtype=torch.uint8)
    w = torch.zeros((n_q, HEADS), dtype=torch.float32)
    buf = torch.full((total_tokens, topk_tokens), -1, dtype=torch.int32)
    kv_cache = torch.zeros((1,), dtype=torch.uint8)
    h.ns["_prefill_topk"](
        metadata,
        kv_cache,
        qv,
        qs,
        w,
        topk_tokens,
        HEAD_DIM,
        buf,
        candidate_blocks,
        CAND_BLOCK_SIZE,
        candidate_write,
        "auto",
        local_row_range=local_row_range,
    )
    return buf


# ---------------------------------------------------------------------------
# CPU Part 3 tests
# ---------------------------------------------------------------------------
def test_coalescing_happy(c: Checks, amp_src: str) -> None:
    print("\n== CPU 3a. Compact reader coalescing happy paths")
    import torch

    # 43 chunks covering 1032 rows; rank 1 of TP=4 owns first 1024 rows
    # via row_shard.narrow (last chunk yields 16 rows).  The 43 chunks
    # coalesce into ONE 1024-row candidate_mqa_logits launch.
    bt = torch.zeros((1, 4), dtype=torch.int32)
    chunks = []
    for i in range(43):
        ts = i * 24
        te = ts + 24
        chunks.append(_make_chunk(ts, te, 1048576, bt))
    total = 43 * 24
    cand = torch.zeros((total, 2048), dtype=torch.int32)

    with _with_env(
        VLLM_DSV41_INDEXER_WRITER_FAST="1",
        VLLM_DSV41_INDEXER_READER_COMPACT="1",
        VLLM_DSV41_INDEXER_READER_MIN_N="32768",
        VLLM_DSV41_INDEXER_READER_COMPACT_MULTIREQ="1",
        VLLM_DSV41_INDEXER_READER_COALESCE="1",
    ):
        h_coal = MockPrefillHarness(amp_src)
        buf_coal = _run_prefill(
            h_coal, chunks, total, candidate_write=False,
            candidate_blocks=cand, row_shard_window=(0, 1024),
        )
    with _with_env(
        VLLM_DSV41_INDEXER_WRITER_FAST="1",
        VLLM_DSV41_INDEXER_READER_COMPACT="1",
        VLLM_DSV41_INDEXER_READER_MIN_N="32768",
        VLLM_DSV41_INDEXER_READER_COMPACT_MULTIREQ="1",
        VLLM_DSV41_INDEXER_READER_COALESCE="0",
    ):
        h_frag = MockPrefillHarness(amp_src)
        buf_frag = _run_prefill(
            h_frag, chunks, total, candidate_write=False,
            candidate_blocks=cand, row_shard_window=(0, 1024),
        )

    c.eq(len(h_coal.candidate_calls), 1,
         "coalesced row_shard path calls candidate_mqa_logits once")
    c.eq(h_coal.candidate_calls[0]["rows"], 1024,
         "coalesced call has rows=1024")
    c.eq(len(h_frag.candidate_calls), 43,
         "fragmented READER_COALESCE=0 calls candidate_mqa_logits 43x")
    c.ok(
        all(call["rows"] == 24 for call in h_frag.candidate_calls[:-1])
        and h_frag.candidate_calls[-1]["rows"] == 16,
        "fragmented calls are 42x24 rows + 1x16 rows (rank shard)",
    )
    frag_ends = torch.cat(
        [call["row_ends"] for call in h_frag.candidate_calls], dim=0
    )
    c.ok(
        torch.equal(frag_ends, h_coal.candidate_calls[0]["row_ends"]),
        "coalesced row_ends equal concatenation of fragmented row_ends",
    )
    c.ok(torch.equal(buf_coal, buf_frag),
         "coalesced and fragmented topk_indices_buffer are bit-identical")
    c.ok(
        bool((buf_coal[:1024] >= 0).all())
        and bool((buf_coal[1024:] == -1).all()),
        "only owned rows [0,1024) written; unowned rows stay -1",
    )
    c.eq(h_coal.gather_calls, [],
         "compact reader path never calls cp_gather accumulation")

    # local_row_range=(512,1536): 64 chunks x 24 rows, 43 chunks intersect
    # the window -> exactly 1024 owned rows -> ONE coalesced call.
    bt2 = torch.zeros((1, 4), dtype=torch.int32)
    chunks2 = []
    for i in range(64):
        ts = i * 24
        chunks2.append(_make_chunk(ts, ts + 24, 1048576, bt2))
    total2 = 64 * 24
    cand2 = torch.zeros((total2, 2048), dtype=torch.int32)
    with _with_env(
        VLLM_DSV41_INDEXER_WRITER_FAST="1",
        VLLM_DSV41_INDEXER_READER_COMPACT="1",
        VLLM_DSV41_INDEXER_READER_MIN_N="32768",
        VLLM_DSV41_INDEXER_READER_COALESCE="1",
    ):
        h_lrr = MockPrefillHarness(amp_src)
        buf_lrr = _run_prefill(
            h_lrr, chunks2, total2, candidate_write=False,
            candidate_blocks=cand2, local_row_range=(512, 1536),
            q_rows=1024,
        )
    with _with_env(
        VLLM_DSV41_INDEXER_WRITER_FAST="1",
        VLLM_DSV41_INDEXER_READER_COMPACT="1",
        VLLM_DSV41_INDEXER_READER_MIN_N="32768",
        VLLM_DSV41_INDEXER_READER_COALESCE="0",
    ):
        h_lrr_f = MockPrefillHarness(amp_src)
        buf_lrr_f = _run_prefill(
            h_lrr_f, chunks2, total2, candidate_write=False,
            candidate_blocks=cand2, local_row_range=(512, 1536),
            q_rows=1024,
        )
    c.eq(len(h_lrr.candidate_calls), 1,
         "local_row_range coalesces 43 intersecting chunks into 1 call")
    c.eq(h_lrr.candidate_calls[0]["rows"], 1024,
         "local_row_range coalesced call rows=1024")
    c.eq(len(h_lrr_f.candidate_calls), 43,
         "local_row_range fragmented path calls 43x")
    c.ok(
        torch.equal(
            torch.cat([x["row_ends"] for x in h_lrr_f.candidate_calls], 0),
            h_lrr.candidate_calls[0]["row_ends"],
        ),
        "local_row_range coalesced row_ends match fragmented concat",
    )
    c.ok(torch.equal(buf_lrr, buf_lrr_f),
         "local_row_range topk buffer bit-identical")
    c.ok(
        bool((buf_lrr[:512] == -1).all())
        and bool((buf_lrr[512:1536] >= 0).all()),
        "local_row_range writes only [512,1536)",
    )


def test_coalescing_breaks(c: Checks, amp_src: str) -> None:
    print("\n== CPU 3b. Compact reader coalescing split conditions")
    import torch

    base_env = dict(
        VLLM_DSV41_INDEXER_WRITER_FAST="1",
        VLLM_DSV41_INDEXER_READER_COMPACT="1",
        VLLM_DSV41_INDEXER_READER_MIN_N="32768",
        VLLM_DSV41_INDEXER_READER_COMPACT_MULTIREQ="1",
        VLLM_DSV41_INDEXER_READER_COALESCE="1",
    )

    # (a1) block_table identity change.
    bt_a = torch.zeros((1, 4), dtype=torch.int32)
    bt_b = torch.zeros((1, 4), dtype=torch.int32)
    chunks = [
        _make_chunk(0, 24, 1048576, bt_a),
        _make_chunk(24, 48, 1048576, bt_a),
        _make_chunk(48, 72, 1048576, bt_b),
        _make_chunk(72, 96, 1048576, bt_b),
    ]
    cand = torch.zeros((96, 2048), dtype=torch.int32)
    with _with_env(**base_env):
        h = MockPrefillHarness(amp_src)
        _run_prefill(h, chunks, 96, candidate_blocks=cand)
    c.eq([x["rows"] for x in h.candidate_calls], [48, 48],
         "block_table change splits run into 2 calls (48+48)")

    # (a2) req_start change with same block_table.
    bt_same = torch.zeros((1, 4), dtype=torch.int32)
    chunks = [
        _make_chunk(0, 24, 1048576, bt_same, req_start=0),
        _make_chunk(24, 48, 1048576, bt_same, req_start=1),
    ]
    cand = torch.zeros((48, 2048), dtype=torch.int32)
    with _with_env(**base_env):
        h = MockPrefillHarness(amp_src)
        _run_prefill(h, chunks, 48, candidate_blocks=cand)
    c.eq([x["rows"] for x in h.candidate_calls], [24, 24],
         "req_start change splits run into 2 calls")

    # (b) local_total_seq_lens == 0 chunk fills -1 and breaks run.
    bt = torch.zeros((1, 4), dtype=torch.int32)
    chunks = [
        _make_chunk(0, 24, 1048576, bt, local_total_seq_lens=1024),
        _make_chunk(24, 48, 1048576, bt, local_total_seq_lens=1024),
        _make_chunk(48, 72, 1048576, bt, local_total_seq_lens=0),
        _make_chunk(72, 96, 1048576, bt, local_total_seq_lens=1024),
    ]
    cand = torch.zeros((96, 2048), dtype=torch.int32)
    with _with_env(**base_env):
        h = MockPrefillHarness(amp_src)
        buf = _run_prefill(h, chunks, 96, candidate_blocks=cand)
    c.eq([x["rows"] for x in h.candidate_calls], [48, 24],
         "zero-seqlen chunk splits run: calls [48, 24]")
    c.ok(bool((buf[48:72] == -1).all()),
         "zero-seqlen chunk rows filled -1")
    c.ok(bool((buf[:48] >= 0).all()) and bool((buf[72:96] >= 0).all()),
         "non-zero chunks around zero chunk still written")

    # (c) non-contiguous row gap.
    chunks = [
        _make_chunk(0, 24, 1048576, bt),
        _make_chunk(48, 72, 1048576, bt),
    ]
    cand = torch.zeros((72, 2048), dtype=torch.int32)
    with _with_env(**base_env):
        h = MockPrefillHarness(amp_src)
        _run_prefill(h, chunks, 72, candidate_blocks=cand)
    c.eq([x["rows"] for x in h.candidate_calls], [24, 24],
         "non-contiguous row gap splits run into 2 calls")

    # (d) chunk max_seqlen_k < READER_MIN_N takes dense path and splits.
    chunks = [
        _make_chunk(0, 24, 1048576, bt),
        _make_chunk(24, 48, 1048576, bt),
        _make_chunk(48, 72, 4096, bt),
        _make_chunk(72, 96, 1048576, bt),
    ]
    cand = torch.zeros((96, 2048), dtype=torch.int32)
    with _with_env(**base_env):
        h = MockPrefillHarness(amp_src)
        _run_prefill(h, chunks, 96, candidate_blocks=cand)
    c.eq([x["rows"] for x in h.candidate_calls], [48, 24],
         "below-reader-min chunk splits compact runs: [48, 24]")
    c.eq(len(h.mqa_calls), 1,
         "below-reader-min chunk uses dense mqa_logits path")
    c.eq(h.mqa_calls[0]["max_len"], 4096,
         "dense path mqa_logits max_len=4096")
    c.eq(len(h.gather_calls), 1,
         "dense path gathers K cache once")

    # (e) multi-req block_table.shape[0]==3: concatenated row_req_ids
    # matches per-chunk fragmented row_req_ids exactly.
    bt3 = torch.zeros((3, 8), dtype=torch.int32)
    cu = torch.tensor([0, 100, 200, 300], dtype=torch.int32)
    ks_all = torch.arange(240, dtype=torch.int32)
    ke_all = (ks_all + 5).to(torch.int32)
    chunks = []
    for i in range(4):
        s = i * 60
        e = s + 60
        chunks.append(
            _make_chunk(
                s, e, 1048576, bt3,
                ks=ks_all[s:e], ke=ke_all[s:e],
                cu_seq_lens=cu, req_start=0, num_reqs=3,
            )
        )
    cand = torch.zeros((240, 2048), dtype=torch.int32)
    with _with_env(**base_env):
        h_m = MockPrefillHarness(amp_src)
        buf_m = _run_prefill(h_m, chunks, 240, candidate_blocks=cand)
    with _with_env(**{**base_env, "VLLM_DSV41_INDEXER_READER_COALESCE": "0"}):
        h_mf = MockPrefillHarness(amp_src)
        buf_mf = _run_prefill(h_mf, chunks, 240, candidate_blocks=cand)
    c.eq(len(h_m.candidate_calls), 1,
         "multi-req coalesced into 1 compact call")
    c.eq(len(h_mf.candidate_calls), 4,
         "multi-req fragmented path calls 4x")
    c.ok(
        h_m.candidate_calls[0]["row_req_ids"] is not None
        and h_mf.candidate_calls[0]["row_req_ids"] is not None,
        "multi-req candidate calls receive row_req_ids",
    )
    frag_req = torch.cat(
        [x["row_req_ids"] for x in h_mf.candidate_calls], dim=0
    )
    c.ok(
        torch.equal(frag_req, h_m.candidate_calls[0]["row_req_ids"]),
        "coalesced row_req_ids equal concatenation of per-chunk ids",
    )
    expected_req = (
        torch.searchsorted(cu[1:], ks_all, right=True)
        .clamp_(0, bt3.shape[0] - 1)
        .to(torch.int32)
    )
    c.ok(
        torch.equal(expected_req, h_m.candidate_calls[0]["row_req_ids"]),
        "coalesced row_req_ids equal searchsorted reference",
    )
    c.ok(
        all(x["next_n"] == 1 for x in h_m.candidate_calls + h_mf.candidate_calls),
        "multi-req passes next_n=1 with row_req_ids",
    )
    frag_ends = torch.cat(
        [x["row_ends"] for x in h_mf.candidate_calls], dim=0
    )
    c.ok(
        torch.equal(frag_ends, h_m.candidate_calls[0]["row_ends"]),
        "multi-req coalesced row_ends match fragmented concat",
    )
    c.ok(torch.equal(buf_m, buf_mf),
         "multi-req coalesced topk buffer bit-identical")

    # (f) differing cu_seq_lens across coalesced chunks: each chunk must
    # map row_req_ids with its OWN cu_seq_lens.
    bt3d = torch.zeros((3, 8), dtype=torch.int32)
    cu_a = torch.tensor([0, 100, 200], dtype=torch.int32)
    cu_b = torch.tensor([0, 150, 300], dtype=torch.int32)
    ks_same = torch.arange(100, 124, dtype=torch.int32)
    ke_same = (ks_same + 5).to(torch.int32)
    chunks = [
        _make_chunk(
            0, 24, 1048576, bt3d,
            ks=ks_same, ke=ke_same,
            cu_seq_lens=cu_a, req_start=0, num_reqs=3,
        ),
        _make_chunk(
            24, 48, 1048576, bt3d,
            ks=ks_same, ke=ke_same,
            cu_seq_lens=cu_b, req_start=0, num_reqs=3,
        ),
    ]
    cand = torch.zeros((48, 2048), dtype=torch.int32)
    with _with_env(**base_env):
        h_cul = MockPrefillHarness(amp_src)
        buf_cul = _run_prefill(h_cul, chunks, 48, candidate_blocks=cand)
    with _with_env(**{**base_env, "VLLM_DSV41_INDEXER_READER_COALESCE": "0"}):
        h_culf = MockPrefillHarness(amp_src)
        buf_culf = _run_prefill(h_culf, chunks, 48, candidate_blocks=cand)
    c.eq(len(h_cul.candidate_calls), 1,
         "differing cu_seq_lens chunks coalesce into 1 call")
    c.eq(len(h_culf.candidate_calls), 2,
         "differing cu_seq_lens fragmented calls 2x")
    frag_req = torch.cat(
        [x["row_req_ids"] for x in h_culf.candidate_calls], dim=0
    )
    want_req = torch.cat([
        torch.searchsorted(cu_a[1:], ks_same, right=True)
        .clamp_(0, bt3d.shape[0] - 1).to(torch.int32),
        torch.searchsorted(cu_b[1:], ks_same, right=True)
        .clamp_(0, bt3d.shape[0] - 1).to(torch.int32),
    ], dim=0)
    c.ok(
        torch.equal(h_cul.candidate_calls[0]["row_req_ids"], frag_req)
        and torch.equal(h_cul.candidate_calls[0]["row_req_ids"], want_req),
        "coalesced differing cu_seq_lens row_req_ids use per-chunk mapping",
    )
    c.ok(torch.equal(buf_cul, buf_culf),
         "differing cu_seq_lens topk buffer bit-identical")

    # (g) same data_ptr/shape but differing block_table.stride() must split.
    stride_base = torch.zeros((2, 16), dtype=torch.int32)
    bt_s1 = torch.as_strided(stride_base, (1, 4), (4, 1))
    bt_s2 = torch.as_strided(stride_base, (1, 4), (8, 1))
    chunks = [
        _make_chunk(0, 24, 1048576, bt_s1),
        _make_chunk(24, 48, 1048576, bt_s2),
        _make_chunk(48, 72, 1048576, bt_s2),
    ]
    cand = torch.zeros((72, 2048), dtype=torch.int32)
    with _with_env(**base_env):
        h_st = MockPrefillHarness(amp_src)
        _run_prefill(h_st, chunks, 72, candidate_blocks=cand)
    c.eq([x["rows"] for x in h_st.candidate_calls], [24, 48],
         "block_table.stride() mismatch splits coalescing run")


def test_l20_prefill_flags(c: Checks, amp_src: str) -> None:
    print("\n== CPU 3c. L20 prefill fused blkmax / subcand gating")
    import torch

    bt = torch.zeros((1, 4), dtype=torch.int32)
    cand = torch.zeros((8, 2048), dtype=torch.int32)

    def one_chunk_run(
        max_seqlen_k,
        *,
        candidate_blocks,
        candidate_write,
        env,
        subcand_mode="return",
        rows: int = 8,
    ):
        chunk = _make_chunk(0, rows, max_seqlen_k, bt)
        h = MockPrefillHarness(amp_src)
        h.subcand_mode = subcand_mode
        with _with_env(**env):
            buf = _run_prefill(
                h, [chunk], rows,
                candidate_write=candidate_write,
                candidate_blocks=candidate_blocks,
                max_seq_len=max(max_seqlen_k, 1048576),
            )
        return h, buf

    # Below min_n: both prefill knobs stay OFF at 32768 < 65536.
    h, _ = one_chunk_run(
        32768,
        candidate_blocks=cand,
        candidate_write=True,
        env=dict(
            VLLM_DSV41_INDEXER_WRITER_FAST="1",
            VLLM_DSV41_INDEXER_PREFILL_FUSED_BLKMAX="1",
            VLLM_DSV41_INDEXER_PREFILL_L20_SUBCAND_TOPK="1",
        ),
    )
    c.ok(not h.mqa_calls[0]["has_block_max"],
         "below min_n: PREFILL_FUSED_BLKMAX does not fire")
    c.eq(len(h.subcand_calls), 0,
         "below min_n: PREFILL_L20_SUBCAND_TOPK does not fire")

    # At min_n 65536: both fire when candidate_write=True.
    h, _ = one_chunk_run(
        65536,
        candidate_blocks=cand,
        candidate_write=True,
        env=dict(
            VLLM_DSV41_INDEXER_WRITER_FAST="1",
            VLLM_DSV41_INDEXER_PREFILL_FUSED_BLKMAX="1",
            VLLM_DSV41_INDEXER_PREFILL_L20_SUBCAND_TOPK="1",
        ),
    )
    c.ok(h.mqa_calls[0]["has_block_max"],
         "at min_n: prefill fused block_max fires")
    c.eq(h.mqa_calls[0]["block_max_shape"], (8, 8192),
         "block_max shape is [rows, ceil(65536/8)]")
    c.eq(len(h.subcand_calls), 1,
         "at min_n: prefill subcand fires once")
    c.eq(h.subcand_calls[0]["enabled"], True,
         "prefill subcand passes enabled=True")
    c.ok(
        any(
            call["logits_shape"] == (8, 16) and call["out_cols"] == TOPK
            for call in h.decode_calls
        ),
        "prefill subcand topk decode consumes compact logits [rows,16]",
    )

    # Production L20 combo: PREFILL_L20_SUBCAND_TOPK=1 with
    # PREFILL_FUSED_BLKMAX=0 at N=1,048,576 (rows=32).
    cand32 = torch.zeros((32, 2048), dtype=torch.int32)
    h, _ = one_chunk_run(
        1048576,
        candidate_blocks=cand32,
        candidate_write=True,
        rows=32,
        env=dict(
            VLLM_DSV41_INDEXER_WRITER_FAST="1",
            VLLM_DSV41_INDEXER_PREFILL_FUSED_BLKMAX="0",
            VLLM_DSV41_INDEXER_PREFILL_L20_SUBCAND_TOPK="1",
        ),
    )
    c.ok(not h.mqa_calls[0]["has_block_max"],
         "prod L20 N=1M combo: PREFILL_FUSED_BLKMAX=0 keeps block_max OFF")
    c.eq(len(h.subcand_calls), 1,
         "prod L20 N=1M combo: PREFILL_L20_SUBCAND_TOPK=1 fires once")
    c.eq(h.subcand_calls[0]["rows"], 32,
         "prod L20 N=1M combo: subcand sees rows=32")

    # Legacy FUSED_BLKMAX=1 keeps backward compatibility below min_n.
    h, _ = one_chunk_run(
        4096,
        candidate_blocks=cand,
        candidate_write=True,
        env=dict(
            VLLM_DSV41_INDEXER_WRITER_FAST="1",
            VLLM_DSV41_INDEXER_FUSED_BLKMAX="1",
        ),
    )
    c.ok(h.mqa_calls[0]["has_block_max"],
         "legacy FUSED_BLKMAX=1 allows all max_seqlen_k")
    c.eq(len(h.subcand_calls), 0,
         "legacy FUSED_BLKMAX does not enable prefill subcand")

    # Invalid min_n ints fail closed to defaults (65536).
    h, _ = one_chunk_run(
        65536,
        candidate_blocks=cand,
        candidate_write=True,
        env=dict(
            VLLM_DSV41_INDEXER_WRITER_FAST="1",
            VLLM_DSV41_INDEXER_PREFILL_FUSED_BLKMAX="1",
            VLLM_DSV41_INDEXER_PREFILL_L20_SUBCAND_TOPK="1",
            VLLM_DSV41_INDEXER_PREFILL_BLKMAX_MIN_N="not-an-int",
            VLLM_DSV41_INDEXER_PREFILL_SUBCAND_MIN_N="also-bad",
        ),
    )
    c.ok(h.mqa_calls[0]["has_block_max"] and len(h.subcand_calls) == 1,
         "invalid min_n env ints fall back to default 65536")

    # candidate_blocks=None (L2/8/14): neither fires.
    h, _ = one_chunk_run(
        131072,
        candidate_blocks=None,
        candidate_write=False,
        env=dict(
            VLLM_DSV41_INDEXER_WRITER_FAST="1",
            VLLM_DSV41_INDEXER_PREFILL_FUSED_BLKMAX="1",
            VLLM_DSV41_INDEXER_PREFILL_L20_SUBCAND_TOPK="1",
        ),
    )
    c.ok(not h.mqa_calls[0]["has_block_max"],
         "candidate_blocks=None (L2/8/14): fused blkmax OFF")
    c.eq(len(h.subcand_calls), 0,
         "candidate_blocks=None (L2/8/14): subcand OFF")

    # candidate_write=False with candidate_blocks (L24..L36): neither fires.
    h, _ = one_chunk_run(
        65536,
        candidate_blocks=cand,
        candidate_write=False,
        env=dict(
            VLLM_DSV41_INDEXER_WRITER_FAST="1",
            VLLM_DSV41_INDEXER_PREFILL_FUSED_BLKMAX="1",
            VLLM_DSV41_INDEXER_PREFILL_L20_SUBCAND_TOPK="1",
        ),
    )
    c.ok(not h.mqa_calls[0]["has_block_max"],
         "candidate_write=False (L24..L36): fused blkmax OFF")
    c.eq(len(h.subcand_calls), 0,
         "candidate_write=False (L24..L36): subcand OFF")
    c.eq(len(h.select_calls), 1,
         "candidate_write=False dense path still uses _select")
    c.eq(len(h.top_k_prefill_calls), 1,
         "candidate_write=False dense path still uses top_k_per_row_prefill")

    # Fail-closed fallback when _subcand_compact_logits returns None.
    h, _ = one_chunk_run(
        65536,
        candidate_blocks=cand,
        candidate_write=True,
        env=dict(
            VLLM_DSV41_INDEXER_WRITER_FAST="1",
            VLLM_DSV41_INDEXER_PREFILL_FUSED_BLKMAX="1",
            VLLM_DSV41_INDEXER_PREFILL_L20_SUBCAND_TOPK="1",
        ),
        subcand_mode=None,
    )
    c.ok(h.mqa_calls[0]["has_block_max"],
         "fallback path still uses fused block_max for candidates")
    c.eq(len(h.subcand_calls), 1,
         "fallback path attempts subcand once")
    topk_decodes = [
        x for x in h.decode_calls if x["out_cols"] == TOPK
    ]
    c.ok(
        len(topk_decodes) == 1
        and topk_decodes[0]["logits_shape"] == (8, 8),
        "subcand None fails closed to full-width logits decode_topk",
    )
    c.ok(
        not any(x["logits_shape"] == (8, 16) for x in h.decode_calls),
        "no compact decode_topk call on subcand None fallback",
    )

    # Decode independence: with decode flags OFF, enabled=None returns
    # None before touching logits; enabled=True proceeds past the gate.
    class ProbeLogits:
        def __init__(self):
            self.dtype_touches = 0

        @property
        def dtype(self):
            self.dtype_touches += 1
            return "not-float32"

    h = MockPrefillHarness(amp_src)
    h.ns["triton"] = object()
    h.ns["_subcand_gather_logits_kernel"] = object()
    probe = ProbeLogits()
    sub_cands = torch.zeros((1, 2048), dtype=torch.int32)
    topk_out = torch.zeros((1, 512), dtype=torch.int32)
    row_lens = torch.ones((1,), dtype=torch.int32)
    with _with_env(
        VLLM_DSV41_INDEXER_FUSED_BLKMAX="0",
        VLLM_DSV41_INDEXER_L20_SUBCAND_TOPK="0",
    ):
        out_none = h.actual_subcand(
            probe, row_lens, sub_cands, topk_out, 8
        )
        c.ok(out_none is None and probe.dtype_touches == 0,
             "decode flags OFF: enabled=None returns None at env gate")
        out_false = h.actual_subcand(
            probe, row_lens, sub_cands, topk_out, 8, enabled=False
        )
        c.ok(out_false is None and probe.dtype_touches == 0,
             "enabled=False returns None even when env enabled")
        out_true = h.actual_subcand(
            probe, row_lens, sub_cands, topk_out, 8, enabled=True
        )
        c.ok(out_true is None and probe.dtype_touches > 0,
             "enabled=True proceeds past decode env gate")
    with _with_env(
        VLLM_DSV41_INDEXER_FUSED_BLKMAX="0",
        VLLM_DSV41_INDEXER_L20_SUBCAND_TOPK="1",
    ):
        probe2 = ProbeLogits()
        h.actual_subcand(probe2, row_lens, sub_cands, topk_out, 8)
        c.ok(probe2.dtype_touches > 0,
             "decode env L20_SUBCAND_TOPK=1 still controls enabled=None")


def test_hostkv_cap(c: Checks, hkv_src: str) -> None:
    print("\n== CPU 3d. HostKV NV12 prefill staging cap")
    tree = ast.parse(hkv_src)
    setup = _find_func(tree, "_setup_nv12_ipc")
    expr = _assignment_expr(setup, "_nv12_stg_mb")
    code = compile(ast.Expression(body=expr), "<nv12_stg>", "eval")
    got = {}
    for raw in (48, 128, 256, 512, 8):
        got[raw] = eval(code, {"__builtins__": {"max": max, "min": min}},
                        {"_raw_stg_mb": raw})
    for raw, want in ((48, 48), (128, 128), (256, 256), (512, 256), (8, 16)):
        c.eq(got[raw], want, f"staging cap {raw} -> {want}")


def test_compact_step_formula(c: Checks, amp_src: str) -> None:
    print("\n== CPU 3e. compact_step padded-width workspace math")
    import torch

    prefill = _find_func(ast.parse(amp_src), "_prefill_topk")
    wanted = {"_cw", "_padded_cw", "compact_step"}
    nodes = []
    for node in ast.walk(prefill):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in wanted
        ):
            nodes.append(node)
    nodes.sort(key=lambda n: n.lineno)
    c.eq([n.targets[0].id for n in nodes], ["_cw", "_padded_cw", "compact_step"],
         "compact_step assignments present in order")
    for max_mb in (96, 256):
        for width in (16384, 16386, 4096):
            ns = {
                "torch": torch,
                "envs": types.SimpleNamespace(
                    VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=max_mb
                ),
                "candidate_blocks": types.SimpleNamespace(
                    shape=(1, width // CAND_BLOCK_SIZE)
                ),
                "candidate_block_size": CAND_BLOCK_SIZE,
            }
            for node in nodes:
                mod = ast.Module(body=[node], type_ignores=[])
                ast.fix_missing_locations(mod)
                exec(compile(mod, "<compact_step>", "exec"), ns)
            step = ns["compact_step"]
            padded = ns["_padded_cw"]
            logits_elems = (max_mb * 1024 * 1024) // 4
            c.ok(
                step >= 1
                and step * padded + step <= logits_elems,
                f"compact_step fits workspace: mb={max_mb} width={width} "
                f"step={step} padded={padded}",
            )
            c.ok(
                (step + 1) * padded + (step + 1) > logits_elems,
                f"compact_step is maximal: mb={max_mb} width={width}",
            )


def test_subcand_guards(c: Checks, amp_src: str) -> None:
    print("\n== CPU 3f. _subcand_compact_logits stride/shape guards & clamp")
    import torch

    h = MockPrefillHarness(amp_src)
    h.ns["triton"] = types.SimpleNamespace(
        cdiv=lambda a, b: (int(a) + int(b) - 1) // int(b)
    )
    calls = []

    class _KernelStub:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                calls.append((grid, args, kwargs))

            return launch

    h.ns["_subcand_gather_logits_kernel"] = _KernelStub()
    rows = 2
    logits = torch.zeros((rows, 20000), dtype=torch.float32)
    row_lens = torch.tensor([10, 20], dtype=torch.int32)
    sub_cands = torch.zeros((rows, 2048), dtype=torch.int32)
    topk_out = torch.zeros((rows, TOPK), dtype=torch.int32)
    fn = h.actual_subcand

    logits_nc = torch.zeros((20000, rows), dtype=torch.float32).t()
    c.ok(fn(logits_nc, row_lens, sub_cands, topk_out, 8, enabled=True) is None,
         "rejects non-contiguous logits.stride(1) != 1")
    sub_nc = torch.zeros((2048, rows), dtype=torch.int32).t()
    c.ok(fn(logits, row_lens, sub_nc, topk_out, 8, enabled=True) is None,
         "rejects non-contiguous sub_cands.stride(1) != 1")
    row_lens_nc = torch.tensor(
        [10, 20, 30, 40], dtype=torch.int32
    )[::2]
    c.ok(fn(logits, row_lens_nc, sub_cands, topk_out, 8, enabled=True) is None,
         "rejects non-contiguous row_lens")
    row_lens_2d = torch.tensor([[10], [20]], dtype=torch.int32)
    c.ok(fn(logits, row_lens_2d, sub_cands, topk_out, 8, enabled=True) is None,
         "rejects non-1D row_lens")
    sub_more = torch.zeros((3, 2048), dtype=torch.int32)
    logits_more = torch.zeros((3, 20000), dtype=torch.float32)
    c.ok(fn(logits, row_lens, sub_more, topk_out, 8, enabled=True) is None,
         "rejects sub_cands row-count mismatch")
    c.ok(fn(logits_more, row_lens, sub_cands, topk_out, 8, enabled=True) is None,
         "rejects logits row-count mismatch")
    topk_more = torch.zeros((3, TOPK), dtype=torch.int32)
    c.ok(fn(logits, row_lens, sub_cands, topk_more, 8, enabled=True) is None,
         "rejects topk_out row-count mismatch")

    # Negative row_lens clamp safely to 0.
    neg_rows = 5
    logits_neg = torch.zeros((neg_rows, 20000), dtype=torch.float32)
    row_lens_neg = torch.tensor(
        [-100, -1, 0, 3, 17], dtype=torch.int32
    )
    sub_neg = torch.zeros((neg_rows, 2048), dtype=torch.int32)
    topk_neg = torch.zeros((neg_rows, TOPK), dtype=torch.int32)
    out = fn(logits_neg, row_lens_neg, sub_neg, topk_neg, 8, enabled=True)
    c.ok(out is not None, "negative row_lens still produce compact output")
    if out is not None:
        clens, compact_lens = out
        c.eq(compact_lens.tolist(), [0, 0, 0, 8, 24],
             "negative row_lens clamp to 0; positives round up")
        c.eq(tuple(int(x) for x in clens.shape), (neg_rows, 16384),
             "compact logits width unchanged on negative clamp")
        c.eq(len(calls), 1, "gather kernel invoked once for negative clamp case")


def test_hostkv_reserve_and_ipc(c: Checks, hkv_src: str) -> None:
    print("\n== CPU 3g. HostKV dynamic staging reserve + IPC staging_rows")
    import textwrap

    tree = ast.parse(hkv_src)
    fn_seg = ast.get_source_segment(
        hkv_src, _find_func(tree, "estimate_host_kv_offload_gpu_bytes")
    )
    assert fn_seg is not None
    ns = {
        "os": os,
        "Any": object,
        "host_kv_offload_enabled": lambda: True,
        "_REGISTERED_SOURCE_SPECS": {
            "fake": types.SimpleNamespace(compress_ratio=8)
        },
        "_env_int": lambda name, default: default,
        "_resolve_hot_slots_for_reqs": lambda ratio, reqs: 4096,
        "NVFP4_RECORD_BYTES": 288,
        "ACTIVE_TAIL_BLOCKS": 2,
    }
    exec(compile(fn_seg, "<estimate_host_kv>", "exec"), ns)
    estimate = ns["estimate_host_kv_offload_gpu_bytes"]
    cfg = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_seqs=4),
        model_config=types.SimpleNamespace(max_model_len=131072),
    )
    with _with_env():
        base48 = estimate(cfg)
    c.ok(base48 > 0, "estimate_host_kv_offload_gpu_bytes returns positive bytes")
    for raw, want_mb in (
        ("48", 48),
        ("96", 96),
        ("256", 256),
        ("512", 256),
        ("bad", 48),
        ("8", 16),
    ):
        with _with_env(VLLM_DSV41_HOST_KV_NV12_STAGING_MB=raw):
            got = estimate(cfg)
        c.eq(
            got,
            base48 + (want_mb - 48) * 1024 * 1024,
            f"hostkv reserve env={raw!r} -> {want_mb} MiB",
        )

    body = _extract_region(
        hkv_src, "HOSTKV_V092_PATCH", "staging_ipc_check"
    )
    body = textwrap.dedent(body)
    assert body.strip()

    def run_check(peer, local_rows, initial=True):
        warnings = []

        class _Logger:
            def warning(self, msg, *args):
                warnings.append((msg, args))

        env = {
            "_prefill_ok": initial,
            "_peer": peer,
            "_local": {"staging_rows": local_rows},
            "logger": _Logger(),
            "self": types.SimpleNamespace(tp_rank=0),
            "Any": object,
        }
        exec(compile(body, "<staging_ipc_check>", "exec"), env)
        return env["_prefill_ok"], warnings

    ok, warns = run_check({"staging_rows": 4096}, 4096)
    c.ok(ok is True and not warns,
         "staging_rows equal partner keeps _prefill_ok True")
    ok, warns = run_check({"staging_rows": 8192}, 4096)
    c.ok(ok is False and len(warns) == 1,
         "staging_rows mismatch fails closed _prefill_ok=False with warning")
    ok, warns = run_check({"staging_rows": None}, 4096)
    c.ok(ok is True and not warns,
         "staging_rows None legacy partner accepted")
    ok, warns = run_check({}, 4096)
    c.ok(ok is True and not warns,
         "staging_rows missing legacy partner accepted")
    ok, warns = run_check({"staging_rows": 8192}, 4096, initial=False)
    c.ok(ok is False and not warns,
         "already-failed prefill_ok stays False without extra warning")


def run_cpu_selftest(indexer_src: Path, hostkv_src: Path) -> int:
    if not PATCHER.is_file():
        print(f"missing patcher: {PATCHER}", file=sys.stderr)
        return 1
    if not indexer_src.is_file() or not hostkv_src.is_file():
        print(
            f"missing overlay source(s): indexer={indexer_src} "
            f"hostkv={hostkv_src}",
            file=sys.stderr,
        )
        return 1
    amp_orig = indexer_src.read_text(encoding="utf-8")
    hkv_orig = hostkv_src.read_text(encoding="utf-8")
    c = Checks()
    with tempfile.TemporaryDirectory(prefix="v092_verify_") as td_name:
        td = Path(td_name)
        try:
            amp_patched, hkv_patched = test_patcher_lifecycle(
                c, indexer_src, hostkv_src, td
            )
            test_static(c, amp_patched, hkv_patched, amp_orig, hkv_orig)
            test_coalescing_happy(c, amp_patched)
            test_coalescing_breaks(c, amp_patched)
            test_l20_prefill_flags(c, amp_patched)
            test_hostkv_cap(c, hkv_patched)
            test_compact_step_formula(c, amp_patched)
            test_subcand_guards(c, amp_patched)
            test_hostkv_reserve_and_ipc(c, hkv_patched)
        except AssertionError as exc:
            print(f"[FAIL] {exc}")
            return 1
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] unexpected error: {type(exc).__name__}: {exc}")
            return 1
    print(f"\nCPU selftest passed: {c.passed} checks")
    return 0


# ---------------------------------------------------------------------------
# GPU verification helpers
# ---------------------------------------------------------------------------
def _load_patcher_module():
    name = "_v092_prefill_patcher_mod"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(PATCHER))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load patcher {PATCHER}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_mqa_module(args):
    if args.mqa_src:
        path = Path(args.mqa_src)
        if path.is_file():
            import vllm  # noqa: F401
            importlib.import_module(PKG_NAME)
            name = PKG_NAME + "._v092_mqa_under_test"
            spec = importlib.util.spec_from_file_location(name, str(path))
            if spec is None or spec.loader is None:
                raise RuntimeError(f"cannot load mqa source {path}")
            mod = importlib.util.module_from_spec(spec)
            mod.__package__ = PKG_NAME
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            return mod
    return importlib.import_module(PKG_NAME + ".mqa_logits")


def _load_gpu_modules(args) -> dict:
    import torch
    import vllm.envs as envs_mod
    import vllm._custom_ops as ops

    mqa_mod = _load_mqa_module(args)
    topk_mod = importlib.import_module(PKG_NAME + ".topk")
    pkg_indexer = importlib.import_module(PKG_NAME + ".indexer")
    row_shard_mod = importlib.import_module(PKG_NAME + ".row_shard")
    sparse_mod = importlib.import_module(
        "vllm.model_executor.layers.sparse_attn_indexer"
    )
    attn_idx_mod = importlib.import_module(
        "vllm.v1.attention.backends.mla.indexer"
    )
    ws_mod = importlib.import_module("vllm.v1.worker.workspace")

    indexer_mod = pkg_indexer
    if args.indexer_src:
        path = Path(args.indexer_src)
        if path.is_file():
            src = path.read_text(encoding="utf-8")
            if "AMPERE_INDEXER_V092_PATCH" not in src:
                try:
                    patcher_mod = _load_patcher_module()
                    src = patcher_mod.patch_ampere_text(src)
                except Exception as exc:  # noqa: BLE001
                    raise RuntimeError(
                        f"cannot patch --indexer-src {path}: {exc}"
                    ) from exc
            tree = ast.parse(src)
            wanted = (
                "_subcand_compact_logits",
                "_indexer_logits_supports_row_req_ids",
                "_indexer_logits_supports_block_max",
                "_prefill_topk",
            )
            parts = ["from __future__ import annotations"]
            for name in wanted:
                parts.append(
                    ast.get_source_segment(src, _find_func(tree, name)) or ""
                )
            _triton_mod = getattr(pkg_indexer, "triton", None)
            _tl_mod = getattr(pkg_indexer, "tl", None)
            if _triton_mod is None or _tl_mod is None:
                try:
                    from vllm.triton_utils import tl as _tl_mod
                    from vllm.triton_utils import triton as _triton_mod
                except Exception:
                    pass
            _subcand_k = getattr(
                pkg_indexer, "_subcand_gather_logits_kernel", None
            )
            if _subcand_k is None and _triton_mod is not None:
                _knode = _find_func(tree, "_subcand_gather_logits_kernel")
                _ksrc = ast.get_source_segment(src, _knode) or ""
                if _ksrc:
                    import textwrap
                    _kded = textwrap.dedent(_ksrc)
                    if not _kded.lstrip().startswith("@"):
                        _kded = "@triton.jit\n" + _kded
                    parts.append(_kded)
            name = PKG_NAME + "._v092_indexer_under_test"
            mod = types.ModuleType(name)
            mod.__package__ = PKG_NAME
            sys.modules[name] = mod
            mod.__dict__.update({
                "torch": torch,
                "os": os,
                "envs": envs_mod,
                "ops": ops,
                "logits_kernels": mqa_mod,
                "decode_topk": getattr(topk_mod, "decode_topk"),
                "_select": getattr(pkg_indexer, "_select"),
                "PrefillRowShard": getattr(
                    row_shard_mod, "PrefillRowShard"
                ),
                "kv_cache_as_quant_view": getattr(
                    sparse_mod, "kv_cache_as_quant_view"
                ),
                "dense_logits_rows": getattr(
                    attn_idx_mod, "dense_logits_rows"
                ),
                "current_workspace_manager": getattr(
                    ws_mod, "current_workspace_manager"
                ),
                "_INDEXER_ROW_REQ_IDS_SUPPORT": None,
                "_INDEXER_BLOCK_MAX_SUPPORT": None,
                "_VALUE_BYTES": 64,
                "_SCALE_BYTES": 4,
                "triton": _triton_mod,
                "tl": _tl_mod,
                "_subcand_gather_logits_kernel": _subcand_k,
            })
            import linecache
            compiled_src = "\n\n".join(parts) + "\n"
            virtual_path = f"<v092_indexer_under_test:{path.name}>"
            linecache.cache[virtual_path] = (
                len(compiled_src),
                None,
                compiled_src.splitlines(keepends=True),
                virtual_path,
            )
            exec(
                compile(compiled_src, virtual_path, "exec"),
                mod.__dict__,
            )
            indexer_mod = mod

    return {
        "torch": torch,
        "ops": ops,
        "envs": envs_mod,
        "mqa_logits": getattr(mqa_mod, "mqa_logits"),
        "candidate_mqa_logits": getattr(mqa_mod, "candidate_mqa_logits"),
        "paged_mqa_logits": getattr(mqa_mod, "paged_mqa_logits", None),
        "decode_topk": getattr(topk_mod, "decode_topk"),
        "_select": getattr(indexer_mod, "_select", getattr(pkg_indexer, "_select")),
        "_prefill_topk": getattr(indexer_mod, "_prefill_topk"),
        "_subcand_compact_logits": getattr(
            indexer_mod, "_subcand_compact_logits"
        ),
        "dense_logits_rows": getattr(indexer_mod, "dense_logits_rows"),
        "kv_cache_as_quant_view": getattr(
            indexer_mod, "kv_cache_as_quant_view"
        ),
        "mqa_src_patched": bool(
            args.mqa_src
            and Path(args.mqa_src).is_file()
            and "MQA_LOGITS_V092_PATCH" in Path(args.mqa_src).read_text(
                encoding="utf-8"
            )
        ),
    }


def _gpu_q(torch, device, rows: int, heads: int, seed: int):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    qv = torch.randint(
        0, 256, (rows, heads, 64), dtype=torch.uint8,
        device=device, generator=gen,
    )
    qs = torch.randint(
        120, 135, (rows, heads, 4), dtype=torch.uint8,
        device=device, generator=gen,
    )
    w = (
        torch.rand(
            (rows, heads), dtype=torch.float32,
            device=device, generator=gen,
        ) - 0.5
    ) * 0.1
    return qv.contiguous(), qs.contiguous(), w.contiguous()


def _gpu_ragged_k(torch, device, n_keys: int, seed: int):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    kv = torch.randint(
        0, 256, (n_keys, 64), dtype=torch.uint8,
        device=device, generator=gen,
    )
    ks = torch.randint(
        120, 135, (n_keys, 4), dtype=torch.uint8,
        device=device, generator=gen,
    )
    return kv.contiguous(), ks.contiguous()


def _gpu_paged_cache(
    torch, device, lengths: list[int], kv_block_size: int, seed: int
):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    pages_per_req = [
        max(1, (int(ln) + kv_block_size - 1) // kv_block_size)
        for ln in lengths
    ]
    total_pages = sum(pages_per_req)
    flat = torch.empty(
        (total_pages, kv_block_size * 68), dtype=torch.uint8, device=device
    )
    vals = torch.randint(
        0, 256, (total_pages, kv_block_size * 64), dtype=torch.uint8,
        device=device, generator=gen,
    )
    flat[:, : kv_block_size * 64].copy_(vals)
    del vals
    scales = torch.randint(
        120, 135, (total_pages, kv_block_size * 4), dtype=torch.uint8,
        device=device, generator=gen,
    )
    flat[:, kv_block_size * 64:].copy_(scales)
    del scales
    k_cache = flat.view(total_pages, kv_block_size, 68)
    max_pages = max(pages_per_req)
    block_table = torch.full(
        (len(lengths), max_pages), -1, dtype=torch.int32, device=device
    )
    cur = 0
    for r, n_pages in enumerate(pages_per_req):
        block_table[r, :n_pages] = torch.arange(
            cur, cur + n_pages, dtype=torch.int32, device=device
        )
        cur += n_pages
    return k_cache, block_table


def _gather_dense_keys(torch, k_cache, block_table, lengths, kv_block_size):
    pages = k_cache.shape[0]
    raw = k_cache.reshape(pages, kv_block_size * 68)
    val_pages = raw[:, : kv_block_size * 64].reshape(
        pages, kv_block_size, 64
    )
    scale_pages = raw[:, kv_block_size * 64:].reshape(
        pages, kv_block_size, 4
    )
    vals_list = []
    scales_list = []
    offsets = []
    off = 0
    for r, ln in enumerate(lengths):
        ln = int(ln)
        n_pages = (ln + kv_block_size - 1) // kv_block_size
        page_ids = block_table[r, :n_pages].to(torch.long)
        vals_list.append(
            val_pages[page_ids].reshape(-1, 64)[:ln].contiguous()
        )
        scales_list.append(
            scale_pages[page_ids].reshape(-1, 4)[:ln].contiguous()
        )
        offsets.append(off)
        off += ln
    kv = torch.cat(vals_list, dim=0).contiguous()
    ks = torch.cat(scales_list, dim=0).contiguous()
    return kv, ks, offsets


def _make_timing_cands(torch, device, row_ends):
    rows = int(row_ends.shape[0])
    ends_cpu = row_ends.detach().cpu().tolist()
    cands_cpu = torch.full(
        (rows, CAND_TOPK_BLOCKS), -1, dtype=torch.int32
    )
    for i, n in enumerate(ends_cpu):
        nb = (int(n) + 7) // 8
        nvalid = min(CAND_TOPK_BLOCKS, nb)
        if nb <= CAND_TOPK_BLOCKS:
            blocks = list(range(nb))
        elif nvalid == 1:
            blocks = [0]
        else:
            blocks = [
                (j * (nb - 1)) // (nvalid - 1)
                for j in range(nvalid)
            ]
            uniq = []
            last = -1
            for b in blocks:
                if b > last:
                    uniq.append(b)
                    last = b
            if uniq[-1] != nb - 1:
                uniq.append(nb - 1)
            if len(uniq) > nvalid:
                uniq = uniq[:nvalid]
                if uniq[-1] != nb - 1:
                    uniq[-1] = nb - 1
            blocks = uniq
        if blocks:
            cands_cpu[i, : len(blocks)] = torch.tensor(
                blocks, dtype=torch.int32
            )
    return cands_cpu.to(device)


def _time_ms(torch, fn, flush, warmup: int = 2, iters: int = 5) -> float:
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


def _fragment_bounds(rows: int, pattern: str):
    if pattern == "43x24":
        bounds = list(range(0, 1008, 24)) + [1008, rows]
        return bounds if rows >= 1024 else [0, rows]
    if pattern == "22x48":
        bounds = list(range(0, 1008, 48)) + [1008, rows]
        return bounds if rows >= 1024 else [0, rows]
    raise ValueError(pattern)


def _check_topk_valid(torch, topk_out, row_lens, label: str):
    lens = row_lens.detach().cpu()
    vals = topk_out.detach().cpu()
    oob = 0
    neg = 0
    for r in range(int(lens.shape[0])):
        n = int(lens[r].item())
        row = vals[r]
        oob += int(((row < 0) | (row >= n)).sum().item())
        neg += int((row < 0).sum().item())
    if oob or neg:
        raise AssertionError(f"{label}: OOB={oob} -1={neg}")
    return oob, neg


def _gpu_suite_compact_exactness(mods, device, max_seq_len: int):
    torch = mods["torch"]
    print("\n== GPU Tier-1 A: Compact Reader fragmented vs coalesced exactness")
    candidate_mqa_logits = mods["candidate_mqa_logits"]
    decode_topk = mods["decode_topk"]
    kv_cache_as_quant_view = mods["kv_cache_as_quant_view"]
    rows = 1024
    results = []

    # Single request: 43x24 @ 1M and 22x48 @ 512K.
    for seq_len, pattern in ((1048576, "43x24"), (524288, "22x48")):
        if seq_len > max_seq_len:
            continue
        qv, qs, w = _gpu_q(torch, device, rows, HEADS, 4100 + seq_len % 997)
        k_cache, block_table = _gpu_paged_cache(
            torch, device, [seq_len], KV_BLOCK_SIZE, 4200 + seq_len % 991
        )
        k_view = kv_cache_as_quant_view(k_cache, HEAD_DIM, True)
        row_ends = torch.arange(
            seq_len - rows + 1, seq_len + 1,
            dtype=torch.int32, device=device,
        ).contiguous()
        cands = _make_timing_cands(torch, device, row_ends)
        compact_width = CAND_TOPK_BLOCKS * CAND_BLOCK_SIZE
        padded_cw = (compact_width + 3) // 4 * 4
        ws = torch.empty(
            rows * padded_cw + rows, dtype=torch.float32, device=device
        )
        bounds = _fragment_bounds(rows, pattern)
        topk_frag = torch.full(
            (rows, TOPK), -1, dtype=torch.int32, device=device
        )
        for c0, c1 in zip(bounds[:-1], bounds[1:]):
            sub = c1 - c0
            logits_c, compact_lens = candidate_mqa_logits(
                qv[c0:c1], qs[c0:c1], k_view, w[c0:c1],
                row_ends[c0:c1].contiguous(), block_table, sub,
                cands[c0:c1], CAND_BLOCK_SIZE, out_workspace=ws,
            )
            decode_topk(
                logits_c, compact_lens, topk_frag[c0:c1], 1,
                cands[c0:c1], CAND_BLOCK_SIZE,
                row_ends[c0:c1].contiguous(),
            )
        topk_coal = torch.full_like(topk_frag, -1)
        logits_c, compact_lens = candidate_mqa_logits(
            qv, qs, k_view, w, row_ends, block_table, rows,
            cands, CAND_BLOCK_SIZE, out_workspace=ws,
        )
        decode_topk(
            logits_c, compact_lens, topk_coal, 1,
            cands, CAND_BLOCK_SIZE, row_ends,
        )
        torch.cuda.synchronize()
        ok = bool(torch.equal(topk_frag, topk_coal))
        if not ok:
            raise AssertionError(
                f"compact reader exactness single-req {pattern} L={seq_len} "
                "topk bitwise mismatch"
            )
        oob, neg = _check_topk_valid(
            torch, topk_coal, row_ends, f"single-req {pattern} L={seq_len}"
        )
        print(
            f"   ok  single-req {pattern} L={seq_len}: "
            f"bitwise_equal=True OOB={oob} -1={neg}"
        )
        results.append({
            "case": "single_req", "pattern": pattern, "seq_len": seq_len,
            "rows": rows, "bitwise_equal": ok, "OOB": oob, "minus1": neg,
        })
        del qv, qs, w, k_cache, block_table, k_view, row_ends, cands, ws
        del topk_frag, topk_coal, logits_c, compact_lens
        torch.cuda.empty_cache()

    # 4-request ragged.
    if max_seq_len >= 262144:
        req_lengths = [262144, 300000, 350000, 400000]
        req_lengths = [
            max(65536, min(max_seq_len, ln)) for ln in req_lengths
        ]
        qv, qs, w = _gpu_q(torch, device, rows, HEADS, 4301)
        k_cache, block_table = _gpu_paged_cache(
            torch, device, req_lengths, KV_BLOCK_SIZE, 4302
        )
        _, _, offsets = _gather_dense_keys(
            torch, k_cache, block_table, req_lengths, KV_BLOCK_SIZE
        )
        k_view = kv_cache_as_quant_view(k_cache, HEAD_DIM, True)
        row_req_list = [i % 4 for i in range(rows)]
        row_ks_list, row_lens_list = [], []
        max_row_len = 0
        for i in range(rows):
            req = row_req_list[i]
            local_i = i // 4
            rlen = req_lengths[req] - ((local_i * 17) % 31) - 1
            row_ks_list.append(offsets[req])
            row_lens_list.append(rlen)
            max_row_len = max(max_row_len, rlen)
        row_ks = torch.tensor(
            row_ks_list, dtype=torch.int32, device=device
        )
        row_ends = torch.tensor(
            [row_ks_list[i] + row_lens_list[i] for i in range(rows)],
            dtype=torch.int32, device=device,
        )
        row_lens = torch.tensor(
            row_lens_list, dtype=torch.int32, device=device
        )
        row_req_ids = torch.tensor(
            row_req_list, dtype=torch.int32, device=device
        )
        cands = torch.full(
            (rows, CAND_TOPK_BLOCKS), -1,
            dtype=torch.int32, device=device,
        )
        # Populate candidate blocks per row using relative block indices.
        cands_rel = _make_timing_cands(torch, device, row_lens)
        cands.copy_(cands_rel)
        compact_width = CAND_TOPK_BLOCKS * CAND_BLOCK_SIZE
        padded_cw = (compact_width + 3) // 4 * 4
        ws = torch.empty(
            rows * padded_cw + rows, dtype=torch.float32, device=device
        )
        bounds = list(range(0, 1024, 24))
        if bounds[-1] != rows:
            bounds.append(rows)
        topk_frag = torch.full(
            (rows, TOPK), -1, dtype=torch.int32, device=device
        )
        for c0, c1 in zip(bounds[:-1], bounds[1:]):
            sub = c1 - c0
            logits_c, compact_lens = candidate_mqa_logits(
                qv[c0:c1], qs[c0:c1], k_view, w[c0:c1],
                row_lens[c0:c1].contiguous(), block_table, 1,
                cands[c0:c1], CAND_BLOCK_SIZE, out_workspace=ws,
                row_req_ids=row_req_ids[c0:c1].contiguous(),
            )
            decode_topk(
                logits_c, compact_lens, topk_frag[c0:c1], 1,
                cands[c0:c1], CAND_BLOCK_SIZE, row_lens[c0:c1].contiguous(),
            )
        topk_coal = torch.full_like(topk_frag, -1)
        logits_c, compact_lens = candidate_mqa_logits(
            qv, qs, k_view, w, row_lens, block_table, 1,
            cands, CAND_BLOCK_SIZE, out_workspace=ws,
            row_req_ids=row_req_ids,
        )
        decode_topk(
            logits_c, compact_lens, topk_coal, 1,
            cands, CAND_BLOCK_SIZE, row_lens,
        )
        torch.cuda.synchronize()
        ok = bool(torch.equal(topk_frag, topk_coal))
        if not ok:
            raise AssertionError(
                "compact reader exactness 4-req ragged topk bitwise mismatch"
            )
        oob, neg = _check_topk_valid(
            torch, topk_coal, row_lens, "4-req ragged"
        )
        print(
            f"   ok  4-req ragged L={req_lengths}: "
            f"bitwise_equal=True OOB={oob} -1={neg}"
        )
        results.append({
            "case": "4req_ragged", "pattern": "43x24",
            "seq_len": req_lengths, "rows": rows,
            "bitwise_equal": ok, "OOB": oob, "minus1": neg,
        })
        del qv, qs, w, k_cache, block_table, k_view, row_ks, row_ends
        del row_lens, row_req_ids, cands, cands_rel, ws
        del topk_frag, topk_coal, logits_c, compact_lens
        torch.cuda.empty_cache()
    return results


def _gpu_suite_l20_exactness(mods, device, max_seq_len: int):
    torch = mods["torch"]
    print(
        "\n== GPU Tier-1 B: L20 prefill stock vs fused blkmax + subcand"
    )
    mqa_logits = mods["mqa_logits"]
    decode_topk = mods["decode_topk"]
    subcand_fn = mods["_subcand_compact_logits"]
    dense_logits_rows = mods["dense_logits_rows"]
    results = []
    rows = 32
    lengths = [ln for ln in (65536, 131072, 262144, 524288, 1048576)
               if ln <= max_seq_len]
    for ln in lengths:
        qv, qs, w = _gpu_q(torch, device, rows, HEADS, 5100 + ln % 997)
        kv, ks = _gpu_ragged_k(torch, device, ln, 5200 + ln % 991)
        # Inject repeated keys to exercise equal-score ties.
        for off in range(4096, min(ln - 256, 32 * 4096), 4096):
            kv[off:off + 64].copy_(kv[:64])
            ks[off:off + 64].copy_(ks[:64])
        row_ends = torch.arange(
            ln - rows + 1, ln + 1, dtype=torch.int32, device=device
        ).contiguous()
        row_starts = torch.zeros(rows, dtype=torch.int32, device=device)
        step = min(rows, max(1, int(dense_logits_rows(ln))))
        padded = (ln + 3) // 4 * 4
        ws = torch.empty(step * padded, dtype=torch.float32, device=device)
        max_blks = (ln + 7) // 8
        padded_blks = ((max_blks + 3) // 4) * 4
        cand_stock = torch.full(
            (rows, CAND_TOPK_BLOCKS), -1, dtype=torch.int32, device=device
        )
        cand_patch = torch.full_like(cand_stock, -1)
        topk_stock = torch.full(
            (rows, TOPK), -1, dtype=torch.int32, device=device
        )
        topk_patch = torch.full_like(topk_stock, -1)
        max_score_diff = 0.0
        for r0 in range(0, rows, step):
            r1 = min(rows, r0 + step)
            sub = r1 - r0
            ends = row_ends[r0:r1].contiguous()
            starts = row_starts[r0:r1]
            logits = mqa_logits(
                qv[r0:r1], qs[r0:r1], kv, ks, w[r0:r1],
                starts, ends, ln, out_workspace=ws,
            )
            decode_topk(logits, ends, cand_stock[r0:r1], CAND_BLOCK_SIZE)
            decode_topk(logits, ends, topk_stock[r0:r1], 1)

            block_max = torch.empty(
                (sub, padded_blks), dtype=torch.float32, device=device
            )[:, :max_blks]
            logits2 = mqa_logits(
                qv[r0:r1], qs[r0:r1], kv, ks, w[r0:r1],
                starts, ends, ln, out_workspace=ws,
                block_max_out=block_max,
            )
            blk_lens = ((ends + 7) // 8).contiguous()
            decode_topk(
                block_max, blk_lens, cand_patch[r0:r1], 1
            )
            compact_out = subcand_fn(
                logits2, ends, cand_patch[r0:r1],
                topk_patch[r0:r1], CAND_BLOCK_SIZE, enabled=True,
            )
            assert compact_out is not None, (
                f"L20 N={ln}: subcand kernel unexpectedly returned None"
            )
            if compact_out is not None:
                compact_logits, compact_lens = compact_out
                decode_topk(
                    compact_logits, compact_lens,
                    topk_patch[r0:r1], 1,
                    cand_patch[r0:r1], CAND_BLOCK_SIZE, ends,
                )
            else:
                decode_topk(logits2, ends, topk_patch[r0:r1], 1)
            torch.cuda.synchronize()
            stock_scores = logits.gather(1, topk_stock[r0:r1].long())
            patch_scores = logits.gather(1, topk_patch[r0:r1].long())
            diff = float(
                (
                    stock_scores.sort(dim=1).values
                    - patch_scores.sort(dim=1).values
                ).abs().max().item()
            )
            if diff != 0.0:
                raise AssertionError(
                    f"L20 N={ln} rows {r0}:{r1} topk score diff={diff}"
                )
            if diff > max_score_diff:
                max_score_diff = diff
            del stock_scores, patch_scores
            del logits, logits2, block_max, blk_lens
            if compact_out is not None:
                del compact_logits, compact_lens

        torch.cuda.synchronize()
        cand_equal = bool(torch.equal(cand_stock, cand_patch))
        topk_equal = bool(torch.equal(topk_stock, topk_patch))
        if not cand_equal:
            # Report exact mismatch details before failing.
            diff_rows = int(
                (cand_stock != cand_patch).any(dim=1).sum().item()
            )
            raise AssertionError(
                f"L20 fused blkmax N={ln}: candidate mismatch on "
                f"{diff_rows} rows"
            )
        if not topk_equal:
            diff_rows = int(
                (topk_stock != topk_patch).any(dim=1).sum().item()
            )
            raise AssertionError(
                f"L20 subcand N={ln}: topk mismatch on {diff_rows} rows"
            )
        # Production L20 combo: PREFILL_L20_SUBCAND_TOPK=1 with
        # PREFILL_FUSED_BLKMAX=0 (no block_max, plain logits + subcand).
        cand_prod = torch.full_like(cand_stock, -1)
        topk_prod = torch.full_like(topk_stock, -1)
        prod_max_diff = 0.0
        for r0 in range(0, rows, step):
            r1 = min(rows, r0 + step)
            ends = row_ends[r0:r1].contiguous()
            starts = row_starts[r0:r1]
            logits_prod = mqa_logits(
                qv[r0:r1], qs[r0:r1], kv, ks, w[r0:r1],
                starts, ends, ln, out_workspace=ws,
            )
            decode_topk(
                logits_prod, ends, cand_prod[r0:r1], CAND_BLOCK_SIZE
            )
            compact_out = subcand_fn(
                logits_prod, ends, cand_prod[r0:r1],
                topk_prod[r0:r1], CAND_BLOCK_SIZE, enabled=True,
            )
            assert compact_out is not None, (
                f"L20 prod combo N={ln}: subcand kernel unexpectedly "
                "returned None"
            )
            if compact_out is not None:
                compact_logits, compact_lens = compact_out
                decode_topk(
                    compact_logits, compact_lens,
                    topk_prod[r0:r1], 1,
                    cand_prod[r0:r1], CAND_BLOCK_SIZE, ends,
                )
                del compact_logits, compact_lens
            else:
                decode_topk(logits_prod, ends, topk_prod[r0:r1], 1)
            torch.cuda.synchronize()
            stock_scores = logits_prod.gather(
                1, topk_stock[r0:r1].long()
            )
            prod_scores = logits_prod.gather(
                1, topk_prod[r0:r1].long()
            )
            diff = float(
                (
                    stock_scores.sort(dim=1).values
                    - prod_scores.sort(dim=1).values
                ).abs().max().item()
            )
            if diff != 0.0:
                raise AssertionError(
                    f"L20 prod combo N={ln} rows {r0}:{r1} "
                    f"topk score diff={diff}"
                )
            if diff > prod_max_diff:
                prod_max_diff = diff
            del stock_scores, prod_scores, logits_prod, compact_out
        torch.cuda.synchronize()
        prod_cand_equal = bool(torch.equal(cand_stock, cand_prod))
        prod_topk_equal = bool(torch.equal(topk_stock, topk_prod))
        if not prod_cand_equal:
            diff_rows = int(
                (cand_stock != cand_prod).any(dim=1).sum().item()
            )
            raise AssertionError(
                f"L20 prod combo N={ln}: candidate mismatch on "
                f"{diff_rows} rows"
            )
        if not prod_topk_equal:
            diff_rows = int(
                (topk_stock != topk_prod).any(dim=1).sum().item()
            )
            raise AssertionError(
                f"L20 prod combo N={ln}: topk mismatch on {diff_rows} rows"
            )
        prod_oob, prod_neg = _check_topk_valid(
            torch, topk_prod, row_ends, f"L20 prod combo N={ln}"
        )
        for r in range(rows):
            blocks = [
                int(b) for b in
                cand_prod[r].detach().cpu().tolist() if int(b) >= 0
            ]
            n = int(row_ends[r].item())
            newest = (n - 1) // 8
            if not blocks or blocks[-1] != newest:
                raise AssertionError(
                    f"L20 prod combo N={ln} row={r}: newest block "
                    f"{newest} not pinned"
                )
        oob, neg = _check_topk_valid(torch, topk_patch, row_ends, f"L20 N={ln}")
        # Newest block pinning on patched candidates.
        for r in range(rows):
            blocks = [
                int(b) for b in
                cand_patch[r].detach().cpu().tolist() if int(b) >= 0
            ]
            n = int(row_ends[r].item())
            newest = (n - 1) // 8
            if not blocks or blocks[-1] != newest:
                raise AssertionError(
                    f"L20 N={ln} row={r}: newest block {newest} not pinned"
                )
        print(
            f"   ok  L20 N={ln}: max_score_diff={max_score_diff} "
            f"cand_equal=True topk_equal=True OOB={oob} -1={neg} "
            "newest_pinned=True"
        )
        print(
            f"   ok  L20 prod combo N={ln}: "
            f"max_score_diff={prod_max_diff} cand_equal=True "
            f"topk_equal=True OOB={prod_oob} -1={prod_neg} "
            "newest_pinned=True"
        )
        results.append({
            "seq_len": ln, "rows": rows,
            "max_score_diff": max_score_diff,
            "cand_equal": cand_equal, "topk_equal": topk_equal,
            "OOB": oob, "minus1": neg, "newest_pinned": True,
            "subcand_only_prod_combo": {
                "prefill_l20_subcand_topk": 1,
                "prefill_fused_blkmax": 0,
                "max_score_diff": prod_max_diff,
                "cand_equal": prod_cand_equal,
                "topk_equal": prod_topk_equal,
                "OOB": prod_oob, "minus1": prod_neg,
                "newest_pinned": True,
            },
        })
        del qv, qs, w, kv, ks, row_ends, row_starts, ws
        del cand_stock, cand_patch, topk_stock, topk_patch
        del cand_prod, topk_prod
        torch.cuda.empty_cache()
    return results


def _gpu_suite_bench(mods, device, args):
    torch = mods["torch"]
    print("\n== GPU Suite 2: Cold-L2 A/B benchmarks")
    mqa_logits = mods["mqa_logits"]
    candidate_mqa_logits = mods["candidate_mqa_logits"]
    decode_topk = mods["decode_topk"]
    subcand_fn = mods["_subcand_compact_logits"]
    _select = mods["_select"]
    ops = mods["ops"]
    dense_logits_rows = mods["dense_logits_rows"]
    kv_cache_as_quant_view = mods["kv_cache_as_quant_view"]
    flush = torch.empty(FLUSH_BYTES, dtype=torch.int8, device=device)

    all_lengths = [65536, 131072, 262144, 524288, 1048576]
    lengths = [ln for ln in all_lengths if ln <= args.max_seq_len]
    rows_arg = int(args.rows)
    results = []

    for ln in lengths:
        rows = min(rows_arg, ln)
        qv, qs, w = _gpu_q(torch, device, rows, HEADS, 6100 + ln % 997)
        kv, ks = _gpu_ragged_k(torch, device, ln, 6200 + ln % 991)
        row_ends = torch.arange(
            ln - rows + 1, ln + 1, dtype=torch.int32, device=device
        ).contiguous()
        row_starts = torch.zeros(rows, dtype=torch.int32, device=device)
        cands = _make_timing_cands(torch, device, row_ends)
        cand_w = torch.empty_like(cands)
        topk_out = torch.empty(
            (rows, TOPK), dtype=torch.int32, device=device
        )
        step_dense = min(rows, max(1, int(dense_logits_rows(ln))))
        padded = (ln + 3) // 4 * 4
        ws = torch.empty(
            max(
                (256 * 1024 * 1024) // 4,
                (LOGITS_MAX_MB * 1024 * 1024) // 4,
                step_dense * padded,
            ) + rows + 64,
            dtype=torch.float32, device=device,
        )

        # ---------------- Compact Reader L24..L36 ----------------
        k_cache, block_table = _gpu_paged_cache(
            torch, device, [ln], KV_BLOCK_SIZE, 6300 + ln % 983
        )
        k_view = kv_cache_as_quant_view(k_cache, HEAD_DIM, True)
        envs_mod = mods.get("envs")
        reader_results = {}
        for score_mb in (96, 256):
            # Explicitly override the production env knob for each workspace size.
            os.environ["VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"] = str(score_mb)
            if envs_mod is not None:
                setattr(
                    envs_mod, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", score_mb
                )
            ws_reader = torch.empty(
                (score_mb * 1024 * 1024) // 4,
                dtype=torch.float32, device=device,
            )
            compact_width = CAND_TOPK_BLOCKS * CAND_BLOCK_SIZE
            padded_cw = ((compact_width + 3) // 4) * 4
            compact_step = max(
                1,
                ((score_mb * 1024 * 1024) // 4)
                // max(1, padded_cw + 1),
            )
            coal_step = min(rows, compact_step)
            frag_step = min(rows, max(1, int(dense_logits_rows(ln))))
            if frag_step >= coal_step:
                frag_step = max(1, min(frag_step, coal_step // 2))
            if not frag_step < coal_step:
                raise AssertionError(
                    f"compact reader bench N={ln} mb={score_mb}: vacuous "
                    f"frag_step_rows={frag_step} >= "
                    f"coalesced_step_rows={coal_step}"
                )

            def reader_loop(step_rows):
                def fn():
                    for r0 in range(0, rows, step_rows):
                        r1 = min(rows, r0 + step_rows)
                        sub = r1 - r0
                        ends = row_ends[r0:r1].contiguous()
                        logits_c, compact_lens = candidate_mqa_logits(
                            qv[r0:r1], qs[r0:r1], k_view, w[r0:r1],
                            ends, block_table, sub, cands[r0:r1],
                            CAND_BLOCK_SIZE, out_workspace=ws_reader,
                        )
                        base = ws_reader.data_ptr()
                        end = base + (
                            ws_reader.numel() * ws_reader.element_size()
                        )
                        if not (base <= logits_c.data_ptr() < end):
                            raise AssertionError(
                                f"compact reader N={ln} mb={score_mb}: "
                                "candidate_mqa_logits allocated a duplicate "
                                "workspace"
                            )
                        decode_topk(
                            logits_c, compact_lens, topk_out[r0:r1], 1,
                            cands[r0:r1], CAND_BLOCK_SIZE, ends,
                        )
                return fn

            frag_ms = _time_ms(torch, reader_loop(frag_step), flush)
            coal_ms = _time_ms(torch, reader_loop(coal_step), flush)
            torch.cuda.synchronize()
            reader_results[str(score_mb)] = {
                "max_logits_mb": score_mb,
                "frag_step_rows": frag_step,
                "coalesced_step_rows": coal_step,
                "fragmented_ms": frag_ms,
                "coalesced_ms": coal_ms,
                "speedup": frag_ms / coal_ms,
                "non_vacuous": frag_step < coal_step,
                "workspace_reused": True,
            }
            del ws_reader
        default_reader = reader_results[str(LOGITS_MAX_MB)]
        frag_step = default_reader["frag_step_rows"]
        coal_step = default_reader["coalesced_step_rows"]
        frag_ms = default_reader["fragmented_ms"]
        coal_ms = default_reader["coalesced_ms"]

        # ---------------- L20 Writer @ 96 / 256 MiB ----------------
        writer_results = {}
        for score_mb in (96, 256):
            w_step = min(
                rows,
                max(1, (score_mb * 1024 * 1024) // max(1, ln * 4)),
            )
            max_blks = (ln + 7) // 8
            padded_blks = ((max_blks + 3) // 4) * 4

            def writer_stock():
                for r0 in range(0, rows, w_step):
                    r1 = min(rows, r0 + w_step)
                    ends = row_ends[r0:r1].contiguous()
                    logits = mqa_logits(
                        qv[r0:r1], qs[r0:r1], kv, ks, w[r0:r1],
                        row_starts[r0:r1], ends, ln, out_workspace=ws,
                    )
                    decode_topk(
                        logits, ends, cand_w[r0:r1], CAND_BLOCK_SIZE
                    )
                    decode_topk(logits, ends, topk_out[r0:r1], 1)

            def writer_fused():
                for r0 in range(0, rows, w_step):
                    r1 = min(rows, r0 + w_step)
                    sub = r1 - r0
                    ends = row_ends[r0:r1].contiguous()
                    block_max = torch.empty(
                        (sub, padded_blks), dtype=torch.float32,
                        device=device,
                    )[:, :max_blks]
                    logits = mqa_logits(
                        qv[r0:r1], qs[r0:r1], kv, ks, w[r0:r1],
                        row_starts[r0:r1], ends, ln, out_workspace=ws,
                        block_max_out=block_max,
                    )
                    blk_lens = ((ends + 7) // 8).contiguous()
                    decode_topk(
                        block_max, blk_lens, cand_w[r0:r1], 1
                    )
                    decode_topk(logits, ends, topk_out[r0:r1], 1)
                    del block_max, blk_lens, logits

            def writer_subcand():
                for r0 in range(0, rows, w_step):
                    r1 = min(rows, r0 + w_step)
                    ends = row_ends[r0:r1].contiguous()
                    logits = mqa_logits(
                        qv[r0:r1], qs[r0:r1], kv, ks, w[r0:r1],
                        row_starts[r0:r1], ends, ln, out_workspace=ws,
                    )
                    decode_topk(
                        logits, ends, cand_w[r0:r1], CAND_BLOCK_SIZE
                    )
                    compact_out = subcand_fn(
                        logits, ends, cand_w[r0:r1], topk_out[r0:r1],
                        CAND_BLOCK_SIZE, enabled=True,
                    )
                    if compact_out is not None:
                        cl, clens = compact_out
                        decode_topk(
                            cl, clens, topk_out[r0:r1], 1,
                            cand_w[r0:r1], CAND_BLOCK_SIZE, ends,
                        )
                        del cl, clens
                    else:
                        decode_topk(logits, ends, topk_out[r0:r1], 1)
                    del logits

            def writer_both():
                for r0 in range(0, rows, w_step):
                    r1 = min(rows, r0 + w_step)
                    sub = r1 - r0
                    ends = row_ends[r0:r1].contiguous()
                    block_max = torch.empty(
                        (sub, padded_blks), dtype=torch.float32,
                        device=device,
                    )[:, :max_blks]
                    logits = mqa_logits(
                        qv[r0:r1], qs[r0:r1], kv, ks, w[r0:r1],
                        row_starts[r0:r1], ends, ln, out_workspace=ws,
                        block_max_out=block_max,
                    )
                    blk_lens = ((ends + 7) // 8).contiguous()
                    decode_topk(
                        block_max, blk_lens, cand_w[r0:r1], 1
                    )
                    compact_out = subcand_fn(
                        logits, ends, cand_w[r0:r1], topk_out[r0:r1],
                        CAND_BLOCK_SIZE, enabled=True,
                    )
                    if compact_out is not None:
                        cl, clens = compact_out
                        decode_topk(
                            cl, clens, topk_out[r0:r1], 1,
                            cand_w[r0:r1], CAND_BLOCK_SIZE, ends,
                        )
                        del cl, clens
                    else:
                        decode_topk(logits, ends, topk_out[r0:r1], 1)
                    del block_max, blk_lens, logits

            t_stock = _time_ms(torch, writer_stock, flush)
            t_fused = _time_ms(torch, writer_fused, flush)
            t_sub = _time_ms(torch, writer_subcand, flush)
            t_both = _time_ms(torch, writer_both, flush)
            torch.cuda.synchronize()
            writer_results[str(score_mb)] = {
                "step_rows": w_step,
                "stock_ms": t_stock,
                "fused_ms": t_fused,
                "subcand_ms": t_sub,
                "both_ms": t_both,
                "fused_speedup": t_stock / t_fused,
                "subcand_speedup": t_stock / t_sub,
                "both_speedup": t_stock / t_both,
            }

        # ---------------- L2/8/14 Dense @ 96 / 256 MiB ----------------
        dense_results = {}
        for score_mb in (96, 256):
            d_step = min(
                rows,
                max(1, (score_mb * 1024 * 1024) // max(1, ln * 4)),
            )

            def dense_fn():
                for r0 in range(0, rows, d_step):
                    r1 = min(rows, r0 + d_step)
                    ends = row_ends[r0:r1].contiguous()
                    logits = mqa_logits(
                        qv[r0:r1], qs[r0:r1], kv, ks, w[r0:r1],
                        row_starts[r0:r1], ends, ln, out_workspace=ws,
                    )
                    decode_topk(logits, ends, topk_out[r0:r1], 1)
                    del logits

            dense_ms = _time_ms(torch, dense_fn, flush)
            torch.cuda.synchronize()
            dense_results[str(score_mb)] = {
                "step_rows": d_step, "ms": dense_ms,
            }
        dense_speedup = (
            dense_results["96"]["ms"] / dense_results["256"]["ms"]
        )

        # Optional combined v0.9.2 MqaLogits + both prefill optimizations.
        combined = None
        if mods.get("mqa_src_patched") and writer_results.get("96"):
            combined = {
                "note": "MQA_LOGITS_V092_PATCH detected; env knobs supplied "
                        "to process apply to combined timing",
                "both_ms_96mb": writer_results["96"]["both_ms"],
                "both_speedup_96mb": writer_results["96"]["both_speedup"],
            }

        row_result = {
            "seq_len": ln,
            "rows": rows,
            "compact_reader": {
                **default_reader,
                "by_max_logits_mb": reader_results,
            },
            "l20_writer": writer_results,
            "dense_l2_8_14": {
                **dense_results,
                "speedup_256_vs_96": dense_speedup,
            },
            "combined": combined,
        }
        results.append(row_result)
        print(
            f"   N={ln:>8}: reader96 frag={reader_results['96']['fragmented_ms']:.4f}ms "
            f"coal={reader_results['96']['coalesced_ms']:.4f}ms "
            f"x{reader_results['96']['speedup']:.3f} | "
            f"reader256 x{reader_results['256']['speedup']:.3f} | "
            f"L20@96 both={writer_results['96']['both_ms']:.4f}ms "
            f"x{writer_results['96']['both_speedup']:.3f} | "
            f"dense@256/96 x{dense_speedup:.3f}"
        )
        del qv, qs, w, kv, ks, row_ends, row_starts, cands, cand_w
        del topk_out, ws, k_cache, block_table, k_view
        torch.cuda.empty_cache()
    del flush
    return results


def run_gpu_test(args) -> int:
    import torch

    if not torch.cuda.is_available():
        print("GPU test requires a CUDA device")
        return 1
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    mods = _load_gpu_modules(args)
    print(
        f"GPU={torch.cuda.get_device_name(0)} "
        f"max_seq_len={args.max_seq_len}"
    )
    compact_exact = _gpu_suite_compact_exactness(
        mods, device, args.max_seq_len
    )
    torch.cuda.empty_cache()
    l20_exact = _gpu_suite_l20_exactness(
        mods, device, args.max_seq_len
    )
    torch.cuda.empty_cache()
    bench = _gpu_suite_bench(mods, device, args)

    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "max_seq_len": args.max_seq_len,
        "rows": args.rows,
        "indexer_src": args.indexer_src,
        "mqa_src": args.mqa_src,
        "mqa_src_patched": mods.get("mqa_src_patched", False),
        "compact_reader_exactness": compact_exact,
        "l20_prefill_exactness": l20_exact,
        "benchmarks": bench,
    }
    if args.json_out:
        out = Path(args.json_out)
        if out.parent and not out.parent.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"JSON summary written to {out}")
    print("\nGPU test passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Verify v0.9.2 prefill indexer coalescing/fused L20"
    )
    ap.add_argument("--cpu-selftest", action="store_true")
    ap.add_argument("--gpu-test", action="store_true")
    ap.add_argument(
        "--indexer-src", default=str(DEFAULT_INDEXER_SRC),
        help="path to patched ampere_indexer.py",
    )
    ap.add_argument(
        "--hostkv-src", default=str(DEFAULT_HOSTKV_SRC),
        help="path to patched host_kv_offload.py",
    )
    ap.add_argument(
        "--mqa-src", default=None,
        help="optional path to patched mqa_logits.py",
    )
    ap.add_argument(
        "--max-seq-len", dest="max_seq_len", type=int, default=1048576
    )
    ap.add_argument("--rows", type=int, default=1024)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    if args.max_seq_len <= 0:
        print("--max-seq-len must be positive", file=sys.stderr)
        return 2
    if args.rows <= 0:
        print("--rows must be positive", file=sys.stderr)
        return 2
    if not args.cpu_selftest and not args.gpu_test:
        args.cpu_selftest = True
    if args.cpu_selftest:
        rc = run_cpu_selftest(
            Path(args.indexer_src), Path(args.hostkv_src)
        )
        if rc:
            return rc
    if args.gpu_test:
        rc = run_gpu_test(args)
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
