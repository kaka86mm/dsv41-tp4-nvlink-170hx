#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verification suite for v0.9.1 prefill indexer fast writer / compact reader.

Covers:
  * Static wiring audit of overlays-1214/ampere_indexer.py and mqa_logits.py
  * Exact pure-Python writer + compact-reader equivalence simulation
  * GPU-0 exactness suites for L20 writer and L24..L36 compact reader
  * Cold-L2 latency A/B and READER_MIN_N crossover sweep up to 1M tokens

Usage:
  python3 opt20pct/verify_v091_indexer_prefill.py --cpu-selftest
  python3 opt20pct/verify_v091_indexer_prefill.py --gpu-test
  python3 opt20pct/verify_v091_indexer_prefill.py --gpu-test \
      --max-seq-len 524288 --rows 1024 --json-out /path/results.json
"""

from __future__ import annotations

import argparse
import ast
import heapq
import importlib
import json
import math
import os
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_OVERLAYS = (
    REPO / "overlays-1214"
    if (REPO / "overlays-1214").is_dir()
    else REPO / "overlays"
)
PKG_NAME = "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere"

HEADS = 32
HEAD_DIM = 128
TOPK = 512
CAND_BLOCK_SIZE = 8
CAND_TOPK_BLOCKS = 2048
KV_BLOCK_SIZE = 1024
LOGITS_MAX_MB = 96
FLUSH_BYTES = 64 * 1024 * 1024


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


def _read_overlay_sources(overlays: Path) -> tuple[str, str]:
    amp = overlays / "ampere_indexer.py"
    mqa = overlays / "mqa_logits.py"
    if not amp.is_file() or not mqa.is_file():
        raise FileNotFoundError(
            f"overlay sources not found under {overlays}: "
            f"ampere_indexer.py={amp.is_file()} mqa_logits.py={mqa.is_file()}"
        )
    return amp.read_text(encoding="utf-8"), mqa.read_text(encoding="utf-8")


def _find_func(tree: ast.AST, name: str) -> ast.FunctionDef:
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


def _if_with_test(func: ast.AST, tokens: tuple[str, ...],
                  exact: bool = False) -> ast.If:
    for node in ast.walk(func):
        if isinstance(node, ast.If):
            test = ast.unparse(node.test)
            if exact:
                if test == " ".join(tokens):
                    return node
            elif all(tok in test for tok in tokens):
                return node
    raise AssertionError(f"If with test tokens {tokens} not found")


# ---------------------------------------------------------------------------
# Part A.1 - static / structural audit
# ---------------------------------------------------------------------------
def test_static(c: Checks, amp_src: str, mqa_src: str) -> None:
    print("\n== CPU 1. Static & structural audit")

    for key, default in (
        ("VLLM_DSV41_INDEXER_WRITER_FAST", "0"),
        ("VLLM_DSV41_INDEXER_READER_COMPACT", "0"),
        ("VLLM_DSV41_INDEXER_READER_COMPACT_MULTIREQ", "1"),
        ("VLLM_DSV41_INDEXER_READER_MIN_N", "32768"),
    ):
        ok = (f'os.environ.get("{key}", "{default}")' in amp_src)
        c.ok(ok, f"ampere wires {key} with default {default}")
    c.ok(
        'os.environ.get("VLLM_DSV41_INDEXER_PREFILL_GROUP", "8")' in mqa_src,
        "mqa_logits wires VLLM_DSV41_INDEXER_PREFILL_GROUP (default 8)",
    )

    amp_tree = ast.parse(amp_src)
    mqa_tree = ast.parse(mqa_src)
    prefill = _find_func(amp_tree, "_prefill_topk")

    writer_fast_expr = ast.unparse(
        _assignment_expr(prefill, "writer_fast")
    )
    c.ok(
        "topk_backend == 'auto'" in writer_fast_expr
        and "VLLM_DSV41_INDEXER_WRITER_FAST" in writer_fast_expr,
        "writer_fast gates on topk_backend=='auto' and WRITER_FAST",
    )

    reader_compact_expr = ast.unparse(
        _assignment_expr(prefill, "reader_compact_env")
    )
    c.ok(
        "writer_fast" in reader_compact_expr
        and "VLLM_DSV41_INDEXER_READER_COMPACT" in reader_compact_expr,
        "reader_compact_env gates on writer_fast and READER_COMPACT",
    )

    multi_req_expr = ast.unparse(
        _assignment_expr(prefill, "multi_req_compact")
    )
    c.ok(
        "VLLM_DSV41_INDEXER_READER_COMPACT_MULTIREQ" in multi_req_expr,
        "multi_req_compact reads READER_COMPACT_MULTIREQ",
    )

    reader_min_expr = ast.unparse(
        _assignment_expr(prefill, "reader_min_k")
    )
    c.ok(
        "max" in reader_min_expr
        and "2048" in reader_min_expr
        and "VLLM_DSV41_INDEXER_READER_MIN_N" in reader_min_expr,
        "reader_min_k = max(2048, READER_MIN_N)",
    )

    use_compact_expr = ast.unparse(
        _assignment_expr(prefill, "use_compact_reader")
    )
    for token in (
        "reader_compact_env",
        "candidate_blocks is not None",
        "not candidate_write",
        "chunk.max_seqlen_k >= reader_min_k",
        "chunk.block_table is not None",
        "chunk.block_table.shape[0] >= 1",
        "chunk.block_table.shape[0] == 1",
        "multi_req_compact and supports_row_req_ids",
    ):
        c.ok(token in use_compact_expr,
             f"use_compact_reader checks {token}")
    c.ok(
        "chunk.cu_seq_lens is not None" in use_compact_expr,
        "use_compact_reader checks multi-req cu_seq_lens availability",
    )

    writer_if = _if_with_test(
        prefill, ("writer_fast", "max_seqlen_k", "candidate_blocks.shape[1]")
    )
    writer_test = ast.unparse(writer_if.test)
    c.ok(
        "candidate_blocks is None" in writer_test
        and "candidate_write" in writer_test
        and "chunk.max_seqlen_k <= candidate_blocks.shape[1] * candidate_block_size"
        in writer_test,
        "writer_fast branch covers candidate_write=False within candidate width",
    )
    writer_body = " ".join(ast.unparse(s) for s in writer_if.body)
    c.ok(
        "candidate_blocks is not None" in writer_body
        and "candidate_write" in writer_body,
        "writer_fast handles candidate_write=True branch",
    )
    cand_if = _if_with_test(writer_if, ("candidate_blocks is not None",
                                        "candidate_write"))
    cand_body = " ".join(ast.unparse(s) for s in cand_if.body)
    c.ok(
        "decode_topk" in cand_body and "candidate_blocks[tokens]" in cand_body,
        "writer_fast candidate_write=True calls decode_topk for candidate blocks",
    )
    c.ok(
        "decode_topk" in writer_body
        and "candidate_blocks[tokens]" in writer_body
        and "topk[rows]" in writer_body,
        "writer_fast calls decode_topk for candidate blocks and top-k",
    )

    compact_step_expr = ast.unparse(
        _assignment_expr(prefill, "compact_step")
    )
    for token in (
        "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB",
        "candidate_blocks.shape[1]",
        "candidate_block_size",
        "float32.itemsize",
    ):
        c.ok(token in compact_step_expr,
             f"compact_step formula uses {token}")

    compact_if = _if_with_test(prefill, ("use_compact_reader",), exact=True)
    compact_body = " ".join(ast.unparse(s) for s in compact_if.body)
    c.ok(
        "candidate_mqa_logits" in compact_body
        and "candidate_kwargs" in compact_body
        and "row_req_ids" in compact_body,
        "compact reader passes row_req_ids to candidate_mqa_logits",
    )
    c.ok(
        "out_workspace=logits_ws" in compact_body,
        "compact reader passes out_workspace=logits_ws",
    )
    c.ok(
        "decode_topk" in compact_body
        and "compact_lens" in compact_body
        and "candidate_blocks[tokens]" in compact_body
        and "candidate_block_size" in compact_body
        and "row_ends" in compact_body,
        "compact reader remaps via decode_topk(compact_lens, candidates, block, row_ends)",
    )

    cand_fn = _find_func(mqa_tree, "candidate_mqa_logits")
    cand_args = {
        a.arg for a in cand_fn.args.args + cand_fn.args.kwonlyargs
    }
    for arg in (
        "q_values", "q_scales", "k_cache", "weights", "lens",
        "block_table", "next_n", "candidates", "candidate_block_size",
        "splits", "out_workspace", "row_req_ids",
    ):
        c.ok(arg in cand_args, f"candidate_mqa_logits accepts {arg}")
    cand_src = ast.unparse(cand_fn)
    c.ok(
        "row_req_ids is not None" in cand_src
        and "out_workspace is not None" in cand_src
        and "out_workspace.view(-1)" in cand_src,
        "candidate_mqa_logits uses row_req_ids and out_workspace",
    )

    mqa_fn = _find_func(mqa_tree, "mqa_logits")
    mqa_args = {a.arg for a in mqa_fn.args.args + mqa_fn.args.kwonlyargs}
    c.ok(
        "out_workspace" in mqa_args and "block_max_out" in mqa_args,
        "mqa_logits accepts out_workspace and block_max_out",
    )


# ---------------------------------------------------------------------------
# Part A.2 - pure-Python algorithmic simulation
# ---------------------------------------------------------------------------
NEG_INF = float("-inf")


def _topk_indices(scores: list[float], k: int) -> list[int]:
    """Top-k positions, ties to lowest position, output ascending."""
    if not scores:
        return []
    k = min(k, len(scores))
    chosen = heapq.nlargest(
        k, range(len(scores)), key=lambda i: (scores[i], -i)
    )
    return sorted(chosen)


def _block_maxima(scores: list[float], block_size: int = 8) -> list[float]:
    n = len(scores)
    nb = (n + block_size - 1) // block_size
    out = []
    for b in range(nb):
        lo = b * block_size
        hi = min(n, lo + block_size)
        out.append(max(scores[lo:hi]))
    if out:
        out[-1] = float("inf")  # newest block pinned
    return out


def _writer_reference(
    scores: list[float], cand_blocks: int, block_size: int
) -> tuple[list[int], list[float]]:
    bmax = _block_maxima(scores, block_size)
    nb = len(bmax)
    k = min(cand_blocks, nb)
    # select_candidate_blocks: highest block max, tie lower block index.
    chosen = heapq.nlargest(k, range(nb), key=lambda b: (bmax[b], -b))
    return sorted(chosen), bmax


def _decode_topk_blocks(
    scores: list[float], cand_blocks: int, block_size: int
) -> tuple[list[int], list[float]]:
    """Simulate decode_topk(..., block_size) block/candidate selection."""
    bmax = _block_maxima(scores, block_size)
    nb = len(bmax)
    k = min(cand_blocks, nb)
    chosen = sorted(range(nb), key=lambda b: (-bmax[b], b))[:k]
    return sorted(chosen), bmax


def _reader_reference(
    l24_scores: list[float],
    cand_blocks: list[int],
    block_size: int,
    topk: int,
) -> list[int]:
    n = len(l24_scores)
    cand_set = set(cand_blocks)
    masked = [
        l24_scores[i] if (i // block_size) in cand_set else NEG_INF
        for i in range(n)
    ]
    return _topk_indices(masked, topk)


def _candidate_mqa_sim(
    l24_scores: list[float],
    cand_slots: list[int],
    cand_blocks: int,
    block_size: int,
    topk: int,
) -> tuple[list[int], int]:
    """Simulate candidate_mqa_logits + compact decode_topk + remap."""
    n = len(l24_scores)
    nb = (n + block_size - 1) // block_size
    n_slots = min(cand_blocks, nb)
    compact_len = n_slots * block_size
    compact = []
    for col in range(compact_len):
        slot = col // block_size
        off = col % block_size
        listed = cand_slots[slot] if slot < len(cand_slots) else -1
        if listed < 0:
            compact.append(NEG_INF)
        else:
            key = listed * block_size + off
            compact.append(l24_scores[key] if key < n else NEG_INF)
    cols = _topk_indices(compact, topk)
    keys = []
    for col in cols:
        listed = cand_slots[col // block_size]
        if listed < 0:
            keys.append(-1)
        else:
            keys.append(listed * block_size + col % block_size)
    return sorted(keys), compact_len


def test_simulation(c: Checks) -> None:
    print("\n== CPU 2. Pure-Python writer + compact reader equivalence")
    block = 8
    cand = 16          # scaled candidate_topk_blocks
    topk = 8           # scaled top-k
    cand_width = cand * block  # 128
    rng = random.Random(20261222)

    single_lengths = [17, 64, 128, 129, 300, 777]
    rows: list[tuple[str, int, int]] = []
    for ln in single_lengths:
        rows.append(("single", 0, ln))

    req_lengths = [90, 200, 260, 500]
    offsets = []
    acc = 0
    for ln in req_lengths:
        offsets.append(acc)
        acc += ln
    for i in range(12):
        req = i % 4
        local = i // 4
        ln = req_lengths[req] - (local * 13) % 25
        rows.append(("multi", req, ln))

    total = 0
    for mode in ("unique", "ties"):
        for kind, req, ln in rows:
            if mode == "unique":
                l20 = [rng.random() * 10.0 for _ in range(ln)]
                l24 = [rng.random() * 10.0 for _ in range(ln)]
            else:
                choices = [0.0, 1.0, 2.0, 3.0]
                l20 = [float(rng.choice(choices)) for _ in range(ln)]
                l24 = [float(rng.choice(choices)) for _ in range(ln)]

            # Writer L20 reference vs fast path.
            ref_blocks, ref_bmax = _writer_reference(l20, cand, block)
            fast_blocks, fast_bmax = _decode_topk_blocks(l20, cand, block)
            if ref_blocks != fast_blocks:
                raise AssertionError(
                    f"{kind} req={req} ln={ln} mode={mode}: "
                    f"candidate blocks differ: {ref_blocks} != {fast_blocks}"
                )
            if not fast_blocks:
                raise AssertionError("writer selected no candidate blocks")
            newest = (ln - 1) // block
            if newest not in fast_blocks:
                raise AssertionError(
                    f"writer ln={ln}: newest block {newest} not pinned"
                )
            if fast_blocks != sorted(fast_blocks):
                raise AssertionError("candidate blocks not ascending")
            if len(set(fast_blocks)) != len(fast_blocks):
                raise AssertionError("duplicate candidate blocks")
            ref_scores = [ref_bmax[b] for b in ref_blocks]
            fast_scores = [fast_bmax[b] for b in fast_blocks]
            if ref_scores != fast_scores:
                raise AssertionError(
                    f"{kind} ln={ln} mode={mode}: block score mismatch"
                )

            # Compact reader path using writer candidates (+ -1 padding).
            slots = fast_blocks + [-1] * (cand - len(fast_blocks))
            ref_keys = _reader_reference(l24, fast_blocks, block, topk)
            got_keys, compact_len = _candidate_mqa_sim(
                l24, slots, cand, block, topk
            )
            if any(k < 0 or k >= ln for k in got_keys):
                raise AssertionError(
                    f"{kind} ln={ln}: compact selected out-of-range key"
                )
            if got_keys != sorted(got_keys):
                raise AssertionError("compact output not ascending")
            if set(got_keys) != set(ref_keys):
                raise AssertionError(
                    f"{kind} req={req} ln={ln} mode={mode}: key set mismatch "
                    f"{sorted(set(got_keys) ^ set(ref_keys))[:8]}"
                )
            if mode == "unique":
                if got_keys != ref_keys:
                    raise AssertionError(
                        f"{kind} ln={ln}: unique-score ascending output mismatch"
                    )
            ref_score_multi = sorted(l24[k] for k in ref_keys)
            got_score_multi = sorted(l24[k] for k in got_keys)
            if ref_score_multi != got_score_multi:
                raise AssertionError(
                    f"{kind} ln={ln} mode={mode}: selected score multiset differs"
                )
            expected_compact_len = min(cand, (ln + block - 1) // block) * block
            if compact_len != expected_compact_len:
                raise AssertionError(
                    f"ln={ln}: compact_len {compact_len} != {expected_compact_len}"
                )
            total += 1
    c.ok(True, f"writer + compact reader exact across {total} rows "
               f"(single + 4-req ragged, <=/> {cand_width} keys, unique+ties)")

    # Explicit branch checks for compact width boundary (cand*block = 128).
    c.ok(128 <= cand_width and 129 > cand_width,
         "simulation covers lengths both <= and > candidate width")
    c.ok(len({r[1] for r in rows if r[0] == "multi"}) == 4,
         "ragged simulation spans 4 requests with mixed row_ks/row_ke")


def test_compact_step_and_gating(c: Checks) -> None:
    print("\n== CPU 3. compact_step and READER_MIN_N gating")
    max_bytes = LOGITS_MAX_MB * 1024 * 1024
    step = max(
        1,
        max_bytes // max(1, CAND_TOPK_BLOCKS * CAND_BLOCK_SIZE * 4),
    )
    c.eq(step, 1536, "compact_step == 1536 at 96 MiB / 2048 blocks x 8")
    workspace_elems = max_bytes // 4
    c.ok(
        CAND_TOPK_BLOCKS * CAND_BLOCK_SIZE * 1024 + 1024 <= workspace_elems,
        "1024 rows x 16384 compact logits + lens fit 96 MiB workspace",
    )
    c.ok(
        (step + 1) * CAND_TOPK_BLOCKS * CAND_BLOCK_SIZE + (step + 1)
        > workspace_elems,
        "compact_step is the maximal chunk size for 96 MiB",
    )

    def gated(min_n: int, seq_len: int) -> bool:
        reader_min_k = max(2048, int(min_n))
        return seq_len >= reader_min_k

    seq_lens = [8192, 16384, 32768, 65536, 131072, 524288, 1048576]
    got = [gated(32768, s) for s in seq_lens]
    want = [False, False, True, True, True, True, True]
    c.eq(got, want, "default READER_MIN_N=32768 gating across 8K..1M")

    c.eq(
        [s for s in seq_lens if gated(65536, s)],
        [65536, 131072, 524288, 1048576],
        "READER_MIN_N=65536 gates lower seq_len off",
    )
    c.eq(gated(0, 2047), False, "READER_MIN_N clamps to 2048 (2047 off)")
    c.eq(gated(0, 2048), True, "READER_MIN_N clamps to 2048 (2048 on)")
    c.eq(gated(4096, 8192), True, "READER_MIN_N=4096 enables 8K")
    c.eq(gated(40500, 32768), False, "READER_MIN_N=40500 disables 32K")
    c.eq(gated(40500, 65536), True, "READER_MIN_N=40500 enables 64K")


def run_cpu_selftest(overlays: Path) -> int:
    c = Checks()
    print(f"overlays={overlays}")
    amp_src, mqa_src = _read_overlay_sources(overlays)
    test_static(c, amp_src, mqa_src)
    test_simulation(c)
    test_compact_step_and_gating(c)
    print(f"\nCPU selftest passed: {c.passed} checks")
    return 0


# ---------------------------------------------------------------------------
# Part B - GPU-0 tests (real DeepSeek-V4.1-Flash-1214 geometry)
# ---------------------------------------------------------------------------
def _load_gpu_modules():
    import torch
    import vllm._custom_ops as ops

    mqa_mod = importlib.import_module(PKG_NAME + ".mqa_logits")
    topk_mod = importlib.import_module(PKG_NAME + ".topk")
    indexer_mod = importlib.import_module(PKG_NAME + ".indexer")
    mods = {
        "torch": torch,
        "ops": ops,
        "mqa_logits": getattr(mqa_mod, "mqa_logits"),
        "candidate_mqa_logits": getattr(mqa_mod, "candidate_mqa_logits"),
        "decode_topk": getattr(topk_mod, "decode_topk"),
        "_select": getattr(indexer_mod, "_select"),
        "dense_logits_rows": getattr(indexer_mod, "dense_logits_rows"),
        "kv_cache_as_quant_view": getattr(
            indexer_mod, "kv_cache_as_quant_view"
        ),
    }
    return mods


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
        torch.rand((rows, heads), dtype=torch.float32, device=device,
                   generator=gen) - 0.5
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


def _gpu_paged_cache(torch, device, lengths: list[int], kv_block_size: int,
                     seed: int):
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


def _gather_dense_keys(torch, k_cache, block_table, lengths: list[int],
                       kv_block_size: int):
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


def _gather_into_buffers(torch, k_cache, k_values, k_scales, block_table,
                         lengths: list[int], kv_block_size: int) -> None:
    kv, ks, _ = _gather_dense_keys(
        torch, k_cache, block_table, lengths, kv_block_size
    )
    k_values.copy_(kv)
    k_scales.copy_(ks)
    del kv, ks


def _ref_block_max(torch, logits, lens, max_blks: int):
    rows = logits.shape[0]
    width = logits.shape[1]
    out = torch.empty(
        (rows, max_blks), dtype=torch.float32, device=logits.device
    )
    for r in range(rows):
        ln = int(lens[r].item())
        nb = (ln + 7) // 8
        if nb == 0:
            continue
        score = logits[r, : min(width, nb * 8)].clone()
        if nb * 8 > width:
            pad = torch.full(
                (nb * 8 - width,), float("-inf"),
                dtype=torch.float32, device=logits.device,
            )
            score = torch.cat([score, pad])
        idx = torch.arange(nb * 8, device=logits.device)
        score = torch.where(
            idx < ln, score,
            torch.full_like(score, float("-inf")),
        )
        bmax = score.view(nb, 8).amax(dim=1)
        bmax[-1] = float("inf")
        out[r, :nb] = bmax
    return out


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


def _assert_compact_equivalent(torch, device, logits_masked, topk_ref,
                               topk_got, lens, topk: int, label: str) -> None:
    rows = int(lens.shape[0])
    lens_cpu = lens.detach().cpu().tolist()
    ref_cpu = topk_ref.detach().cpu().tolist()
    got_cpu = topk_got.detach().cpu().tolist()
    for r in range(rows):
        n = int(lens_cpu[r])
        rlist = ref_cpu[r]
        glist = got_cpu[r]
        if len(rlist) != topk or len(glist) != topk:
            raise AssertionError(f"{label} row={r}: wrong topk output width")
        bad_ref = [i for i in rlist if i < 0 or i >= n]
        bad_got = [i for i in glist if i < 0 or i >= n]
        if bad_ref or bad_got:
            raise AssertionError(
                f"{label} row={r} len={n}: OOB/-1 leakage "
                f"ref_bad={bad_ref[:4]} got_bad={bad_got[:4]}"
            )
    ref_sc = logits_masked.gather(1, topk_ref.to(torch.long))
    got_sc = logits_masked.gather(1, topk_got.to(torch.long))
    if not torch.isfinite(ref_sc).all():
        raise AssertionError(f"{label}: non-finite reference scores")
    if not torch.isfinite(got_sc).all():
        raise AssertionError(
            f"{label}: compact reader leaked -inf/outside-candidate keys"
        )
    ref_sorted = ref_sc.sort(dim=1).values.cpu()
    got_sorted = got_sc.sort(dim=1).values.cpu()
    max_diff = float((ref_sorted - got_sorted).abs().max().item())
    if max_diff != 0.0:
        raise AssertionError(
            f"{label}: max_score_diff={max_diff} != 0.0"
        )

    min_overlap = 1.0
    tie_rows = 0
    for r in range(rows):
        rset = set(ref_cpu[r])
        gset = set(got_cpu[r])
        overlap = len(rset & gset) / topk
        if overlap < min_overlap:
            min_overlap = overlap
        if rset != gset:
            tie_rows += 1
            row_sorted = ref_sorted[r].tolist()
            threshold = row_sorted[0]
            sym = list(rset ^ gset)
            idx_t = torch.tensor(sym, dtype=torch.long, device=device)
            vals = logits_masked[r, idx_t].cpu().tolist()
            if not all(v == threshold for v in vals):
                raise AssertionError(
                    f"{label} row={r}: set mismatch not at threshold tie "
                    f"(threshold={threshold}, vals={vals[:6]})"
                )
    print(
        f"   ok  {label}: max_score_diff={max_diff} "
        f"min_overlap={min_overlap * 100:.2f}% "
        f"threshold_tie_rows={tie_rows} OOB=0 -1=0"
    )


def _run_suite1(mods, device, max_seq_len: int) -> None:
    torch = mods["torch"]
    print("\n== GPU Suite 1: L20 writer WRITER_FAST=0 vs 1 exactness")
    lengths = [4096, 16384, 32768, 65536, 131072, 262144]
    if max_seq_len >= 524288:
        lengths.append(524288)
    lengths = [ln for ln in lengths if ln <= max_seq_len]
    if not lengths:
        print("   (skipped: --max-seq-len below 4096)")
        return
    rows = 32
    for ln in lengths:
        mqa_logits = mods["mqa_logits"]
        _select = mods["_select"]
        ops = mods["ops"]
        decode_topk = mods["decode_topk"]
        dense_logits_rows = mods["dense_logits_rows"]

        qv, qs, w = _gpu_q(torch, device, rows, HEADS, 1100 + ln % 997)
        kv, ks = _gpu_ragged_k(torch, device, ln, 1200 + ln % 991)
        row_ends = torch.arange(
            ln - rows + 1, ln + 1, dtype=torch.int32, device=device
        )
        row_starts = torch.zeros(rows, dtype=torch.int32, device=device)
        step = min(rows, max(1, int(dense_logits_rows(ln))))
        padded = (ln + 3) // 4 * 4
        ws = torch.empty(
            step * padded, dtype=torch.float32, device=device
        )
        cand_ref = torch.full(
            (rows, CAND_TOPK_BLOCKS), -1, dtype=torch.int32, device=device
        )
        cand_fast = torch.full_like(cand_ref, -1)
        topk_ref = torch.full(
            (rows, TOPK), -1, dtype=torch.int32, device=device
        )
        topk_fast = torch.full_like(topk_ref, -1)

        max_topk_diff = 0.0
        max_blk_diff = 0.0
        topk_set_mismatch = 0
        blk_set_mismatch = 0
        for r0 in range(0, rows, step):
            r1 = min(rows, r0 + step)
            sub = r1 - r0
            ends = row_ends[r0:r1].contiguous()
            starts = row_starts[r0:r1]
            logits = mqa_logits(
                qv[r0:r1], qs[r0:r1], kv, ks, w[r0:r1],
                starts, ends, ln, out_workspace=ws,
            )
            # Stock path: mqa_logits + _select(candidate_write) + shared top-k.
            _select(logits, ends, cand_ref[r0:r1], CAND_BLOCK_SIZE,
                    True, "auto")
            ops.top_k_per_row_prefill(
                logits, starts, ends, topk_ref[r0:r1], sub,
                logits.stride(0), logits.stride(1), TOPK,
            )
            # Fast path: mqa_logits + decode_topk candidates + decode_topk topk.
            decode_topk(logits, ends, cand_fast[r0:r1], CAND_BLOCK_SIZE)
            decode_topk(logits, ends, topk_fast[r0:r1], 1)
            torch.cuda.synchronize()

            ref_top_cpu = topk_ref[r0:r1].detach().cpu()
            fast_top_cpu = topk_fast[r0:r1].detach().cpu()
            for i in range(sub):
                n = int(ends[i].item())
                rlist = ref_top_cpu[i].tolist()
                flist = fast_top_cpu[i].tolist()
                if any(x < 0 or x >= n for x in rlist):
                    raise AssertionError(
                        f"Suite1 L={ln} row={i}: stock topk OOB/-1"
                    )
                if any(x < 0 or x >= n for x in flist):
                    raise AssertionError(
                        f"Suite1 L={ln} row={i}: fast topk OOB/-1"
                    )
            ref_sc = logits.gather(1, ref_top_cpu.to(device).long())
            fast_sc = logits.gather(1, fast_top_cpu.to(device).long())
            ref_sorted = ref_sc.sort(dim=1).values.cpu()
            fast_sorted = fast_sc.sort(dim=1).values.cpu()
            diff = float((ref_sorted - fast_sorted).abs().max().item())
            if diff != 0.0:
                raise AssertionError(
                    f"Suite1 L={ln}: topk score max_diff={diff} != 0.0"
                )
            if diff > max_topk_diff:
                max_topk_diff = diff

            for i in range(sub):
                rlist = ref_top_cpu[i].tolist()
                flist = fast_top_cpu[i].tolist()
                if sorted(rlist) != sorted(flist):
                    topk_set_mismatch += 1
                    if ref_sorted[i].tolist() != fast_sorted[i].tolist():
                        raise AssertionError(
                            f"Suite1 L={ln} row={i}: topk set mismatch "
                            "without equal score multiset"
                        )
                    threshold = ref_sorted[i].tolist()[0]
                    sym = list(set(rlist) ^ set(flist))
                    idx_t = torch.tensor(
                        sym, dtype=torch.long, device=device
                    )
                    vals = logits[i, idx_t].cpu().tolist()
                    if not all(v == threshold for v in vals):
                        raise AssertionError(
                            f"Suite1 L={ln} row={i}: topk set mismatch "
                            "not at threshold tie"
                        )

            ref_blk_cpu = cand_ref[r0:r1].detach().cpu()
            fast_blk_cpu = cand_fast[r0:r1].detach().cpu()
            max_blks = (ln + 7) // 8
            bmax = _ref_block_max(torch, logits, ends, max_blks)
            for i in range(sub):
                n = int(ends[i].item())
                nb = (n + 7) // 8
                rblocks = [b for b in ref_blk_cpu[i].tolist() if b >= 0]
                fblocks = [b for b in fast_blk_cpu[i].tolist() if b >= 0]
                if not fblocks:
                    raise AssertionError(
                        f"Suite1 L={ln} row={i}: no fast candidate blocks"
                    )
                if any(b < 0 or b >= nb for b in fblocks):
                    raise AssertionError(
                        f"Suite1 L={ln} row={i}: fast candidate OOB"
                    )
                if any(fblocks[j] >= fblocks[j + 1]
                       for j in range(len(fblocks) - 1)):
                    raise AssertionError(
                        f"Suite1 L={ln} row={i}: candidates not strictly ascending"
                    )
                newest = (n - 1) // 8
                if newest not in fblocks:
                    raise AssertionError(
                        f"Suite1 L={ln} row={i}: newest block {newest} not pinned"
                    )
                if len(fblocks) > CAND_TOPK_BLOCKS:
                    raise AssertionError("candidate block count overflow")
                ridx = torch.tensor(
                    rblocks, dtype=torch.long, device=device
                )
                fidx = torch.tensor(
                    fblocks, dtype=torch.long, device=device
                )
                rsc = sorted(bmax[i, ridx].cpu().tolist())
                fsc = sorted(bmax[i, fidx].cpu().tolist())
                if len(rsc) != len(fsc):
                    raise AssertionError(
                        f"Suite1 L={ln} row={i}: candidate count mismatch "
                        f"{len(rsc)} != {len(fsc)}"
                    )
                for a, b in zip(rsc, fsc):
                    if math.isinf(a) or math.isinf(b):
                        if not (math.isinf(a) and math.isinf(b) and a == b):
                            raise AssertionError(
                                f"Suite1 L={ln} row={i}: inf block score mismatch"
                            )
                    else:
                        d = abs(a - b)
                        if d != 0.0:
                            raise AssertionError(
                                f"Suite1 L={ln} row={i}: block score diff={d}"
                            )
                        if d > max_blk_diff:
                            max_blk_diff = d
                if set(rblocks) != set(fblocks):
                    blk_set_mismatch += 1
                    if rsc != fsc:
                        raise AssertionError(
                            f"Suite1 L={ln} row={i}: candidate set mismatch "
                            "without equal block-max multiset"
                        )
            del logits
        print(
            f"   ok  Suite1 L={ln} rows={rows}: topk_max_diff="
            f"{max_topk_diff} blk_max_diff={max_blk_diff} "
            f"topk_tie_rows={topk_set_mismatch} "
            f"cand_tie_rows={blk_set_mismatch} newest_pinned=True ascending=True"
        )
        del qv, qs, w, kv, ks, row_ends, row_starts, ws
        del cand_ref, cand_fast, topk_ref, topk_fast
        torch.cuda.empty_cache()


def _run_suite2(mods, device, max_seq_len: int) -> None:
    torch = mods["torch"]
    print("\n== GPU Suite 2: Compact reader READER_COMPACT=0 vs 1 exactness")
    mqa_logits = mods["mqa_logits"]
    candidate_mqa_logits = mods["candidate_mqa_logits"]
    decode_topk = mods["decode_topk"]
    _select = mods["_select"]
    ops = mods["ops"]
    dense_logits_rows = mods["dense_logits_rows"]
    kv_cache_as_quant_view = mods["kv_cache_as_quant_view"]

    rows = 32
    single_lengths = [32768, 65536, 131072, 262144]
    single_lengths = [ln for ln in single_lengths if ln <= max_seq_len]
    for ln in single_lengths:
        qv, qs, w = _gpu_q(torch, device, rows, HEADS, 2100 + ln % 997)
        k_cache, block_table = _gpu_paged_cache(
            torch, device, [ln], KV_BLOCK_SIZE, 2200 + ln % 991
        )
        k_values, k_scales, _ = _gather_dense_keys(
            torch, k_cache, block_table, [ln], KV_BLOCK_SIZE
        )
        row_ends = torch.arange(
            ln - rows + 1, ln + 1, dtype=torch.int32, device=device
        ).contiguous()
        row_starts = torch.zeros(rows, dtype=torch.int32, device=device)
        row_lens = (row_ends - row_starts).contiguous()
        padded = (ln + 3) // 4 * 4
        step = min(rows, max(1, int(dense_logits_rows(ln))))
        if step < rows:
            raise AssertionError(
                f"Suite2 single-request expects one subchunk, step={step}"
            )
        ws = torch.empty(
            rows * padded, dtype=torch.float32, device=device
        )
        logits = mqa_logits(
            qv, qs, k_values, k_scales, w,
            row_starts, row_ends, ln, out_workspace=ws,
        )
        cands = torch.full(
            (rows, CAND_TOPK_BLOCKS), -1, dtype=torch.int32, device=device
        )
        decode_topk(logits, row_lens, cands, CAND_BLOCK_SIZE)

        # Stock dense reader path.
        _select(logits, row_lens, cands, CAND_BLOCK_SIZE, False, "auto")
        topk_ref = torch.full(
            (rows, TOPK), -1, dtype=torch.int32, device=device
        )
        ops.top_k_per_row_prefill(
            logits, row_starts, row_lens, topk_ref, rows,
            logits.stride(0), logits.stride(1), TOPK,
        )

        # Compact reader path.
        k_view = kv_cache_as_quant_view(k_cache, HEAD_DIM, True)
        compact_width = CAND_TOPK_BLOCKS * CAND_BLOCK_SIZE
        padded_cw = (compact_width + 3) // 4 * 4
        ws_c = torch.empty(
            rows * padded_cw + rows, dtype=torch.float32, device=device
        )
        logits_c, compact_lens = candidate_mqa_logits(
            qv, qs, k_view, w, row_lens, block_table, rows,
            cands, CAND_BLOCK_SIZE, out_workspace=ws_c,
        )
        topk_cmp = torch.full_like(topk_ref, -1)
        decode_topk(
            logits_c, compact_lens, topk_cmp, 1,
            cands, CAND_BLOCK_SIZE, row_lens,
        )
        torch.cuda.synchronize()
        _assert_compact_equivalent(
            torch, device, logits, topk_ref, topk_cmp, row_lens, TOPK,
            f"Suite2 single-req L={ln} rows={rows}",
        )
        del qv, qs, w, k_cache, block_table, k_values, k_scales
        del row_ends, row_starts, row_lens, ws, logits, cands
        del topk_ref, k_view, ws_c, logits_c, compact_lens, topk_cmp
        torch.cuda.empty_cache()

    # Multi-request ragged (block_table.shape[0] == 4, row_req_ids mixed).
    req_lengths = [35000, 50000, 70000, 90000]
    if max_seq_len < max(req_lengths):
        scale = max_seq_len / max(req_lengths)
        req_lengths = [
            max(8192, min(max_seq_len, int(ln * scale)))
            for ln in req_lengths
        ]
    qv, qs, w = _gpu_q(torch, device, rows, HEADS, 2301)
    k_cache, block_table = _gpu_paged_cache(
        torch, device, req_lengths, KV_BLOCK_SIZE, 2302
    )
    k_values, k_scales, offsets = _gather_dense_keys(
        torch, k_cache, block_table, req_lengths, KV_BLOCK_SIZE
    )
    row_req_ids_list = [i % 4 for i in range(rows)]
    row_lens_list = []
    row_ks_list = []
    row_ke_list = []
    for i in range(rows):
        req = row_req_ids_list[i]
        local_i = i // 4
        rlen = req_lengths[req] - (local_i * 17) % 31 - 1
        row_lens_list.append(rlen)
        row_ks_list.append(offsets[req])
        row_ke_list.append(offsets[req] + rlen)
    row_lens = torch.tensor(
        row_lens_list, dtype=torch.int32, device=device
    ).contiguous()
    row_ks = torch.tensor(
        row_ks_list, dtype=torch.int32, device=device
    ).contiguous()
    row_ke = torch.tensor(
        row_ke_list, dtype=torch.int32, device=device
    ).contiguous()
    row_req_ids = torch.tensor(
        row_req_ids_list, dtype=torch.int32, device=device
    ).contiguous()
    if int(torch.unique(row_req_ids).numel()) != 4:
        raise AssertionError("Suite2 multi-req row_req_ids does not span 4 reqs")
    max_len = max(row_lens_list)
    padded = (max_len + 3) // 4 * 4
    step = min(rows, max(1, int(dense_logits_rows(max_len))))
    if step < rows:
        raise AssertionError(
            f"Suite2 multi-req expects one subchunk, step={step}, max={max_len}"
        )
    ws = torch.empty(rows * padded, dtype=torch.float32, device=device)
    logits = mqa_logits(
        qv, qs, k_values, k_scales, w,
        row_ks, row_ke, max_len, out_workspace=ws,
    )
    cands = torch.full(
        (rows, CAND_TOPK_BLOCKS), -1, dtype=torch.int32, device=device
    )
    decode_topk(logits, row_lens, cands, CAND_BLOCK_SIZE)
    _select(logits, row_lens, cands, CAND_BLOCK_SIZE, False, "auto")
    row_starts = torch.zeros(rows, dtype=torch.int32, device=device)
    topk_ref = torch.full(
        (rows, TOPK), -1, dtype=torch.int32, device=device
    )
    ops.top_k_per_row_prefill(
        logits, row_starts, row_lens, topk_ref, rows,
        logits.stride(0), logits.stride(1), TOPK,
    )
    k_view = kv_cache_as_quant_view(k_cache, HEAD_DIM, True)
    compact_width = CAND_TOPK_BLOCKS * CAND_BLOCK_SIZE
    padded_cw = (compact_width + 3) // 4 * 4
    ws_c = torch.empty(
        rows * padded_cw + rows, dtype=torch.float32, device=device
    )
    logits_c, compact_lens = candidate_mqa_logits(
        qv, qs, k_view, w, row_lens, block_table, 1,
        cands, CAND_BLOCK_SIZE, out_workspace=ws_c,
        row_req_ids=row_req_ids,
    )
    topk_cmp = torch.full_like(topk_ref, -1)
    decode_topk(
        logits_c, compact_lens, topk_cmp, 1,
        cands, CAND_BLOCK_SIZE, row_lens,
    )
    torch.cuda.synchronize()
    _assert_compact_equivalent(
        torch, device, logits, topk_ref, topk_cmp, row_lens, TOPK,
        f"Suite2 multi-req ragged requests={req_lengths} rows={rows}",
    )
    del qv, qs, w, k_cache, block_table, k_values, k_scales
    del row_lens, row_ks, row_ke, row_req_ids, row_starts
    del ws, logits, cands, topk_ref, k_view, ws_c, logits_c
    del compact_lens, topk_cmp
    torch.cuda.empty_cache()


def _make_timing_cands(torch, device, row_ends) -> "torch.Tensor":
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
            # Ensure strictly ascending after integer rounding.
            uniq = []
            last = -1
            for b in blocks:
                if b > last:
                    uniq.append(b)
                    last = b
            if uniq[-1] != nb - 1:
                if uniq and uniq[-1] == nb - 1:
                    pass
                else:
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


def _run_suite3(mods, device, args) -> tuple[list[dict], int | None]:
    torch = mods["torch"]
    print("\n== GPU Suite 3: Cold-L2 latency A/B & READER_MIN_N crossover")
    mqa_logits = mods["mqa_logits"]
    candidate_mqa_logits = mods["candidate_mqa_logits"]
    decode_topk = mods["decode_topk"]
    _select = mods["_select"]
    ops = mods["ops"]
    dense_logits_rows = mods["dense_logits_rows"]
    kv_cache_as_quant_view = mods["kv_cache_as_quant_view"]

    flush = torch.empty(FLUSH_BYTES, dtype=torch.int8, device=device)
    all_lengths = [
        16384, 32768, 49152, 65536, 131072, 262144, 524288, 1048576
    ]
    lengths = [ln for ln in all_lengths if ln <= args.max_seq_len]
    results: list[dict] = []
    header = (
        f"{'seq_len':>9} {'writer_stock':>13} {'writer_fast':>12} "
        f"{'w_speedup':>10} {'reader_stock':>13} {'reader_compact':>15} "
        f"{'r_speedup':>10}"
    )
    print(header)
    print("-" * len(header))

    for ln in lengths:
        rows = min(int(args.rows), ln)
        qv, qs, w = _gpu_q(torch, device, rows, HEADS, 3100 + ln % 997)
        kv, ks = _gpu_ragged_k(torch, device, ln, 3200 + ln % 991)
        row_ends = torch.arange(
            ln - rows + 1, ln + 1, dtype=torch.int32, device=device
        ).contiguous()
        row_starts = torch.zeros(rows, dtype=torch.int32, device=device)
        padded = (ln + 3) // 4 * 4
        step_dense = min(
            rows, max(1, int(dense_logits_rows(ln)))
        )
        ws_elems = max(
            (LOGITS_MAX_MB * 1024 * 1024) // 4,
            step_dense * padded,
        ) + rows + 64
        ws = torch.empty(ws_elems, dtype=torch.float32, device=device)
        k_cache, block_table = _gpu_paged_cache(
            torch, device, [ln], KV_BLOCK_SIZE, 3300 + ln % 983
        )
        cands = _make_timing_cands(torch, device, row_ends)
        cand_w = torch.empty_like(cands)
        topk_out = torch.empty(
            (rows, TOPK), dtype=torch.int32, device=device
        )

        # ---------------- Writer L20 stock vs fast ------------------------
        def writer_stock():
            for r0 in range(0, rows, step_dense):
                r1 = min(rows, r0 + step_dense)
                sub = r1 - r0
                ends = row_ends[r0:r1]
                starts = row_starts[r0:r1]
                logits = mqa_logits(
                    qv[r0:r1], qs[r0:r1], kv, ks, w[r0:r1],
                    starts, ends, ln, out_workspace=ws,
                )
                _select(
                    logits, ends, cand_w[r0:r1], CAND_BLOCK_SIZE,
                    True, "auto",
                )
                ops.top_k_per_row_prefill(
                    logits, starts, ends, topk_out[r0:r1], sub,
                    logits.stride(0), logits.stride(1), TOPK,
                )

        def writer_fast():
            for r0 in range(0, rows, step_dense):
                r1 = min(rows, r0 + step_dense)
                sub = r1 - r0
                ends = row_ends[r0:r1]
                starts = row_starts[r0:r1]
                logits = mqa_logits(
                    qv[r0:r1], qs[r0:r1], kv, ks, w[r0:r1],
                    starts, ends, ln, out_workspace=ws,
                )
                decode_topk(
                    logits, ends, cand_w[r0:r1], CAND_BLOCK_SIZE
                )
                decode_topk(logits, ends, topk_out[r0:r1], 1)

        writer_stock_ms = _time_ms(torch, writer_stock, flush)
        writer_fast_ms = _time_ms(torch, writer_fast, flush)
        torch.cuda.synchronize()

        # ---------------- Reader L24..L36 stock vs compact ----------------
        k_view = kv_cache_as_quant_view(k_cache, HEAD_DIM, True)
        cu_lens = torch.tensor(
            [0, ln], dtype=torch.int32, device=device
        )
        cp_fn = getattr(ops, "cp_gather_indexer_k_quant_cache", None)
        use_cp = False
        if callable(cp_fn):
            try:
                cp_fn(k_cache, kv, ks, block_table, cu_lens)
                torch.cuda.synchronize()
                use_cp = True
            except Exception as exc:  # noqa: BLE001
                print(f"   note: cp_gather unavailable ({exc}); "
                      "using torch paged gather")
                use_cp = False

        def reader_stock():
            if use_cp:
                cp_fn(k_cache, kv, ks, block_table, cu_lens)
            else:
                _gather_into_buffers(
                    torch, k_cache, kv, ks, block_table,
                    [ln], KV_BLOCK_SIZE,
                )
            for r0 in range(0, rows, step_dense):
                r1 = min(rows, r0 + step_dense)
                sub = r1 - r0
                ends = row_ends[r0:r1]
                starts = row_starts[r0:r1]
                logits = mqa_logits(
                    qv[r0:r1], qs[r0:r1], kv, ks, w[r0:r1],
                    starts, ends, ln, out_workspace=ws,
                )
                _select(
                    logits, ends, cands[r0:r1], CAND_BLOCK_SIZE,
                    False, "auto",
                )
                ops.top_k_per_row_prefill(
                    logits, starts, ends, topk_out[r0:r1], sub,
                    logits.stride(0), logits.stride(1), TOPK,
                )

        compact_step = max(
            1,
            (LOGITS_MAX_MB * 1024 * 1024)
            // max(1, CAND_TOPK_BLOCKS * CAND_BLOCK_SIZE * 4),
        )

        def reader_compact():
            for r0 in range(0, rows, compact_step):
                r1 = min(rows, r0 + compact_step)
                sub = r1 - r0
                ends = row_ends[r0:r1].contiguous()
                logits_c, compact_lens = candidate_mqa_logits(
                    qv[r0:r1], qs[r0:r1], k_view, w[r0:r1],
                    ends, block_table, sub, cands[r0:r1],
                    CAND_BLOCK_SIZE, out_workspace=ws,
                )
                decode_topk(
                    logits_c, compact_lens, topk_out[r0:r1], 1,
                    cands[r0:r1], CAND_BLOCK_SIZE, ends,
                )

        reader_stock_ms = _time_ms(torch, reader_stock, flush)
        reader_compact_ms = _time_ms(torch, reader_compact, flush)
        torch.cuda.synchronize()

        w_speed = writer_stock_ms / writer_fast_ms
        r_speed = reader_stock_ms / reader_compact_ms
        print(
            f"{ln:>9} {writer_stock_ms:>13.4f} {writer_fast_ms:>12.4f} "
            f"{w_speed:>9.3f}x {reader_stock_ms:>13.4f} "
            f"{reader_compact_ms:>15.4f} {r_speed:>9.3f}x"
        )
        results.append({
            "seq_len": ln,
            "rows": rows,
            "dense_step_rows": step_dense,
            "compact_step_rows": compact_step,
            "writer_stock_ms": writer_stock_ms,
            "writer_fast_ms": writer_fast_ms,
            "writer_speedup": w_speed,
            "reader_stock_ms": reader_stock_ms,
            "reader_compact_ms": reader_compact_ms,
            "reader_speedup": r_speed,
            "cp_gather": bool(use_cp),
        })

        del writer_stock, writer_fast, reader_stock, reader_compact
        del qv, qs, w, kv, ks, row_ends, row_starts, ws
        del k_cache, block_table, cands, cand_w, topk_out
        del k_view, cu_lens
        torch.cuda.empty_cache()

    crossover = None
    for row in results:
        if row["reader_compact_ms"] < row["reader_stock_ms"]:
            crossover = int(row["seq_len"])
            break
    if crossover is None:
        print("Crossover: reader_compact never beats reader_stock "
              f"up to {args.max_seq_len}")
    else:
        print(f"Crossover: reader_compact beats reader_stock at "
              f"seq_len={crossover}")
    del flush
    return results, crossover


def run_gpu_test(args) -> int:
    import torch

    if not torch.cuda.is_available():
        print("GPU test requires a CUDA device")
        return 1
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    mods = _load_gpu_modules()
    print(
        f"GPU={torch.cuda.get_device_name(0)} "
        f"max_seq_len={args.max_seq_len} rows={args.rows}"
    )
    _run_suite1(mods, device, args.max_seq_len)
    torch.cuda.empty_cache()
    _run_suite2(mods, device, args.max_seq_len)
    torch.cuda.empty_cache()
    results, crossover = _run_suite3(mods, device, args)

    if args.json_out:
        summary = {
            "gpu": torch.cuda.get_device_name(0),
            "heads": HEADS,
            "head_dim": HEAD_DIM,
            "topk": TOPK,
            "candidate_block_size": CAND_BLOCK_SIZE,
            "candidate_topk_blocks": CAND_TOPK_BLOCKS,
            "kv_block_size": KV_BLOCK_SIZE,
            "logits_workspace_mb": LOGITS_MAX_MB,
            "max_seq_len": args.max_seq_len,
            "rows": args.rows,
            "results": results,
            "crossover_seq_len": crossover,
        }
        out = Path(args.json_out)
        if out.parent and not out.parent.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2) + "\n",
                       encoding="utf-8")
        print(f"JSON summary written to {out}")
    print("\nGPU test passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Verify v0.9.1 prefill indexer fast/compact paths"
    )
    ap.add_argument("--cpu-selftest", action="store_true")
    ap.add_argument("--gpu-test", action="store_true")
    ap.add_argument("--overlays-dir", default=str(DEFAULT_OVERLAYS))
    ap.add_argument("--max-seq-len", dest="max_seq_len", type=int,
                    default=524288)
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
