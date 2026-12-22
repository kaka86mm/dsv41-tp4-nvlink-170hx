#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent, fail-closed v0.9.2 Track C MQA prefill patcher.

Adds env-gated, bit-exact prefill optimizations to overlays-1214/mqa_logits.py:

  * VLLM_DSV41_INDEXER_PREFILL_MMA_4X2 (default "0"): compile-time
    warp-tiled (4, 2, 1) MMA for dense ragged prefill (group=8, heads=32,
    fast_decode=True, fp8=False).  Cuts ldmatrix instructions 2.13x, cuts sQ
    SMEM traffic 4x, and keeps weights in 8 loop-invariant registers.
  * VLLM_DSV41_INDEXER_PREFILL_TARGET_CTAS (default "0"): ragged prefill
    split target; positive values are clamped to [128, 65536], invalid and
    non-positive values fall back to stock TILES_PER_CTA=8 behavior.
  * VLLM_DSV41_INDEXER_PREFILL_DOUBLE_BUF (default unset): explicit prefill
    double-buffer override ("1"/"0") layered over the global
    VLLM_DSV41_INDEXER_DOUBLE_BUF, so prefill can enable sK double-buffering
    while paged/candidate decode kernels keep double_buf=False.  The
    mqa_kernel_db_guard region wraps the tile-0 double-buffer prologue in
    `if tile_begin < tile_end:` so same_start == 0 multi-request groups
    (where tile_end = tile_begin) skip OOB/wasted tile-0 GMEM loads and
    barriers.  V092 markers are kept strictly outside/nested with V070 and
    V090 markers (mqa_kernel_qload starts after V090:mqa_kernel_setup_main).

All edits are delimited by MQA_LOGITS_V092_PATCH markers, are idempotent,
preserve original file modes, py_compile the candidate atomically, reject
malformed or unpaired markers, and support --dry-run, --check, --revert and
--cpu-selftest.

Usage:
  python3 opt20pct/patch_v092_mqa_prefill.py --apply
  python3 opt20pct/patch_v092_mqa_prefill.py --check
  python3 opt20pct/patch_v092_mqa_prefill.py --revert
  python3 opt20pct/patch_v092_mqa_prefill.py --dry-run --apply
  python3 opt20pct/patch_v092_mqa_prefill.py --cpu-selftest
"""

from __future__ import annotations

import argparse
import os
import py_compile
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_OVERLAYS = (
    REPO / "overlays-1214"
    if (REPO / "overlays-1214").is_dir()
    else REPO / "overlays"
)
DEFAULT_TARGET = DEFAULT_OVERLAYS / "mqa_logits.py"
MQA_TAG = "MQA_LOGITS_V092_PATCH"


class PatchError(RuntimeError):
    """Malformed source or patch markers."""


# ---------------------------------------------------------------------------
# Original (v0.9.0-patched) snippets.  Revert restores these exact bytes.
# ---------------------------------------------------------------------------
OLD_HELPERS = 'def _ragged_prefill_splits(max_len: int, groups: int) -> int:\n    """CTA splits per row group, keeping small group counts busy."""\n    tiles = (max_len + KEYS - 1) // KEYS\n    return min(\n        tiles,\n        max(\n            1,\n            (max_len + KEYS * TILES_PER_CTA - 1) // (KEYS * TILES_PER_CTA),\n            (128 + max(groups, 1) - 1) // max(groups, 1),\n        ),\n    )'
OLD_INIT_SIG = '        cand_hoist: bool = True,\n    ):'
OLD_INIT_ATTR = '        # Warp-level candidate/page hoist for block > 0 (2b-1).\n        self.cand_hoist = cand_hoist'
OLD_CALL_MMA = '        tiled_mma = cute.make_tiled_mma(\n            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)), (1, WARPS, 1)\n        )'
OLD_LAUNCHER_SIG = '    double_buf: bool = True,\n    cand_hoist: bool = True,\n):'
OLD_LAUNCHER_CALL = '                double_buf,\n                cand_hoist,\n            ),'
OLD_RAGGED_GATE = '    aligned = (rows // group) * group if group > 1 and rows >= group else 0\n    if aligned > 0:'
OLD_RAGGED_ALIGNED_CALL = '        groups = aligned // group\n        splits = _ragged_prefill_splits(max_len, groups)\n        _kernel(\n            q_values.device.index,\n            False,\n            heads,\n            0,\n            group,\n            False,\n            False,\n            fast_decode,\n            emit_block_max,\n            double_buf,\n            cand_hoist,\n        )('
OLD_RAGGED_TAIL_CALL = '        tail = rows - aligned\n        splits = _ragged_prefill_splits(max_len, tail)\n        out_tail = out[aligned:]\n        bm_tail = block_max_out[aligned:] if emit_block_max else out\n        _kernel(\n            q_values.device.index,\n            False,\n            heads,\n            0,\n            1,\n            False,\n            False,\n            fast_decode,\n            emit_block_max,\n            double_buf,\n            cand_hoist,\n        )('
OLD_Q_WEIGHTS = "                thr_store = store.get_slice(tid)\n                chunk = tid % 16\n                # ---- the rows' queries, row r's heads at r * heads ----\n                tQsQ = thr_store.partition_D(sQ)\n                rQ = cute.make_rmem_tensor_like(tQsQ, BFloat16)\n                q_items = group * heads // 16\n                q_codes_buf = cute.make_rmem_tensor(cute.make_layout(q_items), Uint32)\n                q_scales_buf = cute.make_rmem_tensor(cute.make_layout(q_items), Uint32)\n                if cutlass.const_expr(self.fast_decode and not self.fp8):\n                    for m in cutlass.range_constexpr(group * heads // 16):\n                        item = Int64(row) * heads + tid // 16 + 16 * m\n                        q_codes_buf[m] = issue_u32(q_values + item * 64 + chunk * 4)\n                        q_scales_buf[m] = issue_u32(q_scales + item * 4)\n                    for m in cutlass.range_constexpr(group * heads // 16):\n                        _decode_mxfp4_words(\n                            q_codes_buf[m],\n                            q_scales_buf[m],\n                            chunk,\n                            rQ[None, m, None],\n                        )\n                else:\n                    for m in cutlass.range_constexpr(group * heads // 16):\n                        item = Int64(row) * heads + tid // 16 + 16 * m\n                        if cutlass.const_expr(self.fp8):\n                            _decode_e4m3_chunk(\n                                q_values + item * DIM, chunk, rQ[None, m, None]\n                            )\n                        else:\n                            _decode_mxfp4_chunk(\n                                q_values + item * 64,\n                                q_scales + item * 4,\n                                chunk,\n                                rQ[None, m, None],\n                            )\n                cute.copy(store, rQ, tQsQ)\n                if tid < group * heads:\n                    gW = cute.make_tensor(\n                        weights + Int64(row) * heads, cute.make_layout(group * heads)\n                    )\n                    sW[tid] = Float32(gW[tid])"
OLD_MULTI_MASK = '                                if rf_tile_begin < rf_tile_end:\n                                    for rf_tile in cutlass.range(rf_tile_begin, rf_tile_end, unroll=1):'
OLD_MULTI_MMA = '                                        rf_acc = cute.make_rmem_tensor(\n                                            thr_mma.partition_shape_C((group * heads, KEYS)), Float32\n                                        )\n                                        rf_acc.fill(0.0)\n                                        for rf_k in cutlass.range_constexpr(cute.size(tSsQ.shape[2])):\n                                            cute.copy(copy_a, tSsQ[None, None, rf_k], tSrQ_view[None, None, rf_k])\n                                            cute.copy(copy_b, tSsK[None, None, rf_k], tSrK_view[None, None, rf_k])\n                                            cute.gemm(tiled_mma, rf_acc, tSrQ[None, None, rf_k], tSrK[None, None, rf_k], rf_acc)\n                                        rf_sums = cute.make_rmem_tensor(cute.make_layout(2 * group), Float32)\n                                        rf_sums.fill(0.0)\n                                        for rf_i in cutlass.range_constexpr(cute.size(rf_acc)):\n                                            rf_head, rf_column = tScS[rf_i]\n                                            rf_r = (rf_i // 4) * 16 // heads\n                                            rf_score = cute.arch.fmax(rf_acc[rf_i], Float32(0.0)) * sW[rf_head]\n                                            rf_sums[2 * rf_r + rf_column % 2] = rf_sums[2 * rf_r + rf_column % 2] + rf_score\n                                        for rf_r in cutlass.range_constexpr(group):\n                                            rf_mval = Float32(float("-inf"))\n                                            for rf_j in cutlass.range_constexpr(2):\n                                                rf_total = rf_sums[2 * rf_r + rf_j]\n                                                for rf_off in cutlass.range_constexpr(3):\n                                                    rf_total = rf_total + cute.arch.shuffle_sync_bfly(\n                                                        rf_total, offset=4 << rf_off\n                                                    )\n                                                rf_key = rf_tile * KEYS + (tid // 32) * 8 + (lane % 4) * 2 + rf_j\n                                                if row_mask[rf_r] == 1 and lane < 4 and rf_key < row_lengths[rf_r]:\n                                                    gOut[rf_r, rf_key] = rf_total\n                                                    if cutlass.const_expr(self.emit_block_max):\n                                                        rf_mval = cute.arch.fmax(rf_mval, rf_total)\n                                            if cutlass.const_expr(self.emit_block_max):\n                                                rf_mval = cute.arch.fmax(\n                                                    rf_mval, cute.arch.shuffle_sync_bfly(rf_mval, offset=1)\n                                                )\n                                                rf_mval = cute.arch.fmax(\n                                                    rf_mval, cute.arch.shuffle_sync_bfly(rf_mval, offset=2)\n                                                )\n                                                rf_blk = rf_tile * 8 + tid // 32\n                                                rf_num_blks = (row_lengths[rf_r] + 7) // 8\n                                                if lane == 0 and row_mask[rf_r] == 1 and rf_blk < rf_num_blks:\n                                                    if rf_blk == rf_num_blks - 1:\n                                                        rf_mval = Float32(float("inf"))\n                                                    gBlockMax[rf_r, rf_blk] = rf_mval'
OLD_DB_MMA = '                        db_acc = cute.make_rmem_tensor(\n                            thr_mma.partition_shape_C((group * heads, KEYS)), Float32\n                        )\n                        db_acc.fill(0.0)\n                        for db_k in cutlass.range_constexpr(cute.size(tSsQ.shape[2])):\n                            cute.copy(copy_a, tSsQ[None, None, db_k], tSrQ_view[None, None, db_k])\n                            if stage == 0:\n                                cute.copy(copy_b, tSsK0[None, None, db_k], tSrK_view[None, None, db_k])\n                            else:\n                                cute.copy(copy_b, tSsK1[None, None, db_k], tSrK_view[None, None, db_k])\n                            cute.gemm(tiled_mma, db_acc, tSrQ[None, None, db_k], tSrK[None, None, db_k], db_acc)\n                        db_sums = cute.make_rmem_tensor(cute.make_layout(2 * group), Float32)\n                        db_sums.fill(0.0)\n                        for db_i in cutlass.range_constexpr(cute.size(db_acc)):\n                            db_head, db_column = tScS[db_i]\n                            db_r = (db_i // 4) * 16 // heads\n                            db_score = cute.arch.fmax(db_acc[db_i], Float32(0.0)) * sW[db_head]\n                            db_sums[2 * db_r + db_column % 2] = db_sums[2 * db_r + db_column % 2] + db_score\n                        for db_r in cutlass.range_constexpr(group):\n                            db_mval = Float32(float("-inf"))\n                            for db_j in cutlass.range_constexpr(2):\n                                db_total = db_sums[2 * db_r + db_j]\n                                for db_off in cutlass.range_constexpr(3):\n                                    db_total = db_total + cute.arch.shuffle_sync_bfly(\n                                        db_total, offset=4 << db_off\n                                    )\n                                db_key = db_tile * KEYS + (tid // 32) * 8 + (lane % 4) * 2 + db_j\n                                if lane < 4 and db_key < row_lengths[db_r]:\n                                    if cutlass.const_expr(block > 0):\n                                        db_scale = Float32(1.0)\n                                        if stage == 0:\n                                            db_scale = sScale0[db_key - db_tile * KEYS]\n                                        else:\n                                            db_scale = sScale1[db_key - db_tile * KEYS]\n                                        db_total = db_total * db_scale\n                                        if db_scale == Float32(0.0):\n                                            db_total = Float32(float("-inf"))\n                                    gOut[db_r, db_key] = db_total\n                                    if cutlass.const_expr(self.emit_block_max):\n                                        db_mval = cute.arch.fmax(db_mval, db_total)\n                            if cutlass.const_expr(self.emit_block_max):\n                                db_mval = cute.arch.fmax(\n                                    db_mval, cute.arch.shuffle_sync_bfly(db_mval, offset=1)\n                                )\n                                db_mval = cute.arch.fmax(\n                                    db_mval, cute.arch.shuffle_sync_bfly(db_mval, offset=2)\n                                )\n                                db_blk = db_tile * 8 + tid // 32\n                                db_num_blks = (row_lengths[db_r] + 7) // 8\n                                if lane == 0 and db_blk < db_num_blks:\n                                    if db_blk == db_num_blks - 1:\n                                        db_mval = Float32(float("inf"))\n                                    gBlockMax[db_r, db_blk] = db_mval'
OLD_SINGLE_MMA = '                    acc = cute.make_rmem_tensor(\n                        thr_mma.partition_shape_C((group * heads, KEYS)), Float32\n                    )\n                    acc.fill(0.0)\n                    for k in cutlass.range_constexpr(cute.size(tSsQ.shape[2])):\n                        cute.copy(copy_a, tSsQ[None, None, k], tSrQ_view[None, None, k])\n                        cute.copy(copy_b, tSsK[None, None, k], tSrK_view[None, None, k])\n                        cute.gemm(\n                            tiled_mma,\n                            acc,\n                            tSrQ[None, None, k],\n                            tSrK[None, None, k],\n                            acc,\n                        )\n                    # A thread holds rows g, g + 8 of each 16-head block and columns\n                    # 2t, 2t + 1 of its warp\'s 8 keys (g = lane / 4, t = lane % 4).\n                    # Value i is in the 16-head block i // 4 of row\n                    # (i // 4) * 16 // heads.\n                    sums = cute.make_rmem_tensor(cute.make_layout(2 * group), Float32)\n                    sums.fill(0.0)\n                    for i in cutlass.range_constexpr(cute.size(acc)):\n                        head, column = tScS[i]\n                        r = (i // 4) * 16 // heads\n                        score = cute.arch.fmax(acc[i], Float32(0.0)) * sW[head]\n                        sums[2 * r + column % 2] = sums[2 * r + column % 2] + score\n                    for r in cutlass.range_constexpr(group):\n                        mval = Float32(float("-inf"))\n                        for j in cutlass.range_constexpr(2):\n                            total = sums[2 * r + j]\n                            for offset in cutlass.range_constexpr(3):\n                                total = total + cute.arch.shuffle_sync_bfly(\n                                    total, offset=4 << offset\n                                )\n                            key = tile * KEYS + (tid // 32) * 8 + (lane % 4) * 2 + j\n                            if lane < 4 and key < row_lengths[r]:\n                                if cutlass.const_expr(block > 0):\n                                    scale = sScale[key - tile * KEYS]\n                                    total = total * scale\n                                    if scale == Float32(0.0):\n                                        total = Float32(float("-inf"))\n                                gOut[r, key] = total\n                                if cutlass.const_expr(self.emit_block_max):\n                                    mval = cute.arch.fmax(mval, total)\n                        if cutlass.const_expr(self.emit_block_max):\n                            mval = cute.arch.fmax(\n                                mval, cute.arch.shuffle_sync_bfly(mval, offset=1)\n                            )\n                            mval = cute.arch.fmax(\n                                mval, cute.arch.shuffle_sync_bfly(mval, offset=2)\n                            )\n                            blk = tile * 8 + tid // 32\n                            num_blks = (row_lengths[r] + 7) // 8\n                            if lane == 0 and blk < num_blks:\n                                if blk == num_blks - 1:\n                                    mval = Float32(float("inf"))\n                                gBlockMax[r, blk] = mval'

OLD_DB_GUARD = '''                    db_tile_page_ok = Int32(0)
                    db_tile_page = Int32(0)
                    db_tile_page_offset = Int64(0)
                    if cutlass.const_expr(self.paged and block == 0):
                        if block_size > 0 and block_size % KEYS == 0:
                            db_tile_page_ok = Int32(1)
                            db_tile_page = issue_s32(block_table + (Int64(request) * Int64(block_table_stride) + Int64(((tile_begin) * KEYS) // block_size)) * 4)
                            db_tile_page_offset = Int64(((tile_begin) * KEYS) % block_size)
                    if cutlass.const_expr(block > 0):
                        if hoist_ok == 1:
                            for db_m in cutlass.range_constexpr(KEYS // 16):
                                db_key = (tile_begin) * KEYS + tid // 16 + 16 * db_m
                                db_cand_idx = ((tile_begin) * KEYS + (tid // 32) * 2 + 16 * db_m) // block
                                db_listed = Int32(0)
                                if lane == 0:
                                    db_listed = Int32(-1)
                                    if db_cand_idx * block < length:
                                        db_listed = issue_s32(candidates + (Int64(row) * Int64(candidate_stride) + Int64(db_cand_idx)) * 4)
                                db_shfl_v = Int32(0)
                                if lane == 0:
                                    db_shfl_v = db_listed
                                db_shfl_v = db_shfl_v + cute.arch.shuffle_sync_bfly(db_shfl_v, offset=1)
                                db_shfl_v = db_shfl_v + cute.arch.shuffle_sync_bfly(db_shfl_v, offset=2)
                                db_shfl_v = db_shfl_v + cute.arch.shuffle_sync_bfly(db_shfl_v, offset=4)
                                db_shfl_v = db_shfl_v + cute.arch.shuffle_sync_bfly(db_shfl_v, offset=8)
                                db_shfl_v = db_shfl_v + cute.arch.shuffle_sync_bfly(db_shfl_v, offset=16)
                                db_listed = db_shfl_v
                                db_page = Int32(0)
                                if lane == 0:
                                    db_page = Int32(-1)
                                    if db_listed >= 0 and db_listed * block < positions:
                                        db_page = issue_s32(block_table + (Int64(request) * Int64(block_table_stride) + Int64((db_listed * block) // block_size)) * 4)
                                db_shfl_v = Int32(0)
                                if lane == 0:
                                    db_shfl_v = db_page
                                db_shfl_v = db_shfl_v + cute.arch.shuffle_sync_bfly(db_shfl_v, offset=1)
                                db_shfl_v = db_shfl_v + cute.arch.shuffle_sync_bfly(db_shfl_v, offset=2)
                                db_shfl_v = db_shfl_v + cute.arch.shuffle_sync_bfly(db_shfl_v, offset=4)
                                db_shfl_v = db_shfl_v + cute.arch.shuffle_sync_bfly(db_shfl_v, offset=8)
                                db_shfl_v = db_shfl_v + cute.arch.shuffle_sync_bfly(db_shfl_v, offset=16)
                                db_page = db_shfl_v
                                db_position = db_listed * block + db_key % block
                                present_buf[db_m] = Int32(0)
                                if db_key < length and db_listed >= 0 and db_position < positions:
                                    present_buf[db_m] = Int32(1)
                                listed_buf[db_m] = db_listed
                                pos_buf[db_m] = (db_listed * block) % block_size + db_key % block
                                page_buf[db_m] = db_page
                        else:
                            for db_m in cutlass.range_constexpr(KEYS // 16):
                                db_key = (tile_begin) * KEYS + tid // 16 + 16 * db_m
                                present_buf[db_m] = Int32(0)
                                listed_buf[db_m] = Int32(-1)
                                pos_buf[db_m] = db_key
                                if db_key < length:
                                    present_buf[db_m] = Int32(1)
                                if present_buf[db_m] == 1:
                                    listed_buf[db_m] = issue_s32(candidates + (Int64(row) * Int64(candidate_stride) + Int64(db_key // block)) * 4)
                            for db_m in cutlass.range_constexpr(KEYS // 16):
                                db_key = (tile_begin) * KEYS + tid // 16 + 16 * db_m
                                if present_buf[db_m] == 1:
                                    db_position = listed_buf[db_m] * block + db_key % block
                                    pos_buf[db_m] = db_position
                                    if listed_buf[db_m] < 0 or db_position >= positions:
                                        present_buf[db_m] = Int32(0)
                                if cutlass.const_expr(self.paged):
                                    if present_buf[db_m] == 1:
                                        page_buf[db_m] = issue_s32(block_table + (Int64(request) * Int64(block_table_stride) + Int64(pos_buf[db_m] // block_size)) * 4)
                    else:
                        for db_m in cutlass.range_constexpr(KEYS // 16):
                            db_key = (tile_begin) * KEYS + tid // 16 + 16 * db_m
                            present_buf[db_m] = Int32(0)
                            listed_buf[db_m] = Int32(-1)
                            pos_buf[db_m] = db_key
                            if db_key < length:
                                present_buf[db_m] = Int32(1)
                        if cutlass.const_expr(self.paged):
                            for db_m in cutlass.range_constexpr(KEYS // 16):
                                db_key = (tile_begin) * KEYS + tid // 16 + 16 * db_m
                                if present_buf[db_m] == 1:
                                    if db_tile_page_ok == 0:
                                        page_buf[db_m] = issue_s32(block_table + (Int64(request) * Int64(block_table_stride) + Int64(pos_buf[db_m] // block_size)) * 4)
                    for db_m in cutlass.range_constexpr(KEYS // 16):
                        db_key = (tile_begin) * KEYS + tid // 16 + 16 * db_m
                        if present_buf[db_m] == 1:
                            db_values = Int64(0)
                            db_scales = Int64(0)
                            if cutlass.const_expr(self.paged):
                                db_base = Int64(0)
                                db_offset = Int64(0)
                                if cutlass.const_expr(block == 0):
                                    if db_tile_page_ok == 1:
                                        db_base = k_values + Int64(db_tile_page) * block_bytes
                                        db_offset = db_tile_page_offset + Int64(db_key % KEYS)
                                    else:
                                        db_base = k_values + Int64(page_buf[db_m]) * block_bytes
                                        db_offset = Int64(pos_buf[db_m] % block_size)
                                else:
                                    db_base = k_values + Int64(page_buf[db_m]) * block_bytes
                                    db_offset = Int64(pos_buf[db_m] % block_size)
                                db_values = db_base + db_offset * 64
                                db_scales = db_base + Int64(block_size) * 64 + db_offset * 4
                            else:
                                db_index = Int64(start + db_key)
                                db_values = k_values + db_index * 64
                                db_scales = k_scales + db_index * 4
                            codes_buf[db_m] = issue_u32(db_values + chunk * 4)
                            scales_buf[db_m] = issue_u32(db_scales)
                        else:
                            codes_buf[db_m] = Uint32(0)
                            scales_buf[db_m] = Uint32(0)
                        if cutlass.const_expr(block > 0):
                            if chunk == 0:
                                if present_buf[db_m] == 1:
                                    sScale0[tid // 16 + 16 * db_m] = Float32(1.0)
                                else:
                                    sScale0[tid // 16 + 16 * db_m] = Float32(0.0)
                    for db_m in cutlass.range_constexpr(KEYS // 16):
                        db_keys = rK[None, db_m, None]
                        if present_buf[db_m] == 1:
                            _decode_mxfp4_words(codes_buf[db_m], scales_buf[db_m], chunk, db_keys)
                        else:
                            db_keys.fill(0)
                    cute.copy(store, rK, tKsK0)
                    cute.arch.barrier()'''

MQA_REGIONS = (
    "mqa_helpers",
    "mqa_init_sig",
    "mqa_init_attr",
    "mqa_call_mma",
    "mqa_launcher_sig",
    "mqa_launcher_call",
    "mqa_ragged_gate",
    "mqa_ragged_aligned_call",
    "mqa_ragged_tail_call",
    "mqa_kernel_qload",
    "mqa_kernel_db_guard",
    "mqa_kernel_multi_mask",
    "mqa_kernel_multi_mma",
    "mqa_kernel_db_mma",
    "mqa_kernel_single_mma",
)


def _indent_text(text: str, spaces: int) -> str:
    pad = " " * spaces
    out = []
    for line in text.splitlines():
        out.append((pad + line) if line.strip() else "")
    return "\n".join(out)


def _leading_indent(snippet: str) -> str:
    for line in snippet.splitlines():
        if line.strip():
            return line[: len(line) - len(line.lstrip(" \t"))]
    return ""


NEW_HELPERS = '''def _prefill_mma_4x2_enabled() -> bool:
    """Whether ragged prefill uses the (4,2,1) warp-tiled MMA (Track C)."""
    return os.environ.get("VLLM_DSV41_INDEXER_PREFILL_MMA_4X2", "0").strip() == "1"


def _prefill_double_buf_enabled() -> bool:
    """Whether ragged prefill enables double-buffered sK (Track C).

    Explicit VLLM_DSV41_INDEXER_PREFILL_DOUBLE_BUF overrides global
    VLLM_DSV41_INDEXER_DOUBLE_BUF so decode occupancy stays unaffected."""
    raw = os.environ.get("VLLM_DSV41_INDEXER_PREFILL_DOUBLE_BUF", "").strip()
    if raw == "1":
        return True
    if raw == "0":
        return False
    return _double_buf_enabled()


def _prefill_target_ctas() -> int:
    """Target CTAs per ragged prefill launch (0: stock TILES_PER_CTA)."""
    raw = os.environ.get("VLLM_DSV41_INDEXER_PREFILL_TARGET_CTAS", "0").strip()
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return 0
    if value <= 0:
        return 0
    return min(65536, max(128, value))


def _ragged_prefill_splits(max_len: int, groups: int) -> int:
    """CTA splits per row group, keeping small group counts busy."""
    tiles = (max_len + KEYS - 1) // KEYS
    target_ctas = _prefill_target_ctas()
    if target_ctas > 0:
        return min(tiles, max(1, (target_ctas + max(groups, 1) - 1) // max(groups, 1)))
    return min(
        tiles,
        max(
            1,
            (max_len + KEYS * TILES_PER_CTA - 1) // (KEYS * TILES_PER_CTA),
            (128 + max(groups, 1) - 1) // max(groups, 1),
        ),
    )'''

NEW_INIT_SIG = '''        cand_hoist: bool = True,
        mma_4x2: bool = False,
    ):'''

NEW_INIT_ATTR = '''        # Warp-level candidate/page hoist for block > 0 (2b-1).
        self.cand_hoist = cand_hoist
        # Warp-tiled (4,2,1) prefill MMA (Track C), fail-closed.
        self.mma_4x2 = bool(
            mma_4x2
            and not paged
            and candidate_block == 0
            and group == 8
            and heads == 32
            and fast_decode
            and not fp8
        )'''

NEW_CALL_MMA = '''        if cutlass.const_expr(self.mma_4x2):
            tiled_mma = cute.make_tiled_mma(
                warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)), (4, 2, 1)
            )
        else:
            tiled_mma = cute.make_tiled_mma(
                warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)), (1, WARPS, 1)
            )'''

NEW_LAUNCHER_SIG = '''    double_buf: bool = True,
    cand_hoist: bool = True,
    mma_4x2: bool = False,
):'''

NEW_LAUNCHER_CALL = '''                double_buf,
                cand_hoist,
                mma_4x2,
            ),'''

NEW_RAGGED_GATE = '''    aligned = (rows // group) * group if group > 1 and rows >= group else 0
    mma_4x2 = bool(
        aligned > 0
        and _prefill_mma_4x2_enabled()
        and group == 8
        and heads == 32
        and fast_decode
    )
    if aligned > 0:'''

NEW_RAGGED_ALIGNED_CALL = '''        groups = aligned // group
        splits = _ragged_prefill_splits(max_len, groups)
        prefill_db = _prefill_double_buf_enabled() if mma_4x2 else double_buf
        _kernel(
            q_values.device.index,
            False,
            heads,
            0,
            group,
            False,
            False,
            fast_decode,
            emit_block_max,
            prefill_db,
            cand_hoist,
            mma_4x2,
        )('''

NEW_RAGGED_TAIL_CALL = '''        tail = rows - aligned
        splits = _ragged_prefill_splits(max_len, tail)
        out_tail = out[aligned:]
        bm_tail = block_max_out[aligned:] if emit_block_max else out
        _kernel(
            q_values.device.index,
            False,
            heads,
            0,
            1,
            False,
            False,
            fast_decode,
            emit_block_max,
            double_buf,
            cand_hoist,
            False,
        )('''

Q_DECODE_4X2 = '''for m in cutlass.range_constexpr(16):
    r_perm = (m // 8) * 4 + (m % 4)
    half_perm = (m // 4) % 2
    item = Int64(row + r_perm) * 32 + Int64(half_perm * 16 + tid // 16)
    q_codes_buf[m] = issue_u32(q_values + item * 64 + chunk * 4)
    q_scales_buf[m] = issue_u32(q_scales + item * 4)
for m in cutlass.range_constexpr(16):
    _decode_mxfp4_words(
        q_codes_buf[m],
        q_scales_buf[m],
        chunk,
        rQ[None, m, None],
    )'''

WEIGHT_PRELOAD_4X2 = '''warp_id = tid // 32
warp_m = warp_id % 4
warp_n = warp_id // 4
lane = tid % 32
gW = cute.make_tensor(
    weights + Int64(row) * heads,
    cute.make_layout(group * heads),
)
w_reg = cute.make_rmem_tensor(cute.make_layout(8), Float32)
for local_r in cutlass.range_constexpr(2):
    real_r = local_r * 4 + warp_m
    for half_w in cutlass.range_constexpr(2):
        wi = local_r * 2 + half_w
        w_reg[wi * 2] = Float32(
            gW[real_r * 32 + half_w * 16 + (lane // 4)]
        )
        w_reg[wi * 2 + 1] = Float32(
            gW[real_r * 32 + half_w * 16 + (lane // 4) + 8]
        )
my_len0 = Int32(0)
my_len1 = Int32(0)
for r in cutlass.range_constexpr(8):
    if r == warp_m:
        my_len0 = row_lengths[r]
    if r == warp_m + 4:
        my_len1 = row_lengths[r]'''


def _build_qload(old: str) -> str:
    fast_marker = (
        "                if cutlass.const_expr(self.fast_decode and not self.fp8):"
    )
    copy_marker = "                cute.copy(store, rQ, tQsQ)\n"
    weight_marker = "                if tid < group * heads:\n"
    i_fast = old.index(fast_marker)
    i_copy = old.index(copy_marker, i_fast)
    i_weight = old.index(weight_marker, i_copy)
    prefix = old[:i_fast]
    fast_else = old[i_fast:i_copy]
    copy_line = old[i_copy:i_weight]
    weight_load = old[i_weight:]
    return (
        prefix
        + "                if cutlass.const_expr(self.mma_4x2):\n"
        + _indent_text(Q_DECODE_4X2, 20)
        + "\n                else:\n"
        + _indent_text(fast_else, 4)
        + "\n"
        + copy_line
        + "                if cutlass.const_expr(self.mma_4x2):\n"
        + _indent_text(WEIGHT_PRELOAD_4X2, 20)
        + "\n                else:\n"
        + _indent_text(weight_load, 4)
    )


NEW_MULTI_MASK = '''                                if rf_tile_begin < rf_tile_end:
                                    if cutlass.const_expr(self.mma_4x2):
                                        my_mask0 = Int32(0)
                                        my_mask1 = Int32(0)
                                        for rf_r in cutlass.range_constexpr(8):
                                            if rf_r == warp_m:
                                                my_mask0 = row_mask[rf_r]
                                            if rf_r == warp_m + 4:
                                                my_mask1 = row_mask[rf_r]
                                    for rf_tile in cutlass.range(rf_tile_begin, rf_tile_end, unroll=1):'''


def _mma_inner(tile_var: str, copy_b_lines: str, multi: bool) -> str:
    mask_write = "r_mask == 1 and " if multi else ""
    mask_blk = "r_mask == 1 and " if multi else ""
    rmask_def = ""
    if multi:
        rmask_def = (
            "r_mask = my_mask0\n"
            "if cutlass.const_expr(local_r == 1):\n"
            "    r_mask = my_mask1\n"
        )
    return (
        "acc = cute.make_rmem_tensor(\n"
        "    thr_mma.partition_shape_C((group * heads, KEYS)), Float32\n"
        ")\n"
        "acc.fill(0.0)\n"
        "for k in cutlass.range_constexpr(cute.size(tSsQ.shape[2])):\n"
        "    cute.copy(copy_a, tSsQ[None, None, k], tSrQ_view[None, None, k])\n"
        + _indent_text(copy_b_lines, 4)
        + "\n"
        "    cute.gemm(tiled_mma, acc, tSrQ[None, None, k], tSrK[None, None, k], acc)\n"
        "sums = cute.make_rmem_tensor(cute.make_layout(16), Float32)\n"
        "sums.fill(0.0)\n"
        "for i in cutlass.range_constexpr(cute.size(acc)):\n"
        "    m_iter = (i // 4) % 4\n"
        "    n_iter = i // 16\n"
        "    h_sub = (i % 4) // 2\n"
        "    j = i % 2\n"
        "    local_r = m_iter // 2\n"
        "    w_idx = m_iter * 2 + h_sub\n"
        "    s_idx = local_r * 8 + n_iter * 2 + j\n"
        "    score = cute.arch.fmax(acc[i], Float32(0.0)) * w_reg[w_idx]\n"
        "    sums[s_idx] = sums[s_idx] + score\n"
        "for local_r in cutlass.range_constexpr(2):\n"
        "    real_r = local_r * 4 + warp_m\n"
        "    r_len = my_len0\n"
        "    if cutlass.const_expr(local_r == 1):\n"
        "        r_len = my_len1\n"
        + _indent_text(rmask_def.rstrip("\n"), 4)
        + ("\n" if multi else "")
        + "    for n_iter in cutlass.range_constexpr(4):\n"
        "        n_blk = n_iter * 2 + warp_n\n"
        "        mval = Float32(float(\"-inf\"))\n"
        "        for j in cutlass.range_constexpr(2):\n"
        "            total = sums[local_r * 8 + n_iter * 2 + j]\n"
        "            for offset in cutlass.range_constexpr(3):\n"
        "                total = total + cute.arch.shuffle_sync_bfly(\n"
        "                    total, offset=4 << offset\n"
        "                )\n"
        f"            key = {tile_var} * KEYS + n_blk * 8 + (lane % 4) * 2 + j\n"
        f"            if {mask_write}lane < 4 and key < r_len:\n"
        "                gOut[real_r, key] = total\n"
        "                if cutlass.const_expr(self.emit_block_max):\n"
        "                    mval = cute.arch.fmax(mval, total)\n"
        "        if cutlass.const_expr(self.emit_block_max):\n"
        "            mval = cute.arch.fmax(\n"
        "                mval, cute.arch.shuffle_sync_bfly(mval, offset=1)\n"
        "            )\n"
        "            mval = cute.arch.fmax(\n"
        "                mval, cute.arch.shuffle_sync_bfly(mval, offset=2)\n"
        "            )\n"
        f"            blk = {tile_var} * 8 + n_blk\n"
        "            num_blks = (r_len + 7) // 8\n"
        f"            if {mask_blk}lane == 0 and blk < num_blks:\n"
        "                if blk == num_blks - 1:\n"
        "                    mval = Float32(float(\"inf\"))\n"
        "                gBlockMax[real_r, blk] = mval"
    )


def _wrap_mma(old: str, inner: str) -> str:
    base = _leading_indent(old)
    return (
        base
        + "if cutlass.const_expr(self.mma_4x2):\n"
        + _indent_text(inner, len(base) + 4)
        + "\n"
        + base
        + "else:\n"
        + _indent_text(old, 4)
    )


def _build_specs() -> list[dict]:
    multi_inner = _mma_inner(
        "rf_tile",
        "cute.copy(copy_b, tSsK[None, None, k], tSrK_view[None, None, k])",
        multi=True,
    )
    db_copy_b = (
        "if stage == 0:\n"
        "    cute.copy(copy_b, tSsK0[None, None, k], tSrK_view[None, None, k])\n"
        "else:\n"
        "    cute.copy(copy_b, tSsK1[None, None, k], tSrK_view[None, None, k])"
    )
    db_inner = _mma_inner("db_tile", db_copy_b, multi=False)
    single_inner = _mma_inner(
        "tile",
        "cute.copy(copy_b, tSsK[None, None, k], tSrK_view[None, None, k])",
        multi=False,
    )
    return [
        dict(name="mqa_helpers", old=OLD_HELPERS, new=NEW_HELPERS),
        dict(name="mqa_init_sig", old=OLD_INIT_SIG, new=NEW_INIT_SIG),
        dict(name="mqa_init_attr", old=OLD_INIT_ATTR, new=NEW_INIT_ATTR),
        dict(name="mqa_call_mma", old=OLD_CALL_MMA, new=NEW_CALL_MMA),
        dict(name="mqa_launcher_sig", old=OLD_LAUNCHER_SIG,
             new=NEW_LAUNCHER_SIG),
        dict(name="mqa_launcher_call", old=OLD_LAUNCHER_CALL,
             new=NEW_LAUNCHER_CALL),
        dict(name="mqa_ragged_gate", old=OLD_RAGGED_GATE, new=NEW_RAGGED_GATE),
        dict(name="mqa_ragged_aligned_call", old=OLD_RAGGED_ALIGNED_CALL,
             new=NEW_RAGGED_ALIGNED_CALL),
        dict(name="mqa_ragged_tail_call", old=OLD_RAGGED_TAIL_CALL,
             new=NEW_RAGGED_TAIL_CALL),
        dict(name="mqa_kernel_qload", old=OLD_Q_WEIGHTS,
             new=_build_qload(OLD_Q_WEIGHTS)),
        dict(name="mqa_kernel_db_guard", old=OLD_DB_GUARD,
             new="                    if tile_begin < tile_end:\n"
             + _indent_text(OLD_DB_GUARD, 4)),
        dict(name="mqa_kernel_multi_mask", old=OLD_MULTI_MASK,
             new=NEW_MULTI_MASK),
        dict(name="mqa_kernel_multi_mma", old=OLD_MULTI_MMA,
             new=_wrap_mma(OLD_MULTI_MMA, multi_inner)),
        dict(name="mqa_kernel_db_mma", old=OLD_DB_MMA,
             new=_wrap_mma(OLD_DB_MMA, db_inner)),
        dict(name="mqa_kernel_single_mma", old=OLD_SINGLE_MMA,
             new=_wrap_mma(OLD_SINGLE_MMA, single_inner)),
    ]


# ---------------------------------------------------------------------------
# Marker / patch machinery
# ---------------------------------------------------------------------------
def _find_markers(text: str, tag: str, regions: tuple[str, ...]):
    spans: dict[str, tuple[int, int, str]] = {}
    pat = re.compile(
        r"^(?P<indent>[ \t]*)#[ \t]*(?P<arrow>>>>|<<<)[ \t]*"
        + re.escape(tag)
        + r":(?P<name>[A-Za-z0-9_]+)[ \t]+v(?P<ver>[0-9]+)[ \t]+"
        + r"(?P<kind>BEGIN|END)[ \t]*$"
    )
    begin: dict[str, tuple[int, int]] = {}
    end: dict[str, tuple[int, int]] = {}
    off = 0
    for lineno, line in enumerate(text.splitlines(keepends=True), 1):
        stripped = line.rstrip("\n")
        if tag in stripped:
            m = pat.match(stripped)
            if m is None:
                raise PatchError(
                    f"malformed {tag} marker line {lineno}: {stripped.strip()!r}"
                )
            arrow, name, kind = (
                m.group("arrow"), m.group("name"), m.group("kind")
            )
            if (arrow == ">>>") != (kind == "BEGIN"):
                raise PatchError(
                    f"malformed {tag}:{name} arrow/kind mismatch line {lineno}"
                )
            if name not in regions:
                raise PatchError(f"unknown {tag} region: {name}")
            if kind == "BEGIN":
                if name in begin:
                    raise PatchError(f"duplicate {tag}:{name} BEGIN marker")
                begin[name] = (off, off + len(stripped))
            else:
                if name in end:
                    raise PatchError(f"duplicate {tag}:{name} END marker")
                end[name] = (off, off + len(stripped))
        off += len(line)
    for name in set(begin) | set(end):
        if name not in begin or name not in end:
            raise PatchError(f"missing {tag}:{name} BEGIN/END marker")
        bs, _ = begin[name]
        es, _ = end[name]
        if bs >= es:
            raise PatchError(f"reversed {tag}:{name} markers")
        ee = end[name][1]
        spans[name] = (bs, ee, "")
    return spans


def _locate_anchor(text: str, tag: str, name: str, old: str) -> int:
    count = text.count(old)
    if count == 1:
        return text.index(old)
    # The clean qload block body also exists in the paged kernel; the target
    # is always the occurrence immediately following the V090 setup_main END.
    if name == "mqa_kernel_qload" and count > 1:
        marker = "# <<< MQA_LOGITS_V090_PATCH:mqa_kernel_setup_main v1 END"
        positions = []
        pos = 0
        while True:
            idx = text.find(old, pos)
            if idx < 0:
                break
            if text[:idx].rstrip().endswith(marker):
                positions.append(idx)
            pos = idx + 1
        if len(positions) == 1:
            return positions[0]
    raise PatchError(
        f"{tag}:{name}: source anchor matched {count}x (expected 1)"
    )


def _block(tag: str, name: str, body: str, version: int = 1,
           indent: str = "") -> str:
    return (
        f"{indent}# >>> {tag}:{name} v{version} BEGIN\n"
        + body.rstrip("\n")
        + f"\n{indent}# <<< {tag}:{name} v{version} END"
    )


def _apply_specs(text: str, tag: str, regions: tuple[str, ...],
                 specs: list[dict], *, revert: bool = False) -> str:
    spans = _find_markers(text, tag, regions)
    if revert:
        for spec in specs:
            name = spec["name"]
            if name not in spans:
                continue
            s, e, _ = spans[name]
            text = text[:s] + spec["old"] + text[e:]
            spans = _find_markers(text, tag, regions)
        if spans:
            raise PatchError(f"unreverted {tag} regions: {sorted(spans)}")
        return text
    for spec in specs:
        name = spec["name"]
        old = spec["old"]
        new = spec["new"]
        block = _block(tag, name, new, indent=_leading_indent(old))
        if name in spans:
            s, e, _ = spans[name]
            if text[s:e] != block:
                text = text[:s] + block + text[e:]
                spans = _find_markers(text, tag, regions)
            continue
        s = _locate_anchor(text, tag, name, old)
        text = text[:s] + block + text[s + len(old):]
        spans = _find_markers(text, tag, regions)
    _find_markers(text, tag, regions)
    return text


_LEGACY_QLOAD_RE = re.compile(
    r"(?P<indent>[ \t]*)# >>> MQA_LOGITS_V092_PATCH:mqa_kernel_qload v1 BEGIN\n"
    r"(?P<v090indent>[ \t]*)# <<< MQA_LOGITS_V090_PATCH:mqa_kernel_setup_main v1 END\n"
    r"\n?"
    r"(?P<body>.*?)"
    r"(?P<endindent>[ \t]*)# <<< MQA_LOGITS_V092_PATCH:mqa_kernel_qload v1 END\n?",
    re.S,
)


def _normalize_legacy_qload(text: str) -> str:
    """Un-cross the old v0.9.2 qload marker that started before V090 END."""
    def repl(match: re.Match) -> str:
        return (
            match.group("v090indent")
            + "# <<< MQA_LOGITS_V090_PATCH:mqa_kernel_setup_main v1 END\n\n"
            + OLD_Q_WEIGHTS
            + "\n"
        )

    return _LEGACY_QLOAD_RE.sub(repl, text, count=1)


def patch_mqa_text(text: str) -> str:
    text = _normalize_legacy_qload(text)
    return _apply_specs(text, MQA_TAG, MQA_REGIONS, _build_specs())


def revert_mqa_text(text: str) -> str:
    text = _normalize_legacy_qload(text)
    return _apply_specs(
        text, MQA_TAG, MQA_REGIONS, _build_specs(), revert=True
    )


def _compile_text(text: str, filename: str) -> None:
    with tempfile.TemporaryDirectory(prefix=".v092_mqa_") as td:
        p = os.path.join(td, os.path.basename(filename) or "cand.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
        py_compile.compile(p, cfile=p + "c", doraise=True)


def _atomic_write(src: str, dst: str, text: str) -> None:
    parent = os.path.dirname(os.path.abspath(dst)) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        prefix=".mqa_v092_", suffix=".py", dir=parent
    )
    cfile = tmp + "c"
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        py_compile.compile(tmp, cfile=cfile, doraise=True)
        try:
            shutil.copymode(src, tmp)
        except OSError:
            pass
        os.replace(tmp, dst)
    except Exception:
        for p in (tmp, cfile):
            try:
                os.unlink(p)
            except OSError:
                pass
        raise
    else:
        try:
            os.unlink(cfile)
        except OSError:
            pass


def apply_patch(path: str, *, dry_run: bool = False, check: bool = False,
                revert: bool = False) -> tuple[bool, str]:
    if not os.path.isfile(path):
        return False, f"missing {path}"
    with open(path, "r", encoding="utf-8") as f:
        original = f.read()
    try:
        updated = revert_mqa_text(original) if revert else patch_mqa_text(original)
    except (PatchError, ValueError) as exc:
        return False, f"marker/source error: {exc}"
    changed = updated != original
    if check:
        return (not changed), (
            ("already reverted" if not changed else "revert needed")
            if revert
            else ("already patched" if not changed else "patch needed")
        )
    if dry_run:
        try:
            _compile_text(updated, path)
        except Exception as exc:
            return False, f"compile error: {exc}"
        if revert:
            return True, ("would revert" if changed else "already reverted")
        return True, ("would patch" if changed else "already up to date")
    if changed:
        try:
            _atomic_write(path, path, updated)
        except Exception as exc:
            return False, f"write/compile error: {exc}"
    return True, (
        ("reverted" if changed else "already reverted")
        if revert
        else ("patched" if changed else "already up to date")
    )


# ---------------------------------------------------------------------------
# Patcher-local CPU selftest
# ---------------------------------------------------------------------------
def run_cpu_selftest(default_target: str | None = None) -> int:
    target = default_target or str(DEFAULT_TARGET)
    if not os.path.isfile(target):
        print(f"[FAIL] selftest: missing {target}", file=sys.stderr)
        return 1
    original_text = Path(target).read_text(encoding="utf-8")
    if f"# >>> {MQA_TAG}:" in original_text:
        original_text = revert_mqa_text(original_text)
    original_bytes = original_text.encode("utf-8")
    original_mode = os.stat(target).st_mode & 0o7777
    checks = 0
    with tempfile.TemporaryDirectory(prefix=".v092_mqa_self_") as td:
        copy = os.path.join(td, "mqa_logits.py")
        Path(copy).write_bytes(original_bytes)
        os.chmod(copy, 0o640)
        try:
            # dry-run does not touch bytes
            ok, msg = apply_patch(copy, dry_run=True)
            assert ok and msg == "would patch", (ok, msg)
            assert Path(copy).read_bytes() == original_bytes
            checks += 1
            # check reports patch needed before apply
            ok, msg = apply_patch(copy, check=True)
            assert not ok and msg == "patch needed", (ok, msg)
            checks += 1
            # apply
            ok, msg = apply_patch(copy)
            assert ok and msg == "patched", (ok, msg)
            patched = Path(copy).read_bytes()
            assert patched != original_bytes
            assert (os.stat(copy).st_mode & 0o7777) == 0o640
            py_compile.compile(copy, cfile=copy + "c", doraise=True)
            checks += 1
            # check reports already patched
            ok, msg = apply_patch(copy, check=True)
            assert ok and msg == "already patched", (ok, msg)
            checks += 1
            # re-apply is byte identical
            ok, msg = apply_patch(copy)
            assert ok and msg == "already up to date", (ok, msg)
            assert Path(copy).read_bytes() == patched
            checks += 1
            # revert restores exact bytes + mode
            ok, msg = apply_patch(copy, revert=True)
            assert ok and msg == "reverted", (ok, msg)
            assert Path(copy).read_bytes() == original_bytes
            assert (os.stat(copy).st_mode & 0o7777) == 0o640
            checks += 1
            # malformed markers fail closed
            bad = original_bytes.decode("utf-8").replace(
                "# <<< MQA_LOGITS_V090_PATCH:mqa_helpers v1 END",
                "# >>> MQA_LOGITS_V092_PATCH:mqa_helpers v1 BEGIN",
                1,
            )
            Path(copy).write_text(bad, encoding="utf-8")
            try:
                patch_mqa_text(bad)
                raise AssertionError("unpaired marker accepted")
            except PatchError:
                checks += 1
            # unpaired END marker rejection
            bad2 = original_bytes.decode("utf-8") + (
                "\n# <<< MQA_LOGITS_V092_PATCH:mqa_helpers v1 END\n"
            )
            try:
                patch_mqa_text(bad2)
                raise AssertionError("unpaired END accepted")
            except PatchError:
                checks += 1
            # bad region rejection
            bad3 = original_bytes.decode("utf-8") + (
                "\n# >>> MQA_LOGITS_V092_PATCH:bogus v1 BEGIN\n"
                "# <<< MQA_LOGITS_V092_PATCH:bogus v1 END\n"
            )
            try:
                patch_mqa_text(bad3)
                raise AssertionError("unknown region accepted")
            except PatchError:
                checks += 1
        finally:
            os.chmod(copy, original_mode)
    print(f"[OK] patch_v092_mqa_prefill selftest passed ({checks} checks)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Patch v0.9.2 Track C MQA prefill kernel"
    )
    ap.add_argument("--target", default=str(DEFAULT_TARGET),
                    help="path to mqa_logits.py")
    ap.add_argument("--apply", action="store_true",
                    help="apply patch (default action)")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cpu-selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.cpu_selftest:
        return run_cpu_selftest(args.target)
    if args.check:
        ok, msg = apply_patch(args.target, check=True, revert=args.revert)
    elif args.revert:
        ok, msg = apply_patch(
            args.target, dry_run=args.dry_run, revert=True
        )
    else:
        ok, msg = apply_patch(args.target, dry_run=args.dry_run)
    print(f"[{'OK' if ok else 'FAIL'}] mqa_logits ({args.target}): {msg}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
