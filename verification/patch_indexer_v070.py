#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent, fail-closed patcher for Track 2 (v0.7.0 indexer MQA logits).

Patches:
  * mqa_logits.py -- exact vectorized BF16x2 MXFP4 key/query decode with
    batched issue_u32/issue_s32 prefetch and a single hoisted page-table
    lookup per 64-key tile for page-aligned dense paged keys, plus optional
    fused per-8-key block maxima emitted from the write-out loop.
  * ampere_indexer.py -- fused block-max decode/prefill top-k path behind
    VLLM_DSV41_INDEXER_FUSED_BLKMAX (default "0"), failing closed when the
    overlaid mqa_logits does not accept block_max_out.

Usage:
  python3 opt20pct/patch_indexer_v070.py --only all \
      --mqa-src <mqa_logits.py> --overlays-dir <dir> [--dry-run] [--check]
"""

from __future__ import annotations

import argparse
import os
import py_compile
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DEFAULT_OVERLAYS = (
    os.path.join(REPO, "overlays-1214")
    if os.path.isdir(os.path.join(REPO, "overlays-1214"))
    else os.path.join(REPO, "overlays")
)
DEFAULT_MQA_SRC = os.path.join(DEFAULT_OVERLAYS, "mqa_logits.py")

MQA_TAG = "MQA_LOGITS_V070_PATCH"
MQA_REGIONS = (
    "mqa_imports",
    "mqa_codecs_import",
    "mqa_decode_helpers",
    "mqa_init",
    "mqa_call",
    "mqa_kernel",
    "mqa_launcher",
    "mqa_ragged",
    "mqa_paged",
    "mqa_candidate",
)
AMP_TAG = "AMPERE_INDEXER_V070_PATCH"
AMP_REGIONS = (
    "indexer_block_max_helper",
    "indexer_prefill_fused_flags",
    "indexer_prefill_mqa_call",
    "indexer_prefill_writer_decode",
    "indexer_decode_fused_flags",
    "indexer_decode_paged_call",
    "indexer_decode_candidate_topk",
)

MQA_IMPORTS_BODY = '''import os
from functools import cache'''

MQA_CODECS_IMPORT_BODY = '''from .codecs import (
    e2m1,
    e2m1x2_bf16,
    e4m3,
    f32_from_bits,
    issue_s32,
    issue_u32,
    load_s32,
    load_u32,
    store_u32,
    ue8m0,
    ue8m0_bf16x2,
)'''

MQA_DECODE_HELPERS_BODY = '''def _fast_decode_enabled() -> bool:
    """Whether MXFP4 keys and queries decode with the exact BF16x2 path."""
    return os.environ.get("VLLM_DSV41_MQA_FAST_DECODE", "1").strip() != "0"


@cute.jit
def _decode_mxfp4_words(
    codes: Uint32, scale_word: Uint32, chunk: Int32, out: cute.Tensor
) -> None:
    """Dims `8 chunk .. 8 chunk + 7` from preloaded MXFP4 words into
    `out[0:8]` as BF16 using the exact BF16x2 decoder of codecs.py."""
    scale = ue8m0_bf16x2((scale_word >> ((chunk // 4) * 8)) & 0xFF)
    values = cute.recast_tensor(out, Uint32)
    for i in cutlass.range_constexpr(4):
        values[i] = e2m1x2_bf16(codes, i, scale)


@cute.jit
def _decode_mxfp4_chunk_fast(
    values: Int64, scales: Int64, chunk: Int32, out: cute.Tensor
) -> None:
    """`_decode_mxfp4_chunk` with one codes word and one scale word."""
    codes = load_u32(values + chunk * 4)
    scale_word = load_u32(scales)
    _decode_mxfp4_words(codes, scale_word, chunk, out)'''

MQA_INIT_BODY = '''    def __init__(
        self,
        paged: bool,
        heads: int,
        candidate_block: int = 0,
        group: int = 1,
        fp8: bool = False,
        has_row_req_ids: bool = False,
        fast_decode: bool = True,
        emit_block_max: bool = False,
    ):
        assert heads % 16 == 0 and heads <= MAX_HEADS
        assert group == 1 or (paged and group * heads <= THREADS)
        assert candidate_block == 0 or (
            paged and group == 1 and KEYS % candidate_block == 0
        )
        assert not fp8 or candidate_block > 0
        assert not emit_block_max or candidate_block == 0
        self.paged = paged
        self.heads = heads
        # Rows of one request a CTA scores together (they share its keys).
        self.group = group
        # Keys per candidate block of compact rows, or 0 for dense rows.
        self.candidate_block = candidate_block
        # FP8 keys and queries in place of MXFP4.
        self.fp8 = fp8
        # `row_starts` carries int32 per-row request ids when true.
        self.has_row_req_ids = has_row_req_ids
        # Exact BF16x2 decode with batched loads for MXFP4 keys and queries.
        self.fast_decode = fast_decode
        # Write one FP32 maximum per 8-key block from the write-out loop.
        self.emit_block_max = emit_block_max'''

MQA_CALL_BODY = '''    @cute.jit
    def __call__(
        self,
        q_values: Int64,
        q_scales: Int64,
        weights: cute.Pointer,
        out: cute.Pointer,
        k_values: Int64,
        k_scales: Int64,
        row_starts: Int64,
        row_ends: Int64,
        block_table: Int64,
        candidates: Int64,
        compact_lens: Int64,
        rows: Int32,
        splits: Int32,
        out_stride: Int32,
        block_table_stride: Int32,
        block_size: Int32,
        block_bytes: Int64,
        next_n: Int32,
        candidate_stride: Int32,
        candidate_count: Int32,
        block_max_out: cute.Pointer,
        block_max_stride: Int32,
        stream: cuda.CUstream,
    ):
        atom = cute.make_composed_layout(
            cute.make_swizzle(3, 3, 3), 0, cute.make_layout((8, 64), stride=(64, 1))
        )
        q_layout = cute.tile_to_shape(atom, (self.group * self.heads, DIM), (0, 1))
        k_layout = cute.tile_to_shape(atom, (KEYS, DIM), (0, 1))

        @cute.struct
        class Storage:
            q: cute.struct.Align[
                cute.struct.MemRange[BFloat16, self.group * self.heads * DIM], 1024
            ]
            k: cute.struct.Align[cute.struct.MemRange[BFloat16, KEYS * DIM], 1024]
            w: cute.struct.MemRange[Float32, self.group * self.heads]
            # A compact tile's key scales (FP8) or ones (MXFP4); 0: no key.
            scale: cute.struct.MemRange[Float32, KEYS]

        # 256 threads as 16 rows x 16 vectors of eight BF16 (one 128-dim row
        # per thread row).
        store = cute.make_tiled_copy_tv(
            cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128
            ),
            cute.make_layout((16, 16), stride=(16, 1)),
            cute.make_layout((1, 8)),
        )
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)), (1, WARPS, 1)
        )
        self.kernel(
            q_values,
            q_scales,
            weights,
            out,
            k_values,
            k_scales,
            row_starts,
            row_ends,
            block_table,
            candidates,
            compact_lens,
            out_stride,
            block_table_stride,
            block_size,
            block_bytes,
            next_n,
            candidate_stride,
            candidate_count,
            block_max_out,
            block_max_stride,
            q_layout,
            k_layout,
            store,
            tiled_mma,
            Storage,
        ).launch(grid=(splits, rows, 1), block=[THREADS, 1, 1], stream=stream)'''

MQA_KERNEL_BODY = '''    @cute.kernel
    def kernel(
        self,
        q_values: Int64,
        q_scales: Int64,
        weights: cute.Pointer,
        out: cute.Pointer,
        k_values: Int64,
        k_scales: Int64,
        row_starts: Int64,
        row_ends: Int64,
        block_table: Int64,
        candidates: Int64,
        compact_lens: Int64,
        out_stride: Int32,
        block_table_stride: Int32,
        block_size: Int32,
        block_bytes: Int64,
        next_n: Int32,
        candidate_stride: Int32,
        candidate_count: Int32,
        block_max_out: cute.Pointer,
        block_max_stride: Int32,
        q_layout: cute.ComposedLayout,
        k_layout: cute.ComposedLayout,
        store: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
        Storage: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        split, row_group, _ = cute.arch.block_idx()
        splits, _, _ = cute.arch.grid_dim()
        heads = self.heads
        group = self.group
        row = row_group * group

        # Each row's key range [start, end) and its output columns from 0;
        # the rows of a group share their start and keys.
        start = Int32(0)
        if cutlass.const_expr(not self.paged):
            start = load_s32(row_starts + Int64(row) * 4)
        lengths = [
            load_s32(row_ends + Int64(row + r) * 4) - start for r in range(group)
        ]
        length = lengths[0]
        row_lengths = cute.make_rmem_tensor(cute.make_layout(group), Int32)
        for r in cutlass.range_constexpr(group):
            length = cutlass.max(length, lengths[r])
            row_lengths[r] = lengths[r]
        block = self.candidate_block
        positions = length
        if cutlass.const_expr(block > 0):
            # The listed blocks' keys.
            length = cutlass.min(candidate_count, (length + block - 1) // block) * block
            row_lengths[0] = length
            if split == 0 and tid == 0:
                store_u32(compact_lens + Int64(row) * 4, Uint32(length))
        # paged_mqa_logits(group > 1, has_row_req_ids=True) receives a
        # per-token-expanded block_table (each token row copies its request's
        # page list): the block-table row is base_row // next_n or pass_row //
        # next_n. candidate_mqa_logits(group == 1) receives a per-request
        # block_table and indexes it directly with row_req_ids[row].
        if cutlass.const_expr(
            self.paged
            and block == 0
            and group > 1
            and self.has_row_req_ids
        ):
            req_ids = cute.make_rmem_tensor(cute.make_layout(group), Int32)
            for r in cutlass.range_constexpr(group):
                req_ids[r] = load_s32(row_starts + Int64(row + r) * 4)
            base_req = Int32(0)
            base_row = row
            found = Int32(0)
            for r in cutlass.range_constexpr(group):
                if found == 0 and row_lengths[r] > 0 and req_ids[r] >= 0:
                    base_req = req_ids[r]
                    base_row = row + r
                    found = Int32(1)
            same_req = Int32(1)
            if found == 0:
                same_req = Int32(0)
            else:
                for r in cutlass.range_constexpr(group):
                    if row_lengths[r] > 0 and req_ids[r] < 0:
                        same_req = Int32(0)
                    if row_lengths[r] > 0 and req_ids[r] >= 0 and req_ids[r] != base_req:
                        same_req = Int32(0)
            if length > 0:
                smem = cutlass.utils.SmemAllocator()
                storage = smem.allocate(Storage)
                sQ = storage.q.get_tensor(q_layout)
                sK = storage.k.get_tensor(k_layout)
                sW = storage.w.get_tensor(cute.make_layout(group * heads))
                sScale = storage.scale.get_tensor(cute.make_layout(KEYS))

                thr_store = store.get_slice(tid)
                chunk = tid % 16
                # ---- the rows' queries, row r's heads at r * heads ----
                tQsQ = thr_store.partition_D(sQ)
                rQ = cute.make_rmem_tensor_like(tQsQ, BFloat16)
                q_items = group * heads // 16
                q_codes_buf = cute.make_rmem_tensor(cute.make_layout(q_items), Uint32)
                q_scales_buf = cute.make_rmem_tensor(cute.make_layout(q_items), Uint32)
                if cutlass.const_expr(self.fast_decode and not self.fp8):
                    for m in cutlass.range_constexpr(group * heads // 16):
                        item = Int64(row) * heads + tid // 16 + 16 * m
                        q_codes_buf[m] = issue_u32(q_values + item * 64 + chunk * 4)
                        q_scales_buf[m] = issue_u32(q_scales + item * 4)
                    for m in cutlass.range_constexpr(group * heads // 16):
                        _decode_mxfp4_words(
                            q_codes_buf[m],
                            q_scales_buf[m],
                            chunk,
                            rQ[None, m, None],
                        )
                else:
                    for m in cutlass.range_constexpr(group * heads // 16):
                        item = Int64(row) * heads + tid // 16 + 16 * m
                        if cutlass.const_expr(self.fp8):
                            _decode_e4m3_chunk(
                                q_values + item * DIM, chunk, rQ[None, m, None]
                            )
                        else:
                            _decode_mxfp4_chunk(
                                q_values + item * 64,
                                q_scales + item * 4,
                                chunk,
                                rQ[None, m, None],
                            )
                cute.copy(store, rQ, tQsQ)
                if tid < group * heads:
                    gW = cute.make_tensor(
                        weights + Int64(row) * heads, cute.make_layout(group * heads)
                    )
                    sW[tid] = Float32(gW[tid])

                thr_mma = tiled_mma.get_slice(tid)
                tSrQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
                tSrK = thr_mma.make_fragment_B(thr_mma.partition_B(sK))
                tScS = thr_mma.partition_C(cute.make_identity_tensor((group * heads, KEYS)))
                copy_a = cute.make_tiled_copy_A(
                    cute.make_copy_atom(
                        warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16
                    ),
                    tiled_mma,
                )
                copy_b = cute.make_tiled_copy_B(
                    cute.make_copy_atom(
                        warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=2), BFloat16
                    ),
                    tiled_mma,
                )
                thr_copy_a = copy_a.get_slice(tid)
                thr_copy_b = copy_b.get_slice(tid)
                tSsQ = thr_copy_a.partition_S(sQ)
                tSrQ_view = thr_copy_a.retile(tSrQ)
                tSsK = thr_copy_b.partition_S(sK)
                tSrK_view = thr_copy_b.retile(tSrK)

                tKsK = thr_store.partition_D(sK)
                rK = cute.make_rmem_tensor_like(tKsK, BFloat16)
                codes_buf = cute.make_rmem_tensor(
                    cute.make_layout(KEYS // 16), Uint32
                )
                scales_buf = cute.make_rmem_tensor(
                    cute.make_layout(KEYS // 16), Uint32
                )
                present_buf = cute.make_rmem_tensor(
                    cute.make_layout(KEYS // 16), Int32
                )
                listed_buf = cute.make_rmem_tensor(
                    cute.make_layout(KEYS // 16), Int32
                )
                pos_buf = cute.make_rmem_tensor(cute.make_layout(KEYS // 16), Int32)
                page_buf = cute.make_rmem_tensor(cute.make_layout(KEYS // 16), Int32)
                gOut = cute.make_tensor(
                    out + Int64(row) * Int64(out_stride),
                    cute.make_layout((group, length), stride=(out_stride, 1)),
                )
                if cutlass.const_expr(self.emit_block_max):
                    gBlockMax = cute.make_tensor(
                        block_max_out + Int64(row) * Int64(block_max_stride),
                        cute.make_layout(
                            (group, block_max_stride),
                            stride=(block_max_stride, 1),
                        ),
                    )
                lane = tid % 32
                if same_req == 1:
                    tiles = (length + KEYS - 1) // KEYS
                    per_cta = (tiles + splits - 1) // splits
                    tile_begin = split * per_cta
                    tile_end = cutlass.min(tile_begin + per_cta, tiles)
                    if tile_begin < tile_end:
                        request = base_row // next_n
                        for tile in cutlass.range(tile_begin, tile_end, unroll=1):
                            # ---- decode 64 keys ----
                            if cutlass.const_expr(self.fast_decode and not self.fp8):
                                tile_page_ok = Int32(0)
                                tile_page = Int32(0)
                                tile_page_offset = Int64(0)
                                if cutlass.const_expr(self.paged and block == 0):
                                    if block_size > 0 and block_size % KEYS == 0:
                                        tile_page_ok = Int32(1)
                                        tile_page = issue_s32(
                                            block_table
                                            + (
                                                Int64(request) * Int64(block_table_stride)
                                                + Int64((tile * KEYS) // block_size)
                                            )
                                            * 4
                                        )
                                        tile_page_offset = Int64((tile * KEYS) % block_size)
                                for m in cutlass.range_constexpr(KEYS // 16):
                                    key = tile * KEYS + tid // 16 + 16 * m
                                    present_buf[m] = Int32(0)
                                    listed_buf[m] = Int32(-1)
                                    pos_buf[m] = key
                                    if key < length:
                                        present_buf[m] = Int32(1)
                                    if cutlass.const_expr(block > 0):
                                        if present_buf[m] == 1:
                                            listed_buf[m] = issue_s32(
                                                candidates
                                                + (
                                                    Int64(row) * Int64(candidate_stride)
                                                    + Int64(key // block)
                                                )
                                                * 4
                                            )
                                for m in cutlass.range_constexpr(KEYS // 16):
                                    key = tile * KEYS + tid // 16 + 16 * m
                                    if cutlass.const_expr(block > 0):
                                        if present_buf[m] == 1:
                                            position = listed_buf[m] * block + key % block
                                            pos_buf[m] = position
                                            if listed_buf[m] < 0 or position >= positions:
                                                present_buf[m] = Int32(0)
                                    if cutlass.const_expr(self.paged):
                                        if present_buf[m] == 1:
                                            if cutlass.const_expr(block == 0):
                                                if tile_page_ok == 0:
                                                    page_buf[m] = issue_s32(
                                                        block_table
                                                        + (
                                                            Int64(request)
                                                            * Int64(block_table_stride)
                                                            + Int64(pos_buf[m] // block_size)
                                                        )
                                                        * 4
                                                    )
                                            else:
                                                page_buf[m] = issue_s32(
                                                    block_table
                                                    + (
                                                        Int64(request)
                                                        * Int64(block_table_stride)
                                                        + Int64(pos_buf[m] // block_size)
                                                    )
                                                    * 4
                                                )
                                for m in cutlass.range_constexpr(KEYS // 16):
                                    key = tile * KEYS + tid // 16 + 16 * m
                                    if present_buf[m] == 1:
                                        values = Int64(0)
                                        scales = Int64(0)
                                        if cutlass.const_expr(self.paged):
                                            base = Int64(0)
                                            offset = Int64(0)
                                            if cutlass.const_expr(block == 0):
                                                if tile_page_ok == 1:
                                                    base = k_values + Int64(tile_page) * block_bytes
                                                    offset = tile_page_offset + Int64(key % KEYS)
                                                else:
                                                    base = k_values + Int64(page_buf[m]) * block_bytes
                                                    offset = Int64(pos_buf[m] % block_size)
                                            else:
                                                base = k_values + Int64(page_buf[m]) * block_bytes
                                                offset = Int64(pos_buf[m] % block_size)
                                            values = base + offset * 64
                                            scales = base + Int64(block_size) * 64 + offset * 4
                                        else:
                                            index = Int64(start + key)
                                            values = k_values + index * 64
                                            scales = k_scales + index * 4
                                        codes_buf[m] = issue_u32(values + chunk * 4)
                                        scales_buf[m] = issue_u32(scales)
                                    else:
                                        codes_buf[m] = Uint32(0)
                                        scales_buf[m] = Uint32(0)
                                    if cutlass.const_expr(block > 0):
                                        if chunk == 0:
                                            if present_buf[m] == 1:
                                                sScale[tid // 16 + 16 * m] = Float32(1.0)
                                            else:
                                                sScale[tid // 16 + 16 * m] = Float32(0.0)
                                for m in cutlass.range_constexpr(KEYS // 16):
                                    keys = rK[None, m, None]
                                    if present_buf[m] == 1:
                                        _decode_mxfp4_words(
                                            codes_buf[m], scales_buf[m], chunk, keys
                                        )
                                    else:
                                        keys.fill(0)
                            else:
                                for m in cutlass.range_constexpr(KEYS // 16):
                                    key = tile * KEYS + tid // 16 + 16 * m
                                    keys = rK[None, m, None]
                                    position = key
                                    present = Int32(0)
                                    if key < length:
                                        present = Int32(1)
                                    if cutlass.const_expr(block > 0):
                                        listed = Int32(-1)
                                        if present == 1:
                                            listed = load_s32(
                                                candidates
                                                + (
                                                    Int64(row) * Int64(candidate_stride)
                                                    + Int64(key // block)
                                                )
                                                * 4
                                            )
                                        position = listed * block + key % block
                                        if listed < 0 or position >= positions:
                                            present = Int32(0)
                                    if present == 1:
                                        values = Int64(0)
                                        scales = Int64(0)
                                        if cutlass.const_expr(self.paged):
                                            page = load_s32(
                                                block_table
                                                + (
                                                    Int64(request) * Int64(block_table_stride)
                                                    + Int64(position // block_size)
                                                )
                                                * 4
                                            )
                                            base = k_values + Int64(page) * block_bytes
                                            offset = Int64(position % block_size)
                                            if cutlass.const_expr(self.fp8):
                                                values = base + offset * DIM
                                                scales = base + Int64(block_size) * DIM + offset * 4
                                            else:
                                                values = base + offset * 64
                                                scales = base + Int64(block_size) * 64 + offset * 4
                                        else:
                                            index = Int64(start + key)
                                            values = k_values + index * 64
                                            scales = k_scales + index * 4
                                        if cutlass.const_expr(self.fp8):
                                            _decode_e4m3_chunk(values, chunk, keys)
                                        else:
                                            _decode_mxfp4_chunk(values, scales, chunk, keys)
                                        if cutlass.const_expr(block > 0):  # noqa: SIM102
                                            if chunk == 0:
                                                scale = Float32(1.0)
                                                if cutlass.const_expr(self.fp8):
                                                    scale = f32_from_bits(load_u32(scales))
                                                sScale[tid // 16 + 16 * m] = scale
                                    else:
                                        keys.fill(0)
                                        if cutlass.const_expr(block > 0):  # noqa: SIM102
                                            if chunk == 0:
                                                sScale[tid // 16 + 16 * m] = Float32(0.0)
                            cute.copy(store, rK, tKsK)
                            cute.arch.barrier()

                            # ---- S = Q K^T, then sum_h w_h relu(S) ----
                            acc = cute.make_rmem_tensor(
                                thr_mma.partition_shape_C((group * heads, KEYS)), Float32
                            )
                            acc.fill(0.0)
                            for k in cutlass.range_constexpr(cute.size(tSsQ.shape[2])):
                                cute.copy(copy_a, tSsQ[None, None, k], tSrQ_view[None, None, k])
                                cute.copy(copy_b, tSsK[None, None, k], tSrK_view[None, None, k])
                                cute.gemm(
                                    tiled_mma,
                                    acc,
                                    tSrQ[None, None, k],
                                    tSrK[None, None, k],
                                    acc,
                                )
                            # A thread holds rows g, g + 8 of each 16-head block and columns
                            # 2t, 2t + 1 of its warp's 8 keys (g = lane / 4, t = lane % 4).
                            # Value i is in the 16-head block i // 4 of row
                            # (i // 4) * 16 // heads.
                            sums = cute.make_rmem_tensor(cute.make_layout(2 * group), Float32)
                            sums.fill(0.0)
                            for i in cutlass.range_constexpr(cute.size(acc)):
                                head, column = tScS[i]
                                r = (i // 4) * 16 // heads
                                score = cute.arch.fmax(acc[i], Float32(0.0)) * sW[head]
                                sums[2 * r + column % 2] = sums[2 * r + column % 2] + score
                            for r in cutlass.range_constexpr(group):
                                mval = Float32(float("-inf"))
                                for j in cutlass.range_constexpr(2):
                                    total = sums[2 * r + j]
                                    for offset in cutlass.range_constexpr(3):
                                        total = total + cute.arch.shuffle_sync_bfly(
                                            total, offset=4 << offset
                                        )
                                    key = tile * KEYS + (tid // 32) * 8 + (lane % 4) * 2 + j
                                    if lane < 4 and key < row_lengths[r]:
                                        if cutlass.const_expr(block > 0):
                                            scale = sScale[key - tile * KEYS]
                                            total = total * scale
                                            if scale == Float32(0.0):
                                                total = Float32(float("-inf"))
                                        gOut[r, key] = total
                                        if cutlass.const_expr(self.emit_block_max):
                                            mval = cute.arch.fmax(mval, total)
                                if cutlass.const_expr(self.emit_block_max):
                                    mval = cute.arch.fmax(
                                        mval, cute.arch.shuffle_sync_bfly(mval, offset=1)
                                    )
                                    mval = cute.arch.fmax(
                                        mval, cute.arch.shuffle_sync_bfly(mval, offset=2)
                                    )
                                    blk = tile * 8 + tid // 32
                                    num_blks = (row_lengths[r] + 7) // 8
                                    if lane == 0 and blk < num_blks:
                                        if blk == num_blks - 1:
                                            mval = Float32(float("inf"))
                                        gBlockMax[r, blk] = mval
                            cute.arch.barrier()
                else:
                    row_mask = cute.make_rmem_tensor(
                        cute.make_layout(group), Int32
                    )
                    for pass_i in cutlass.range(group, unroll=1):
                        pass_req = Int32(0)
                        pass_row = row
                        selected = Int32(0)
                        for r in cutlass.range_constexpr(group):
                            if pass_i == r:
                                pass_req = req_ids[r]
                                pass_row = row + r
                                if row_lengths[r] > 0 and req_ids[r] >= 0:
                                    selected = Int32(1)
                        dup = Int32(0)
                        for r in cutlass.range_constexpr(group):
                            if pass_i > r and row_lengths[r] > 0 and req_ids[r] >= 0:
                                if req_ids[r] == pass_req:
                                    dup = Int32(1)
                        pass_len = Int32(0)
                        for r in cutlass.range_constexpr(group):
                            if row_lengths[r] > 0 and req_ids[r] >= 0:
                                if req_ids[r] == pass_req:
                                    row_mask[r] = Int32(1)
                                    pass_len = cutlass.max(pass_len, row_lengths[r])
                                else:
                                    row_mask[r] = Int32(0)
                            else:
                                row_mask[r] = Int32(0)
                        if selected == 1 and dup == 0 and pass_len > 0:
                            tiles = (pass_len + KEYS - 1) // KEYS
                            per_cta = (tiles + splits - 1) // splits
                            tile_begin = split * per_cta
                            tile_end = cutlass.min(tile_begin + per_cta, tiles)
                            if tile_begin < tile_end:
                                request = pass_row // next_n
                                for tile in cutlass.range(tile_begin, tile_end, unroll=1):
                                    # ---- decode 64 keys ----
                                    if cutlass.const_expr(self.fast_decode and not self.fp8):
                                        tile_page_ok = Int32(0)
                                        tile_page = Int32(0)
                                        tile_page_offset = Int64(0)
                                        if cutlass.const_expr(self.paged and block == 0):
                                            if block_size > 0 and block_size % KEYS == 0:
                                                tile_page_ok = Int32(1)
                                                tile_page = issue_s32(
                                                    block_table
                                                    + (
                                                        Int64(request)
                                                        * Int64(block_table_stride)
                                                        + Int64((tile * KEYS) // block_size)
                                                    )
                                                    * 4
                                                )
                                                tile_page_offset = Int64(
                                                    (tile * KEYS) % block_size
                                                )
                                        for m in cutlass.range_constexpr(KEYS // 16):
                                            key = tile * KEYS + tid // 16 + 16 * m
                                            present_buf[m] = Int32(0)
                                            listed_buf[m] = Int32(-1)
                                            pos_buf[m] = key
                                            if key < pass_len:
                                                present_buf[m] = Int32(1)
                                            if cutlass.const_expr(block > 0):
                                                if present_buf[m] == 1:
                                                    listed_buf[m] = issue_s32(
                                                        candidates
                                                        + (
                                                            Int64(row) * Int64(candidate_stride)
                                                            + Int64(key // block)
                                                        )
                                                        * 4
                                                    )
                                        for m in cutlass.range_constexpr(KEYS // 16):
                                            key = tile * KEYS + tid // 16 + 16 * m
                                            if cutlass.const_expr(block > 0):
                                                if present_buf[m] == 1:
                                                    position = listed_buf[m] * block + key % block
                                                    pos_buf[m] = position
                                                    if listed_buf[m] < 0 or position >= positions:
                                                        present_buf[m] = Int32(0)
                                            if cutlass.const_expr(self.paged):
                                                if present_buf[m] == 1:
                                                    if cutlass.const_expr(block == 0):
                                                        if tile_page_ok == 0:
                                                            page_buf[m] = issue_s32(
                                                                block_table
                                                                + (
                                                                    Int64(request)
                                                                    * Int64(block_table_stride)
                                                                    + Int64(
                                                                        pos_buf[m] // block_size
                                                                    )
                                                                )
                                                                * 4
                                                            )
                                                    else:
                                                        page_buf[m] = issue_s32(
                                                            block_table
                                                            + (
                                                                Int64(request)
                                                                * Int64(block_table_stride)
                                                                + Int64(pos_buf[m] // block_size)
                                                            )
                                                            * 4
                                                        )
                                        for m in cutlass.range_constexpr(KEYS // 16):
                                            key = tile * KEYS + tid // 16 + 16 * m
                                            if present_buf[m] == 1:
                                                values = Int64(0)
                                                scales = Int64(0)
                                                if cutlass.const_expr(self.paged):
                                                    base = Int64(0)
                                                    offset = Int64(0)
                                                    if cutlass.const_expr(block == 0):
                                                        if tile_page_ok == 1:
                                                            base = k_values + Int64(
                                                                tile_page
                                                            ) * block_bytes
                                                            offset = tile_page_offset + Int64(
                                                                key % KEYS
                                                            )
                                                        else:
                                                            base = k_values + Int64(
                                                                page_buf[m]
                                                            ) * block_bytes
                                                            offset = Int64(
                                                                pos_buf[m] % block_size
                                                            )
                                                    else:
                                                        base = k_values + Int64(
                                                            page_buf[m]
                                                        ) * block_bytes
                                                        offset = Int64(pos_buf[m] % block_size)
                                                    values = base + offset * 64
                                                    scales = base + Int64(
                                                        block_size
                                                    ) * 64 + offset * 4
                                                else:
                                                    index = Int64(start + key)
                                                    values = k_values + index * 64
                                                    scales = k_scales + index * 4
                                                codes_buf[m] = issue_u32(values + chunk * 4)
                                                scales_buf[m] = issue_u32(scales)
                                            else:
                                                codes_buf[m] = Uint32(0)
                                                scales_buf[m] = Uint32(0)
                                            if cutlass.const_expr(block > 0):
                                                if chunk == 0:
                                                    if present_buf[m] == 1:
                                                        sScale[tid // 16 + 16 * m] = Float32(1.0)
                                                    else:
                                                        sScale[tid // 16 + 16 * m] = Float32(0.0)
                                        for m in cutlass.range_constexpr(KEYS // 16):
                                            keys = rK[None, m, None]
                                            if present_buf[m] == 1:
                                                _decode_mxfp4_words(
                                                    codes_buf[m], scales_buf[m], chunk, keys
                                                )
                                            else:
                                                keys.fill(0)
                                    else:
                                        for m in cutlass.range_constexpr(KEYS // 16):
                                            key = tile * KEYS + tid // 16 + 16 * m
                                            keys = rK[None, m, None]
                                            position = key
                                            present = Int32(0)
                                            if key < pass_len:
                                                present = Int32(1)
                                            if cutlass.const_expr(block > 0):
                                                listed = Int32(-1)
                                                if present == 1:
                                                    listed = load_s32(
                                                        candidates
                                                        + (
                                                            Int64(row)
                                                            * Int64(candidate_stride)
                                                            + Int64(key // block)
                                                        )
                                                        * 4
                                                    )
                                                position = listed * block + key % block
                                                if listed < 0 or position >= positions:
                                                    present = Int32(0)
                                            if present == 1:
                                                values = Int64(0)
                                                scales = Int64(0)
                                                if cutlass.const_expr(self.paged):
                                                    page = load_s32(
                                                        block_table
                                                        + (
                                                            Int64(request)
                                                            * Int64(block_table_stride)
                                                            + Int64(position // block_size)
                                                        )
                                                        * 4
                                                    )
                                                    base = k_values + Int64(page) * block_bytes
                                                    offset = Int64(position % block_size)
                                                    if cutlass.const_expr(self.fp8):
                                                        values = base + offset * DIM
                                                        scales = (
                                                            base
                                                            + Int64(block_size) * DIM
                                                            + offset * 4
                                                        )
                                                    else:
                                                        values = base + offset * 64
                                                        scales = (
                                                            base
                                                            + Int64(block_size) * 64
                                                            + offset * 4
                                                        )
                                                else:
                                                    index = Int64(start + key)
                                                    values = k_values + index * 64
                                                    scales = k_scales + index * 4
                                                if cutlass.const_expr(self.fp8):
                                                    _decode_e4m3_chunk(values, chunk, keys)
                                                else:
                                                    _decode_mxfp4_chunk(
                                                        values, scales, chunk, keys
                                                    )
                                                if cutlass.const_expr(block > 0):  # noqa: SIM102
                                                    if chunk == 0:
                                                        scale = Float32(1.0)
                                                        if cutlass.const_expr(self.fp8):
                                                            scale = f32_from_bits(
                                                                load_u32(scales)
                                                            )
                                                        sScale[tid // 16 + 16 * m] = scale
                                            else:
                                                keys.fill(0)
                                                if cutlass.const_expr(block > 0):  # noqa: SIM102
                                                    if chunk == 0:
                                                        sScale[tid // 16 + 16 * m] = Float32(0.0)
                                    cute.copy(store, rK, tKsK)
                                    cute.arch.barrier()

                                    # ---- S = Q K^T, then sum_h w_h relu(S) ----
                                    acc = cute.make_rmem_tensor(
                                        thr_mma.partition_shape_C(
                                            (group * heads, KEYS)
                                        ),
                                        Float32,
                                    )
                                    acc.fill(0.0)
                                    for k in cutlass.range_constexpr(cute.size(tSsQ.shape[2])):
                                        cute.copy(
                                            copy_a,
                                            tSsQ[None, None, k],
                                            tSrQ_view[None, None, k],
                                        )
                                        cute.copy(
                                            copy_b,
                                            tSsK[None, None, k],
                                            tSrK_view[None, None, k],
                                        )
                                        cute.gemm(
                                            tiled_mma,
                                            acc,
                                            tSrQ[None, None, k],
                                            tSrK[None, None, k],
                                            acc,
                                        )
                                    # A thread holds rows g, g + 8 of each 16-head block and columns
                                    # 2t, 2t + 1 of its warp's 8 keys (g = lane / 4, t = lane % 4).
                                    # Value i is in the 16-head block i // 4 of row
                                    # (i // 4) * 16 // heads.
                                    sums = cute.make_rmem_tensor(
                                        cute.make_layout(2 * group), Float32
                                    )
                                    sums.fill(0.0)
                                    for i in cutlass.range_constexpr(cute.size(acc)):
                                        head, column = tScS[i]
                                        r = (i // 4) * 16 // heads
                                        score = cute.arch.fmax(acc[i], Float32(0.0)) * sW[head]
                                        sums[2 * r + column % 2] = (
                                            sums[2 * r + column % 2] + score
                                        )
                                    for r in cutlass.range_constexpr(group):
                                        mval = Float32(float("-inf"))
                                        for j in cutlass.range_constexpr(2):
                                            total = sums[2 * r + j]
                                            for offset in cutlass.range_constexpr(3):
                                                total = total + cute.arch.shuffle_sync_bfly(
                                                    total, offset=4 << offset
                                                )
                                            key = (
                                                tile * KEYS
                                                + (tid // 32) * 8
                                                + (lane % 4) * 2
                                                + j
                                            )
                                            if row_mask[r] == 1 and lane < 4 and key < row_lengths[r]:
                                                if cutlass.const_expr(block > 0):
                                                    scale = sScale[key - tile * KEYS]
                                                    total = total * scale
                                                    if scale == Float32(0.0):
                                                        total = Float32(float("-inf"))
                                                gOut[r, key] = total
                                                if cutlass.const_expr(self.emit_block_max):
                                                    mval = cute.arch.fmax(mval, total)
                                        if cutlass.const_expr(self.emit_block_max):
                                            mval = cute.arch.fmax(
                                                mval,
                                                cute.arch.shuffle_sync_bfly(mval, offset=1),
                                            )
                                            mval = cute.arch.fmax(
                                                mval,
                                                cute.arch.shuffle_sync_bfly(mval, offset=2),
                                            )
                                            blk = tile * 8 + tid // 32
                                            num_blks = (row_lengths[r] + 7) // 8
                                            if (
                                                lane == 0
                                                and row_mask[r] == 1
                                                and blk < num_blks
                                            ):
                                                if blk == num_blks - 1:
                                                    mval = Float32(float("inf"))
                                                gBlockMax[r, blk] = mval
                                    cute.arch.barrier()
        else:
            tiles = (length + KEYS - 1) // KEYS
            per_cta = (tiles + splits - 1) // splits
            tile_begin = split * per_cta
            tile_end = cutlass.min(tile_begin + per_cta, tiles)
            if tile_begin < tile_end:
                smem = cutlass.utils.SmemAllocator()
                storage = smem.allocate(Storage)
                sQ = storage.q.get_tensor(q_layout)
                sK = storage.k.get_tensor(k_layout)
                sW = storage.w.get_tensor(cute.make_layout(group * heads))
                sScale = storage.scale.get_tensor(cute.make_layout(KEYS))

                thr_store = store.get_slice(tid)
                chunk = tid % 16
                # ---- the rows' queries, row r's heads at r * heads ----
                tQsQ = thr_store.partition_D(sQ)
                rQ = cute.make_rmem_tensor_like(tQsQ, BFloat16)
                q_items = group * heads // 16
                q_codes_buf = cute.make_rmem_tensor(cute.make_layout(q_items), Uint32)
                q_scales_buf = cute.make_rmem_tensor(cute.make_layout(q_items), Uint32)
                if cutlass.const_expr(self.fast_decode and not self.fp8):
                    for m in cutlass.range_constexpr(group * heads // 16):
                        item = Int64(row) * heads + tid // 16 + 16 * m
                        q_codes_buf[m] = issue_u32(q_values + item * 64 + chunk * 4)
                        q_scales_buf[m] = issue_u32(q_scales + item * 4)
                    for m in cutlass.range_constexpr(group * heads // 16):
                        _decode_mxfp4_words(
                            q_codes_buf[m],
                            q_scales_buf[m],
                            chunk,
                            rQ[None, m, None],
                        )
                else:
                    for m in cutlass.range_constexpr(group * heads // 16):
                        item = Int64(row) * heads + tid // 16 + 16 * m
                        if cutlass.const_expr(self.fp8):
                            _decode_e4m3_chunk(
                                q_values + item * DIM, chunk, rQ[None, m, None]
                            )
                        else:
                            _decode_mxfp4_chunk(
                                q_values + item * 64,
                                q_scales + item * 4,
                                chunk,
                                rQ[None, m, None],
                            )
                cute.copy(store, rQ, tQsQ)
                if tid < group * heads:
                    gW = cute.make_tensor(
                        weights + Int64(row) * heads, cute.make_layout(group * heads)
                    )
                    sW[tid] = Float32(gW[tid])

                thr_mma = tiled_mma.get_slice(tid)
                tSrQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
                tSrK = thr_mma.make_fragment_B(thr_mma.partition_B(sK))
                tScS = thr_mma.partition_C(cute.make_identity_tensor((group * heads, KEYS)))
                copy_a = cute.make_tiled_copy_A(
                    cute.make_copy_atom(
                        warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16
                    ),
                    tiled_mma,
                )
                copy_b = cute.make_tiled_copy_B(
                    cute.make_copy_atom(
                        warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=2), BFloat16
                    ),
                    tiled_mma,
                )
                thr_copy_a = copy_a.get_slice(tid)
                thr_copy_b = copy_b.get_slice(tid)
                tSsQ = thr_copy_a.partition_S(sQ)
                tSrQ_view = thr_copy_a.retile(tSrQ)
                tSsK = thr_copy_b.partition_S(sK)
                tSrK_view = thr_copy_b.retile(tSrK)

                tKsK = thr_store.partition_D(sK)
                rK = cute.make_rmem_tensor_like(tKsK, BFloat16)
                codes_buf = cute.make_rmem_tensor(
                    cute.make_layout(KEYS // 16), Uint32
                )
                scales_buf = cute.make_rmem_tensor(
                    cute.make_layout(KEYS // 16), Uint32
                )
                present_buf = cute.make_rmem_tensor(
                    cute.make_layout(KEYS // 16), Int32
                )
                listed_buf = cute.make_rmem_tensor(
                    cute.make_layout(KEYS // 16), Int32
                )
                pos_buf = cute.make_rmem_tensor(cute.make_layout(KEYS // 16), Int32)
                page_buf = cute.make_rmem_tensor(cute.make_layout(KEYS // 16), Int32)
                gOut = cute.make_tensor(
                    out + Int64(row) * Int64(out_stride),
                    cute.make_layout((group, length), stride=(out_stride, 1)),
                )
                if cutlass.const_expr(self.emit_block_max):
                    gBlockMax = cute.make_tensor(
                        block_max_out + Int64(row) * Int64(block_max_stride),
                        cute.make_layout(
                            (group, block_max_stride),
                            stride=(block_max_stride, 1),
                        ),
                    )
                request = row // next_n
                if cutlass.const_expr(group == 1 and self.has_row_req_ids):
                    request = load_s32(row_starts + Int64(row) * 4)
                lane = tid % 32
                for tile in cutlass.range(tile_begin, tile_end, unroll=1):
                    # ---- decode 64 keys ----
                    if cutlass.const_expr(self.fast_decode and not self.fp8):
                        tile_page_ok = Int32(0)
                        tile_page = Int32(0)
                        tile_page_offset = Int64(0)
                        if cutlass.const_expr(self.paged and block == 0):
                            if block_size > 0 and block_size % KEYS == 0:
                                tile_page_ok = Int32(1)
                                tile_page = issue_s32(
                                    block_table
                                    + (
                                        Int64(request) * Int64(block_table_stride)
                                        + Int64((tile * KEYS) // block_size)
                                    )
                                    * 4
                                )
                                tile_page_offset = Int64((tile * KEYS) % block_size)
                        for m in cutlass.range_constexpr(KEYS // 16):
                            key = tile * KEYS + tid // 16 + 16 * m
                            present_buf[m] = Int32(0)
                            listed_buf[m] = Int32(-1)
                            pos_buf[m] = key
                            if key < length:
                                present_buf[m] = Int32(1)
                            if cutlass.const_expr(block > 0):
                                if present_buf[m] == 1:
                                    listed_buf[m] = issue_s32(
                                        candidates
                                        + (
                                            Int64(row) * Int64(candidate_stride)
                                            + Int64(key // block)
                                        )
                                        * 4
                                    )
                        for m in cutlass.range_constexpr(KEYS // 16):
                            key = tile * KEYS + tid // 16 + 16 * m
                            if cutlass.const_expr(block > 0):
                                if present_buf[m] == 1:
                                    position = listed_buf[m] * block + key % block
                                    pos_buf[m] = position
                                    if listed_buf[m] < 0 or position >= positions:
                                        present_buf[m] = Int32(0)
                            if cutlass.const_expr(self.paged):
                                if present_buf[m] == 1:
                                    if cutlass.const_expr(block == 0):
                                        if tile_page_ok == 0:
                                            page_buf[m] = issue_s32(
                                                block_table
                                                + (
                                                    Int64(request)
                                                    * Int64(block_table_stride)
                                                    + Int64(pos_buf[m] // block_size)
                                                )
                                                * 4
                                            )
                                    else:
                                        page_buf[m] = issue_s32(
                                            block_table
                                            + (
                                                Int64(request)
                                                * Int64(block_table_stride)
                                                + Int64(pos_buf[m] // block_size)
                                            )
                                            * 4
                                        )
                        for m in cutlass.range_constexpr(KEYS // 16):
                            key = tile * KEYS + tid // 16 + 16 * m
                            if present_buf[m] == 1:
                                values = Int64(0)
                                scales = Int64(0)
                                if cutlass.const_expr(self.paged):
                                    base = Int64(0)
                                    offset = Int64(0)
                                    if cutlass.const_expr(block == 0):
                                        if tile_page_ok == 1:
                                            base = k_values + Int64(tile_page) * block_bytes
                                            offset = tile_page_offset + Int64(key % KEYS)
                                        else:
                                            base = k_values + Int64(page_buf[m]) * block_bytes
                                            offset = Int64(pos_buf[m] % block_size)
                                    else:
                                        base = k_values + Int64(page_buf[m]) * block_bytes
                                        offset = Int64(pos_buf[m] % block_size)
                                    values = base + offset * 64
                                    scales = base + Int64(block_size) * 64 + offset * 4
                                else:
                                    index = Int64(start + key)
                                    values = k_values + index * 64
                                    scales = k_scales + index * 4
                                codes_buf[m] = issue_u32(values + chunk * 4)
                                scales_buf[m] = issue_u32(scales)
                            else:
                                codes_buf[m] = Uint32(0)
                                scales_buf[m] = Uint32(0)
                            if cutlass.const_expr(block > 0):
                                if chunk == 0:
                                    if present_buf[m] == 1:
                                        sScale[tid // 16 + 16 * m] = Float32(1.0)
                                    else:
                                        sScale[tid // 16 + 16 * m] = Float32(0.0)
                        for m in cutlass.range_constexpr(KEYS // 16):
                            keys = rK[None, m, None]
                            if present_buf[m] == 1:
                                _decode_mxfp4_words(
                                    codes_buf[m], scales_buf[m], chunk, keys
                                )
                            else:
                                keys.fill(0)
                    else:
                        for m in cutlass.range_constexpr(KEYS // 16):
                            key = tile * KEYS + tid // 16 + 16 * m
                            keys = rK[None, m, None]
                            position = key
                            present = Int32(0)
                            if key < length:
                                present = Int32(1)
                            if cutlass.const_expr(block > 0):
                                listed = Int32(-1)
                                if present == 1:
                                    listed = load_s32(
                                        candidates
                                        + (
                                            Int64(row) * Int64(candidate_stride)
                                            + Int64(key // block)
                                        )
                                        * 4
                                    )
                                position = listed * block + key % block
                                if listed < 0 or position >= positions:
                                    present = Int32(0)
                            if present == 1:
                                values = Int64(0)
                                scales = Int64(0)
                                if cutlass.const_expr(self.paged):
                                    page = load_s32(
                                        block_table
                                        + (
                                            Int64(request) * Int64(block_table_stride)
                                            + Int64(position // block_size)
                                        )
                                        * 4
                                    )
                                    base = k_values + Int64(page) * block_bytes
                                    offset = Int64(position % block_size)
                                    if cutlass.const_expr(self.fp8):
                                        values = base + offset * DIM
                                        scales = (
                                            base + Int64(block_size) * DIM + offset * 4
                                        )
                                    else:
                                        values = base + offset * 64
                                        scales = (
                                            base + Int64(block_size) * 64 + offset * 4
                                        )
                                else:
                                    index = Int64(start + key)
                                    values = k_values + index * 64
                                    scales = k_scales + index * 4
                                if cutlass.const_expr(self.fp8):
                                    _decode_e4m3_chunk(values, chunk, keys)
                                else:
                                    _decode_mxfp4_chunk(values, scales, chunk, keys)
                                if cutlass.const_expr(block > 0):  # noqa: SIM102
                                    if chunk == 0:
                                        scale = Float32(1.0)
                                        if cutlass.const_expr(self.fp8):
                                            scale = f32_from_bits(load_u32(scales))
                                        sScale[tid // 16 + 16 * m] = scale
                            else:
                                keys.fill(0)
                                if cutlass.const_expr(block > 0):  # noqa: SIM102
                                    if chunk == 0:
                                        sScale[tid // 16 + 16 * m] = Float32(0.0)
                    cute.copy(store, rK, tKsK)
                    cute.arch.barrier()

                    # ---- S = Q K^T, then sum_h w_h relu(S) ----
                    acc = cute.make_rmem_tensor(
                        thr_mma.partition_shape_C((group * heads, KEYS)), Float32
                    )
                    acc.fill(0.0)
                    for k in cutlass.range_constexpr(cute.size(tSsQ.shape[2])):
                        cute.copy(copy_a, tSsQ[None, None, k], tSrQ_view[None, None, k])
                        cute.copy(copy_b, tSsK[None, None, k], tSrK_view[None, None, k])
                        cute.gemm(
                            tiled_mma,
                            acc,
                            tSrQ[None, None, k],
                            tSrK[None, None, k],
                            acc,
                        )
                    # A thread holds rows g, g + 8 of each 16-head block and columns
                    # 2t, 2t + 1 of its warp's 8 keys (g = lane / 4, t = lane % 4).
                    # Value i is in the 16-head block i // 4 of row
                    # (i // 4) * 16 // heads.
                    sums = cute.make_rmem_tensor(cute.make_layout(2 * group), Float32)
                    sums.fill(0.0)
                    for i in cutlass.range_constexpr(cute.size(acc)):
                        head, column = tScS[i]
                        r = (i // 4) * 16 // heads
                        score = cute.arch.fmax(acc[i], Float32(0.0)) * sW[head]
                        sums[2 * r + column % 2] = sums[2 * r + column % 2] + score
                    for r in cutlass.range_constexpr(group):
                        mval = Float32(float("-inf"))
                        for j in cutlass.range_constexpr(2):
                            total = sums[2 * r + j]
                            for offset in cutlass.range_constexpr(3):
                                total = total + cute.arch.shuffle_sync_bfly(
                                    total, offset=4 << offset
                                )
                            key = tile * KEYS + (tid // 32) * 8 + (lane % 4) * 2 + j
                            if lane < 4 and key < row_lengths[r]:
                                if cutlass.const_expr(block > 0):
                                    scale = sScale[key - tile * KEYS]
                                    total = total * scale
                                    if scale == Float32(0.0):
                                        total = Float32(float("-inf"))
                                gOut[r, key] = total
                                if cutlass.const_expr(self.emit_block_max):
                                    mval = cute.arch.fmax(mval, total)
                        if cutlass.const_expr(self.emit_block_max):
                            mval = cute.arch.fmax(
                                mval, cute.arch.shuffle_sync_bfly(mval, offset=1)
                            )
                            mval = cute.arch.fmax(
                                mval, cute.arch.shuffle_sync_bfly(mval, offset=2)
                            )
                            blk = tile * 8 + tid // 32
                            num_blks = (row_lengths[r] + 7) // 8
                            if lane == 0 and blk < num_blks:
                                if blk == num_blks - 1:
                                    mval = Float32(float("inf"))
                                gBlockMax[r, blk] = mval
                    cute.arch.barrier()'''

MQA_LAUNCHER_BODY = '''@cache
def _kernel(
    device_index: int,
    paged: bool,
    heads: int,
    candidate_block: int = 0,
    group: int = 1,
    fp8: bool = False,
    has_row_req_ids: bool = False,
    fast_decode: bool = True,
    emit_block_max: bool = False,
):
    """`MqaLogits` compiled for a device, key source, head count, candidate
    block size (0: dense rows), row group, key format, fast BF16x2 decode
    and fused block-max output."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            MqaLogits(
                paged,
                heads,
                candidate_block,
                group,
                fp8,
                has_row_req_ids,
                fast_decode,
                emit_block_max,
            ),
            Int64(0),
            Int64(0),
            _fake(Float32, 4),
            _fake(Float32, 4),
            *(Int64(0),) * 7,
            *(Int32(1),) * 5,
            Int64(1),
            *(Int32(1),) * 3,
            _fake(Float32, 4),
            Int32(1),
            make_fake_stream(),
        )'''

MQA_RAGGED_BODY = '''def mqa_logits(
    q_values: torch.Tensor,
    q_scales: torch.Tensor,
    k_values: torch.Tensor,
    k_scales: torch.Tensor,
    weights: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    max_len: int,
    out_workspace: torch.Tensor | None = None,
    block_max_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Ragged logits `[rows, max_len]` (FP32): row `m` scores keys
    `[row_starts[m], row_ends[m])` of `k_values [N, 64]` /
    `k_scales [N, 4]` (uint8, contiguous). With `block_max_out` (FP32
    `[rows, width]`, rows 16-byte aligned, `width >= ceil(max_len / 8)`),
    also writes each row's maximum per 8-key block, newest block pinned on
    top."""
    rows, heads = _check_query(q_values, q_scales, weights)
    assert k_values.is_contiguous() and k_scales.is_contiguous()
    assert row_starts.dtype == torch.int32 and row_ends.dtype == torch.int32
    width = max(max_len, 1)
    padded_width = (width + 3) // 4 * 4
    emit_block_max = block_max_out is not None
    if emit_block_max:
        assert block_max_out.dtype == torch.float32
        assert block_max_out.device == q_values.device
        assert block_max_out.stride(1) == 1
        assert block_max_out.stride(0) % 4 == 0
        assert block_max_out.data_ptr() % 16 == 0
        assert block_max_out.shape[0] >= rows
        assert block_max_out.shape[1] >= (max_len + 7) // 8
    if (
        out_workspace is not None
        and out_workspace.dtype == torch.float32
        and out_workspace.device == q_values.device
        and out_workspace.is_contiguous()
        and out_workspace.numel() >= rows * padded_width
    ):
        out = out_workspace.view(-1)[: rows * padded_width].view(rows, padded_width)[
            :, :width
        ]
    else:
        out = torch.empty(
            (rows, padded_width), dtype=torch.float32, device=q_values.device
        )[:, :width]
    splits = (max_len + KEYS * TILES_PER_CTA - 1) // (KEYS * TILES_PER_CTA)
    if rows == 0 or splits == 0:
        return out
    fast_decode = _fast_decode_enabled()
    row_starts_c = row_starts.contiguous()
    row_ends_c = row_ends.contiguous()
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
    )(
        Int64(q_values.data_ptr()),
        Int64(q_scales.data_ptr()),
        _pointer(Float32, weights, 4),
        _pointer(Float32, out, 4),
        Int64(k_values.data_ptr()),
        Int64(k_scales.data_ptr()),
        Int64(row_starts_c.data_ptr()),
        Int64(row_ends_c.data_ptr()),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(rows),
        Int32(splits),
        Int32(out.stride(0)),
        Int32(0),
        Int32(1),
        Int64(0),
        Int32(1),
        Int32(0),
        Int32(0),
        _pointer(Float32, block_max_out if emit_block_max else out, 4),
        Int32(block_max_out.stride(0) if emit_block_max else 0),
        current_cu_stream(),
    )
    return out'''

MQA_PAGED_BODY = '''def paged_mqa_logits(
    q_values: torch.Tensor,
    q_scales: torch.Tensor,
    k_cache: torch.Tensor,
    weights: torch.Tensor,
    lens: torch.Tensor,
    block_table: torch.Tensor,
    next_n: int,
    max_len: int,
    splits: int | None = None,
    group: int = 1,
    out_workspace: torch.Tensor | None = None,
    row_req_ids: torch.Tensor | None = None,
    block_max_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Paged logits `[rows, max_len]` (FP32, rows 16-byte aligned): row
    `m` scores the first `lens[m]` keys of request `m // next_n` in the
    indexer key cache `k_cache` (`[blocks, block_size, ...]` uint8 pages of
    68-byte keys). Each `group` consecutive rows (tokens of one request:
    equal block tables) share a CTA and the keys it decodes. `splits` (CTAs
    per group) defaults to about eight CTAs per SM over all groups. With
    `block_max_out` (FP32 `[rows, width]`, rows 16-byte aligned, `width >=
    ceil(max_len / 8)`), also writes each row's maximum per 8-key block,
    newest block pinned on top."""
    rows, heads = _check_query(q_values, q_scales, weights)
    assert lens.dtype == torch.int32 and lens.numel() == rows
    assert block_table.dtype == torch.int32 and block_table.stride(1) == 1
    assert k_cache.dtype == torch.uint8 and k_cache.shape[1] * 68 <= k_cache.stride(0)
    if row_req_ids is not None:
        assert row_req_ids.dtype == torch.int32
        assert row_req_ids.numel() >= rows
        assert row_req_ids.is_contiguous()
    emit_block_max = block_max_out is not None
    if emit_block_max:
        assert block_max_out.dtype == torch.float32
        assert block_max_out.device == q_values.device
        assert block_max_out.stride(1) == 1
        assert block_max_out.stride(0) % 4 == 0
        assert block_max_out.data_ptr() % 16 == 0
        assert block_max_out.shape[0] >= rows
        assert block_max_out.shape[1] >= (max_len + 7) // 8
    padded_width = (max_len + 3) // 4 * 4
    if (
        out_workspace is not None
        and out_workspace.dtype == torch.float32
        and out_workspace.device == q_values.device
        and out_workspace.is_contiguous()
        and out_workspace.numel() >= rows * padded_width
    ):
        out = out_workspace.view(-1)[: rows * padded_width].view(rows, padded_width)[
            :, :max_len
        ]
    else:
        out = torch.empty(
            (rows, padded_width), dtype=torch.float32, device=q_values.device
        )[:, :max_len]
    if rows == 0 or max_len == 0:
        return out
    assert rows % group == 0 and group * heads <= THREADS
    groups = rows // group
    if splits is None:
        tiles = (max_len + KEYS - 1) // KEYS
        target = _decode_splits_target(q_values.device.index, group)
        splits = min(tiles, max(1, (target + groups - 1) // groups))
    fast_decode = _fast_decode_enabled()
    lens_c = lens.contiguous()
    _kernel(
        q_values.device.index,
        True,
        heads,
        0,
        group,
        False,
        row_req_ids is not None,
        fast_decode,
        emit_block_max,
    )(
        Int64(q_values.data_ptr()),
        Int64(q_scales.data_ptr()),
        _pointer(Float32, weights, 4),
        _pointer(Float32, out, 4),
        Int64(k_cache.data_ptr()),
        Int64(0),
        Int64(row_req_ids.data_ptr() if row_req_ids is not None else 0),
        Int64(lens_c.data_ptr()),
        Int64(block_table.data_ptr()),
        Int64(0),
        Int64(0),
        Int32(groups),
        Int32(splits),
        Int32(out.stride(0)),
        Int32(block_table.stride(0)),
        Int32(k_cache.shape[1]),
        Int64(k_cache.stride(0)),
        Int32(next_n),
        Int32(0),
        Int32(0),
        _pointer(Float32, block_max_out if emit_block_max else out, 4),
        Int32(block_max_out.stride(0) if emit_block_max else 0),
        current_cu_stream(),
    )
    return out'''

MQA_CANDIDATE_BODY = '''def candidate_mqa_logits(
    q_values: torch.Tensor,
    q_scales: torch.Tensor | None,
    k_cache: torch.Tensor,
    weights: torch.Tensor,
    lens: torch.Tensor,
    block_table: torch.Tensor,
    next_n: int,
    candidates: torch.Tensor,
    candidate_block_size: int,
    splits: int | None = None,
    out_workspace: torch.Tensor | None = None,
    row_req_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compact paged logits of the candidate keys only, and the rows' compact
    lengths (int32 `[rows]`). `candidates` (int32 `[rows, count]`) lists
    row `m`'s blocks of `candidate_block_size` keys, in any order and
    `-1` padded, with every valid block within the row's first
    `min(count, ceil(lens[m] / candidate_block_size))` slots (the slots
    scored). Column `c` of row `m` (FP32
    `[rows, count * candidate_block_size]`, rows 16-byte aligned) scores key
    `candidate_block_size * candidates[m, c // candidate_block_size] +
    c % candidate_block_size` of request `m // next_n` as
    `paged_mqa_logits` does, or `-inf` for a `-1` slot or at or past
    `lens[m]`; the compact length counts the scored slots' keys, and later
    columns are not written.

    The queries are MXFP4 as in `paged_mqa_logits`, or with `q_scales`
    `None` FP8 (`[rows, heads, 128]`, their scales in `weights`) against
    the FP8 cache (`[blocks, block_size, ...]` uint8 pages of 128-byte keys,
    then their FP32 scales). `splits` (CTAs per row) defaults to about eight
    CTAs per SM over all rows."""
    fp8 = q_scales is None
    if q_scales is None:
        rows, heads = q_values.shape[:2]
        assert q_values.shape[2:] == (DIM,) and q_values.element_size() == 1
        assert q_values.is_contiguous() and heads % 16 == 0 and heads <= MAX_HEADS
        assert weights.shape == (rows, heads) and weights.dtype == torch.float32
        assert weights.is_contiguous()
    else:
        rows, heads = _check_query(q_values, q_scales, weights)
    record = DIM + 4 if fp8 else 68
    assert lens.dtype == torch.int32 and lens.numel() == rows
    assert block_table.dtype == torch.int32 and block_table.stride(1) == 1
    assert k_cache.dtype == torch.uint8
    assert k_cache.shape[1] * record <= k_cache.stride(0)
    assert candidates.dtype == torch.int32 and candidates.stride(1) == 1
    assert candidates.shape[0] >= rows and KEYS % candidate_block_size == 0
    if row_req_ids is not None:
        assert row_req_ids.dtype == torch.int32
        assert row_req_ids.numel() >= rows
        assert row_req_ids.is_contiguous()
    width = candidates.shape[1] * candidate_block_size
    padded_width = (width + 3) // 4 * 4
    if (
        out_workspace is not None
        and out_workspace.dtype == torch.float32
        and out_workspace.device == q_values.device
        and out_workspace.is_contiguous()
        and out_workspace.numel() >= rows * padded_width + rows
    ):
        flat = out_workspace.view(-1)
        out = flat[: rows * padded_width].view(rows, padded_width)[:, :width]
        compact_lens = flat[rows * padded_width : rows * padded_width + rows].view(
            torch.int32
        )
    else:
        out = torch.empty(
            (rows, padded_width), dtype=torch.float32, device=q_values.device
        )[:, :width]
        compact_lens = torch.empty(rows, dtype=torch.int32, device=q_values.device)
    if rows == 0:
        return out, compact_lens
    if splits is None:
        tiles = (width + KEYS - 1) // KEYS
        target = _decode_splits_target(q_values.device.index, 1)
        splits = min(tiles, max(1, (target + rows - 1) // rows))
    fast_decode = _fast_decode_enabled()
    lens_c = lens.contiguous()
    _kernel(
        q_values.device.index,
        True,
        heads,
        candidate_block_size,
        1,
        fp8,
        row_req_ids is not None,
        fast_decode,
        False,
    )(
        Int64(q_values.data_ptr()),
        Int64(q_scales.data_ptr() if q_scales is not None else 0),
        _pointer(Float32, weights, 4),
        _pointer(Float32, out, 4),
        Int64(k_cache.data_ptr()),
        Int64(0),
        Int64(row_req_ids.data_ptr() if row_req_ids is not None else 0),
        Int64(lens_c.data_ptr()),
        Int64(block_table.data_ptr()),
        Int64(candidates.data_ptr()),
        Int64(compact_lens.data_ptr()),
        Int32(rows),
        Int32(splits),
        Int32(out.stride(0)),
        Int32(block_table.stride(0)),
        Int32(k_cache.shape[1]),
        Int64(k_cache.stride(0)),
        Int32(next_n),
        Int32(candidates.stride(0)),
        Int32(candidates.shape[1]),
        _pointer(Float32, out, 4),
        Int32(0),
        current_cu_stream(),
    )
    return out, compact_lens'''

AMP_HELPER_BODY = '''_INDEXER_BLOCK_MAX_SUPPORT: bool | None = None


def _indexer_logits_supports_block_max() -> bool:
    """Whether the overlaid mqa_logits accepts `block_max_out`."""
    global _INDEXER_BLOCK_MAX_SUPPORT
    if _INDEXER_BLOCK_MAX_SUPPORT is None:
        import inspect

        _INDEXER_BLOCK_MAX_SUPPORT = (
            "block_max_out"
            in inspect.signature(logits_kernels.mqa_logits).parameters
            and "block_max_out"
            in inspect.signature(logits_kernels.paged_mqa_logits).parameters
        )
    return _INDEXER_BLOCK_MAX_SUPPORT'''

AMP_PREFILL_FLAGS_BODY = '''    fused_blkmax = (
        os.environ.get("VLLM_DSV41_INDEXER_FUSED_BLKMAX", "0") == "1"
        and _indexer_logits_supports_block_max()
    )'''

AMP_PREFILL_MQA_CALL_BODY = '''            # Row m's scores start at column zero.
            use_fused_blkmax = (
                writer_fast
                and candidate_blocks is not None
                and candidate_write
                and candidate_block_size == 8
                and fused_blkmax
            )
            block_max = None
            mqa_kwargs = {}
            if use_fused_blkmax:
                max_blks = (chunk.max_seqlen_k + 7) // 8
                padded_blks = ((max_blks + 3) // 4) * 4
                block_max = torch.empty(
                    (rows.stop - rows.start, padded_blks),
                    dtype=torch.float32,
                    device=q_values.device,
                )[:, :max_blks]
                mqa_kwargs["block_max_out"] = block_max
            logits = logits_kernels.mqa_logits(
                q_values[q_tokens],
                q_scales[q_tokens],
                k_values,
                k_scales,
                weights[q_tokens].contiguous(),
                row_ks[rows],
                row_ke[rows],
                chunk.max_seqlen_k,
                out_workspace=logits_ws,
                **mqa_kwargs,
            )'''

AMP_PREFILL_WRITER_BODY = '''                if candidate_blocks is not None and candidate_write:
                    if use_fused_blkmax:
                        blk_lens = ((row_ends_c + 7) // 8).contiguous()
                        decode_topk(block_max, blk_lens, candidate_blocks[tokens], 1)
                        del block_max
                    else:
                        decode_topk(
                            logits,
                            row_ends_c,
                            candidate_blocks[tokens],
                            candidate_block_size,
                        )'''

AMP_DECODE_FLAGS_BODY = '''    fused_blkmax = (
        os.environ.get("VLLM_DSV41_INDEXER_FUSED_BLKMAX", "0") == "1"
        and _indexer_logits_supports_block_max()
    )'''

AMP_DECODE_PAGED_CALL_BODY = '''        sub_group = group
        row_req_ids = None
        if varlen_group:
            if (r1 - r0) % group == 0:
                row_req_ids = decode.indices[start + r0 : start + r1]
            else:
                sub_group = 1
        use_fused_blkmax = (
            own
            and candidate_write
            and sub_cands is not None
            and candidate_block_size == 8
            and fused_blkmax
        )
        block_max = None
        blk_lens = None
        if use_fused_blkmax:
            max_blks = (eff_max_len + 7) // 8
            padded_blks = ((max_blks + 3) // 4) * 4
            block_max = torch.empty(
                (r1 - r0, padded_blks),
                dtype=torch.float32,
                device=q_values.device,
            )[:, :max_blks]
            blk_lens = ((row_lens[r0:r1] + 7) // 8).to(torch.int32).contiguous()
        paged_kwargs = {}
        if row_req_ids is not None:
            paged_kwargs["row_req_ids"] = row_req_ids
        if use_fused_blkmax:
            paged_kwargs["block_max_out"] = block_max
        logits = logits_kernels.paged_mqa_logits(
            q_values[r0:r1],
            q_scales[r0:r1],
            kv_cache,
            weights[r0:r1].contiguous(),
            row_lens[r0:r1],
            block_table[r0:r1],
            1,
            eff_max_len,
            group=sub_group,
            out_workspace=logits_ws,
            **paged_kwargs,
        )'''

AMP_DECODE_CANDIDATE_TOPK_BODY = '''        if sub_cands is not None and candidate_write:
            if use_fused_blkmax:
                decode_topk(block_max, blk_lens, sub_cands, 1)
                del block_max
            else:
                decode_topk(
                    logits, row_lens[r0:r1], sub_cands, candidate_block_size
                )'''


class PatchError(RuntimeError):
    """Malformed source or patch markers."""


def _marker_re(tag: str) -> re.Pattern:
    return re.compile(
        r"^(?P<indent>[ \t]*)#[ \t]*(?P<marker>>>>|<<<)[ \t]*"
        + re.escape(tag)
        + r":(?P<name>[A-Za-z0-9_]+)[ \t]+v(?P<ver>[0-9]+)[ \t]+"
        + r"(?P<kind>BEGIN|END)[ \t]*$",
        re.MULTILINE,
    )


def _find_markers(text: str, tag: str, regions: tuple[str, ...]):
    found: dict[str, dict[str, list]] = {}
    for m in _marker_re(tag).finditer(text):
        name = m.group("name")
        found.setdefault(name, {"BEGIN": [], "END": []})
        found[name][m.group("kind")].append(m)
    unknown = set(found) - set(regions)
    if unknown:
        raise PatchError(f"unknown {tag} marker(s): {sorted(unknown)}")
    spans = {}
    for name, info in found.items():
        bs, es = info["BEGIN"], info["END"]
        if len(bs) != 1 or len(es) != 1:
            raise PatchError(
                f"malformed {tag}:{name} markers ({len(bs)} BEGIN, {len(es)} END)"
            )
        b, e = bs[0], es[0]
        if b.start() >= e.start():
            raise PatchError(f"reversed {tag}:{name} markers")
        spans[name] = (b.start(), e.end(), b.group("indent"), b.group("ver"))
    return spans


def _block(tag: str, name: str, body: str, version: int = 1) -> str:
    return (
        f"# >>> {tag}:{name} v{version} BEGIN\n"
        + body.rstrip("\n")
        + f"\n# <<< {tag}:{name} v{version} END"
    )


def _apply_specs(text: str, tag: str, regions: tuple[str, ...],
                 specs: list, version: int = 1) -> str:
    spans = _find_markers(text, tag, regions)
    for spec in specs:
        name = spec["name"]
        block = _block(tag, name, spec["body"], version)
        if name in spans:
            s, e, _indent, _ver = spans[name]
            if text[s:e] != block:
                text = text[:s] + block + text[e:]
                spans = _find_markers(text, tag, regions)
            continue
        kind = spec["kind"]
        if kind == "replace":
            old = spec["old"]
            n = text.count(old)
            if n != 1:
                raise PatchError(f"{name}: anchor matched {n} times")
            s = text.index(old)
            text = text[:s] + block + text[s + len(old):]
        elif kind == "replace_span":
            sa, ea = spec["start"], spec["end"]
            n = text.count(sa)
            if n != 1:
                raise PatchError(f"{name}: start anchor matched {n} times")
            s = text.index(sa)
            e = text.find(ea, s)
            if e < 0:
                raise PatchError(f"{name}: end anchor missing")
            text = text[:s] + block + text[e:]
        elif kind == "insert_before":
            a = spec["anchor"]
            n = text.count(a)
            if n != 1:
                raise PatchError(f"{name}: anchor matched {n} times")
            s = text.index(a)
            text = text[:s] + block + spec.get("sep", "\n") + text[s:]
        elif kind == "insert_after":
            a = spec["anchor"]
            n = text.count(a)
            if n != 1:
                raise PatchError(f"{name}: anchor matched {n} times")
            e = text.index(a) + len(a)
            if text[e:e + 1] == "\n":
                e += 1
            text = text[:e] + block + "\n" + text[e:]
        elif kind == "replace_tail":
            a = spec["anchor"]
            n = text.count(a)
            if n != 1:
                raise PatchError(f"{name}: anchor matched {n} times")
            s = text.index(a)
            text = text[:s] + block + "\n"
        else:
            raise PatchError(f"unknown kind {kind}")
        spans = _find_markers(text, tag, regions)
    _find_markers(text, tag, regions)
    return text


def patch_mqa_text(text: str) -> str:
    return _apply_specs(text, MQA_TAG, MQA_REGIONS, [
        dict(name="mqa_imports", body=MQA_IMPORTS_BODY, kind="replace",
             old="from functools import cache"),
        dict(name="mqa_codecs_import", body=MQA_CODECS_IMPORT_BODY,
             kind="replace",
             old="""from .codecs import (
    e2m1,
    e4m3,
    f32_from_bits,
    load_s32,
    load_u32,
    store_u32,
    ue8m0,
)"""),
        dict(name="mqa_decode_helpers", body=MQA_DECODE_HELPERS_BODY,
             kind="insert_before", anchor="class MqaLogits:", sep="\n\n"),
        dict(name="mqa_init", body=MQA_INIT_BODY, kind="replace_span",
             start="# >>> MQA_LOGITS_V060_PATCH:mqa_init v1 BEGIN",
             end="\n    @cute.jit\n    def __call__("),
        dict(name="mqa_call", body=MQA_CALL_BODY, kind="replace_span",
             start="    @cute.jit\n    def __call__(",
             end="\n# >>> MQA_LOGITS_V060_PATCH:mqa_kernel v1 BEGIN"),
        dict(name="mqa_kernel", body=MQA_KERNEL_BODY, kind="replace_span",
             start="# >>> MQA_LOGITS_V060_PATCH:mqa_kernel v1 BEGIN",
             end="\n\n\ndef _fake("),
        dict(name="mqa_launcher", body=MQA_LAUNCHER_BODY, kind="replace_span",
             start="# >>> MQA_LOGITS_V060_PATCH:mqa_launcher v1 BEGIN",
             end="\n\n@cache\ndef _decode_splits_target("),
        dict(name="mqa_ragged", body=MQA_RAGGED_BODY, kind="replace_span",
             start="def mqa_logits(",
             end="\n\n\n# >>> MQA_LOGITS_V060_PATCH:mqa_paged v1 BEGIN"),
        dict(name="mqa_paged", body=MQA_PAGED_BODY, kind="replace_span",
             start="# >>> MQA_LOGITS_V060_PATCH:mqa_paged v1 BEGIN",
             end="\n\n\n# >>> MQA_LOGITS_V060_PATCH:mqa_candidate v1 BEGIN"),
        dict(name="mqa_candidate", body=MQA_CANDIDATE_BODY, kind="replace_tail",
             anchor="# >>> MQA_LOGITS_V060_PATCH:mqa_candidate v1 BEGIN"),
    ])


def patch_ampere_text(text: str) -> str:
    text = _apply_specs(text, AMP_TAG, AMP_REGIONS, [
        dict(name="indexer_block_max_helper", body=AMP_HELPER_BODY,
             kind="insert_after",
             anchor="# <<< AMPERE_INDEXER_V060_PATCH:indexer_row_req_helper v1 END"),
        dict(name="indexer_prefill_fused_flags", body=AMP_PREFILL_FLAGS_BODY,
             kind="insert_after",
             anchor="# <<< AMPERE_INDEXER_V060_PATCH:indexer_compact_flags v1 END"),
        dict(name="indexer_prefill_mqa_call", body=AMP_PREFILL_MQA_CALL_BODY,
             kind="replace",
             old="""            # Row m's scores start at column zero.
            logits = logits_kernels.mqa_logits(
                q_values[q_tokens],
                q_scales[q_tokens],
                k_values,
                k_scales,
                weights[q_tokens].contiguous(),
                row_ks[rows],
                row_ke[rows],
                chunk.max_seqlen_k,
                out_workspace=logits_ws,
            )"""),
        dict(name="indexer_prefill_writer_decode", body=AMP_PREFILL_WRITER_BODY,
             kind="replace",
             old="""                if candidate_blocks is not None and candidate_write:
                    decode_topk(
                        logits,
                        row_ends_c,
                        candidate_blocks[tokens],
                        candidate_block_size,
                    )"""),
        dict(name="indexer_decode_fused_flags", body=AMP_DECODE_FLAGS_BODY,
             kind="insert_before",
             anchor="    for r0 in range(0, rows, max_chunk_rows):"),
        dict(name="indexer_decode_paged_call", body=AMP_DECODE_PAGED_CALL_BODY,
             kind="replace_span",
             start="# >>> AMPERE_INDEXER_V060_PATCH:indexer_paged_call v1 BEGIN",
             end="\n        if not own:\n"),
        dict(name="indexer_decode_candidate_topk",
             body=AMP_DECODE_CANDIDATE_TOPK_BODY, kind="replace",
             old="""        if sub_cands is not None and candidate_write:
            decode_topk(logits, row_lens[r0:r1], sub_cands, candidate_block_size)"""),
    ])
    # Older v0.7.0 patches consumed the V060 BEGIN marker but left its END
    # line orphaned right after the V070 block; clean it up idempotently.
    text = text.replace(
        "# <<< AMPERE_INDEXER_V070_PATCH:indexer_decode_paged_call v1 END\n"
        "# <<< AMPERE_INDEXER_V060_PATCH:indexer_paged_call v1 END\n",
        "# <<< AMPERE_INDEXER_V070_PATCH:indexer_decode_paged_call v1 END\n",
    )
    return text


def _compile_text(text: str, filename: str) -> None:
    with tempfile.TemporaryDirectory(prefix="idx_v070_") as td:
        p = os.path.join(td, os.path.basename(filename) or "cand.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
        py_compile.compile(p, cfile=p + "c", doraise=True)


def _atomic_write(src: str, dst: str, text: str) -> None:
    import shutil

    parent = os.path.dirname(os.path.abspath(dst)) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".idx_v070_", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        _compile_text(text, dst)
        try:
            shutil.copymode(src, tmp)
        except OSError:
            pass
        os.replace(tmp, dst)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def apply_patch(path: str, patcher, *, output: str | None = None,
                dry_run: bool = False, check: bool = False) -> tuple[bool, str]:
    if not os.path.isfile(path):
        return False, f"missing {path}"
    with open(path, "r", encoding="utf-8") as f:
        original = f.read()
    try:
        patched = patcher(original)
    except PatchError as exc:
        return False, f"marker/source error: {exc}"
    changed = patched != original
    if check:
        return (not changed), ("already patched" if not changed else "patch needed")
    dst = output or path
    if dry_run:
        _compile_text(patched, dst)
        return True, ("would patch" if changed else "already up to date")
    if changed or os.path.abspath(dst) != os.path.abspath(path):
        _atomic_write(path, dst, patched)
    return True, ("patched" if changed else "already up to date")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Patch v070 indexer files")
    ap.add_argument("--only", choices=("mqa_logits", "ampere_indexer", "all"),
                    default="all")
    ap.add_argument("--mqa-src", default=None, help="path to mqa_logits.py")
    ap.add_argument("--mqa-output", default=None)
    ap.add_argument("--overlays-dir", default=None,
                    help="directory containing ampere_indexer.py")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    ok = True
    if args.only in ("mqa_logits", "all"):
        path = args.mqa_src
        if path is None and args.overlays_dir is not None:
            cand = os.path.join(args.overlays_dir, "mqa_logits.py")
            if os.path.isfile(cand):
                path = cand
        if path is None:
            path = DEFAULT_MQA_SRC
        good, msg = apply_patch(path, patch_mqa_text, output=args.mqa_output,
                                dry_run=args.dry_run, check=args.check)
        print(f"[{'OK' if good else 'FAIL'}] mqa_logits ({path}): {msg}")
        ok = ok and good
    if args.only in ("ampere_indexer", "all"):
        d = args.overlays_dir or DEFAULT_OVERLAYS
        path = os.path.join(d, "ampere_indexer.py")
        good, msg = apply_patch(path, patch_ampere_text,
                                dry_run=args.dry_run, check=args.check)
        print(f"[{'OK' if good else 'FAIL'}] ampere_indexer ({path}): {msg}")
        ok = ok and good
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
