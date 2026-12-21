#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent, fail-closed v0.9.0 indexer patcher (Track W5).

Implements four independently env-gated, bit-exact optimizations on top of the
v0.7.0 overlays in overlays-1214/mqa_logits.py and ampere_indexer.py:

  2d   Grouped ragged prefill in mqa_logits.py (VLLM_DSV41_INDEXER_PREFILL_GROUP,
       default "8"; valid 1/2/4/8 clamped to group * heads <= THREADS) with a
       same_start fast path and a multi-request mixed-start fallback, plus a
       pre-gather empty-shard skip in ampere_indexer.py (zero host sync).
  2b-1 Warp-level candidate/page-table hoist for fast_decode block > 0
       (VLLM_DSV41_INDEXER_CAND_HOIST, default "0", compile-time cand_hoist
       flag and runtime block_size % block == 0 check).
  2a   Two-stage double-buffered sK[2] / sScale[2] pipeline in MqaLogits.kernel
       (VLLM_DSV41_INDEXER_DOUBLE_BUF, default "0", compile-time double_buf
       key in _kernel's cache key; single sK/sScale when disabled).
  2c   L20 decode candidate_write second top-k over compact sub_cands via a
       small Triton gather kernel (VLLM_DSV41_INDEXER_L20_SUBCAND_TOPK,
       default "0": saves 0.020 ms/step at +20 MiB CUDA Graph private pool),
       failing closed to the full-width decode_topk.

All edits are delimited by MQA_LOGITS_V090_PATCH / AMPERE_INDEXER_V090_PATCH
markers, are idempotent (stale blocks upgraded in place), preserve file modes,
py_compile the result atomically, reject malformed markers, and support
--dry-run, --check and --revert.

Usage:
  python3 opt20pct/patch_indexer_v090.py --only all \
      --mqa-src <mqa_logits.py> --overlays-dir <dir> [--dry-run] [--check]
  python3 opt20pct/patch_indexer_v090.py --only all \
      --mqa-src <mqa_logits.py> --overlays-dir <dir> --revert
"""

from __future__ import annotations

import argparse
import os
import py_compile
import re
import shutil
import sys
import tempfile
import textwrap
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_OVERLAYS = (
    REPO / "overlays-1214"
    if (REPO / "overlays-1214").is_dir()
    else REPO / "overlays"
)
DEFAULT_MQA_SRC = DEFAULT_OVERLAYS / "mqa_logits.py"

MQA_TAG = "MQA_LOGITS_V090_PATCH"
AMP_TAG = "AMPERE_INDEXER_V090_PATCH"

MQA_REGIONS = (
    "mqa_helpers",          # env helpers
    "mqa_init",             # group assert, compile flags, Storage classes
    "mqa_call_storage",     # select Storage from __init__
    "mqa_launcher",         # _kernel cache key + compile args
    "mqa_ragged",           # grouped ragged prefill + tail
    "mqa_paged_kernel_call",
    "mqa_candidate_kernel_call",
    "mqa_kernel_header",    # starts/row_lengths/same_start
    "mqa_kernel_setup_paged",
    "mqa_kernel_setup_main",
    "mqa_kernel_same_req_for",
    "mqa_kernel_else_for",
    "mqa_kernel_fast_else",
)

AMP_REGIONS = (
    "indexer_triton_gather",        # guarded triton import + gather kernel
    "indexer_subcand_helper",       # _subcand_compact_logits
    "indexer_prefill_gather_init",  # per-KV-group _v090_k_gathered tracker
    "indexer_prefill_pregather_skip",
    "indexer_decode_l20_subcand",
)

# ---------------------------------------------------------------------------
# Original v0.8.1 (v0.7.0-overlaid) snippets.  Revert restores these bytes.
# ---------------------------------------------------------------------------
OLD_MQA_HELPERS = '''class MqaLogits:
    """MXFP4 (or, compact, FP8) indexer logits; see the module docstring."""'''

OLD_MQA_INIT = '''    def __init__(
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

OLD_MQA_CALL_STORAGE = '''        @cute.struct
        class Storage:
            q: cute.struct.Align[
                cute.struct.MemRange[BFloat16, self.group * self.heads * DIM], 1024
            ]
            k: cute.struct.Align[cute.struct.MemRange[BFloat16, KEYS * DIM], 1024]
            w: cute.struct.MemRange[Float32, self.group * self.heads]
            # A compact tile's key scales (FP8) or ones (MXFP4); 0: no key.
            scale: cute.struct.MemRange[Float32, KEYS]'''

OLD_MQA_LAUNCHER = '''@cache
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

OLD_MQA_RAGGED = '''def mqa_logits(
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

OLD_MQA_PAGED_KERNEL_CALL = '''    fast_decode = _fast_decode_enabled()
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
    )('''

OLD_MQA_CANDIDATE_KERNEL_CALL = '''    fast_decode = _fast_decode_enabled()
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
    )('''

OLD_MQA_KERNEL_HEADER = '''        # Each row's key range [start, end) and its output columns from 0;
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
            row_lengths[r] = lengths[r]'''

OLD_MQA_KERNEL_SETUP_PAGED = '''            if length > 0:
                smem = cutlass.utils.SmemAllocator()
                storage = smem.allocate(Storage)
                sQ = storage.q.get_tensor(q_layout)
                sK = storage.k.get_tensor(k_layout)
                sW = storage.w.get_tensor(cute.make_layout(group * heads))
                sScale = storage.scale.get_tensor(cute.make_layout(KEYS))'''

OLD_MQA_KERNEL_SETUP_MAIN = '''            if tile_begin < tile_end:
                smem = cutlass.utils.SmemAllocator()
                storage = smem.allocate(Storage)
                sQ = storage.q.get_tensor(q_layout)
                sK = storage.k.get_tensor(k_layout)
                sW = storage.w.get_tensor(cute.make_layout(group * heads))
                sScale = storage.scale.get_tensor(cute.make_layout(KEYS))'''

OLD_MQA_KERNEL_SAME_REQ_FOR = '''                        for tile in cutlass.range(tile_begin, tile_end, unroll=1):
                            # ---- decode 64 keys ----'''

OLD_MQA_KERNEL_ELSE_FOR = '''                for tile in cutlass.range(tile_begin, tile_end, unroll=1):
                    # ---- decode 64 keys ----'''

OLD_MQA_KERNEL_FAST_ELSE = '''                        for m in cutlass.range_constexpr(KEYS // 16):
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
                                        )'''

OLD_AMP_TRITON_ANCHOR = '''from . import mqa_logits as logits_kernels'''

OLD_AMP_HELPER_ANCHOR = '''def _scale_bytes(scales: torch.Tensor) -> torch.Tensor:'''

OLD_AMP_PREFILL_GATHER_INIT = '''    for chunk in prefill.chunks:'''

OLD_AMP_PREFILL_GATHER = '''        k_values = k_values_all[: chunk.max_local_total_seq_lens]
        k_scales = k_scales_all[: chunk.max_local_total_seq_lens]
        if (
            not use_compact_reader
            and not chunk.skip_kv_gather
            and chunk.local_total_seq_lens > 0
        ):
            assert chunk.block_table is not None
            assert chunk.local_cu_seq_lens is not None
            ops.cp_gather_indexer_k_quant_cache(
                kv_cache, k_values, k_scales, chunk.block_table, chunk.local_cu_seq_lens
            )
        row_start, row_end = chunk.token_start, chunk.token_end
        row_ks, row_ke = chunk.cu_seqlen_ks, chunk.cu_seqlen_ke
        if local_row_range is not None:
            r_lo, r_hi = local_row_range
            s_win = max(chunk.token_start, r_lo)
            e_win = min(chunk.token_end, r_hi)
            if s_win >= e_win:
                continue
            lo = s_win - chunk.token_start
            hi = e_win - chunk.token_start
            row_start, row_end = s_win, e_win
            row_ks, row_ke = chunk.cu_seqlen_ks[lo:hi], chunk.cu_seqlen_ke[lo:hi]
        elif row_shard is not None:
            narrowed = row_shard.narrow(chunk)
            if narrowed is None:
                continue
            row_start, row_end, row_ks, row_ke = narrowed
        topk = topk_indices_buffer[row_start:row_end, :topk_tokens]
        if chunk.local_total_seq_lens == 0 or row_end == row_start:
            topk.fill_(-1)
            continue'''

OLD_AMP_DECODE_L20 = '''        decode_topk(logits, row_lens[r0:r1], topk_out[r0:r1])'''

# ---------------------------------------------------------------------------
# New v0.9.0 bodies
# ---------------------------------------------------------------------------
NEW_MQA_HELPERS = '''def _double_buf_enabled() -> bool:
    """Whether MqaLogits.kernel double-buffers sK/sScale (2a; default off: SM80 occupancy)."""
    return os.environ.get("VLLM_DSV41_INDEXER_DOUBLE_BUF", "0").strip() == "1"


def _cand_hoist_enabled() -> bool:
    """Whether fast_decode hoists block>0 candidate/page loads to lane 0 (2b-1; default off)."""
    return os.environ.get("VLLM_DSV41_INDEXER_CAND_HOIST", "0").strip() == "1"


def _ragged_prefill_group(heads: int, rows: int) -> int:
    """Prefill row-group size from VLLM_DSV41_INDEXER_PREFILL_GROUP."""
    raw = os.environ.get("VLLM_DSV41_INDEXER_PREFILL_GROUP", "8").strip()
    try:
        group = int(raw)
    except ValueError:
        group = 8
    if group not in (1, 2, 4, 8):
        group = 8
    group = min(group, max(1, THREADS // heads))
    return group


def _ragged_prefill_splits(max_len: int, groups: int) -> int:
    """CTA splits per row group, keeping small group counts busy."""
    tiles = (max_len + KEYS - 1) // KEYS
    return min(
        tiles,
        max(
            1,
            (max_len + KEYS * TILES_PER_CTA - 1) // (KEYS * TILES_PER_CTA),
            (128 + max(groups, 1) - 1) // max(groups, 1),
        ),
    )


class MqaLogits:
    """MXFP4 (or, compact, FP8) indexer logits; see the module docstring."""'''

NEW_MQA_INIT = '''    def __init__(
        self,
        paged: bool,
        heads: int,
        candidate_block: int = 0,
        group: int = 1,
        fp8: bool = False,
        has_row_req_ids: bool = False,
        fast_decode: bool = True,
        emit_block_max: bool = False,
        double_buf: bool = True,
        cand_hoist: bool = True,
    ):
        assert heads % 16 == 0 and heads <= MAX_HEADS
        assert group == 1 or (candidate_block == 0 and group * heads <= THREADS)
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
        self.emit_block_max = emit_block_max
        # Double-buffer sK/sScale (2a), compile-time kernel specialization.
        self.double_buf = double_buf
        # Warp-level candidate/page hoist for block > 0 (2b-1).
        self.cand_hoist = cand_hoist
        if double_buf:
            @cute.struct
            class Storage:
                q: cute.struct.Align[
                    cute.struct.MemRange[BFloat16, group * heads * DIM], 1024
                ]
                sK0: cute.struct.Align[
                    cute.struct.MemRange[BFloat16, KEYS * DIM], 1024
                ]
                sK1: cute.struct.Align[
                    cute.struct.MemRange[BFloat16, KEYS * DIM], 1024
                ]
                w: cute.struct.MemRange[Float32, group * heads]
                sScale0: cute.struct.MemRange[Float32, KEYS]
                sScale1: cute.struct.MemRange[Float32, KEYS]
        else:
            @cute.struct
            class Storage:
                q: cute.struct.Align[
                    cute.struct.MemRange[BFloat16, group * heads * DIM], 1024
                ]
                sK: cute.struct.Align[
                    cute.struct.MemRange[BFloat16, KEYS * DIM], 1024
                ]
                w: cute.struct.MemRange[Float32, group * heads]
                sScale: cute.struct.MemRange[Float32, KEYS]
        self._storage_cls = Storage'''

NEW_MQA_CALL_STORAGE = '''        Storage = self._storage_cls'''

NEW_MQA_LAUNCHER = '''@cache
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
    double_buf: bool = True,
    cand_hoist: bool = True,
):
    """`MqaLogits` compiled for a device, key source, head count, candidate
    block size (0: dense rows), row group, key format, fast BF16x2 decode,
    fused block-max output, double-buffered sK and warp candidate hoist."""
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
                double_buf,
                cand_hoist,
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

NEW_MQA_RAGGED = '''def mqa_logits(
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
    top.  Prefill rows are scored in groups of
    VLLM_DSV41_INDEXER_PREFILL_GROUP (default 8, clamped to group * heads <=
    THREADS) sharing each decoded key tile; a non-divisible tail (< group
    rows) is scored with group == 1."""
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
    if rows == 0 or max_len == 0:
        return out
    fast_decode = _fast_decode_enabled()
    double_buf = _double_buf_enabled()
    cand_hoist = _cand_hoist_enabled()
    row_starts_c = row_starts.contiguous()
    row_ends_c = row_ends.contiguous()
    bm_ptr = _pointer(Float32, block_max_out if emit_block_max else out, 4)
    bm_stride = Int32(block_max_out.stride(0) if emit_block_max else 0)
    group = _ragged_prefill_group(heads, rows)
    aligned = (rows // group) * group if group > 1 and rows >= group else 0
    if aligned > 0:
        groups = aligned // group
        splits = _ragged_prefill_splits(max_len, groups)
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
            double_buf,
            cand_hoist,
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
            Int32(groups),
            Int32(splits),
            Int32(out.stride(0)),
            Int32(0),
            Int32(1),
            Int64(0),
            Int32(1),
            Int32(0),
            Int32(0),
            bm_ptr,
            bm_stride,
            current_cu_stream(),
        )
    if aligned < rows:
        tail = rows - aligned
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
        )(
            Int64(
                q_values.data_ptr()
                + aligned * heads * 64
            ),
            Int64(
                q_scales.data_ptr()
                + aligned * heads * 4
            ),
            _pointer(Float32, weights[aligned:], 4),
            _pointer(Float32, out_tail, 4),
            Int64(k_values.data_ptr()),
            Int64(k_scales.data_ptr()),
            Int64(row_starts_c.data_ptr() + aligned * 4),
            Int64(row_ends_c.data_ptr() + aligned * 4),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(tail),
            Int32(splits),
            Int32(out.stride(0)),
            Int32(0),
            Int32(1),
            Int64(0),
            Int32(1),
            Int32(0),
            Int32(0),
            _pointer(Float32, bm_tail, 4),
            bm_stride,
            current_cu_stream(),
        )
    return out'''

NEW_MQA_PAGED_KERNEL_CALL = '''    fast_decode = _fast_decode_enabled()
    double_buf = _double_buf_enabled()
    cand_hoist = _cand_hoist_enabled()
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
        double_buf,
        cand_hoist,
    )('''

NEW_MQA_CANDIDATE_KERNEL_CALL = '''    fast_decode = _fast_decode_enabled()
    double_buf = _double_buf_enabled()
    cand_hoist = _cand_hoist_enabled()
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
        double_buf,
        cand_hoist,
    )('''

NEW_MQA_KERNEL_HEADER = '''        # Each row's key range [start, end) and its output columns from 0;
        # ragged rows of a group may belong to different requests (2d).
        start = Int32(0)
        starts = cute.make_rmem_tensor(cute.make_layout(group), Int32)
        row_lengths = cute.make_rmem_tensor(cute.make_layout(group), Int32)
        if cutlass.const_expr(not self.paged):
            for r in cutlass.range_constexpr(group):
                starts[r] = load_s32(row_starts + Int64(row + r) * 4)
                row_lengths[r] = (
                    load_s32(row_ends + Int64(row + r) * 4) - starts[r]
                )
            start = starts[0]
        else:
            for r in cutlass.range_constexpr(group):
                starts[r] = Int32(0)
                row_lengths[r] = load_s32(row_ends + Int64(row + r) * 4)
        same_start = Int32(1)
        if cutlass.const_expr(not self.paged and group > 1):
            for r in cutlass.range_constexpr(group):
                if starts[r] != starts[0]:
                    same_start = Int32(0)
        length = row_lengths[0]
        for r in cutlass.range_constexpr(group):
            length = cutlass.max(length, row_lengths[r])'''


def _setup_body(indent: str, header: str) -> str:
    return (
        f"{indent}{header}\n"
        f"{indent}    smem = cutlass.utils.SmemAllocator()\n"
        f"{indent}    storage = smem.allocate(Storage)\n"
        f"{indent}    sQ = storage.q.get_tensor(q_layout)\n"
        f"{indent}    if cutlass.const_expr(self.double_buf):\n"
        f"{indent}        sK0 = storage.sK0.get_tensor(k_layout)\n"
        f"{indent}        sK1 = storage.sK1.get_tensor(k_layout)\n"
        f"{indent}        sK = sK0\n"
        f"{indent}        sScale0 = storage.sScale0.get_tensor(\n"
        f"{indent}            cute.make_layout(KEYS)\n"
        f"{indent}        )\n"
        f"{indent}        sScale1 = storage.sScale1.get_tensor(\n"
        f"{indent}            cute.make_layout(KEYS)\n"
        f"{indent}        )\n"
        f"{indent}        sScale = sScale0\n"
        f"{indent}    else:\n"
        f"{indent}        sK = storage.sK.get_tensor(k_layout)\n"
        f"{indent}        sScale = storage.sScale.get_tensor(\n"
        f"{indent}            cute.make_layout(KEYS)\n"
        f"{indent}        )\n"
        f"{indent}    sW = storage.w.get_tensor(cute.make_layout(group * heads))\n"
        f"{indent}    hoist_ok = Int32(0)\n"
        f"{indent}    if cutlass.const_expr(\n"
        f"{indent}        self.cand_hoist\n"
        f"{indent}        and block > 0\n"
        f"{indent}        and block >= 8\n"
        f"{indent}        and block % 8 == 0\n"
        f"{indent}        and self.paged\n"
        f"{indent}    ):\n"
        f"{indent}        if block_size > 0 and block_size % block == 0:\n"
        f"{indent}            hoist_ok = Int32(1)"
    )


NEW_MQA_KERNEL_SETUP_PAGED = _setup_body("            ", "if length > 0:")
NEW_MQA_KERNEL_SETUP_MAIN = _setup_body("            ", "if tile_begin < tile_end:")


def _add_line(L: list[str], indent: int, rel: int, text: str) -> None:
    prefix = " " * (indent + rel * 4)
    for line in text.splitlines():
        L.append(prefix + line if line.strip() else "")


def _emit_bcast_lane0(
    L: list[str], indent: int, rel: int, src: str, dst: str, var: str = "shfl_v"
) -> None:
    _add_line(L, indent, rel, f"{var} = Int32(0)")
    _add_line(L, indent, rel, "if lane == 0:")
    _add_line(L, indent, rel + 1, f"{var} = {src}")
    for off in (1, 2, 4, 8, 16):
        _add_line(
            L, indent, rel,
            f"{var} = {var} + cute.arch.shuffle_sync_bfly({var}, "
            f"offset={off})",
        )
    _add_line(L, indent, rel, f"{dst} = {var}")


def _emit_pipeline_prep(
    L: list[str], indent: int, rel: int, tile_expr: str, scale_mode: str
) -> None:
    """Load one 64-key tile into rmem buffers; write sScale for block > 0.

    All local temporaries are db_-prefixed so they never shadow single-buffer
    loop variables in CuTe DSL's SSA pre-pass when double_buf=False.
    """
    T = tile_expr
    _add_line(L, indent, rel, "db_tile_page_ok = Int32(0)")
    _add_line(L, indent, rel, "db_tile_page = Int32(0)")
    _add_line(L, indent, rel, "db_tile_page_offset = Int64(0)")
    _add_line(L, indent, rel, "if cutlass.const_expr(self.paged and block == 0):")
    _add_line(L, indent, rel + 1, "if block_size > 0 and block_size % KEYS == 0:")
    _add_line(L, indent, rel + 2, "db_tile_page_ok = Int32(1)")
    _add_line(
        L, indent, rel + 2,
        "db_tile_page = issue_s32(block_table + (Int64(request) "
        "* Int64(block_table_stride) + Int64(((" + T + ") * KEYS) "
        "// block_size)) * 4)",
    )
    _add_line(
        L, indent, rel + 2,
        f"db_tile_page_offset = Int64((({T}) * KEYS) % block_size)",
    )
    _add_line(L, indent, rel, "if cutlass.const_expr(block > 0):")
    _add_line(L, indent, rel + 1, "if hoist_ok == 1:")
    hr = rel + 2
    _add_line(L, indent, hr, "for db_m in cutlass.range_constexpr(KEYS // 16):")
    _add_line(L, indent, hr + 1, f"db_key = ({T}) * KEYS + tid // 16 + 16 * db_m")
    _add_line(
        L, indent, hr + 1,
        f"db_cand_idx = (({T}) * KEYS + (tid // 32) * 2 + 16 * db_m) // block",
    )
    _add_line(L, indent, hr + 1, "db_listed = Int32(0)")
    _add_line(L, indent, hr + 1, "if lane == 0:")
    _add_line(L, indent, hr + 2, "db_listed = Int32(-1)")
    _add_line(L, indent, hr + 2, "if db_cand_idx * block < length:")
    _add_line(
        L, indent, hr + 3,
        "db_listed = issue_s32(candidates + (Int64(row) "
        "* Int64(candidate_stride) + Int64(db_cand_idx)) * 4)",
    )
    _emit_bcast_lane0(L, indent, hr + 1, "db_listed", "db_listed", var="db_shfl_v")
    _add_line(L, indent, hr + 1, "db_page = Int32(0)")
    _add_line(L, indent, hr + 1, "if lane == 0:")
    _add_line(L, indent, hr + 2, "db_page = Int32(-1)")
    _add_line(
        L, indent, hr + 2,
        "if db_listed >= 0 and db_listed * block < positions:",
    )
    _add_line(
        L, indent, hr + 3,
        "db_page = issue_s32(block_table + (Int64(request) "
        "* Int64(block_table_stride) + Int64((db_listed * block) "
        "// block_size)) * 4)",
    )
    _emit_bcast_lane0(L, indent, hr + 1, "db_page", "db_page", var="db_shfl_v")
    _add_line(L, indent, hr + 1, "db_position = db_listed * block + db_key % block")
    _add_line(L, indent, hr + 1, "present_buf[db_m] = Int32(0)")
    _add_line(
        L, indent, hr + 1,
        "if db_key < length and db_listed >= 0 and db_position < positions:",
    )
    _add_line(L, indent, hr + 2, "present_buf[db_m] = Int32(1)")
    _add_line(L, indent, hr + 1, "listed_buf[db_m] = db_listed")
    _add_line(
        L, indent, hr + 1,
        "pos_buf[db_m] = (db_listed * block) % block_size + db_key % block",
    )
    _add_line(L, indent, hr + 1, "page_buf[db_m] = db_page")
    # non-hoisted fallback (unaligned runtime block_size): exact original logic
    _add_line(L, indent, rel + 1, "else:")
    fr = rel + 2
    _add_line(L, indent, fr, "for db_m in cutlass.range_constexpr(KEYS // 16):")
    _add_line(L, indent, fr + 1, f"db_key = ({T}) * KEYS + tid // 16 + 16 * db_m")
    _add_line(L, indent, fr + 1, "present_buf[db_m] = Int32(0)")
    _add_line(L, indent, fr + 1, "listed_buf[db_m] = Int32(-1)")
    _add_line(L, indent, fr + 1, "pos_buf[db_m] = db_key")
    _add_line(L, indent, fr + 1, "if db_key < length:")
    _add_line(L, indent, fr + 2, "present_buf[db_m] = Int32(1)")
    _add_line(L, indent, fr + 1, "if present_buf[db_m] == 1:")
    _add_line(
        L, indent, fr + 2,
        "listed_buf[db_m] = issue_s32(candidates + (Int64(row) "
        "* Int64(candidate_stride) + Int64(db_key // block)) * 4)",
    )
    _add_line(L, indent, fr, "for db_m in cutlass.range_constexpr(KEYS // 16):")
    _add_line(L, indent, fr + 1, f"db_key = ({T}) * KEYS + tid // 16 + 16 * db_m")
    _add_line(L, indent, fr + 1, "if present_buf[db_m] == 1:")
    _add_line(L, indent, fr + 2, "db_position = listed_buf[db_m] * block + db_key % block")
    _add_line(L, indent, fr + 2, "pos_buf[db_m] = db_position")
    _add_line(
        L, indent, fr + 2,
        "if listed_buf[db_m] < 0 or db_position >= positions:",
    )
    _add_line(L, indent, fr + 3, "present_buf[db_m] = Int32(0)")
    _add_line(L, indent, fr + 1, "if cutlass.const_expr(self.paged):")
    _add_line(L, indent, fr + 2, "if present_buf[db_m] == 1:")
    _add_line(
        L, indent, fr + 3,
        "page_buf[db_m] = issue_s32(block_table + (Int64(request) "
        "* Int64(block_table_stride) + Int64(pos_buf[db_m] // block_size)) * 4)",
    )
    # block == 0 dense / ragged keys
    _add_line(L, indent, rel, "else:")
    dr = rel + 1
    _add_line(L, indent, dr, "for db_m in cutlass.range_constexpr(KEYS // 16):")
    _add_line(L, indent, dr + 1, f"db_key = ({T}) * KEYS + tid // 16 + 16 * db_m")
    _add_line(L, indent, dr + 1, "present_buf[db_m] = Int32(0)")
    _add_line(L, indent, dr + 1, "listed_buf[db_m] = Int32(-1)")
    _add_line(L, indent, dr + 1, "pos_buf[db_m] = db_key")
    _add_line(L, indent, dr + 1, "if db_key < length:")
    _add_line(L, indent, dr + 2, "present_buf[db_m] = Int32(1)")
    _add_line(L, indent, dr, "if cutlass.const_expr(self.paged):")
    _add_line(L, indent, dr + 1, "for db_m in cutlass.range_constexpr(KEYS // 16):")
    _add_line(L, indent, dr + 2, f"db_key = ({T}) * KEYS + tid // 16 + 16 * db_m")
    _add_line(L, indent, dr + 2, "if present_buf[db_m] == 1:")
    _add_line(L, indent, dr + 3, "if db_tile_page_ok == 0:")
    _add_line(
        L, indent, dr + 4,
        "page_buf[db_m] = issue_s32(block_table + (Int64(request) "
        "* Int64(block_table_stride) + Int64(pos_buf[db_m] // block_size)) * 4)",
    )
    # codes/scales pointer issue + optional sScale write
    _add_line(L, indent, rel, "for db_m in cutlass.range_constexpr(KEYS // 16):")
    _add_line(L, indent, rel + 1, f"db_key = ({T}) * KEYS + tid // 16 + 16 * db_m")
    _add_line(L, indent, rel + 1, "if present_buf[db_m] == 1:")
    _add_line(L, indent, rel + 2, "db_values = Int64(0)")
    _add_line(L, indent, rel + 2, "db_scales = Int64(0)")
    _add_line(L, indent, rel + 2, "if cutlass.const_expr(self.paged):")
    _add_line(L, indent, rel + 3, "db_base = Int64(0)")
    _add_line(L, indent, rel + 3, "db_offset = Int64(0)")
    _add_line(L, indent, rel + 3, "if cutlass.const_expr(block == 0):")
    _add_line(L, indent, rel + 4, "if db_tile_page_ok == 1:")
    _add_line(
        L, indent, rel + 5,
        "db_base = k_values + Int64(db_tile_page) * block_bytes",
    )
    _add_line(
        L, indent, rel + 5,
        "db_offset = db_tile_page_offset + Int64(db_key % KEYS)",
    )
    _add_line(L, indent, rel + 4, "else:")
    _add_line(
        L, indent, rel + 5,
        "db_base = k_values + Int64(page_buf[db_m]) * block_bytes",
    )
    _add_line(
        L, indent, rel + 5,
        "db_offset = Int64(pos_buf[db_m] % block_size)",
    )
    _add_line(L, indent, rel + 3, "else:")
    _add_line(
        L, indent, rel + 4,
        "db_base = k_values + Int64(page_buf[db_m]) * block_bytes",
    )
    _add_line(L, indent, rel + 4, "db_offset = Int64(pos_buf[db_m] % block_size)")
    _add_line(L, indent, rel + 3, "db_values = db_base + db_offset * 64")
    _add_line(
        L, indent, rel + 3,
        "db_scales = db_base + Int64(block_size) * 64 + db_offset * 4",
    )
    _add_line(L, indent, rel + 2, "else:")
    _add_line(L, indent, rel + 3, "db_index = Int64(start + db_key)")
    _add_line(L, indent, rel + 3, "db_values = k_values + db_index * 64")
    _add_line(L, indent, rel + 3, "db_scales = k_scales + db_index * 4")
    _add_line(L, indent, rel + 2, "codes_buf[db_m] = issue_u32(db_values + chunk * 4)")
    _add_line(L, indent, rel + 2, "scales_buf[db_m] = issue_u32(db_scales)")
    _add_line(L, indent, rel + 1, "else:")
    _add_line(L, indent, rel + 2, "codes_buf[db_m] = Uint32(0)")
    _add_line(L, indent, rel + 2, "scales_buf[db_m] = Uint32(0)")
    _add_line(L, indent, rel + 1, "if cutlass.const_expr(block > 0):")
    _add_line(L, indent, rel + 2, "if chunk == 0:")
    idx = "tid // 16 + 16 * db_m"
    if scale_mode == "scale0":
        _add_line(L, indent, rel + 3, "if present_buf[db_m] == 1:")
        _add_line(L, indent, rel + 4, f"sScale0[{idx}] = Float32(1.0)")
        _add_line(L, indent, rel + 3, "else:")
        _add_line(L, indent, rel + 4, f"sScale0[{idx}] = Float32(0.0)")
    else:
        _add_line(L, indent, rel + 3, "if stage == 0:")
        _add_line(L, indent, rel + 4, "if present_buf[db_m] == 1:")
        _add_line(L, indent, rel + 5, f"sScale1[{idx}] = Float32(1.0)")
        _add_line(L, indent, rel + 4, "else:")
        _add_line(L, indent, rel + 5, f"sScale1[{idx}] = Float32(0.0)")
        _add_line(L, indent, rel + 3, "else:")
        _add_line(L, indent, rel + 4, "if present_buf[db_m] == 1:")
        _add_line(L, indent, rel + 5, f"sScale0[{idx}] = Float32(1.0)")
        _add_line(L, indent, rel + 4, "else:")
        _add_line(L, indent, rel + 5, f"sScale0[{idx}] = Float32(0.0)")


def _build_double_buffer(indent: int) -> str:
    """Body of the 2-stage double-buffer pipeline at given indentation."""
    L: list[str] = []
    _add_line(L, indent, 0, "tSsK0 = thr_copy_b.partition_S(sK0)")
    _add_line(L, indent, 0, "tSsK1 = thr_copy_b.partition_S(sK1)")
    _add_line(L, indent, 0, "tKsK0 = thr_store.partition_D(sK0)")
    _add_line(L, indent, 0, "tKsK1 = thr_store.partition_D(sK1)")
    # Prologue: decode tile_begin into buffer 0.
    _emit_pipeline_prep(L, indent, 0, "tile_begin", "scale0")
    _add_line(L, indent, 0, "for db_m in cutlass.range_constexpr(KEYS // 16):")
    _add_line(L, indent, 1, "db_keys = rK[None, db_m, None]")
    _add_line(L, indent, 1, "if present_buf[db_m] == 1:")
    _add_line(
        L, indent, 2,
        "_decode_mxfp4_words(codes_buf[db_m], scales_buf[db_m], chunk, db_keys)",
    )
    _add_line(L, indent, 1, "else:")
    _add_line(L, indent, 2, "db_keys.fill(0)")
    _add_line(L, indent, 0, "cute.copy(store, rK, tKsK0)")
    _add_line(L, indent, 0, "cute.arch.barrier()")
    # Main loop
    _add_line(
        L, indent, 0,
        "for db_tile in cutlass.range(tile_begin, tile_end, unroll=1):",
    )
    _add_line(L, indent, 1, "stage = (db_tile - tile_begin) & 1")
    _add_line(L, indent, 1, "has_next = Int32(0)")
    _add_line(L, indent, 1, "if db_tile + 1 < tile_end:")
    _add_line(L, indent, 2, "has_next = Int32(1)")
    _add_line(L, indent, 2, "next_tile = db_tile + 1")
    _emit_pipeline_prep(L, indent, 2, "next_tile", "next_stage")
    # MMA on current shared buffer
    _add_line(
        L, indent, 1,
        "db_acc = cute.make_rmem_tensor(",
    )
    _add_line(
        L, indent, 2,
        "thr_mma.partition_shape_C((group * heads, KEYS)), Float32",
    )
    _add_line(L, indent, 1, ")")
    _add_line(L, indent, 1, "db_acc.fill(0.0)")
    _add_line(
        L, indent, 1,
        "for db_k in cutlass.range_constexpr(cute.size(tSsQ.shape[2])):",
    )
    _add_line(
        L, indent, 2,
        "cute.copy(copy_a, tSsQ[None, None, db_k], tSrQ_view[None, None, db_k])",
    )
    _add_line(L, indent, 2, "if stage == 0:")
    _add_line(
        L, indent, 3,
        "cute.copy(copy_b, tSsK0[None, None, db_k], tSrK_view[None, None, db_k])",
    )
    _add_line(L, indent, 2, "else:")
    _add_line(
        L, indent, 3,
        "cute.copy(copy_b, tSsK1[None, None, db_k], tSrK_view[None, None, db_k])",
    )
    _add_line(
        L, indent, 2,
        "cute.gemm(tiled_mma, db_acc, tSrQ[None, None, db_k], "
        "tSrK[None, None, db_k], db_acc)",
    )
    _add_line(
        L, indent, 1,
        "db_sums = cute.make_rmem_tensor(cute.make_layout(2 * group), Float32)",
    )
    _add_line(L, indent, 1, "db_sums.fill(0.0)")
    _add_line(L, indent, 1, "for db_i in cutlass.range_constexpr(cute.size(db_acc)):")
    _add_line(L, indent, 2, "db_head, db_column = tScS[db_i]")
    _add_line(L, indent, 2, "db_r = (db_i // 4) * 16 // heads")
    _add_line(
        L, indent, 2,
        "db_score = cute.arch.fmax(db_acc[db_i], Float32(0.0)) * sW[db_head]",
    )
    _add_line(
        L, indent, 2,
        "db_sums[2 * db_r + db_column % 2] = db_sums[2 * db_r + db_column % 2] + db_score",
    )
    _add_line(L, indent, 1, "for db_r in cutlass.range_constexpr(group):")
    _add_line(L, indent, 2, 'db_mval = Float32(float("-inf"))')
    _add_line(L, indent, 2, "for db_j in cutlass.range_constexpr(2):")
    _add_line(L, indent, 3, "db_total = db_sums[2 * db_r + db_j]")
    _add_line(L, indent, 3, "for db_off in cutlass.range_constexpr(3):")
    _add_line(L, indent, 4, "db_total = db_total + cute.arch.shuffle_sync_bfly(")
    _add_line(L, indent, 5, "db_total, offset=4 << db_off")
    _add_line(L, indent, 4, ")")
    _add_line(
        L, indent, 3,
        "db_key = db_tile * KEYS + (tid // 32) * 8 + (lane % 4) * 2 + db_j",
    )
    _add_line(L, indent, 3, "if lane < 4 and db_key < row_lengths[db_r]:")
    _add_line(L, indent, 4, "if cutlass.const_expr(block > 0):")
    _add_line(L, indent, 5, "db_scale = Float32(1.0)")
    _add_line(L, indent, 5, "if stage == 0:")
    _add_line(L, indent, 6, "db_scale = sScale0[db_key - db_tile * KEYS]")
    _add_line(L, indent, 5, "else:")
    _add_line(L, indent, 6, "db_scale = sScale1[db_key - db_tile * KEYS]")
    _add_line(L, indent, 5, "db_total = db_total * db_scale")
    _add_line(L, indent, 5, "if db_scale == Float32(0.0):")
    _add_line(L, indent, 6, 'db_total = Float32(float("-inf"))')
    _add_line(L, indent, 4, "gOut[db_r, db_key] = db_total")
    _add_line(L, indent, 4, "if cutlass.const_expr(self.emit_block_max):")
    _add_line(L, indent, 5, "db_mval = cute.arch.fmax(db_mval, db_total)")
    _add_line(L, indent, 2, "if cutlass.const_expr(self.emit_block_max):")
    _add_line(L, indent, 3, "db_mval = cute.arch.fmax(")
    _add_line(
        L, indent, 4,
        "db_mval, cute.arch.shuffle_sync_bfly(db_mval, offset=1)",
    )
    _add_line(L, indent, 3, ")")
    _add_line(L, indent, 3, "db_mval = cute.arch.fmax(")
    _add_line(
        L, indent, 4,
        "db_mval, cute.arch.shuffle_sync_bfly(db_mval, offset=2)",
    )
    _add_line(L, indent, 3, ")")
    _add_line(L, indent, 3, "db_blk = db_tile * 8 + tid // 32")
    _add_line(L, indent, 3, "db_num_blks = (row_lengths[db_r] + 7) // 8")
    _add_line(L, indent, 3, "if lane == 0 and db_blk < db_num_blks:")
    _add_line(L, indent, 4, "if db_blk == db_num_blks - 1:")
    _add_line(L, indent, 5, 'db_mval = Float32(float("inf"))')
    _add_line(L, indent, 4, "gBlockMax[db_r, db_blk] = db_mval")
    # Decode next tile and publish to opposite stage, then one barrier.
    _add_line(L, indent, 1, "if has_next == 1:")
    _add_line(L, indent, 2, "for db_m in cutlass.range_constexpr(KEYS // 16):")
    _add_line(L, indent, 3, "db_keys = rK[None, db_m, None]")
    _add_line(L, indent, 3, "if present_buf[db_m] == 1:")
    _add_line(
        L, indent, 4,
        "_decode_mxfp4_words(codes_buf[db_m], scales_buf[db_m], chunk, db_keys)",
    )
    _add_line(L, indent, 3, "else:")
    _add_line(L, indent, 4, "db_keys.fill(0)")
    _add_line(L, indent, 2, "if stage == 0:")
    _add_line(L, indent, 3, "cute.copy(store, rK, tKsK1)")
    _add_line(L, indent, 2, "else:")
    _add_line(L, indent, 3, "cute.copy(store, rK, tKsK0)")
    _add_line(L, indent, 2, "cute.arch.barrier()")
    return "\n".join(L)


def _build_same_req_for() -> str:
    I = 24  # body indentation of the same_req tile loop
    body = _build_double_buffer(I + 4)
    lines = [
        " " * I + "if cutlass.const_expr(",
        " " * I + "    self.double_buf and self.fast_decode and not self.fp8",
        " " * I + "):",
        body,
        " " * I + "single_end = tile_end",
        " " * I + "if cutlass.const_expr(",
        " " * I + "    self.double_buf and self.fast_decode and not self.fp8",
        " " * I + "):",
        " " * I + "    single_end = tile_begin",
        " " * I
        + "for tile in cutlass.range(tile_begin, single_end, unroll=1):",
        " " * I + "    # ---- decode 64 keys ----",
    ]
    return "\n".join(lines)


def _build_ragged_fallback(indent: int) -> str:
    L: list[str] = []
    _add_line(L, indent, 0, "if cutlass.const_expr(not self.paged and group > 1):")
    _add_line(L, indent, 1, "if same_start == 0:")
    br = 2
    _add_line(
        L, indent, br,
        "row_mask = cute.make_rmem_tensor(cute.make_layout(group), Int32)",
    )
    _add_line(L, indent, br, "for pass_i in cutlass.range(group, unroll=1):")
    pr = br + 1
    _add_line(L, indent, pr, "pass_start = starts[pass_i]")
    _add_line(L, indent, pr, "selected = Int32(0)")
    _add_line(L, indent, pr, "if row_lengths[pass_i] > 0:")
    _add_line(L, indent, pr + 1, "selected = Int32(1)")
    _add_line(L, indent, pr, "dup = Int32(0)")
    _add_line(L, indent, pr, "for rf_r in cutlass.range_constexpr(group):")
    _add_line(
        L, indent, pr + 1,
        "if pass_i > rf_r and row_lengths[rf_r] > 0 and starts[rf_r] == pass_start:",
    )
    _add_line(L, indent, pr + 2, "dup = Int32(1)")
    _add_line(L, indent, pr, "pass_len = Int32(0)")
    _add_line(L, indent, pr, "for rf_r in cutlass.range_constexpr(group):")
    _add_line(
        L, indent, pr + 1,
        "if row_lengths[rf_r] > 0 and starts[rf_r] == pass_start:",
    )
    _add_line(L, indent, pr + 2, "row_mask[rf_r] = Int32(1)")
    _add_line(
        L, indent, pr + 2,
        "pass_len = cutlass.max(pass_len, row_lengths[rf_r])",
    )
    _add_line(L, indent, pr + 1, "else:")
    _add_line(L, indent, pr + 2, "row_mask[rf_r] = Int32(0)")
    _add_line(L, indent, pr, "if selected == 1 and dup == 0 and pass_len > 0:")
    ir = pr + 1
    _add_line(L, indent, ir, "rf_tiles = (pass_len + KEYS - 1) // KEYS")
    _add_line(L, indent, ir, "rf_tile_begin = tile_begin")
    _add_line(L, indent, ir, "rf_tile_end = cutlass.min(tile_end, rf_tiles)")
    _add_line(L, indent, ir, "if rf_tile_begin < rf_tile_end:")
    tr = ir + 1
    _add_line(
        L, indent, tr,
        "for rf_tile in cutlass.range(rf_tile_begin, rf_tile_end, unroll=1):",
    )
    br2 = tr + 1
    _add_line(L, indent, br2, "for rf_m in cutlass.range_constexpr(KEYS // 16):")
    _add_line(L, indent, br2 + 1, "rf_key = rf_tile * KEYS + tid // 16 + 16 * rf_m")
    _add_line(L, indent, br2 + 1, "if rf_key < pass_len:")
    _add_line(L, indent, br2 + 2, "rf_index = Int64(pass_start + rf_key)")
    _add_line(L, indent, br2 + 2, "rf_values = k_values + rf_index * 64")
    _add_line(L, indent, br2 + 2, "rf_scales_ptr = k_scales + rf_index * 4")
    _add_line(
        L, indent, br2 + 2,
        "codes_buf[rf_m] = issue_u32(rf_values + chunk * 4)",
    )
    _add_line(L, indent, br2 + 2, "scales_buf[rf_m] = issue_u32(rf_scales_ptr)")
    _add_line(L, indent, br2 + 2, "present_buf[rf_m] = Int32(1)")
    _add_line(L, indent, br2 + 1, "else:")
    _add_line(L, indent, br2 + 2, "codes_buf[rf_m] = Uint32(0)")
    _add_line(L, indent, br2 + 2, "scales_buf[rf_m] = Uint32(0)")
    _add_line(L, indent, br2 + 2, "present_buf[rf_m] = Int32(0)")
    _add_line(L, indent, br2, "for rf_m in cutlass.range_constexpr(KEYS // 16):")
    _add_line(L, indent, br2 + 1, "rf_keys = rK[None, rf_m, None]")
    _add_line(L, indent, br2 + 1, "if present_buf[rf_m] == 1:")
    _add_line(
        L, indent, br2 + 2,
        "_decode_mxfp4_words(codes_buf[rf_m], scales_buf[rf_m], chunk, rf_keys)",
    )
    _add_line(L, indent, br2 + 1, "else:")
    _add_line(L, indent, br2 + 2, "rf_keys.fill(0)")
    _add_line(L, indent, br2, "cute.copy(store, rK, tKsK)")
    _add_line(L, indent, br2, "cute.arch.barrier()")
    _add_line(
        L, indent, br2,
        "rf_acc = cute.make_rmem_tensor(",
    )
    _add_line(
        L, indent, br2 + 1,
        "thr_mma.partition_shape_C((group * heads, KEYS)), Float32",
    )
    _add_line(L, indent, br2, ")")
    _add_line(L, indent, br2, "rf_acc.fill(0.0)")
    _add_line(
        L, indent, br2,
        "for rf_k in cutlass.range_constexpr(cute.size(tSsQ.shape[2])):",
    )
    _add_line(
        L, indent, br2 + 1,
        "cute.copy(copy_a, tSsQ[None, None, rf_k], tSrQ_view[None, None, rf_k])",
    )
    _add_line(
        L, indent, br2 + 1,
        "cute.copy(copy_b, tSsK[None, None, rf_k], tSrK_view[None, None, rf_k])",
    )
    _add_line(
        L, indent, br2 + 1,
        "cute.gemm(tiled_mma, rf_acc, tSrQ[None, None, rf_k], "
        "tSrK[None, None, rf_k], rf_acc)",
    )
    _add_line(
        L, indent, br2,
        "rf_sums = cute.make_rmem_tensor(cute.make_layout(2 * group), Float32)",
    )
    _add_line(L, indent, br2, "rf_sums.fill(0.0)")
    _add_line(
        L, indent, br2,
        "for rf_i in cutlass.range_constexpr(cute.size(rf_acc)):",
    )
    _add_line(L, indent, br2 + 1, "rf_head, rf_column = tScS[rf_i]")
    _add_line(L, indent, br2 + 1, "rf_r = (rf_i // 4) * 16 // heads")
    _add_line(
        L, indent, br2 + 1,
        "rf_score = cute.arch.fmax(rf_acc[rf_i], Float32(0.0)) * sW[rf_head]",
    )
    _add_line(
        L, indent, br2 + 1,
        "rf_sums[2 * rf_r + rf_column % 2] = rf_sums[2 * rf_r + rf_column % 2] + rf_score",
    )
    _add_line(L, indent, br2, "for rf_r in cutlass.range_constexpr(group):")
    _add_line(L, indent, br2 + 1, 'rf_mval = Float32(float("-inf"))')
    _add_line(L, indent, br2 + 1, "for rf_j in cutlass.range_constexpr(2):")
    _add_line(L, indent, br2 + 2, "rf_total = rf_sums[2 * rf_r + rf_j]")
    _add_line(L, indent, br2 + 2, "for rf_off in cutlass.range_constexpr(3):")
    _add_line(L, indent, br2 + 3, "rf_total = rf_total + cute.arch.shuffle_sync_bfly(")
    _add_line(L, indent, br2 + 4, "rf_total, offset=4 << rf_off")
    _add_line(L, indent, br2 + 3, ")")
    _add_line(
        L, indent, br2 + 2,
        "rf_key = rf_tile * KEYS + (tid // 32) * 8 + (lane % 4) * 2 + rf_j",
    )
    _add_line(
        L, indent, br2 + 2,
        "if row_mask[rf_r] == 1 and lane < 4 and rf_key < row_lengths[rf_r]:",
    )
    _add_line(L, indent, br2 + 3, "gOut[rf_r, rf_key] = rf_total")
    _add_line(
        L, indent, br2 + 3,
        "if cutlass.const_expr(self.emit_block_max):",
    )
    _add_line(L, indent, br2 + 4, "rf_mval = cute.arch.fmax(rf_mval, rf_total)")
    _add_line(
        L, indent, br2 + 1,
        "if cutlass.const_expr(self.emit_block_max):",
    )
    _add_line(L, indent, br2 + 2, "rf_mval = cute.arch.fmax(")
    _add_line(
        L, indent, br2 + 3,
        "rf_mval, cute.arch.shuffle_sync_bfly(rf_mval, offset=1)",
    )
    _add_line(L, indent, br2 + 2, ")")
    _add_line(L, indent, br2 + 2, "rf_mval = cute.arch.fmax(")
    _add_line(
        L, indent, br2 + 3,
        "rf_mval, cute.arch.shuffle_sync_bfly(rf_mval, offset=2)",
    )
    _add_line(L, indent, br2 + 2, ")")
    _add_line(L, indent, br2 + 2, "rf_blk = rf_tile * 8 + tid // 32")
    _add_line(
        L, indent, br2 + 2,
        "rf_num_blks = (row_lengths[rf_r] + 7) // 8",
    )
    _add_line(
        L, indent, br2 + 2,
        "if lane == 0 and row_mask[rf_r] == 1 and rf_blk < rf_num_blks:",
    )
    _add_line(L, indent, br2 + 3, "if rf_blk == rf_num_blks - 1:")
    _add_line(L, indent, br2 + 4, 'rf_mval = Float32(float("inf"))')
    _add_line(L, indent, br2 + 3, "gBlockMax[rf_r, rf_blk] = rf_mval")
    _add_line(L, indent, br2, "cute.arch.barrier()")
    _add_line(L, indent, br, "tile_end = tile_begin")
    return "\n".join(L)


def _build_else_for() -> str:
    I = 16  # body indentation of the single-pass else tile loop
    lines: list[str] = []
    lines.append(_build_ragged_fallback(I))
    lines.append(" " * I + "if cutlass.const_expr(")
    lines.append(" " * I + "    self.double_buf and self.fast_decode and not self.fp8")
    lines.append(" " * I + "):")
    lines.append(_build_double_buffer(I + 4))
    lines.append(" " * I + "single_end = tile_end")
    lines.append(" " * I + "if cutlass.const_expr(")
    lines.append(" " * I + "    self.double_buf and self.fast_decode and not self.fp8")
    lines.append(" " * I + "):")
    lines.append(" " * I + "    single_end = tile_begin")
    lines.append(
        " " * I
        + "for tile in cutlass.range(tile_begin, single_end, unroll=1):"
    )
    lines.append(" " * I + "    # ---- decode 64 keys ----")
    return "\n".join(lines)


def _build_fast_else_block() -> str:
    """2b-1 hoist inside the single-buffer else fast_decode block."""
    I = 24
    L: list[str] = []
    _add_line(L, I, 0, "if cutlass.const_expr(block > 0):")
    _add_line(L, I, 1, "if hoist_ok == 1:")
    hr = 2
    _add_line(L, I, hr, "for m in cutlass.range_constexpr(KEYS // 16):")
    _add_line(L, I, hr + 1, "key = tile * KEYS + tid // 16 + 16 * m")
    _add_line(
        L, I, hr + 1,
        "cand_idx = (tile * KEYS + (tid // 32) * 2 + 16 * m) // block",
    )
    _add_line(L, I, hr + 1, "listed = Int32(0)")
    _add_line(L, I, hr + 1, "if lane == 0:")
    _add_line(L, I, hr + 2, "listed = Int32(-1)")
    _add_line(L, I, hr + 2, "if cand_idx * block < length:")
    _add_line(
        L, I, hr + 3,
        "listed = issue_s32(candidates + (Int64(row) "
        "* Int64(candidate_stride) + Int64(cand_idx)) * 4)",
    )
    _emit_bcast_lane0(L, I, hr + 1, "listed", "listed")
    _add_line(L, I, hr + 1, "page = Int32(0)")
    _add_line(L, I, hr + 1, "if lane == 0:")
    _add_line(L, I, hr + 2, "page = Int32(-1)")
    _add_line(L, I, hr + 2, "if listed >= 0 and listed * block < positions:")
    _add_line(
        L, I, hr + 3,
        "page = issue_s32(block_table + (Int64(request) "
        "* Int64(block_table_stride) + Int64((listed * block) "
        "// block_size)) * 4)",
    )
    _emit_bcast_lane0(L, I, hr + 1, "page", "page")
    _add_line(L, I, hr + 1, "position = listed * block + key % block")
    _add_line(L, I, hr + 1, "present_buf[m] = Int32(0)")
    _add_line(
        L, I, hr + 1,
        "if key < length and listed >= 0 and position < positions:",
    )
    _add_line(L, I, hr + 2, "present_buf[m] = Int32(1)")
    _add_line(L, I, hr + 1, "listed_buf[m] = listed")
    _add_line(
        L, I, hr + 1,
        "pos_buf[m] = (listed * block) % block_size + key % block",
    )
    _add_line(L, I, hr + 1, "page_buf[m] = page")
    # fallback hoist_ok == 0
    _add_line(L, I, 1, "else:")
    fr = 2
    _add_line(L, I, fr, "for m in cutlass.range_constexpr(KEYS // 16):")
    _add_line(L, I, fr + 1, "key = tile * KEYS + tid // 16 + 16 * m")
    _add_line(L, I, fr + 1, "present_buf[m] = Int32(0)")
    _add_line(L, I, fr + 1, "listed_buf[m] = Int32(-1)")
    _add_line(L, I, fr + 1, "pos_buf[m] = key")
    _add_line(L, I, fr + 1, "if key < length:")
    _add_line(L, I, fr + 2, "present_buf[m] = Int32(1)")
    _add_line(L, I, fr + 1, "if present_buf[m] == 1:")
    _add_line(
        L, I, fr + 2,
        "listed_buf[m] = issue_s32(candidates + (Int64(row) "
        "* Int64(candidate_stride) + Int64(key // block)) * 4)",
    )
    _add_line(L, I, fr, "for m in cutlass.range_constexpr(KEYS // 16):")
    _add_line(L, I, fr + 1, "key = tile * KEYS + tid // 16 + 16 * m")
    _add_line(L, I, fr + 1, "if present_buf[m] == 1:")
    _add_line(L, I, fr + 2, "position = listed_buf[m] * block + key % block")
    _add_line(L, I, fr + 2, "pos_buf[m] = position")
    _add_line(
        L, I, fr + 2,
        "if listed_buf[m] < 0 or position >= positions:",
    )
    _add_line(L, I, fr + 3, "present_buf[m] = Int32(0)")
    _add_line(L, I, fr + 1, "if cutlass.const_expr(self.paged):")
    _add_line(L, I, fr + 2, "if present_buf[m] == 1:")
    _add_line(
        L, I, fr + 3,
        "page_buf[m] = issue_s32(block_table + (Int64(request) "
        "* Int64(block_table_stride) + Int64(pos_buf[m] // block_size)) * 4)",
    )
    # block == 0 dense / ragged
    _add_line(L, I, 0, "else:")
    dr = 1
    _add_line(L, I, dr, "for m in cutlass.range_constexpr(KEYS // 16):")
    _add_line(L, I, dr + 1, "key = tile * KEYS + tid // 16 + 16 * m")
    _add_line(L, I, dr + 1, "present_buf[m] = Int32(0)")
    _add_line(L, I, dr + 1, "listed_buf[m] = Int32(-1)")
    _add_line(L, I, dr + 1, "pos_buf[m] = key")
    _add_line(L, I, dr + 1, "if key < length:")
    _add_line(L, I, dr + 2, "present_buf[m] = Int32(1)")
    _add_line(L, I, dr, "if cutlass.const_expr(self.paged):")
    _add_line(L, I, dr + 1, "for m in cutlass.range_constexpr(KEYS // 16):")
    _add_line(L, I, dr + 2, "key = tile * KEYS + tid // 16 + 16 * m")
    _add_line(L, I, dr + 2, "if present_buf[m] == 1:")
    _add_line(L, I, dr + 3, "if tile_page_ok == 0:")
    _add_line(
        L, I, dr + 4,
        "page_buf[m] = issue_s32(block_table + (Int64(request) "
        "* Int64(block_table_stride) + Int64(pos_buf[m] // block_size)) * 4)",
    )
    return "\n".join(L)


NEW_MQA_KERNEL_SAME_REQ_FOR = _build_same_req_for()
NEW_MQA_KERNEL_ELSE_FOR = _build_else_for()
NEW_MQA_KERNEL_FAST_ELSE = _build_fast_else_block()

# ---------------------------------------------------------------------------
# Ampere bodies
# ---------------------------------------------------------------------------
NEW_AMP_TRITON_GATHER = '''try:
    from vllm.triton_utils import tl, triton
except Exception:
    tl = None
    triton = None

if triton is not None:
    @triton.jit
    def _subcand_gather_logits_kernel(
        logits_ptr,
        cand_ptr,
        out_ptr,
        row_lens_ptr,
        compact_lens_ptr,
        stride_logits,
        stride_cand,
        stride_out,
        compact_width,
        padded_width,
        block_size: tl.constexpr,
        n_cand,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col_offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask_col = col_offs < padded_width
        row_len = tl.load(row_lens_ptr + row)
        comp_len = tl.load(compact_lens_ptr + row)
        valid = (
            mask_col
            & (col_offs < comp_len)
            & (col_offs < compact_width)
        )
        cand_idx = col_offs // block_size
        cand_in = cand_idx < n_cand
        listed = tl.load(
            cand_ptr + row * stride_cand + cand_idx.to(tl.int64),
            mask=valid & cand_in,
            other=-1,
        )
        pos = listed * block_size + (col_offs % block_size)
        use = (
            valid
            & cand_in
            & (listed >= 0)
            & (pos >= 0)
            & (pos < row_len)
        )
        val = tl.load(
            logits_ptr + row * stride_logits + pos.to(tl.int64),
            mask=use,
            other=float("-inf"),
        )
        tl.store(
            out_ptr + row * stride_out + col_offs.to(tl.int64),
            val,
            mask=mask_col,
        )
else:
    _subcand_gather_logits_kernel = None
from . import mqa_logits as logits_kernels'''

NEW_AMP_SUBCAND_HELPER = '''def _subcand_compact_logits(
    logits: torch.Tensor,
    row_lens: torch.Tensor,
    sub_cands: torch.Tensor,
    topk_out: torch.Tensor,
    candidate_block_size: int,
):
    """Gather compact candidate logits for the L20 sub_cands top-k (2c).

    Returns `(compact_logits, compact_lens)` or None when the optimization
    is disabled or any precondition is unmet (caller fails closed)."""
    try:
        if os.environ.get(
            "VLLM_DSV41_INDEXER_L20_SUBCAND_TOPK", "0"
        ).strip() != "1":
            return None
        if triton is None or _subcand_gather_logits_kernel is None:
            return None
        if candidate_block_size <= 0:
            return None
        if logits.dtype != torch.float32 or sub_cands.dtype != torch.int32:
            return None
        if row_lens.dtype != torch.int32:
            return None
        try:
            from .topk import chunk_elements
        except Exception:
            def chunk_elements(tok: int, grp: int) -> int:
                return 1 << 30
        cand_blocks = int(sub_cands.shape[1])
        compact_width = cand_blocks * candidate_block_size
        k_out = int(topk_out.shape[1])
        rows_cur = int(logits.shape[0])
        if rows_cur <= 0:
            return None
        if cand_blocks < k_out + 1:
            return None
        if logits.shape[1] <= compact_width:
            return None
        if compact_width > chunk_elements(k_out, 1):
            return None
        padded_compact_width = (compact_width + 3) // 4 * 4
        compact_logits = torch.empty(
            (rows_cur, padded_compact_width),
            dtype=torch.float32,
            device=logits.device,
        )
        compact_lens = torch.clamp(
            (row_lens + candidate_block_size - 1) // candidate_block_size,
            max=cand_blocks,
        ) * candidate_block_size
        compact_lens = compact_lens.to(torch.int32).contiguous()
        block = 256
        grid = (rows_cur, triton.cdiv(padded_compact_width, block))
        _subcand_gather_logits_kernel[grid](
            logits,
            sub_cands,
            compact_logits,
            row_lens,
            compact_lens,
            logits.stride(0),
            sub_cands.stride(0),
            compact_logits.stride(0),
            compact_width,
            padded_compact_width,
            block_size=candidate_block_size,
            n_cand=cand_blocks,
            BLOCK=block,
        )
        return compact_logits[:, :compact_width], compact_lens
    except Exception:
        return None


def _scale_bytes(scales: torch.Tensor) -> torch.Tensor:'''

NEW_AMP_PREFILL_GATHER_INIT = '''    _v090_k_gathered = False
    for chunk in prefill.chunks:'''

NEW_AMP_PREFILL_GATHER = '''        if not chunk.skip_kv_gather:
            _v090_k_gathered = False
        row_start, row_end = chunk.token_start, chunk.token_end
        row_ks, row_ke = chunk.cu_seqlen_ks, chunk.cu_seqlen_ke
        if local_row_range is not None:
            r_lo, r_hi = local_row_range
            s_win = max(chunk.token_start, r_lo)
            e_win = min(chunk.token_end, r_hi)
            if s_win >= e_win:
                continue
            lo = s_win - chunk.token_start
            hi = e_win - chunk.token_start
            row_start, row_end = s_win, e_win
            row_ks, row_ke = chunk.cu_seqlen_ks[lo:hi], chunk.cu_seqlen_ke[lo:hi]
        elif row_shard is not None:
            narrowed = row_shard.narrow(chunk)
            if narrowed is None:
                continue
            row_start, row_end, row_ks, row_ke = narrowed
        if row_end == row_start:
            continue
        topk = topk_indices_buffer[row_start:row_end, :topk_tokens]
        if chunk.local_total_seq_lens == 0:
            topk.fill_(-1)
            continue
        k_values = k_values_all[: chunk.max_local_total_seq_lens]
        k_scales = k_scales_all[: chunk.max_local_total_seq_lens]
        if not use_compact_reader and (
            not chunk.skip_kv_gather or not _v090_k_gathered
        ):
            assert chunk.block_table is not None
            assert chunk.local_cu_seq_lens is not None
            ops.cp_gather_indexer_k_quant_cache(
                kv_cache,
                k_values,
                k_scales,
                chunk.block_table,
                chunk.local_cu_seq_lens,
            )
            _v090_k_gathered = True'''

NEW_AMP_DECODE_L20 = '''        compact_out = None
        if sub_cands is not None and candidate_write:
            compact_out = _subcand_compact_logits(
                logits,
                row_lens[r0:r1],
                sub_cands,
                topk_out[r0:r1],
                candidate_block_size,
            )
        if compact_out is not None:
            compact_logits, compact_lens = compact_out
            decode_topk(
                compact_logits,
                compact_lens,
                topk_out[r0:r1],
                1,
                sub_cands,
                candidate_block_size,
                row_lens[r0:r1],
            )
            del compact_logits, compact_lens
        else:
            decode_topk(logits, row_lens[r0:r1], topk_out[r0:r1])'''

# ---------------------------------------------------------------------------
# Marker / patch machinery
# ---------------------------------------------------------------------------
class PatchError(RuntimeError):
    """Malformed source or patch markers."""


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
                info = (off, off + len(stripped), m.group("indent"))
                if name in begin:
                    raise PatchError(f"duplicate {tag}:{name} BEGIN marker")
                begin[name] = info
            else:
                info = (off, off + len(stripped), m.group("indent"))
                if name in end:
                    raise PatchError(f"duplicate {tag}:{name} END marker")
                end[name] = info
        off += len(line)
    for name in set(begin) | set(end):
        if name not in begin or name not in end:
            raise PatchError(f"missing {tag}:{name} BEGIN/END marker")
        bs, be, _ = begin[name]
        es, ee, _ = end[name]
        if bs >= es:
            raise PatchError(f"reversed {tag}:{name} markers")
        spans[name] = (bs, ee, "")
    return spans


def _leading_indent(snippet: str) -> str:
    for line in snippet.splitlines():
        if line.strip():
            return line[: len(line) - len(line.lstrip(" \t"))]
    return ""


def _block(
    tag: str, name: str, body: str, version: int = 1, indent: str = ""
) -> str:
    return (
        f"{indent}# >>> {tag}:{name} v{version} BEGIN\n"
        + body.rstrip("\n")
        + f"\n{indent}# <<< {tag}:{name} v{version} END"
    )


def _specs_mqa() -> list[dict]:
    return [
        dict(name="mqa_helpers", old=OLD_MQA_HELPERS, new=NEW_MQA_HELPERS),
        dict(name="mqa_init", old=OLD_MQA_INIT, new=NEW_MQA_INIT),
        dict(name="mqa_call_storage", old=OLD_MQA_CALL_STORAGE,
             new=NEW_MQA_CALL_STORAGE),
        dict(name="mqa_launcher", old=OLD_MQA_LAUNCHER, new=NEW_MQA_LAUNCHER),
        dict(name="mqa_ragged", old=OLD_MQA_RAGGED, new=NEW_MQA_RAGGED),
        dict(name="mqa_paged_kernel_call", old=OLD_MQA_PAGED_KERNEL_CALL,
             new=NEW_MQA_PAGED_KERNEL_CALL),
        dict(name="mqa_candidate_kernel_call", old=OLD_MQA_CANDIDATE_KERNEL_CALL,
             new=NEW_MQA_CANDIDATE_KERNEL_CALL),
        dict(name="mqa_kernel_header", old=OLD_MQA_KERNEL_HEADER,
             new=NEW_MQA_KERNEL_HEADER),
        dict(name="mqa_kernel_setup_paged", old=OLD_MQA_KERNEL_SETUP_PAGED,
             new=NEW_MQA_KERNEL_SETUP_PAGED),
        dict(name="mqa_kernel_setup_main", old=OLD_MQA_KERNEL_SETUP_MAIN,
             new=NEW_MQA_KERNEL_SETUP_MAIN),
        dict(name="mqa_kernel_same_req_for", old=OLD_MQA_KERNEL_SAME_REQ_FOR,
             new=NEW_MQA_KERNEL_SAME_REQ_FOR),
        dict(name="mqa_kernel_else_for", old=OLD_MQA_KERNEL_ELSE_FOR,
             new=NEW_MQA_KERNEL_ELSE_FOR),
        dict(name="mqa_kernel_fast_else", old=OLD_MQA_KERNEL_FAST_ELSE,
             new=NEW_MQA_KERNEL_FAST_ELSE),
    ]


def _specs_amp() -> list[dict]:
    return [
        dict(name="indexer_triton_gather", old=OLD_AMP_TRITON_ANCHOR,
             new=NEW_AMP_TRITON_GATHER),
        dict(name="indexer_subcand_helper", old=OLD_AMP_HELPER_ANCHOR,
             new=NEW_AMP_SUBCAND_HELPER),
        dict(name="indexer_prefill_gather_init",
             old=OLD_AMP_PREFILL_GATHER_INIT,
             new=NEW_AMP_PREFILL_GATHER_INIT),
        dict(name="indexer_prefill_pregather_skip", old=OLD_AMP_PREFILL_GATHER,
             new=NEW_AMP_PREFILL_GATHER),
        dict(name="indexer_decode_l20_subcand", old=OLD_AMP_DECODE_L20,
             new=NEW_AMP_DECODE_L20),
    ]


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
        _find_markers(text, tag, regions)
        return text
    for spec in specs:
        name = spec["name"]
        block = _block(
            tag, name, spec["new"], indent=_leading_indent(spec["old"])
        )
        if name in spans:
            s, e, _ = spans[name]
            if text[s:e] != block:
                text = text[:s] + block + text[e:]
                spans = _find_markers(text, tag, regions)
            continue
        old = spec["old"]
        # Anchor snippets may include a trailing newline mismatch; match exact.
        count = text.count(old)
        if count != 1:
            raise PatchError(
                f"{tag}:{name}: source anchor matched {count}x (expected 1)"
            )
        s = text.index(old)
        text = text[:s] + block + text[s + len(old):]
        spans = _find_markers(text, tag, regions)
    _find_markers(text, tag, regions)
    return text


def patch_mqa_text(text: str) -> str:
    return _apply_specs(text, MQA_TAG, MQA_REGIONS, _specs_mqa())


def revert_mqa_text(text: str) -> str:
    return _apply_specs(text, MQA_TAG, MQA_REGIONS, _specs_mqa(), revert=True)


def patch_ampere_text(text: str) -> str:
    return _apply_specs(text, AMP_TAG, AMP_REGIONS, _specs_amp())


def revert_ampere_text(text: str) -> str:
    return _apply_specs(text, AMP_TAG, AMP_REGIONS, _specs_amp(), revert=True)


def _compile_text(text: str, filename: str) -> None:
    with tempfile.TemporaryDirectory(prefix=".v090_idx_") as td:
        p = os.path.join(td, os.path.basename(filename) or "cand.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
        py_compile.compile(p, cfile=p + "c", doraise=True)


def _atomic_write(src: str, dst: str, text: str) -> None:
    parent = os.path.dirname(os.path.abspath(dst)) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".idx_v090_", suffix=".tmp", dir=parent)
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


def apply_patch(path: str, patcher, reverter, *, output: str | None = None,
                dry_run: bool = False, check: bool = False,
                revert: bool = False) -> tuple[bool, str]:
    if not os.path.isfile(path):
        return False, f"missing {path}"
    with open(path, "r", encoding="utf-8") as f:
        original = f.read()
    try:
        updated = reverter(original) if revert else patcher(original)
    except PatchError as exc:
        return False, f"marker/source error: {exc}"
    changed = updated != original
    if check:
        return (not changed), (
            ("already reverted" if not changed else "revert needed")
            if revert
            else ("already patched" if not changed else "patch needed")
        )
    dst = output or path
    if dry_run:
        _compile_text(updated, dst)
        if revert:
            return True, ("would revert" if changed else "already reverted")
        return True, ("would patch" if changed else "already up to date")
    if changed or os.path.abspath(dst) != os.path.abspath(path):
        _atomic_write(path, dst, updated)
    action = "reverted" if revert else "patched"
    unchanged = "already reverted" if revert else "already up to date"
    return True, (action if changed else unchanged)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Patch v0.9.0 indexer files")
    ap.add_argument("--only", choices=("mqa_logits", "ampere_indexer", "all"),
                    default="all")
    ap.add_argument("--mqa-src", default=None, help="path to mqa_logits.py")
    ap.add_argument("--mqa-output", default=None)
    ap.add_argument("--overlays-dir", default=None,
                    help="directory containing ampere_indexer.py")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args(argv)
    ok = True
    if args.only in ("mqa_logits", "all"):
        path = args.mqa_src
        if path is None and args.overlays_dir is not None:
            cand = os.path.join(args.overlays_dir, "mqa_logits.py")
            if os.path.isfile(cand):
                path = cand
        if path is None:
            path = str(DEFAULT_MQA_SRC)
        good, msg = apply_patch(
            path, patch_mqa_text, revert_mqa_text,
            output=args.mqa_output, dry_run=args.dry_run, check=args.check,
            revert=args.revert,
        )
        print(f"[{'OK' if good else 'FAIL'}] mqa_logits ({path}): {msg}")
        ok = ok and good
    if args.only in ("ampere_indexer", "all"):
        d = args.overlays_dir or str(DEFAULT_OVERLAYS)
        path = os.path.join(d, "ampere_indexer.py")
        good, msg = apply_patch(
            path, patch_ampere_text, revert_ampere_text,
            dry_run=args.dry_run, check=args.check, revert=args.revert,
        )
        print(f"[{'OK' if good else 'FAIL'}] ampere_indexer ({path}): {msg}")
        ok = ok and good
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
