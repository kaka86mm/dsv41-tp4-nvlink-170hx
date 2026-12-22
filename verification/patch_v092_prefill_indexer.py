#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent, fail-closed v0.9.2 prefill indexer patcher (Tracks A/B/D).

Patches two overlays in place (or on temporary copies for selftests):

  Track A (ampere_indexer.py)
      Coalesce maximal contiguous same-request compact-reader prefill chunks
      into single `compact_step`-sized candidate_mqa_logits + decode_topk
      launches (VLLM_DSV41_INDEXER_READER_COALESCE, default "1").
  Track B (ampere_indexer.py)
      Enable prefill-only L20 fused block-max and compact sub-candidate
      top-k behind VLLM_DSV41_INDEXER_PREFILL_FUSED_BLKMAX /
      VLLM_DSV41_INDEXER_PREFILL_L20_SUBCAND_TOPK (default "0"), each with
      its own min-seqlen threshold (default 65536).  Decode flags
      FUSED_BLKMAX and L20_SUBCAND_TOPK stay untouched.
  Track D (host_kv_offload.py)
      Raise the NV12 prefill staging cap clamp from 64 MiB to 256 MiB
      (default remains VLLM_DSV41_HOST_KV_NV12_STAGING_MB="48").

All edits are delimited by AMPERE_INDEXER_V092_PATCH / HOSTKV_V092_PATCH
markers, preserve all existing V060/V070/V090 markers, are idempotent,
reversible to exact pre-patch bytes, py_compile atomically, preserve mode
bits, and reject malformed/unpaired markers.

Usage:
  python3 opt20pct/patch_v092_prefill_indexer.py --apply
  python3 opt20pct/patch_v092_prefill_indexer.py --check
  python3 opt20pct/patch_v092_prefill_indexer.py --revert
  python3 opt20pct/patch_v092_prefill_indexer.py --cpu-selftest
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
DEFAULT_INDEXER_TARGET = DEFAULT_OVERLAYS / "ampere_indexer.py"
DEFAULT_HOSTKV_TARGET = DEFAULT_OVERLAYS / "host_kv_offload.py"

AMP_TAG = "AMPERE_INDEXER_V092_PATCH"
HOSTKV_TAG = "HOSTKV_V092_PATCH"

AMP_REGIONS = (
    "subcand_helper_signature",
    "subcand_helper_enabled",
    "subcand_helper_guards",
    "subcand_helper_clamp",
    "prefill_flags",
    "prefill_loop_head",
    "prefill_chunk_prep",
    "prefill_compact_reader",
    "prefill_use_fused_blkmax",
    "prefill_writer_subcand",
    "prefill_loop_advance",
)

HOSTKV_REGIONS = (
    "staging_cap",
    "staging_reserve",
    "staging_ipc_local",
    "staging_ipc_check",
)


class PatchError(RuntimeError):
    """Malformed source or patch markers."""


# ---------------------------------------------------------------------------
# Anchors (exact pre-v0.9.2 source bytes)
# ---------------------------------------------------------------------------
OLD_SUBCAND_SIGNATURE = '''def _subcand_compact_logits(
    logits: torch.Tensor,
    row_lens: torch.Tensor,
    sub_cands: torch.Tensor,
    topk_out: torch.Tensor,
    candidate_block_size: int,
):'''

NEW_SUBCAND_SIGNATURE = '''def _subcand_compact_logits(
    logits: torch.Tensor,
    row_lens: torch.Tensor,
    sub_cands: torch.Tensor,
    topk_out: torch.Tensor,
    candidate_block_size: int,
    enabled: bool | None = None,
):'''

OLD_SUBCAND_ENABLED = '''        if os.environ.get(
            "VLLM_DSV41_INDEXER_L20_SUBCAND_TOPK", "0"
        ).strip() != "1":
            return None'''

OLD_SUBCAND_GUARDS = '''        if row_lens.dtype != torch.int32:
            return None
        try:
            from .topk import chunk_elements'''

NEW_SUBCAND_GUARDS = '''        if row_lens.dtype != torch.int32:
            return None
        if not (
            logits.ndim == 2
            and sub_cands.ndim == 2
            and row_lens.ndim == 1
        ):
            return None
        if not (
            logits.stride(1) == 1
            and sub_cands.stride(1) == 1
            and row_lens.is_contiguous()
        ):
            return None
        if not (
            logits.shape[0]
            == sub_cands.shape[0]
            == row_lens.shape[0]
            == topk_out.shape[0]
        ):
            return None
        try:
            from .topk import chunk_elements'''

OLD_SUBCAND_CLAMP = '''        compact_lens = torch.clamp(
            (row_lens + candidate_block_size - 1) // candidate_block_size,
            max=cand_blocks,
        ) * candidate_block_size'''

NEW_SUBCAND_CLAMP = '''        compact_lens = torch.clamp(
            (row_lens + candidate_block_size - 1) // candidate_block_size,
            min=0, max=cand_blocks,
        ) * candidate_block_size'''

NEW_SUBCAND_ENABLED = '''        _enabled = (
            os.environ.get(
                "VLLM_DSV41_INDEXER_L20_SUBCAND_TOPK", "0"
            ).strip() == "1"
            if enabled is None
            else bool(enabled)
        )
        if not _enabled:
            return None'''

OLD_PREFILL_FLAGS_ANCHOR = '''    reader_min_k = max('''

# Legacy pre-v0.9.2.1 patcher crossed the V070 END marker inside this block.
LEGACY_PREFILL_FLAGS_ANCHOR = '''# <<< AMPERE_INDEXER_V070_PATCH:indexer_prefill_fused_flags v1 END
    reader_min_k = max('''

NEW_PREFILL_FLAGS = '''    def _safe_env_int(_name: str, _default: int) -> int:
        try:
            return int(os.environ.get(_name, str(_default)).strip())
        except (TypeError, ValueError):
            return _default

    reader_coalesce = (
        os.environ.get("VLLM_DSV41_INDEXER_READER_COALESCE", "1").strip()
        == "1"
    )
    prefill_fused_blkmax_env = (
        os.environ.get(
            "VLLM_DSV41_INDEXER_PREFILL_FUSED_BLKMAX", "0"
        ).strip()
        == "1"
        or os.environ.get(
            "VLLM_DSV41_INDEXER_FUSED_BLKMAX", "0"
        ).strip()
        == "1"
    )
    prefill_blkmax_min_n = max(
        1,
        _safe_env_int("VLLM_DSV41_INDEXER_PREFILL_BLKMAX_MIN_N", 65536),
    )
    prefill_l20_subcand = (
        os.environ.get(
            "VLLM_DSV41_INDEXER_PREFILL_L20_SUBCAND_TOPK", "0"
        ).strip()
        == "1"
    )
    prefill_subcand_min_n = max(
        1,
        _safe_env_int("VLLM_DSV41_INDEXER_PREFILL_SUBCAND_MIN_N", 65536),
    )
    reader_min_k = max('''

OLD_LOOP_HEAD = '''    for chunk in prefill.chunks:'''

NEW_LOOP_HEAD = '''    def _narrow_chunk(c):
        row_start, row_end = c.token_start, c.token_end
        row_ks, row_ke = c.cu_seqlen_ks, c.cu_seqlen_ke
        if local_row_range is not None:
            r_lo, r_hi = local_row_range
            s_win = max(c.token_start, r_lo)
            e_win = min(c.token_end, r_hi)
            if s_win >= e_win:
                return None
            lo = s_win - c.token_start
            hi = e_win - c.token_start
            row_start, row_end = s_win, e_win
            row_ks, row_ke = c.cu_seqlen_ks[lo:hi], c.cu_seqlen_ke[lo:hi]
        elif row_shard is not None:
            narrowed = row_shard.narrow(c)
            if narrowed is None:
                return None
            row_start, row_end, row_ks, row_ke = narrowed
        if row_end == row_start:
            return None
        return row_start, row_end, row_ks, row_ke

    def _chunk_use_compact_reader(c):
        return (
            reader_compact_env
            and candidate_blocks is not None
            and not candidate_write
            and c.max_seqlen_k >= reader_min_k
            and c.block_table is not None
            and c.block_table.shape[0] >= 1
            and (
                c.block_table.shape[0] == 1
                or (
                    multi_req_compact
                    and supports_row_req_ids
                    and c.cu_seq_lens is not None
                )
            )
        )

    _chunks = prefill.chunks
    _ci = 0
    while _ci < len(_chunks):
        chunk = _chunks[_ci]'''

OLD_CHUNK_PREP = '''        # >>> AMPERE_INDEXER_V090_PATCH:indexer_prefill_pregather_skip v1 BEGIN
        if not chunk.skip_kv_gather:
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
            _v090_k_gathered = True
        # <<< AMPERE_INDEXER_V090_PATCH:indexer_prefill_pregather_skip v1 END'''

NEW_CHUNK_PREP = '''        # >>> AMPERE_INDEXER_V090_PATCH:indexer_prefill_pregather_skip v1 BEGIN
        if not chunk.skip_kv_gather:
            _v090_k_gathered = False
        _narrowed = _narrow_chunk(chunk)
        if _narrowed is None:
            _ci += 1
            continue
        row_start, row_end, row_ks, row_ke = _narrowed
        topk = topk_indices_buffer[row_start:row_end, :topk_tokens]
        if chunk.local_total_seq_lens == 0:
            topk.fill_(-1)
            _ci += 1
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
            _v090_k_gathered = True
        # <<< AMPERE_INDEXER_V090_PATCH:indexer_prefill_pregather_skip v1 END'''

OLD_COMPACT_READER = '''        if use_compact_reader:
            assert candidate_blocks is not None and chunk.block_table is not None
            if k_quant_view is None:
                k_quant_view = kv_cache_as_quant_view(kv_cache, head_dim, True)
# >>> AMPERE_INDEXER_V060_PATCH:indexer_chunk_req_ids v1 BEGIN
            chunk_row_req_ids = None
            if chunk.block_table.shape[0] > 1:
                chunk_row_req_ids = (
                    torch.searchsorted(
                        chunk.cu_seq_lens[1:], row_ks, right=True
                    )
                    .clamp_(0, chunk.block_table.shape[0] - 1)
                    .to(torch.int32)
                    .contiguous()
                )
# <<< AMPERE_INDEXER_V060_PATCH:indexer_chunk_req_ids v1 END
            compact_step = max(
                1,
                (envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024)
                // max(
                    1,
                    candidate_blocks.shape[1]
                    * candidate_block_size
                    * torch.float32.itemsize,
                ),
            )
            for sub in range(0, row_end - row_start, compact_step):
                rows = slice(sub, min(sub + compact_step, row_end - row_start))
                tokens = slice(row_start + rows.start, row_start + rows.stop)
                q_tokens = slice(
                    row_start - q_offset + rows.start,
                    row_start - q_offset + rows.stop,
                )
                sub_rows = rows.stop - rows.start
                row_ends = (row_ke[rows] - row_ks[rows]).contiguous()
# >>> AMPERE_INDEXER_V060_PATCH:indexer_candidate_call v1 BEGIN
                candidate_kwargs = {}
                candidate_next_n = sub_rows
                if chunk.block_table.shape[0] > 1:
                    candidate_next_n = 1
                    candidate_kwargs["row_req_ids"] = chunk_row_req_ids[rows]
                logits, compact_lens = logits_kernels.candidate_mqa_logits(
                    q_values[q_tokens],
                    q_scales[q_tokens],
                    k_quant_view,
                    weights[q_tokens].contiguous(),
                    row_ends,
                    chunk.block_table,
                    candidate_next_n,
                    candidate_blocks[tokens],
                    candidate_block_size,
                    out_workspace=logits_ws,
                    **candidate_kwargs,
                )
# <<< AMPERE_INDEXER_V060_PATCH:indexer_candidate_call v1 END
                decode_topk(
                    logits,
                    compact_lens,
                    topk[rows],
                    1,
                    candidate_blocks[tokens],
                    candidate_block_size,
                    row_ends,
                )
                del logits, compact_lens
            continue'''

NEW_COMPACT_READER = '''        if use_compact_reader:
            assert candidate_blocks is not None and chunk.block_table is not None
            if k_quant_view is None:
                k_quant_view = kv_cache_as_quant_view(kv_cache, head_dim, True)
            _run = [(chunk, row_start, row_end, row_ks, row_ke)]
            _run_row_start = row_start
            _run_row_end = row_end
            _cj = _ci + 1
            if reader_coalesce:
                while _cj < len(_chunks):
                    nxt = _chunks[_cj]
                    if not _chunk_use_compact_reader(nxt):
                        break
                    if nxt.local_total_seq_lens == 0:
                        break
                    if not (
                        nxt.block_table is not None
                        and nxt.block_table.data_ptr()
                        == chunk.block_table.data_ptr()
                        and nxt.block_table.shape == chunk.block_table.shape
                        and nxt.block_table.stride()
                        == chunk.block_table.stride()
                        and getattr(nxt, "req_start", None)
                        == getattr(chunk, "req_start", None)
                        and getattr(nxt, "num_reqs", None)
                        == getattr(chunk, "num_reqs", None)
                    ):
                        break
                    _nxt_narrowed = _narrow_chunk(nxt)
                    if _nxt_narrowed is None:
                        break
                    (
                        nxt_row_start,
                        nxt_row_end,
                        nxt_row_ks,
                        nxt_row_ke,
                    ) = _nxt_narrowed
                    if nxt_row_start != _run_row_end:
                        break
                    if not nxt.skip_kv_gather:
                        _v090_k_gathered = False
                    _run.append(
                        (
                            nxt,
                            nxt_row_start,
                            nxt_row_end,
                            nxt_row_ks,
                            nxt_row_ke,
                        )
                    )
                    _run_row_end = nxt_row_end
                    _cj += 1
# >>> AMPERE_INDEXER_V060_PATCH:indexer_chunk_req_ids v1 BEGIN
            if len(_run) == 1:
                run_row_ends = (_run[0][4] - _run[0][3]).contiguous()
                if chunk.block_table.shape[0] > 1:
                    run_row_req_ids = (
                        torch.searchsorted(
                            chunk.cu_seq_lens[1:], row_ks, right=True
                        )
                        .clamp_(0, chunk.block_table.shape[0] - 1)
                        .to(torch.int32)
                        .contiguous()
                    )
                else:
                    run_row_req_ids = None
            else:
                run_row_ends = torch.cat(
                    [(ke - ks) for (_, _, _, ks, ke) in _run], dim=0
                ).contiguous()
                if chunk.block_table.shape[0] > 1:
                    run_row_req_ids = torch.cat(
                        [
                            torch.searchsorted(
                                c.cu_seq_lens[1:], ks, right=True
                            )
                            .clamp_(0, c.block_table.shape[0] - 1)
                            .to(torch.int32)
                            for (c, _, _, ks, _) in _run
                        ],
                        dim=0,
                    ).contiguous()
                else:
                    run_row_req_ids = None
# <<< AMPERE_INDEXER_V060_PATCH:indexer_chunk_req_ids v1 END
            _cw = candidate_blocks.shape[1] * candidate_block_size
            _padded_cw = ((_cw + 3) // 4) * 4
            compact_step = max(
                1,
                ((envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024) // torch.float32.itemsize)
                // max(1, _padded_cw + 1 + (candidate_blocks.shape[1] * candidate_block_size - _cw)),
            )
            topk_run = topk_indices_buffer[
                _run_row_start:_run_row_end, :topk_tokens
            ]
            _run_rows = _run_row_end - _run_row_start
            for sub in range(0, _run_rows, compact_step):
                rows = slice(sub, min(sub + compact_step, _run_rows))
                tokens = slice(
                    _run_row_start + rows.start, _run_row_start + rows.stop
                )
                q_tokens = slice(
                    _run_row_start - q_offset + rows.start,
                    _run_row_start - q_offset + rows.stop,
                )
                sub_rows = rows.stop - rows.start
                row_ends = run_row_ends[rows].contiguous()
# >>> AMPERE_INDEXER_V060_PATCH:indexer_candidate_call v1 BEGIN
                candidate_kwargs = {}
                candidate_next_n = sub_rows
                if chunk.block_table.shape[0] > 1:
                    candidate_next_n = 1
                    candidate_kwargs["row_req_ids"] = run_row_req_ids[rows]
                logits, compact_lens = logits_kernels.candidate_mqa_logits(
                    q_values[q_tokens],
                    q_scales[q_tokens],
                    k_quant_view,
                    weights[q_tokens].contiguous(),
                    row_ends,
                    chunk.block_table,
                    candidate_next_n,
                    candidate_blocks[tokens],
                    candidate_block_size,
                    out_workspace=logits_ws,
                    **candidate_kwargs,
                )
# <<< AMPERE_INDEXER_V060_PATCH:indexer_candidate_call v1 END
                decode_topk(
                    logits,
                    compact_lens,
                    topk_run[rows],
                    1,
                    candidate_blocks[tokens],
                    candidate_block_size,
                    row_ends,
                )
                del logits, compact_lens
            _ci = _cj
            continue'''

OLD_USE_FUSED_BLKMAX = '''            use_fused_blkmax = (
                writer_fast
                and candidate_blocks is not None
                and candidate_write
                and candidate_block_size == 8
                and fused_blkmax
            )'''

NEW_USE_FUSED_BLKMAX = '''            use_fused_blkmax = (
                writer_fast
                and candidate_blocks is not None
                and candidate_write
                and candidate_block_size == 8
                and _indexer_logits_supports_block_max()
                and (
                    fused_blkmax
                    or (
                        prefill_fused_blkmax_env
                        and chunk.max_seqlen_k >= prefill_blkmax_min_n
                    )
                )
            )'''

OLD_WRITER_TOPK_DECODE = '''                decode_topk(logits, row_ends_c, topk[rows])'''

NEW_WRITER_TOPK_DECODE = '''                use_prefill_subcand = (
                    prefill_l20_subcand
                    and candidate_blocks is not None
                    and candidate_write
                    and chunk.max_seqlen_k >= prefill_subcand_min_n
                )
                if use_prefill_subcand:
                    compact_out = _subcand_compact_logits(
                        logits,
                        row_ends_c,
                        candidate_blocks[tokens],
                        topk[rows],
                        candidate_block_size,
                        enabled=True,
                    )
                    if compact_out is not None:
                        compact_logits, compact_lens = compact_out
                        decode_topk(
                            compact_logits,
                            compact_lens,
                            topk[rows],
                            1,
                            candidate_blocks[tokens],
                            candidate_block_size,
                            row_ends_c,
                        )
                        del compact_logits, compact_lens
                    else:
                        decode_topk(logits, row_ends_c, topk[rows])
                else:
                    decode_topk(logits, row_ends_c, topk[rows])'''

OLD_LOOP_ADVANCE = '''            del logits
    if row_shard is not None:
        row_shard.exchange_topk(topk_indices_buffer, topk_tokens)'''

NEW_LOOP_ADVANCE = '''            del logits
        _ci += 1
    if row_shard is not None:
        row_shard.exchange_topk(topk_indices_buffer, topk_tokens)'''

OLD_HOSTKV_STAGING_CAP = '''                _nv12_stg_mb = max(16, min(64, _raw_stg_mb))'''

NEW_HOSTKV_STAGING_CAP = '''                _nv12_stg_mb = max(16, min(256, _raw_stg_mb))'''

OLD_HOSTKV_STAGING_RESERVE = '''    total += 48 * 1024 * 1024'''

NEW_HOSTKV_STAGING_RESERVE = '''    try:
        _est_stg_mb = int(
            os.environ.get("VLLM_DSV41_HOST_KV_NV12_STAGING_MB", "48").strip()
        )
    except Exception:
        _est_stg_mb = 48
    _est_stg_mb = max(16, min(256, _est_stg_mb))
    total += _est_stg_mb * 1024 * 1024'''

OLD_HOSTKV_IPC_LOCAL = '''            _local: dict[str, Any] = {
                "slabs": {},
                "sync_dec": _sync_dec_h,
                "sync_pre": _sync_pre_h,
                "staging": (
                    _get_handle(self._prefill_staging.data_ptr(), "staging")
                    if getattr(self, "_prefill_staging", None) is not None
                    else None
                ),
            }'''

NEW_HOSTKV_IPC_LOCAL = '''            _local: dict[str, Any] = {
                "slabs": {},
                "sync_dec": _sync_dec_h,
                "sync_pre": _sync_pre_h,
                "staging": (
                    _get_handle(self._prefill_staging.data_ptr(), "staging")
                    if getattr(self, "_prefill_staging", None) is not None
                    else None
                ),
                "staging_rows": int(getattr(self, "_prefill_staging_rows", 0) or (self._prefill_staging.shape[0] if getattr(self, "_prefill_staging", None) is not None else 0)),
            }'''

OLD_HOSTKV_IPC_CHECK = '''            _agree: list[Any] = [None] * 4'''

NEW_HOSTKV_IPC_CHECK = '''            if _prefill_ok and _peer.get("staging_rows") not in (None, _local["staging_rows"]):
                logger.warning(
                    "HostKV NV12 IPC staging_rows mismatch "
                    "(rank=%d local=%s peer=%s); failing closed",
                    int(getattr(self, "tp_rank", -1)),
                    _local["staging_rows"],
                    _peer.get("staging_rows"),
                )
                _prefill_ok = False
            _agree: list[Any] = [None] * 4'''


def _specs_amp() -> list[dict]:
    return [
        dict(name="subcand_helper_signature",
             old=OLD_SUBCAND_SIGNATURE, new=NEW_SUBCAND_SIGNATURE),
        dict(name="subcand_helper_enabled",
             old=OLD_SUBCAND_ENABLED, new=NEW_SUBCAND_ENABLED),
        dict(name="subcand_helper_guards",
             old=OLD_SUBCAND_GUARDS, new=NEW_SUBCAND_GUARDS),
        dict(name="subcand_helper_clamp",
             old=OLD_SUBCAND_CLAMP, new=NEW_SUBCAND_CLAMP),
        dict(name="prefill_flags",
             old=OLD_PREFILL_FLAGS_ANCHOR, new=NEW_PREFILL_FLAGS,
             legacy_old=LEGACY_PREFILL_FLAGS_ANCHOR,
             legacy_detect="# <<< AMPERE_INDEXER_V070_PATCH:"),
        dict(name="prefill_loop_head",
             old=OLD_LOOP_HEAD, new=NEW_LOOP_HEAD),
        dict(name="prefill_chunk_prep",
             old=OLD_CHUNK_PREP, new=NEW_CHUNK_PREP),
        dict(name="prefill_compact_reader",
             old=OLD_COMPACT_READER, new=NEW_COMPACT_READER),
        dict(name="prefill_use_fused_blkmax",
             old=OLD_USE_FUSED_BLKMAX, new=NEW_USE_FUSED_BLKMAX),
        dict(name="prefill_writer_subcand",
             old=OLD_WRITER_TOPK_DECODE, new=NEW_WRITER_TOPK_DECODE),
        dict(name="prefill_loop_advance",
             old=OLD_LOOP_ADVANCE, new=NEW_LOOP_ADVANCE),
    ]


def _specs_hostkv() -> list[dict]:
    return [
        dict(name="staging_cap",
             old=OLD_HOSTKV_STAGING_CAP, new=NEW_HOSTKV_STAGING_CAP),
        dict(name="staging_reserve",
             old=OLD_HOSTKV_STAGING_RESERVE, new=NEW_HOSTKV_STAGING_RESERVE),
        dict(name="staging_ipc_local",
             old=OLD_HOSTKV_IPC_LOCAL, new=NEW_HOSTKV_IPC_LOCAL),
        dict(name="staging_ipc_check",
             old=OLD_HOSTKV_IPC_CHECK, new=NEW_HOSTKV_IPC_CHECK),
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
                info = (off, off + len(stripped))
                if name in begin:
                    raise PatchError(f"duplicate {tag}:{name} BEGIN marker")
                begin[name] = info
            else:
                info = (off, off + len(stripped))
                if name in end:
                    raise PatchError(f"duplicate {tag}:{name} END marker")
                end[name] = info
        off += len(line)
    for name in set(begin) | set(end):
        if name not in begin or name not in end:
            raise PatchError(f"missing {tag}:{name} BEGIN/END marker")
        bs, _ = begin[name]
        es, _ = end[name]
        if bs >= es:
            raise PatchError(f"reversed {tag}:{name} markers")
        spans[name] = (bs, end[name][1], "")
    return spans


def _leading_indent(snippet: str) -> str:
    for line in snippet.splitlines():
        if line.strip():
            return line[: len(line) - len(line.lstrip(" \t"))]
    return ""


def _block(tag: str, name: str, body: str, version: int = 1,
           indent: str = "") -> str:
    return (
        f"{indent}# >>> {tag}:{name} v{version} BEGIN\n"
        + body.rstrip("\n")
        + f"\n{indent}# <<< {tag}:{name} v{version} END"
    )


def _restore_anchor(spec: dict, inner: str) -> str:
    legacy_old = spec.get("legacy_old")
    detect = spec.get("legacy_detect")
    if legacy_old is not None and detect is not None and detect in inner:
        return legacy_old
    return spec["old"]


def _apply_specs(text: str, tag: str, regions: tuple[str, ...],
                 specs: list[dict], *, revert: bool = False) -> str:
    spans = _find_markers(text, tag, regions)
    if revert:
        for spec in specs:
            name = spec["name"]
            if name not in spans:
                continue
            s, e, _ = spans[name]
            text = text[:s] + _restore_anchor(spec, text[s:e]) + text[e:]
            spans = _find_markers(text, tag, regions)
        _find_markers(text, tag, regions)
        return text
    for spec in specs:
        name = spec["name"]
        old = spec["old"]
        new = spec["new"]
        block = _block(
            tag, name, new, indent=_leading_indent(old)
        )
        spans = _find_markers(text, tag, regions)
        if name in spans:
            s, e, _ = spans[name]
            if text[s:e] == block:
                continue
            # Upgrade an older/legacy region: restore its pre-patch anchor and
            # reapply the canonical block (handles moved/legacy anchors).
            text = text[:s] + _restore_anchor(spec, text[s:e]) + text[e:]
            spans = _find_markers(text, tag, regions)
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


def patch_ampere_text(text: str) -> str:
    return _apply_specs(text, AMP_TAG, AMP_REGIONS, _specs_amp())


def revert_ampere_text(text: str) -> str:
    return _apply_specs(
        text, AMP_TAG, AMP_REGIONS, _specs_amp(), revert=True
    )


def patch_hostkv_text(text: str) -> str:
    return _apply_specs(text, HOSTKV_TAG, HOSTKV_REGIONS, _specs_hostkv())


def revert_hostkv_text(text: str) -> str:
    return _apply_specs(
        text, HOSTKV_TAG, HOSTKV_REGIONS, _specs_hostkv(), revert=True
    )


def _compile_text(text: str, filename: str) -> None:
    with tempfile.TemporaryDirectory(prefix=".v092_idx_") as td:
        p = os.path.join(td, os.path.basename(filename) or "cand.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
        py_compile.compile(p, cfile=p + "c", doraise=True)


def _atomic_write(src: str, dst: str, text: str) -> None:
    parent = os.path.dirname(os.path.abspath(dst)) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        prefix=".v092_prefill_", suffix=".tmp", dir=parent
    )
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


def apply_patch(path: str, patcher, reverter, *, dry_run: bool = False,
                check: bool = False, revert: bool = False) -> tuple[bool, str]:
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
    action = "reverted" if revert else "patched"
    unchanged = "already reverted" if revert else "already up to date"
    return True, (action if changed else unchanged)


def _run_lifecycle_selftest(indexer_src: Path, hostkv_src: Path) -> None:
    with tempfile.TemporaryDirectory(prefix=".v092_patch_selftest_") as td:
        td_path = Path(td)
        idx = td_path / "ampere_indexer.py"
        hkv = td_path / "host_kv_offload.py"
        shutil.copy2(indexer_src, idx)
        shutil.copy2(hostkv_src, hkv)
        idx_text = idx.read_text(encoding="utf-8")
        if f"# >>> {AMP_TAG}:" in idx_text:
            idx.write_text(revert_ampere_text(idx_text), encoding="utf-8")
        hkv_text = hkv.read_text(encoding="utf-8")
        if f"# >>> {HOSTKV_TAG}:" in hkv_text:
            hkv.write_text(revert_hostkv_text(hkv_text), encoding="utf-8")
        os.chmod(idx, 0o640)
        os.chmod(hkv, 0o640)
        idx_orig = idx.read_bytes()
        hkv_orig = hkv.read_bytes()

        for label, patcher, reverter, path, orig in (
            ("indexer", patch_ampere_text, revert_ampere_text, idx, idx_orig),
            ("hostkv", patch_hostkv_text, revert_hostkv_text, hkv, hkv_orig),
        ):
            ok, msg = apply_patch(str(path), patcher, reverter, dry_run=True)
            assert ok and path.read_bytes() == orig, (
                f"{label} dry-run failed/changed: {msg}"
            )
            ok, msg = apply_patch(str(path), patcher, reverter)
            assert ok and path.read_bytes() != orig, f"{label} apply: {msg}"
            ok, msg = apply_patch(str(path), patcher, reverter, check=True)
            assert ok, f"{label} check: {msg}"
            patched_bytes = path.read_bytes()
            ok, msg = apply_patch(str(path), patcher, reverter)
            assert ok and path.read_bytes() == patched_bytes, (
                f"{label} not idempotent: {msg}"
            )
            _compile_text(patched_bytes.decode("utf-8"), str(path))
            assert (os.stat(path).st_mode & 0o777) == 0o640, (
                f"{label} mode changed after apply"
            )
            ok, msg = apply_patch(str(path), patcher, reverter, revert=True)
            assert ok and path.read_bytes() == orig, (
                f"{label} revert mismatch: {msg}"
            )
            assert (os.stat(path).st_mode & 0o777) == 0o640, (
                f"{label} mode changed after revert"
            )

        # Malformed marker must fail closed without touching bytes.
        text = idx_orig.decode("utf-8")
        bad = text.replace(
            "    for chunk in prefill.chunks:",
            "    # >>> AMPERE_INDEXER_V092_PATCH:prefill_loop_head v1 OOPS\n"
            "    for chunk in prefill.chunks:",
            1,
        )
        idx.write_text(bad, encoding="utf-8")
        ok, _ = apply_patch(str(idx), patch_ampere_text, revert_ampere_text)
        assert not ok and idx.read_text(encoding="utf-8") == bad, (
            "malformed marker was not rejected"
        )

        # Unpaired V092 marker must also fail closed.
        unpaired = text.replace(
            "# <<< AMPERE_INDEXER_V090_PATCH:indexer_prefill_gather_init v1 END",
            "# <<< AMPERE_INDEXER_V090_PATCH:indexer_prefill_gather_init v1 END",
            1,
        )
        patched = patch_ampere_text(text)
        corrupt = patched.replace(
            "# <<< AMPERE_INDEXER_V092_PATCH:prefill_flags v1 END",
            "# <<< AMPERE_INDEXER_V092_PATCH:prefill_flags v1 BOGUS",
            1,
        )
        assert corrupt != patched
        idx.write_text(corrupt, encoding="utf-8")
        ok, _ = apply_patch(
            str(idx), patch_ampere_text, revert_ampere_text, revert=True
        )
        assert not ok and idx.read_text(encoding="utf-8") == corrupt, (
            "corrupted marker was not rejected"
        )
        _ = unpaired


def run_cpu_selftest(indexer_src: Path, hostkv_src: Path) -> int:
    if not indexer_src.is_file() or not hostkv_src.is_file():
        print(
            f"missing source(s): indexer={indexer_src} "
            f"hostkv={hostkv_src}",
            file=sys.stderr,
        )
        return 1
    try:
        _run_lifecycle_selftest(indexer_src, hostkv_src)
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] patcher cpu-selftest: {exc}")
        return 1
    print("[OK] patcher cpu-selftest: lifecycle/idempotence/revert/markers")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Patch v0.9.2 prefill indexer coalescing / fused L20"
    )
    ap.add_argument(
        "--indexer-target", default=str(DEFAULT_INDEXER_TARGET),
        help="path to overlays-1214/ampere_indexer.py",
    )
    ap.add_argument(
        "--hostkv-target", default=str(DEFAULT_HOSTKV_TARGET),
        help="path to overlays-1214/host_kv_offload.py",
    )
    ap.add_argument(
        "--only", choices=("all", "indexer", "hostkv"), default="all"
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true",
                      help="apply patch (default)")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--revert", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cpu-selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.cpu_selftest:
        return run_cpu_selftest(
            Path(args.indexer_target), Path(args.hostkv_target)
        )

    revert = bool(args.revert)
    check = bool(args.check)
    dry_run = bool(args.dry_run)
    ok = True
    if args.only in ("all", "indexer"):
        path = args.indexer_target
        good, msg = apply_patch(
            path, patch_ampere_text, revert_ampere_text,
            dry_run=dry_run, check=check, revert=revert,
        )
        print(f"[{'OK' if good else 'FAIL'}] indexer ({path}): {msg}")
        ok = ok and good
    if args.only in ("all", "hostkv"):
        path = args.hostkv_target
        good, msg = apply_patch(
            path, patch_hostkv_text, revert_hostkv_text,
            dry_run=dry_run, check=check, revert=revert,
        )
        print(f"[{'OK' if good else 'FAIL'}] hostkv ({path}): {msg}")
        ok = ok and good
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
