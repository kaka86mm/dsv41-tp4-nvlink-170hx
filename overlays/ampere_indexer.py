# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DeepSeek-V4.1 sparse-attention indexer on SM80.

The indexer scores every compressed key of a request against each query
token and keeps the `index_topk` best for sparse MLA. On SM100 its queries
and keys are MXFP4 and DeepGEMM computes the scores; SM80 has neither the
FP4 conversion instructions nor a DeepGEMM build. This module keeps the stock
indexer layer, its MXFP4 key cache, and vLLM's top-k and candidate selection,
and brings its own versions of the pieces that need DeepGEMM:

* `forward_q`, which RoPEs the indexer queries and quantizes them to MXFP4,
  and `_produce_k`, which writes the MXFP4 keys;
* the indexer op `dsv41_ampere_sparse_attn_indexer`: the stock op's SM80
  subset (MXFP4 cache, no context parallelism, no fused MQA+top-k) on the
  SM80 logits kernels of `mqa_logits.py`;
* the index K cache layer, whose metadata builder (`indexer_metadata.py`)
  plans no DeepGEMM schedule.

The op scores prefill tokens chunk by chunk over keys gathered from the cache
(the ragged kernel), and decode tokens one row each straight from the cache
pages (the paged kernel). Both write FP32 logits from column zero, which the
two-level candidate selection and the per-row top-k then read.

A decode step's logits are as wide as `max_model_len` (CUDA graphs fix the
shapes) while its rows are far shorter, and vLLM's shared selection kernels
size their work by that width. With the default top-k backend (`auto`),
the decode tokens therefore select with this package's kernels, which read
only each row's own length: `topk.py` selects the candidate blocks and the
top-k, and the candidate consumers score their candidate keys only (at most
`2048 * 8` per row, however long the context) and select among them. They
select the same sets as the shared kernels over masked dense logits (ties at
the threshold go to the lowest positions) and list them in ascending order.
An explicit backend keeps vLLM's shared candidate and top-k kernels.
"""

from collections.abc import Callable
import os
from typing import TYPE_CHECKING, Any, ClassVar, cast

import torch
import torch.nn as nn

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CUDAGraphMode, VllmConfig, get_current_vllm_config_or_none
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
    apply_candidate_mask,
    select_candidate_blocks,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.indexer_topk import (
    RADIX_TOPK_WORKSPACE_SIZE,
    get_indexer_topk,
)
from vllm.model_executor.layers.sparse_attn_indexer import (
    SparseAttnIndexer,
    kv_cache_as_quant_view,
)
from vllm.models.common.ops.sequence_parallel import sp_all_gather
from vllm.models.deepseek_v41.attention import (
    DeepseekV4Indexer,
    DeepseekV4IndexerCache,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.mla.indexer import (
    DeepSeekV32IndexerDecodeMetadata,
    DeepseekV32IndexerMetadata,
    dense_logits_rows,
)
from vllm.v1.worker.workspace import current_workspace_manager

# >>> AMPERE_INDEXER_V090_PATCH:indexer_triton_gather v1 BEGIN
try:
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
from . import mqa_logits as logits_kernels
# <<< AMPERE_INDEXER_V090_PATCH:indexer_triton_gather v1 END
from . import rope_table_f32
from .indexer_metadata import AmpereIndexerBackend
from .quantize import indexer_q_rope_quant, store_index_keys
from .row_shard import PrefillRowShard, reserve_exchange_memory
from .topk import decode_topk, workspace_bytes

if TYPE_CHECKING:
    from .all_gather import AmpereAllGather

# MXFP4 keys: 64 packed value bytes and 4 UE8M0 scale bytes per 128 dims.
_VALUE_BYTES, _SCALE_BYTES = 64, 4
# Fewest requests of a decode step whose rows are split over the TP ranks:
# from two on, the scoring a rank saves outweighs the top-k exchange.
ROW_SHARD_MIN_REQUESTS = 2
# The Lamport all-gather of the decode shares, built once by
# init_ampere_all_gather.
_ampere_all_gather: "AmpereAllGather | None" = None
# >>> HIER_V9_EXT:ampere_helper BEGIN
def _ensure_hier_ampere_all_gather(row_bytes: int, capacity: int) -> bool:
    """Lazily bind `HierNv12AmpereAllGather` when the host-shm backend is up.

    `model.py` skips `init_ampere_all_gather` when the HierNv12 v9 adapter is
    active, so the first `_gather_topk_shares` call opportunistically binds
    the zero-allocation adapter. Construction does no device allocation, so
    this stays CUDA-graph safe. Returns True iff a usable adapter is bound.
    """
    global _ampere_all_gather
    if _ampere_all_gather is not None:
        return True
    if os.environ.get("VLLM_HIER_AG_H1", "1").strip() == "0":
        return False
    try:
        group = get_tp_group()
        comm = getattr(group, "device_communicator", None)
        hostshm = getattr(comm, "hostshm_comm", None)
        if hostshm is None or getattr(hostshm, "disabled", True):
            return False
        if not getattr(hostshm, "_hier_mode", False):
            return False
        if not hasattr(hostshm, "as_ampere_all_gather"):
            return False
        adapter = hostshm.as_ampere_all_gather(
            row_bytes=int(row_bytes),
            capacity=int(capacity),
            side_by_side=False,
        )
    except Exception:
        return False
    if adapter is None or not getattr(adapter, "enabled", False):
        return False
    _ampere_all_gather = adapter
    return True
# <<< HIER_V9_EXT:ampere_helper END


# >>> HIER_V9_EXT:ampere_init BEGIN
def init_ampere_all_gather(vllm_config: VllmConfig) -> None:
    """Build the row-sharded decode top-k all-gather.

    Prefer the zero-allocation HierNv12 `hier_ag_h1_4` adapter when the
    host-shm backend is available (the Dual-NV12 path where full-mesh
    `AmpereAllGather` is unavailable); otherwise use the stock Lamport
    `AmpereAllGather`.
    """
    global _ampere_all_gather
    from .all_gather import AmpereAllGather
    from .all_reduce import (
        MAX_ROWS,
        ampere_peer_topology,
        default_ampere_ag_capacity,
    )
    from .columns import _column_gather_max_row_bytes

    group = get_tp_group()
    row_bytes = int(vllm_config.model_config.hf_config.index_topk) * 4
    max_cg_rows = max(
        MAX_ROWS,
        int(vllm_config.compilation_config.max_cudagraph_capture_size or MAX_ROWS),
    )
    if _ensure_hier_ampere_all_gather(
        row_bytes,
        max(max_cg_rows, 131072 // max(row_bytes, 1)),
    ):
        return
    topo = ampere_peer_topology() or "pcie"
    max_row_bytes = _column_gather_max_row_bytes(topo)
    if max_row_bytes is not None and row_bytes > max_row_bytes:
        return
    share_cap = default_ampere_ag_capacity(
        topo, row_bytes, max_cg_rows // group.world_size
    )
    _ampere_all_gather = AmpereAllGather(
        group.device_group,
        row_bytes,
        share_cap,
        group.device,
    )
# <<< HIER_V9_EXT:ampere_init END

# >>> AMPERE_INDEXER_V090_PATCH:indexer_subcand_helper v1 BEGIN
# >>> AMPERE_INDEXER_V092_PATCH:subcand_helper_signature v1 BEGIN
def _subcand_compact_logits(
    logits: torch.Tensor,
    row_lens: torch.Tensor,
    sub_cands: torch.Tensor,
    topk_out: torch.Tensor,
    candidate_block_size: int,
    enabled: bool | None = None,
):
# <<< AMPERE_INDEXER_V092_PATCH:subcand_helper_signature v1 END
    """Gather compact candidate logits for the L20 sub_cands top-k (2c).

    Returns `(compact_logits, compact_lens)` or None when the optimization
    is disabled or any precondition is unmet (caller fails closed)."""
    try:
        # >>> AMPERE_INDEXER_V092_PATCH:subcand_helper_enabled v1 BEGIN
        _enabled = (
            os.environ.get(
                "VLLM_DSV41_INDEXER_L20_SUBCAND_TOPK", "0"
            ).strip() == "1"
            if enabled is None
            else bool(enabled)
        )
        if not _enabled:
            return None
        # <<< AMPERE_INDEXER_V092_PATCH:subcand_helper_enabled v1 END
        if triton is None or _subcand_gather_logits_kernel is None:
            return None
        if candidate_block_size <= 0:
            return None
        if logits.dtype != torch.float32 or sub_cands.dtype != torch.int32:
            return None
        # >>> AMPERE_INDEXER_V092_PATCH:subcand_helper_guards v1 BEGIN
        if row_lens.dtype != torch.int32:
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
            from .topk import chunk_elements
        # <<< AMPERE_INDEXER_V092_PATCH:subcand_helper_guards v1 END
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
        # >>> AMPERE_INDEXER_V092_PATCH:subcand_helper_clamp v1 BEGIN
        compact_lens = torch.clamp(
            (row_lens + candidate_block_size - 1) // candidate_block_size,
            min=0, max=cand_blocks,
        ) * candidate_block_size
        # <<< AMPERE_INDEXER_V092_PATCH:subcand_helper_clamp v1 END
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


def _scale_bytes(scales: torch.Tensor) -> torch.Tensor:
# <<< AMPERE_INDEXER_V090_PATCH:indexer_subcand_helper v1 END
    """Four UE8M0 bytes packed as one int32 per (token, head) back to uint8
    `[..., 4]`."""
    return scales.contiguous().view(torch.uint8).view(*scales.shape, 4)


def _reserve_profile_memory(
    device: torch.device,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
) -> None:
    """Allocate, once, the op's peak transient memory for the memory profile:
    the key-gather workspace, the larger of a prefill chunk's FP32 logits and
    a decode step's (with its top-k workspace), and the TP row-shard
    exchange."""
    assert head_dim // 2 == _VALUE_BYTES
    cfg = get_current_vllm_config_or_none()
    max_decode_tokens = 0
    if cfg is not None:
        max_decode_tokens = min(
            cfg.scheduler_config.max_num_seqs,
            cfg.scheduler_config.max_num_batched_tokens,
        ) * (1 + cfg.num_speculative_tokens)
    logits_row_bytes = max(1, round_up(max_model_len, 256) * torch.float32.itemsize)
    topk_ws_row_bytes = workspace_bytes(max_model_len, topk_indices_buffer.shape[1])
    logits_bytes = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
    if os.environ.get("VLLM_DSV41_DECODE_LOGITS_CHUNK", "1") != "1":
        logits_bytes = max(logits_bytes, max_decode_tokens * logits_row_bytes)
    ws_keys = max(
        total_seq_lens, max_model_len // 4, 262144 if max_model_len > 131072 else 0
    )
    current_workspace_manager().get_simultaneous(
        ((ws_keys, _VALUE_BYTES), torch.uint8),
        ((ws_keys, _SCALE_BYTES), torch.uint8),
        ((max(logits_bytes, RADIX_TOPK_WORKSPACE_SIZE) // 4,), torch.float32),
    )
    max_chunk_rows = (
        max(1, logits_bytes // logits_row_bytes)
        if os.environ.get("VLLM_DSV41_DECODE_LOGITS_CHUNK", "1") == "1"
        else max(1, max_decode_tokens)
    )
    _ = torch.empty(
        max_chunk_rows * topk_ws_row_bytes, dtype=torch.uint8, device=device
    )
    reserve_exchange_memory(topk_indices_buffer, device)


def _select(
    logits: torch.Tensor,
    row_ends: torch.Tensor,
    candidate_blocks: torch.Tensor | None,
    candidate_block_size: int,
    candidate_write: bool,
    topk_backend: str,
) -> None:
    """Two-level selection (V4.1): the candidate source indexer publishes its
    rows' best key blocks; the later indexers mask their scores to them."""
    if candidate_blocks is None:
        return
    if candidate_write:
        select_candidate_blocks(
            logits,
            None,
            row_ends,
            candidate_blocks.shape[1],
            candidate_block_size,
            candidate_blocks,
            score_dtype=(
                torch.float32 if topk_backend in ("auto", "persistent") else None
            ),
        )
    else:
        apply_candidate_mask(
            logits, None, row_ends, candidate_blocks, candidate_block_size
        )


# >>> AMPERE_INDEXER_V060_PATCH:indexer_row_req_helper v1 BEGIN
_INDEXER_ROW_REQ_IDS_SUPPORT: bool | None = None


def _indexer_logits_supports_row_req_ids() -> bool:
    """Whether the overlaid mqa_logits accepts `row_req_ids`."""
    global _INDEXER_ROW_REQ_IDS_SUPPORT
    if _INDEXER_ROW_REQ_IDS_SUPPORT is None:
        import inspect

        _INDEXER_ROW_REQ_IDS_SUPPORT = (
            "row_req_ids"
            in inspect.signature(logits_kernels.candidate_mqa_logits).parameters
            and "row_req_ids"
            in inspect.signature(logits_kernels.paged_mqa_logits).parameters
        )
    return _INDEXER_ROW_REQ_IDS_SUPPORT
# <<< AMPERE_INDEXER_V060_PATCH:indexer_row_req_helper v1 END
# >>> AMPERE_INDEXER_V070_PATCH:indexer_block_max_helper v1 BEGIN
_INDEXER_BLOCK_MAX_SUPPORT: bool | None = None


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
    return _INDEXER_BLOCK_MAX_SUPPORT
# <<< AMPERE_INDEXER_V070_PATCH:indexer_block_max_helper v1 END

def _prefill_topk(
    metadata: DeepseekV32IndexerMetadata,
    kv_cache: torch.Tensor,
    q_values: torch.Tensor,
    q_scales: torch.Tensor,
    weights: torch.Tensor,
    topk_tokens: int,
    head_dim: int,
    topk_indices_buffer: torch.Tensor,
    candidate_blocks: torch.Tensor | None,
    candidate_block_size: int,
    candidate_write: bool,
    topk_backend: str,
    local_row_range: tuple[int, int] | None = None,
) -> None:
    """Top-k of the prefill tokens, chunk by chunk over gathered keys."""
    prefill = metadata.prefill
    assert prefill is not None
    num_decode_tokens = metadata.num_decode_tokens
    writer_fast = (
        topk_backend == "auto"
        and os.environ.get("VLLM_DSV41_INDEXER_WRITER_FAST", "0") == "1"
    )
    reader_compact_env = (
        writer_fast
        and os.environ.get("VLLM_DSV41_INDEXER_READER_COMPACT", "0") == "1"
    )
# >>> AMPERE_INDEXER_V060_PATCH:indexer_compact_flags v1 BEGIN
    multi_req_compact = (
        os.environ.get("VLLM_DSV41_INDEXER_READER_COMPACT_MULTIREQ", "1") == "1"
    )
    supports_row_req_ids = _indexer_logits_supports_row_req_ids()
# <<< AMPERE_INDEXER_V060_PATCH:indexer_compact_flags v1 END
# >>> AMPERE_INDEXER_V070_PATCH:indexer_prefill_fused_flags v1 BEGIN
    fused_blkmax = (
        os.environ.get("VLLM_DSV41_INDEXER_FUSED_BLKMAX", "0") == "1"
        and _indexer_logits_supports_block_max()
    )
# <<< AMPERE_INDEXER_V070_PATCH:indexer_prefill_fused_flags v1 END
    # >>> AMPERE_INDEXER_V092_PATCH:prefill_flags v1 BEGIN
    def _safe_env_int(_name: str, _default: int) -> int:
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
    reader_min_k = max(
    # <<< AMPERE_INDEXER_V092_PATCH:prefill_flags v1 END
        2048, int(os.environ.get("VLLM_DSV41_INDEXER_READER_MIN_N", "32768"))
    )
    k_quant_view: torch.Tensor | None = None
    # Sized for this step's largest chunk, at the workspace head.
    # Pre-size to max_seq_len (up to 262,144 compressed keys = 17 MiB) once a
    # prefill exceeds 32K keys so 1M prefill never grows the workspace 266x.
    max_keys = max(c.max_local_total_seq_lens for c in prefill.chunks)
    ws_keys = max(max_keys, metadata.max_seq_len, 262144) if max_keys > 32768 else max_keys
    wm = current_workspace_manager()
    logits_elems = (envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024) // 4
    specs_with_logits = (
        ((ws_keys, _VALUE_BYTES), torch.uint8),
        ((ws_keys, _SCALE_BYTES), torch.uint8),
        ((logits_elems,), torch.float32),
    )
    if not wm.is_locked() or wm.fits(*specs_with_logits):
        k_values_all, k_scales_all, logits_ws = wm.get_simultaneous(*specs_with_logits)
    else:
        k_values_all, k_scales_all = wm.get_simultaneous(*specs_with_logits[:2])
        logits_ws = None
    # The rows are split over the TP ranks, candidate rows included: the
    # candidate consumers read their source's index K cache, so they narrow
    # by the source's metadata, a rank's consumers read only the candidate
    # blocks its own source wrote, and only the top-k indices are exchanged.
    # When local_row_range=(r_lo, r_hi) is provided (Row-Sharded Attention),
    # q_values/q_scales/weights hold ONLY [r_lo, r_hi) and no top-k exchange
    # is needed because each rank only attends to its own [r_lo, r_hi) rows.
    q_offset = local_row_range[0] if local_row_range is not None else 0
    row_shard = (
        None
        if local_row_range is not None
        else PrefillRowShard.from_metadata(prefill, num_decode_tokens)
    )
    # >>> AMPERE_INDEXER_V090_PATCH:indexer_prefill_gather_init v1 BEGIN
    _v090_k_gathered = False
    # >>> AMPERE_INDEXER_V092_PATCH:prefill_loop_head v1 BEGIN
    def _narrow_chunk(c):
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
        chunk = _chunks[_ci]
    # <<< AMPERE_INDEXER_V092_PATCH:prefill_loop_head v1 END
    # <<< AMPERE_INDEXER_V090_PATCH:indexer_prefill_gather_init v1 END
# >>> AMPERE_INDEXER_V060_PATCH:indexer_compact_condition v1 BEGIN
        use_compact_reader = (
            reader_compact_env
            and candidate_blocks is not None
            and not candidate_write
            and chunk.max_seqlen_k >= reader_min_k
            and chunk.block_table is not None
            and chunk.block_table.shape[0] >= 1
            and (
                chunk.block_table.shape[0] == 1
                or (
                    multi_req_compact
                    and supports_row_req_ids
                    and chunk.cu_seq_lens is not None
                )
            )
        )
# <<< AMPERE_INDEXER_V060_PATCH:indexer_compact_condition v1 END
        # >>> AMPERE_INDEXER_V092_PATCH:prefill_chunk_prep v1 BEGIN
        # >>> AMPERE_INDEXER_V090_PATCH:indexer_prefill_pregather_skip v1 BEGIN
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
        # <<< AMPERE_INDEXER_V090_PATCH:indexer_prefill_pregather_skip v1 END
        # <<< AMPERE_INDEXER_V092_PATCH:prefill_chunk_prep v1 END
        # >>> AMPERE_INDEXER_V092_PATCH:prefill_compact_reader v1 BEGIN
        if use_compact_reader:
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
            continue
        # <<< AMPERE_INDEXER_V092_PATCH:prefill_compact_reader v1 END
        step = dense_logits_rows(chunk.max_seqlen_k)
        for sub in range(0, row_end - row_start, step):
            rows = slice(sub, min(sub + step, row_end - row_start))
            tokens = slice(row_start + rows.start, row_start + rows.stop)
            q_tokens = slice(
                row_start - q_offset + rows.start,
                row_start - q_offset + rows.stop,
            )
# >>> AMPERE_INDEXER_V070_PATCH:indexer_prefill_mqa_call v1 BEGIN
            # Row m's scores start at column zero.
            # >>> AMPERE_INDEXER_V092_PATCH:prefill_use_fused_blkmax v1 BEGIN
            use_fused_blkmax = (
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
            )
            # <<< AMPERE_INDEXER_V092_PATCH:prefill_use_fused_blkmax v1 END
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
            )
# <<< AMPERE_INDEXER_V070_PATCH:indexer_prefill_mqa_call v1 END
            row_ends = row_ke[rows] - row_ks[rows]
            if writer_fast and (
                candidate_blocks is None
                or candidate_write
                or chunk.max_seqlen_k
                <= candidate_blocks.shape[1] * candidate_block_size
            ):
                row_ends_c = row_ends.contiguous()
# >>> AMPERE_INDEXER_V070_PATCH:indexer_prefill_writer_decode v1 BEGIN
                if candidate_blocks is not None and candidate_write:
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
                        )
# <<< AMPERE_INDEXER_V070_PATCH:indexer_prefill_writer_decode v1 END
                # >>> AMPERE_INDEXER_V092_PATCH:prefill_writer_subcand v1 BEGIN
                use_prefill_subcand = (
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
                    decode_topk(logits, row_ends_c, topk[rows])
                # <<< AMPERE_INDEXER_V092_PATCH:prefill_writer_subcand v1 END
                del logits
                continue
            _select(
                logits,
                row_ends,
                candidate_blocks[tokens] if candidate_blocks is not None else None,
                candidate_block_size,
                candidate_write,
                topk_backend,
            )
            ops.top_k_per_row_prefill(
                logits,
                torch.zeros_like(row_ends),
                row_ends,
                topk[rows],
                logits.shape[0],
                logits.stride(0),
                logits.stride(1),
                topk_tokens,
            )
            # >>> AMPERE_INDEXER_V092_PATCH:prefill_loop_advance v1 BEGIN
            del logits
        _ci += 1
    if row_shard is not None:
        row_shard.exchange_topk(topk_indices_buffer, topk_tokens)
            # <<< AMPERE_INDEXER_V092_PATCH:prefill_loop_advance v1 END


def _decode_topk(
    metadata: DeepseekV32IndexerMetadata,
    kv_cache: torch.Tensor,
    q_values: torch.Tensor,
    q_scales: torch.Tensor,
    weights: torch.Tensor,
    topk_tokens: int,
    max_model_len: int,
    topk_indices_buffer: torch.Tensor,
    candidate_blocks: torch.Tensor | None,
    candidate_block_size: int,
    candidate_write: bool,
    topk_backend: str,
) -> None:
    """Top-k of the decode tokens, one row per token straight from the cache
    pages.

    In a pure-decode step of at least `ROW_SHARD_MIN_REQUESTS` requests,
    each TP rank scores and selects only its share of the rows, whole
    requests when the decodes are uniform (`_decode_row_shard`), and a TP
    all-gather of the int32 top-k rows rebuilds `topk_indices_buffer`
    (`_gather_topk_shares`). The candidate consumers read their source's
    index K cache and so take its share: a rank's consumers read only the
    candidate blocks its own source wrote, and the candidate blocks are not
    exchanged."""
    decode = metadata.decode
    assert decode is not None
    rows = metadata.num_decode_tokens
    # The decode tokens lead the step's rows.
    q_values, q_scales, weights = q_values[:rows], q_scales[:rows], weights[:rows]
    tp_group = get_tp_group()
    shard = None
    _allow_mixed_shard = (
        metadata.num_prefills == 0
        or (
            os.environ.get("VLLM_DSV41_INDEXER_MIXED_DECODE_SHARD", "1") == "1"
            and metadata.num_decodes >= 4
        )
    )
    if topk_backend == "auto" and _allow_mixed_shard:
        shard = _decode_row_shard(
            rows,
            metadata.num_decodes,
            tp_group.world_size,
            tp_group.rank_in_group,
            decode_is_uniform=decode.decode_is_uniform,
            max_buffer_rows=topk_indices_buffer.shape[0] if metadata.num_prefills == 0 else 0,
        )
    if shard is None:
        _decode_rows_topk(
            decode,
            kv_cache,
            q_values,
            q_scales,
            weights,
            topk_tokens,
            max_model_len,
            metadata.max_seq_len,
            topk_indices_buffer[:rows, :topk_tokens],
            candidate_blocks,
            candidate_block_size,
            candidate_write,
            topk_backend,
            0,
            rows,
            metadata.num_decodes,
        )
        return
    start, end, share_rows = shard
    _gather_topk_shares(
        topk_indices_buffer,
        topk_tokens,
        rows,
        share_rows,
        end - start,
        lambda out: _decode_rows_topk(
            decode,
            kv_cache,
            q_values[start:end],
            q_scales[start:end],
            weights[start:end],
            topk_tokens,
            max_model_len,
            metadata.max_seq_len,
            out,
            candidate_blocks,
            candidate_block_size,
            candidate_write,
            topk_backend,
            start,
            end,
            max(1, (end - start) * metadata.num_decodes // rows),
        ),
        allow_inplace=(metadata.num_prefills == 0),
    )


def _gather_topk_shares(
    topk_indices_buffer: torch.Tensor,
    topk_tokens: int,
    rows: int,
    share_rows: int,
    filled: int,
    score: Callable[[torch.Tensor], None],
    allow_inplace: bool = True,
) -> None:
    """Score this rank's share of the decode rows and gather every rank's
    share, in rank order, into the first `rows` rows of
    `topk_indices_buffer`.

    `score` writes the share's first `filled` top-k rows into the tensor
    it is given; the rest of the share is -1. With SM80's Lamport all-gather
    (`ampere/all_gather.py`) the shares are scored into and gathered in
    place in the buffer's first `world * share_rows` rows (past `rows`
    only -1 padding lands); otherwise into a private share, gathered with
    the TP group's custom all-gather and copied.
    """
    # >>> HIER_V9_EXT:ampere_lazy BEGIN
    if allow_inplace and _ampere_all_gather is None:
        _rb = int(topk_indices_buffer.shape[-1]) * int(topk_indices_buffer.element_size())
        _ensure_hier_ampere_all_gather(
            _rb,
            max(int(share_rows), 131072 // max(_rb, 1)),
        )
    # <<< HIER_V9_EXT:ampere_lazy END
    tp_group = get_tp_group()
    if allow_inplace and _ampere_all_gather is not None:
        shares = topk_indices_buffer[: tp_group.world_size * share_rows, :topk_tokens]
        first = tp_group.rank_in_group * share_rows
        local = shares[first : first + share_rows]
        gather = _ampere_all_gather
    else:
        shares = local = gather = None
    if gather is not None and gather.supports(local, shares):
        if filled < share_rows:
            local[filled:] = -1
        if filled:
            score(local[:filled])
        gather(local, shares)
        return
    # Equal shares for the all-gather; a short or empty share is -1 padded.
    local = torch.full(
        (share_rows, topk_tokens),
        -1,
        dtype=torch.int32,
        device=topk_indices_buffer.device,
    )
    if filled:
        score(local[:filled])
    # The custom all-gather takes floating-point rows and copies the int32
    # bits unchanged.
    gathered = sp_all_gather(local.view(torch.float32)).view(torch.int32)
    topk_indices_buffer[:rows, :topk_tokens] = gathered[:rows]


# >>> AMPERE_INDEXER_V060_PATCH:indexer_row_shard v1 BEGIN
def _decode_row_shard(
    rows: int,
    num_requests: int,
    world_size: int,
    rank: int,
    decode_is_uniform: bool = True,
    max_buffer_rows: int = 0,
) -> tuple[int, int, int] | None:
    """Rows `[start, end)` that `rank` scores in a pure-decode step and
    the rows of a full share, or None when the step stays replicated.

    Each rank takes `ceil(num_requests / world_size)` whole requests in
    order on uniform steps, or `ceil(rows / world_size)` token rows on
    varlen mixed-spec-k steps (`not decode_is_uniform`, where per-row
    metadata is already expanded and `group == 1`).
    """
    if world_size < 2:
        return None
    if num_requests == 1:
        if (
            rows >= world_size
            and os.environ.get("VLLM_DSV41_INDEXER_C1_SHARD", "1") == "1"
        ):
            share_rows = -(-rows // world_size)
            if max_buffer_rows <= 0 or world_size * share_rows <= max_buffer_rows:
                first = min(rank * share_rows, rows)
                last = min(first + share_rows, rows)
                return first, last, share_rows
        return None
    if num_requests < ROW_SHARD_MIN_REQUESTS:
        return None
    if rows % num_requests == 0:
        per_request = rows // num_requests
        share = -(-num_requests // world_size)
        first = min(rank * share, num_requests)
        last = min(first + share, num_requests)
        return first * per_request, last * per_request, share * per_request
    if not decode_is_uniform and rows >= world_size:
        share_rows = -(-rows // world_size)
        if max_buffer_rows <= 0 or world_size * share_rows <= max_buffer_rows:
            first = min(rank * share_rows, rows)
            last = min(first + share_rows, rows)
            return first, last, share_rows
    return None
# <<< AMPERE_INDEXER_V060_PATCH:indexer_row_shard v1 END


def _decode_rows_topk(
    decode: DeepSeekV32IndexerDecodeMetadata,
    kv_cache: torch.Tensor,
    q_values: torch.Tensor,
    q_scales: torch.Tensor,
    weights: torch.Tensor,
    topk_tokens: int,
    max_model_len: int,
    max_seq_len: int,
    topk_out: torch.Tensor,
    candidate_blocks: torch.Tensor | None,
    candidate_block_size: int,
    candidate_write: bool,
    topk_backend: str,
    start: int,
    end: int,
    num_requests: int,
) -> None:
    """Top-k of decode rows `[start, end)`, whole requests, into
    `topk_out`."""
    rows = end - start
    lens = decode.seq_lens[start:end]
    row_lens = lens.reshape(-1)
    block_table = decode.block_table[start:end]
    candidates = candidate_blocks[start:end] if candidate_blocks is not None else None
    wm = current_workspace_manager()
    logits_elems = (envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024) // 4
    logits_ws = (
        wm.get_simultaneous(((logits_elems,), torch.float32))[0]
        if wm.fits(((logits_elems,), torch.float32))
        else None
    )
    own = topk_backend == "auto"
    if own and candidates is not None and not candidate_write:
        # A candidate consumer: the source listed each row's blocks in
        # ascending order (decode_topk), so it scores and selects only those.
        logits, compact_lens = logits_kernels.candidate_mqa_logits(
            q_values,
            q_scales,
            kv_cache,
            weights.contiguous(),
            row_lens,
            block_table,
            1,
            candidates,
            candidate_block_size,
            out_workspace=logits_ws,
        )
        decode_topk(
            logits,
            compact_lens,
            topk_out,
            1,
            candidates,
            candidate_block_size,
            row_lens,
        )
        return
    # A uniform step's tokens of one request share their keys: score them in
    # one CTA (their rows are consecutive and their block tables equal).
# >>> AMPERE_INDEXER_V060_PATCH:indexer_group_select v1 BEGIN
    varlen_group = False
    group = decode.write_max_decode_len
    if not (
        decode.decode_is_uniform
        and group > 1
        and rows == num_requests * group
        and group * q_values.shape[1] <= logits_kernels.THREADS
    ):
        group = 1
    if (
        group == 1
        and rows >= 2
        and decode.indices is not None
        and os.environ.get("VLLM_DSV41_INDEXER_VARLEN_GROUP", "1") == "1"
        and _indexer_logits_supports_row_req_ids()
    ):
        max_g = min(
            max(1, int(decode.write_max_decode_len)),
            logits_kernels.THREADS // q_values.shape[1],
        )
        for candidate_g in range(max_g, 1, -1):
            if rows % candidate_g == 0:
                group = candidate_g
                varlen_group = True
                break
# <<< AMPERE_INDEXER_V060_PATCH:indexer_group_select v1 END
    eff_max_len = max_model_len
    if (
        not torch.cuda.is_current_stream_capturing()
        and max_seq_len > 0
        and max_seq_len < max_model_len
    ):
        eff_max_len = min(
            max_model_len,
            ((max(int(max_seq_len) + 1024, 65536) + 65535) // 65536) * 65536,
        )
# >>> AMPERE_INDEXER_V060_PATCH:indexer_chunk_align v1 BEGIN
    max_chunk_rows = rows
    if os.environ.get("VLLM_DSV41_DECODE_LOGITS_CHUNK", "1") == "1" and rows > 1:
        cap_bytes = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
        row_bytes = max(1, round_up(eff_max_len, 256) * torch.float32.itemsize)
        max_chunk_rows = max(1, cap_bytes // row_bytes)
        if group > 1:
            if max_chunk_rows >= group:
                max_chunk_rows = (max_chunk_rows // group) * group
            else:
                group = 1
                varlen_group = False
# <<< AMPERE_INDEXER_V060_PATCH:indexer_chunk_align v1 END
# >>> AMPERE_INDEXER_V070_PATCH:indexer_decode_fused_flags v1 BEGIN
    fused_blkmax = (
        os.environ.get("VLLM_DSV41_INDEXER_FUSED_BLKMAX", "0") == "1"
        and _indexer_logits_supports_block_max()
    )
# <<< AMPERE_INDEXER_V070_PATCH:indexer_decode_fused_flags v1 END
    for r0 in range(0, rows, max_chunk_rows):
        r1 = min(r0 + max_chunk_rows, rows)
        sub_cands = candidates[r0:r1] if candidates is not None else None
# >>> AMPERE_INDEXER_V070_PATCH:indexer_decode_paged_call v1 BEGIN
        sub_group = group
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
        )
# <<< AMPERE_INDEXER_V070_PATCH:indexer_decode_paged_call v1 END
        if not own:
            _select(
                logits,
                row_lens[r0:r1],
                sub_cands,
                candidate_block_size,
                candidate_write,
                topk_backend,
            )
            get_indexer_topk(topk_backend)(
                logits, lens[r0:r1], 1, topk_out[r0:r1], topk_tokens, max_seq_len
            )
            del logits
            continue
# >>> AMPERE_INDEXER_V070_PATCH:indexer_decode_candidate_topk v1 BEGIN
        if sub_cands is not None and candidate_write:
            if use_fused_blkmax:
                decode_topk(block_max, blk_lens, sub_cands, 1)
                del block_max
            else:
                decode_topk(
                    logits, row_lens[r0:r1], sub_cands, candidate_block_size
                )
# <<< AMPERE_INDEXER_V070_PATCH:indexer_decode_candidate_topk v1 END
        # >>> AMPERE_INDEXER_V090_PATCH:indexer_decode_l20_subcand v1 BEGIN
        compact_out = None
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
            decode_topk(logits, row_lens[r0:r1], topk_out[r0:r1])
        # <<< AMPERE_INDEXER_V090_PATCH:indexer_decode_l20_subcand v1 END
        del logits


@eager_break_during_capture
def dsv41_ampere_sparse_attn_indexer(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_values: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
    dense_mha_metadata_layer_name: LayerNameType,
    candidate_blocks: torch.Tensor | None = None,
    candidate_block_size: int = 0,
    candidate_write: bool = False,
    topk_backend: str = "auto",
) -> torch.Tensor:
    """The indexer top-k of every token of the step into
    `topk_indices_buffer` (request-local compressed positions, -1 padded)."""
    forward_context = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    if not isinstance(attn_metadata, dict):
        # Profile and dummy runs: account for the peak transient memory.
        _reserve_profile_memory(
            hidden_states.device,
            head_dim,
            max_model_len,
            total_seq_lens,
            topk_indices_buffer,
        )
        return topk_indices_buffer
    metadata = attn_metadata[_resolve_layer_name(k_cache_prefix)]
    assert isinstance(metadata, DeepseekV32IndexerMetadata)
    if forward_context.cudagraph_runtime_mode != CUDAGraphMode.FULL:
        # As the stock op: a prefill-only step whose main MLA runs dense MHA
        # reads no top-k, so leave the buffer untouched.
        dense_mha_layer = _resolve_layer_name(dense_mha_metadata_layer_name)
        if dense_mha_layer:
            mla_metadata = attn_metadata.get(dense_mha_layer)
            if (
                getattr(getattr(mla_metadata, "prefill", None), "use_dense_mha", False)
                and getattr(mla_metadata, "num_decode_tokens", -1) == 0
                and not torch.cuda.is_current_stream_capturing()
            ):
                return topk_indices_buffer
    forward_context._dsv41_topk_ver = (
        getattr(forward_context, "_dsv41_topk_ver", 0) + 1
    )
    topk_cache = getattr(forward_context, "_dsv41_topk_cache", None)
    if topk_cache:
        topk_cache.clear()
    # Decode rows are written whole by the default backend's top-k.
    first_unwritten = metadata.num_decode_tokens if topk_backend == "auto" else 0
    topk_indices_buffer[first_unwritten : hidden_states.shape[0]] = -1
    q_scales = _scale_bytes(q_scale)
    selection = (candidate_blocks, candidate_block_size, candidate_write, topk_backend)
    if metadata.num_prefills > 0:
        _prefill_topk(
            metadata,
            kv_cache,
            q_values,
            q_scales,
            weights,
            topk_tokens,
            head_dim,
            topk_indices_buffer,
            *selection,
        )
    if metadata.num_decodes > 0:
        _decode_topk(
            metadata,
            kv_cache_as_quant_view(kv_cache, head_dim, True),
            q_values,
            q_scales,
            weights,
            topk_tokens,
            max_model_len,
            topk_indices_buffer,
            *selection,
        )
    return topk_indices_buffer


def _dsv41_ampere_sparse_attn_indexer_fake(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_values: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
    dense_mha_metadata_layer_name: LayerNameType,
    candidate_blocks: torch.Tensor | None = None,
    candidate_block_size: int = 0,
    candidate_write: bool = False,
    topk_backend: str = "auto",
) -> torch.Tensor:
    return topk_indices_buffer


direct_register_custom_op(
    op_name="dsv41_ampere_sparse_attn_indexer",
    op_func=dsv41_ampere_sparse_attn_indexer,
    mutates_args=["topk_indices_buffer", "candidate_blocks"],
    fake_impl=_dsv41_ampere_sparse_attn_indexer_fake,
    dispatch_key=current_platform.dispatch_key,
)


class AmpereIndexerCache(DeepseekV4IndexerCache):
    """The index K cache, with the SM80 metadata builder."""

    def get_attn_backend(self) -> type[AttentionBackend]:
        return AmpereIndexerBackend


class AmpereSparseAttnIndexer(SparseAttnIndexer):
    """The stock indexer layer on the SM80 indexer op."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.dcp_world_size > 1 or self.use_pcp:
            raise NotImplementedError(
                "The DeepSeek-V4.1 SM80 indexer supports no context parallelism."
            )
        assert self.skip_k_cache_insert, "AmpereIndexer writes its own keys"

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Top-k indices of the step's tokens; `k` was already written."""
        assert isinstance(q_quant, tuple), "SM80 indexer queries are MXFP4"
        q_values, q_scale = q_quant
        return torch.ops.vllm.dsv41_ampere_sparse_attn_indexer(
            hidden_states,
            _encode_layer_name(self.k_cache.prefix),
            self.k_cache.kv_cache,
            q_values,
            q_scale,
            weights,
            self.topk_tokens,
            self.head_dim,
            self.max_model_len,
            self.max_total_seq_len,
            self.topk_indices_buffer,
            _encode_layer_name(self.dense_mha_metadata_layer_name),
            candidate_blocks=self.candidate_blocks,
            candidate_block_size=self.candidate_block_size,
            candidate_write=self.candidate_write,
            topk_backend=self.topk_backend,
        )

    def forward_row_sharded(
        self,
        r_lo: int,
        r_hi: int,
        q_quant: tuple[torch.Tensor, torch.Tensor],
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Row-sharded prefill or decode indexer: scores ONLY [r_lo, r_hi) with no top-k exchange."""
        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        assert isinstance(attn_metadata, dict)
        metadata = attn_metadata[self.k_cache.prefix]
        assert isinstance(metadata, DeepseekV32IndexerMetadata)
        dense_mha_layer = self.dense_mha_metadata_layer_name
        if dense_mha_layer:
            mla_metadata = attn_metadata.get(dense_mha_layer)
            if (
                getattr(getattr(mla_metadata, "prefill", None), "use_dense_mha", False)
                and getattr(mla_metadata, "num_decode_tokens", -1) == 0
                and not torch.cuda.is_current_stream_capturing()
            ):
                return self.topk_indices_buffer
        forward_context._dsv41_topk_ver = (
            getattr(forward_context, "_dsv41_topk_ver", 0) + 1
        )
        topk_cache = getattr(forward_context, "_dsv41_topk_cache", None)
        if topk_cache:
            topk_cache.clear()
        if r_hi > r_lo:
            self.topk_indices_buffer[r_lo:r_hi] = -1
        q_values, q_scale = q_quant
        q_scales = _scale_bytes(q_scale)
        if metadata.num_decodes > 0 and metadata.num_prefills == 0:
            decode = metadata.decode
            assert decode is not None
            if r_hi > r_lo:
                group = decode.write_max_decode_len
                local_rows = r_hi - r_lo
                if (
                    decode.decode_is_uniform
                    and group > 1
                    and (r_lo % group) == 0
                    and (local_rows % group) == 0
                ):
                    num_reqs = local_rows // group
                else:
                    num_reqs = 0
                _decode_rows_topk(
                    decode,
                    self.k_cache.kv_cache,
                    q_values,
                    q_scales,
                    weights,
                    self.topk_tokens,
                    self.max_model_len,
                    metadata.max_seq_len,
                    self.topk_indices_buffer[r_lo:r_hi, : self.topk_tokens],
                    self.candidate_blocks,
                    self.candidate_block_size,
                    self.candidate_write,
                    self.topk_backend,
                    r_lo,
                    r_hi,
                    num_reqs,
                )
            return self.topk_indices_buffer
        assert metadata.num_decodes == 0
        if metadata.num_prefills > 0:
            _prefill_topk(
                metadata,
                self.k_cache.kv_cache,
                q_values,
                q_scales,
                weights,
                self.topk_tokens,
                self.head_dim,
                self.topk_indices_buffer,
                self.candidate_blocks,
                self.candidate_block_size,
                self.candidate_write,
                self.topk_backend,
                local_row_range=(r_lo, r_hi),
            )
        return self.topk_indices_buffer


class AmpereIndexer(DeepseekV4Indexer):
    """The DeepSeek-V4.1 indexer with SM80 query quantization and logits."""

    attn_cls: ClassVar[type[SparseAttnIndexer]] = AmpereSparseAttnIndexer

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if not self.use_fp4_kv or not isinstance(
            self.indexer_op, AmpereSparseAttnIndexer
        ):
            raise ValueError(
                "The SM80 indexer scores the MXFP4 key cache with dense logits; "
                "leave attention_config.indexer_sparse_logits off."
            )

    def _produce_k(
        self,
        latent: torch.Tensor | None,
        positions: torch.Tensor,
        rotary_emb: nn.Module,
    ) -> None:
        """MXFP4 index keys of the group-boundary latents into the key cache:
        `k_norm(wk(latent))`, RoPE'd at the group's first position."""
        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict) or latent is None:
            return
        slot_mapping = cast(Any, attn_metadata[self.k_cache.prefix]).slot_mapping
        k_pre, _ = self.wk(latent)
        store_index_keys(
            k_pre,
            positions,
            slot_mapping,
            self.k_norm.weight,
            self.k_norm.variance_epsilon,
            rope_table_f32(rotary_emb),
            self.compress_ratio,
            self.k_cache.kv_cache,
        )

    def forward_q(
        self,
        qr: torch.Tensor | QuantizedActivation,
        qr_scale: torch.Tensor | None,
        indexer_weights: torch.Tensor,
        positions: torch.Tensor,
        rotary_emb: nn.Module,
        *,
        precomputed_index_q: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """MXFP4 indexer queries: values `[T, H, 64]`, scales as one int32
        per (token, head), and the FP32 head weights."""
        q_raw = (
            precomputed_index_q
            if precomputed_index_q is not None
            else self._wq_b_proj(qr, qr_scale)
        )
        q = q_raw.view(-1, self.n_head, self.head_dim)
        values, scales, weights = indexer_q_rope_quant(
            positions,
            q,
            rope_table_f32(rotary_emb),
            indexer_weights,
            self.softmax_scale * self.n_head**-0.5,
        )
        return values, scales.view(torch.int32).squeeze(-1), weights
