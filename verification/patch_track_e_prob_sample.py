#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track E patcher: Wave-2 `T > 0` TP-local probabilistic sampling + chunked
HierNv12 BF16 AllGather.

Two independent, env-gated paths, both injected as BEGIN/END marker blocks so
re-running this script upgrades a previously injected block in place (and is a
0-edit no-op when the block text is already current):

  1. `<overlays-dir>/model_runner.py` -- Path 1, `VLLM_OPT_TP_LOCAL_PROB_SAMPLE=1`
     (default `0`).  `GPUModelRunner._try_tp_local_prob_sample()` replaces the
     full-vocab `logits` all-gather with a **4 float32 per row packet** gather:
     each rank packs `(max_logit, sum_exp_partial, sampled_id, lse)` for its own
     vocab shard, one `all_gather_columns` of `num_logits x 16 B` gathers the
     four packets, and every rank then replays the identical reduction, so
     `sampled` is bit-exact across TP ranks with no extra broadcast.  Spec
     decode gets the same treatment through the Leviathan verify/resample
     packets (`sm80_tp_prob_verify_pack` -> `decide` -> `resample_pack` ->
     `resample_insert`), which is the `C=32 T=1.0` `+5.51 ms/step` AG hot spot.

     All six kernels live in `/opt/hdlab/libsm80_kernels.so`
     (`argmax_sm80.cu`, 0 B spill) and return `int` (`0` = ok).

  2. `<overlays-dir>/cuda_communicator.py` -- Path 2, `VLLM_HIER_AG_CHUNKED=1`
     (default `0`).  Auto-shards a 2-D [`rows`, `cols`] all-gather into
     `hier_ag_max // row_bytes`-row chunks so payloads above the 4 MiB
     `VLLM_HIER_AG_MAX_SIZE` DMA window are still served by the HierNv12 host
     path instead of falling back to NCCL.  Any dtype is accepted as long as
     `row_bytes % 16 == 0`; bit-exact by construction (byte copy per chunk).

Both injections are atomic: the candidate text is written into a
`tempfile.TemporaryDirectory(dir=<file's dir>)`, syntax-checked with
`py_compile`, given the original file mode, then `os.replace`d over the target.

Usage (on the 4-GPU box):

    python3 opt20pct/patch_track_e_prob_sample.py \\
        --overlays-dir ./overlays
    python3 opt20pct/patch_track_e_prob_sample.py --dry-run
    python3 opt20pct/patch_track_e_prob_sample.py --only cuda_communicator
"""

from __future__ import annotations

import argparse
import ctypes as _ct
import os
import py_compile
import shutil
import tempfile

DEFAULT_OVERLAYS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "overlays"
)

BEGIN_METHODS = "# BEGIN OPT20PCT_TRACK_E_PROB_SAMPLE_METHODS"
END_METHODS = "# END OPT20PCT_TRACK_E_PROB_SAMPLE_METHODS"
BEGIN_CALL = "# BEGIN OPT20PCT_TRACK_E_PROB_SAMPLE_CALL"
END_CALL = "# END OPT20PCT_TRACK_E_PROB_SAMPLE_CALL"
BEGIN_AG = "# BEGIN OPT20PCT_TRACK_E_HIER_AG_CHUNKED"
END_AG = "# END OPT20PCT_TRACK_E_HIER_AG_CHUNKED"

# `GPUModelRunner` method that the greedy Wave-1 track injects; Track E lands its
# own two methods immediately before it and its call site immediately after the
# greedy call site, so the two tracks compose without touching each other.
GREEDY_METHOD_ANCHOR = "    def _try_tp_local_greedy_sample("

GREEDY_CALL_ANCHOR = (
    "        fast_greedy = self._try_tp_local_greedy_sample(\n"
    "            hidden_states, input_batch, grammar_output\n"
    "        )\n"
    "        if fast_greedy is not None:\n"
    "            return fast_greedy\n"
)

# `Sm80CudaCommunicator.all_gather` (fork `cuda_communicator.py`, the
# `VLLM_HOST_ALLREDUCE` host-shm fast path).  Track E lands right after the
# existing `should_host_ag` block, before upstream's `super().all_gather(...)`.
AG_ANCHOR = (
    "    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:\n"
    "        hostshm_comm = self.hostshm_comm\n"
    "        if hostshm_comm is not None and hostshm_comm.should_host_ag(input_):\n"
    "            if dim < 0:\n"
    "                dim += input_.dim()\n"
    "            input_size = input_.size()\n"
    "            out = hostshm_comm.host_all_gather(input_)\n"
    "            if dim != 0:\n"
    "                out = out.movedim(0, dim)\n"
    "            return out.reshape(\n"
    "                input_size[:dim]\n"
    "                + (self.world_size * input_size[dim],)\n"
    "                + input_size[dim + 1 :]\n"
    "            )\n"
)


# ---------------------------------------------------------------------------
# C ABI of the six `/opt/hdlab/libsm80_kernels.so` symbols (`argmax_sm80.cu`).
# Exported so `verify_track_e_prob_sample.py` binds the exact same signatures;
# `--cpu-selftest` re-parses them out of the injected source and asserts the two
# tables are identical, so they cannot drift.
# ---------------------------------------------------------------------------
ARG_TYPES = {
    "sm80_tp_local_gumbel_argmax_pack": (
        _ct.c_void_p,  # logits
        _ct.c_void_p,  # pkt_out
        _ct.c_void_p,  # logits_cache_opt
        _ct.c_int64,  # cache_stride0_elems
        _ct.c_int64,  # cache_stride1_elems
        _ct.c_int,  # cache_col
        _ct.c_void_p,  # idx_mapping
        _ct.c_int,  # idx_is_i64
        _ct.c_void_p,  # temp
        _ct.c_void_p,  # seeds
        _ct.c_void_p,  # pos
        _ct.c_int,  # M
        _ct.c_int,  # valid
        _ct.c_int64,  # row_stride_bytes
        _ct.c_int,  # vocab_start
        _ct.c_int,  # dtype_code
        _ct.c_int,  # is_drafting
        _ct.c_int,  # apply_temperature
        _ct.c_void_p,  # stream_ptr
    ),
    "sm80_tp_ag_reduce_argmax": (
        _ct.c_void_p,  # gathered
        _ct.c_void_p,  # out_ids
        _ct.c_int,  # M
        _ct.c_int,  # tp
        _ct.c_void_p,  # stream_ptr
    ),
    "sm80_tp_prob_verify_pack": (
        _ct.c_void_p,  # target_logits
        _ct.c_int64,  # t_row_stride_bytes
        _ct.c_int,  # t_dtype_code
        _ct.c_void_p,  # draft_logits
        _ct.c_int64,  # d_stride0_bytes
        _ct.c_int64,  # d_stride1_bytes
        _ct.c_int,  # d_dtype_code
        _ct.c_void_p,  # draft_sampled
        _ct.c_int,  # draft_is_i32
        _ct.c_void_p,  # cu_num_logits
        _ct.c_void_p,  # idx_mapping
        _ct.c_int,  # idx_is_i64
        _ct.c_void_p,  # temp
        _ct.c_void_p,  # suffix_override_u8_opt
        _ct.c_void_p,  # pkt_out
        _ct.c_int,  # M
        _ct.c_int,  # num_reqs
        _ct.c_int,  # valid
        _ct.c_int,  # vocab_start
        _ct.c_void_p,  # stream_ptr
    ),
    "sm80_tp_prob_verify_decide": (
        _ct.c_void_p,  # gathered_pkt
        _ct.c_void_p,  # draft_sampled
        _ct.c_int,  # draft_is_i32
        _ct.c_void_p,  # cu_num_logits
        _ct.c_void_p,  # idx_mapping
        _ct.c_int,  # idx_is_i64
        _ct.c_void_p,  # temp
        _ct.c_void_p,  # seeds
        _ct.c_void_p,  # pos
        _ct.c_void_p,  # suffix_override_u8_opt
        _ct.c_void_p,  # sampled_out
        _ct.c_void_p,  # num_sampled_out
        _ct.c_void_p,  # rejected_step_out
        _ct.c_void_p,  # target_lse_out
        _ct.c_void_p,  # draft_lse_out
        _ct.c_int,  # num_reqs
        _ct.c_int,  # tp
        _ct.c_int,  # width
        _ct.c_void_p,  # stream_ptr
    ),
    "sm80_tp_prob_resample_pack": (
        _ct.c_void_p,  # target_logits
        _ct.c_int64,  # t_row_stride_bytes
        _ct.c_int,  # t_dtype_code
        _ct.c_void_p,  # draft_logits
        _ct.c_int64,  # d_stride0_bytes
        _ct.c_int64,  # d_stride1_bytes
        _ct.c_int,  # d_dtype_code
        _ct.c_void_p,  # draft_sampled
        _ct.c_int,  # draft_is_i32
        _ct.c_void_p,  # cu_num_logits
        _ct.c_void_p,  # idx_mapping
        _ct.c_int,  # idx_is_i64
        _ct.c_void_p,  # rejected_step
        _ct.c_void_p,  # target_lse
        _ct.c_void_p,  # draft_lse
        _ct.c_void_p,  # temp
        _ct.c_void_p,  # seeds
        _ct.c_void_p,  # pos
        _ct.c_void_p,  # suffix_override_u8_opt
        _ct.c_void_p,  # pkt_out
        _ct.c_int,  # num_reqs
        _ct.c_int,  # valid
        _ct.c_int,  # vocab_start
        _ct.c_void_p,  # stream_ptr
    ),
    "sm80_tp_prob_resample_insert": (
        _ct.c_void_p,  # gathered_pkt
        _ct.c_void_p,  # rejected_step
        _ct.c_void_p,  # sampled_out
        _ct.c_int,  # num_reqs
        _ct.c_int,  # tp
        _ct.c_int,  # width
        _ct.c_void_p,  # stream_ptr
    ),
}


PROB_METHODS_BLOCK = r'''    # BEGIN OPT20PCT_TRACK_E_PROB_SAMPLE_METHODS
    @classmethod
    def _load_hdlab_prob_sample_lib(cls):
        """Bind the six Track E `hdlab` TP-local sampling kernels (fail closed).

        Cached on the class as `(so_path, lib)`; an env path change rebinds.
        A missing `.so` or a missing symbol disables the fast path for that
        path (`(so_path, None)`) instead of raising inside `sample()`.
        """
        import ctypes

        so_path = os.environ.get(
            "VLLM_HDLAB_SM80_KERNELS_SO", "/opt/hdlab/libsm80_kernels.so"
        )
        state = getattr(cls, "_hdlab_prob_lib_state", None)
        if state is not None and state[0] == so_path:
            return state[1]
        _argtypes = {
            # logits, pkt_out, logits_cache_opt, cache_stride0_elems,
            # cache_stride1_elems, cache_col, idx_mapping, idx_is_i64, temp,
            # seeds, pos, M, valid, row_stride_bytes, vocab_start, dtype_code,
            # is_drafting, apply_temperature, stream_ptr
            "sm80_tp_local_gumbel_argmax_pack": [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int64,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p,
            ],
            # gathered, out_ids, M, tp, stream_ptr
            "sm80_tp_ag_reduce_argmax": [
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p,
            ],
            # target_logits, t_row_stride_bytes, t_dtype_code, draft_logits,
            # d_stride0_bytes, d_stride1_bytes, d_dtype_code, draft_sampled,
            # draft_is_i32, cu_num_logits, idx_mapping, idx_is_i64, temp,
            # suffix_override_u8_opt, pkt_out, M, num_reqs, valid, vocab_start,
            # stream_ptr
            "sm80_tp_prob_verify_pack": [
                ctypes.c_void_p, ctypes.c_int64, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p,
            ],
            # gathered_pkt, draft_sampled, draft_is_i32, cu_num_logits,
            # idx_mapping, idx_is_i64, temp, seeds, pos,
            # suffix_override_u8_opt, sampled_out, num_sampled_out,
            # rejected_step_out, target_lse_out, draft_lse_out, num_reqs, tp,
            # width, stream_ptr
            "sm80_tp_prob_verify_decide": [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p,
            ],
            # target_logits, t_row_stride_bytes, t_dtype_code, draft_logits,
            # d_stride0_bytes, d_stride1_bytes, d_dtype_code, draft_sampled,
            # draft_is_i32, cu_num_logits, idx_mapping, idx_is_i64,
            # rejected_step, target_lse, draft_lse, temp, seeds, pos,
            # suffix_override_u8_opt, pkt_out, num_reqs, valid, vocab_start,
            # stream_ptr
            "sm80_tp_prob_resample_pack": [
                ctypes.c_void_p, ctypes.c_int64, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p,
            ],
            # gathered_pkt, rejected_step, sampled_out, num_reqs, tp, width,
            # stream_ptr
            "sm80_tp_prob_resample_insert": [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p,
            ],
        }
        try:
            lib = ctypes.CDLL(so_path)
            for _name, _at in _argtypes.items():
                _kfn = getattr(lib, _name)
                _kfn.argtypes = _at
                _kfn.restype = ctypes.c_int
        except (OSError, AttributeError) as exc:
            _warn = getattr(logger, "warning_once", None) or logger.warning
            _warn("DSV41: TP-local prob sampling disabled (%s: %s)", so_path, exc)
            cls._hdlab_prob_lib_state = (so_path, None)
            return None
        cls._hdlab_prob_lib_state = (so_path, lib)
        return lib

    def _try_tp_local_prob_sample(self, hidden_states, input_batch, grammar_output):
        """Track E: `T > 0` TP-local probabilistic sampling (no full-vocab AG).

        Each rank reduces its own vocab shard to a 4-float packet per logit row
        (`argmax_sm80.cu`), the four packets are all-gathered as
        `num_logits x 4 * tp` float32 (16 B/row instead of `D * elem_size`), and
        every rank replays the *same* reduction, so the sampled ids are
        bit-exact across TP ranks without an extra broadcast.  Spec decode uses
        the Leviathan verify/resample packets the same way.

        Every fail-closed test below is rank-symmetric and runs before the first
        collective: one rank falling back while another proceeds would deadlock
        inside `all_gather_columns`.
        """
        if os.environ.get("VLLM_OPT_TP_LOCAL_PROB_SAMPLE", "0") != "1":
            return None
        import ctypes

        if self.batch_sharder is not None:
            return None
        if input_batch.num_reqs == 0 or input_batch.logits_indices.shape[0] == 0:
            return None
        if grammar_output is not None:
            return None
        if getattr(self, "masked_token_ids", None) is not None:
            return None
        sampler = self.sampler
        if sampler is None:
            return None
        # P0-2: only the stock `Sampler` may take this path, on EVERY step
        # (prefill, non-spec decode and spec decode alike).  `GPUWatermarkSampler`
        # and any other sampler subclass own their own post-GEMM logic, which
        # reads state after the local GEMM and would run rank-asymmetrically
        # here (and then desynchronise the next TP collective).
        if type(sampler).__name__ != "Sampler":
            return None
        if (
            getattr(getattr(self, "vllm_config", None), "watermark_config", None)
            is not None
        ):
            return None
        if (
            sampler.compute_nans
            or sampler.return_sampling_mask
            or sampler.trace_replay_state is not None
            or getattr(sampler, "use_fp64_gumbel", False)
        ):
            return None
        # P1-4: the VLM wrapper (`DeepseekV41ForCausalLM`) and the text-only
        # `DeepseekV41LLMForCausalLM` both expose `compute_logits_local` on the
        # *outer* model, so it is required and called there; only the `lm_head` /
        # `logits_processor` / `yoco` inspection goes through `language_model`.
        if not hasattr(self.model, "compute_logits_local"):
            return None
        lm_model = (
            self.model.language_model
            if hasattr(self.model, "language_model")
            else self.model
        )
        # P0-1: a prefill-only (`yoco`) language model never samples logits
        # (`DeepseekV4ForCausalLM` stores `yoco_prefill_only` on `lm_model.model`).
        if getattr(lm_model, "yoco_prefill_only", False) or getattr(
            getattr(lm_model, "model", None), "yoco_prefill_only", False
        ):
            return None
        lm_head = getattr(lm_model, "lm_head", None)
        lp = getattr(lm_model, "logits_processor", None)
        if (
            lm_head is None
            or lp is None
            or not getattr(lp, "use_all_gather", True)
            or getattr(lp, "logits_as_input", False)
            or getattr(lp, "soft_cap", None) is not None
        ):
            return None
        # P2-2: `scale` must be a *finite positive* float.  `getattr(...) <= 0.0`
        # is False for both `NaN` (all comparisons are False) and `+inf`, so a
        # non-finite scale would silently sail into the local GEMM.
        try:
            _lp_scale = float(getattr(lp, "scale", 1.0))
        except (TypeError, ValueError):
            return None
        if not (0.0 < _lp_scale < float("inf")):
            return None
        # P0-1: an LM head or logits processor that carries LoRA adapters
        # (`LogitsProcessorWithLoRA` / `ColumnParallelLinearWithLoRA`) applies the
        # adapter *inside* the local GEMM, so the plain shard geometry the
        # kernels assume no longer holds; `lora_config` means the runner may also
        # swap adapters mid-step.  All three tests are rank-uniform, hence safe to
        # fail closed before any collective or GEMM.
        if (
            hasattr(lp, "base_layer")
            or hasattr(lm_head, "base_layer")
            or getattr(self, "lora_config", None) is not None
        ):
            return None
        # P0-1: the TP / shard invariants below are *rank-uniform* (every rank
        # owns the same `lm_head` geometry), so failing closed on them can never
        # desynchronise a collective -- unlike anything checked after the GEMM.
        tp_size = getattr(lm_head, "tp_size", 1)
        try:
            tp_size = int(tp_size)
        except (TypeError, ValueError):
            return None
        if tp_size <= 1:
            return None
        shard_idx = getattr(lm_head, "shard_indices", None)
        if shard_idx is None:
            return None
        part_size = getattr(lm_head, "num_embeddings_per_partition", None)
        if part_size is None:
            return None
        try:
            part_size = int(part_size)
            org_vocab_size = int(getattr(lp, "org_vocab_size", None))
        except (TypeError, ValueError):
            return None
        if part_size <= 0 or org_vocab_size <= 0:
            return None
        # Every rank must own at least one *real* vocab column, otherwise the
        # last rank's `valid_cols == 0` packet is all -inf while its peers are
        # not, i.e. one rank would have to fall back after the GEMM.
        if org_vocab_size <= (tp_size - 1) * part_size:
            return None
        # P0-3: added (adapter / prompt-adapted) vocabulary repads the shard
        # layout; the kernels only model the plain padded-org-vocab case.
        try:
            num_added = int(getattr(shard_idx, "num_added_elements", 0))
            num_added_padded = int(
                getattr(shard_idx, "num_added_elements_padded", 0)
            )
            vocab_offset = int(shard_idx.padded_org_vocab_start_index)
            org_start = int(
                getattr(shard_idx, "org_vocab_start_index", vocab_offset)
            )
            num_org_elements = int(shard_idx.num_org_elements)
        except (TypeError, ValueError, AttributeError):
            return None
        if (
            num_added != 0
            or num_added_padded != 0
            or org_start != vocab_offset
        ):
            return None
        # Plain vocab *padding* (`vocab_size > org_vocab_size` with no added
        # elements) is fine: the tail columns are simply never sampled.
        valid_cols = min(num_org_elements, max(0, org_vocab_size - vocab_offset))
        if valid_cols <= 0 or valid_cols > part_size:
            return None
        # NOTE: `needs_logits_processing` is deliberately *not* rejected: any
        # `T != 1.0` request sets it, and APEX/APC argmax reuse is handled by the
        # kernels.  Only the four sampling knobs the fast path actually folds in
        # (`temp`, `top_p`, `top_k`, `min_p`), grammar/mask/logprob side channels
        # and the RNG mode are gated.
        idx_np = input_batch.idx_mapping_np
        ss = sampler.sampling_states
        temp_np = ss.temperature.np[idx_np]
        if bool(np.any(sampler.may_mask_logits[idx_np])):
            return None
        # P1-9: a subnormal positive temperature (`0 < T < 1e-5`) overflows
        # `logit / T` inside the kernel, so it must fail closed just like a
        # negative one.  `T == 0` (greedy) and `T >= 1e-5` are supported.
        if not bool(
            np.all(np.isfinite(temp_np) & ((temp_np == 0.0) | (temp_np >= 1e-5)))
        ):
            return None
        if not bool(np.all(ss.top_p.np[idx_np] == 1.0)):
            return None
        if not bool(np.all(ss.top_k.np[idx_np] == ss.vocab_size)):
            return None
        if not bool(np.all(ss.min_p.np[idx_np] == 0.0)):
            return None
        if sampler.get_logprobs_dims(idx_np) is not None:
            return None
        is_spec = (
            input_batch.num_draft_tokens > 0 and self.rejection_sampler is not None
        )
        if not is_spec and int(input_batch.logits_indices.shape[0]) != int(
            input_batch.num_reqs
        ):
            return None
        width = 1
        if is_spec:
            rs = self.rejection_sampler
            if self.speculator is None:
                return None
            # Only the stock Leviathan `RejectionSampler` is bit-reproducible
            # here: block verification, watermark keys, synthetic rates and the
            # fly window all consume *post-GEMM* state.
            if type(rs).__name__ != "RejectionSampler":
                return None
            if getattr(self.speculator, "draft_logits", None) is not None:
                return None
            if (
                getattr(rs, "use_block_verification", False)
                or getattr(rs, "watermark_key", None) is not None
                or getattr(rs, "synthetic_conditional_rates", None) is not None
                or getattr(rs, "fly_window_size", 0) > 0
            ):
                return None
            # P0-4: exactly one sampled token per step, so `cu_num_logits` is a
            # plain `width`-span table the kernels can index by step.
            if (
                int(
                    getattr(
                        getattr(self, "model_state", None),
                        "num_new_sampled_tokens_per_step",
                        1,
                    )
                )
                != 1
            ):
                return None
            width = int(getattr(rs, "num_speculative_steps", 0)) + 1
            if width < 2:
                return None
            # P1-1: under `adaptive_verification` `reallocate_drafts()` may
            # unevenly reallocate drafts across requests on the GPU (up to
            # `self.decode_query_len` for one request), so the CPU mirror
            # `cu_num_logits_np` is the *only* pre-GEMM view of each request's
            # span.  Both that table and `decode_query_len` must stay `<= width`,
            # and a missing/malformed table must fail closed: the kernels index
            # rows by step, so a wider span would silently drop or alias rows.
            cu_np = getattr(input_batch, "cu_num_logits_np", None)
            if cu_np is None:
                return None
            try:
                cu_arr = np.asarray(cu_np)
            except (TypeError, ValueError):
                return None
            if cu_arr.ndim != 1 or int(cu_arr.size) < 2:
                return None
            if int(cu_arr.size) != int(input_batch.num_reqs) + 1:
                return None
            try:
                if int(cu_arr[0]) != 0:
                    return None
                diffs = np.diff(cu_arr)
                if int(diffs.min()) < 0 or int(diffs.max()) > width:
                    return None
                decode_query_len = int(getattr(self, "decode_query_len", width))
            except (TypeError, ValueError):
                return None
            if decode_query_len > width:
                return None
        # Library + RNG tensor dtypes are checked *before* `compute_logits_local`
        # so a fallback burns zero GEMM time.
        lib = self._load_hdlab_prob_sample_lib()
        if lib is None:
            return None
        temp_gpu = ss.temperature.gpu
        seeds_gpu = ss.seeds.gpu
        if (
            not temp_gpu.is_cuda
            or temp_gpu.dtype != torch.float32
            or not temp_gpu.is_contiguous()
            or not seeds_gpu.is_cuda
            or seeds_gpu.dtype != torch.int64
            or not seeds_gpu.is_contiguous()
        ):
            return None
        # P1-4: a temperature / seed buffer on a *foreign* device would be read
        # by kernels launched on `dev` (or silently pull the GEMM across devices),
        # so reject it before the GEMM like every other rank-uniform invariant.
        if getattr(self, "device", None) is not None and (
            temp_gpu.device != self.device or seeds_gpu.device != self.device
        ):
            return None
        # P0-1: bind the collective *before* the GEMM (rank-uniform ImportError
        # -> fail closed, never a half-patched rank).
        try:
            from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.columns import (  # noqa: E501
                all_gather_columns,
            )
        except ImportError:
            return None
        sample_hidden_states = hidden_states[input_batch.logits_indices]
        local_logits = self.model.compute_logits_local(sample_hidden_states)
        dtype_map = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}
        # Every rank runs the identical `lm_head`, so device / rank / dtype / (M,
        # part_size) shape are rank-uniform and may fail closed.
        if (
            not local_logits.is_cuda
            or local_logits.dim() != 2
            or local_logits.dtype not in dtype_map
        ):
            return None
        if (
            int(local_logits.shape[0])
            != int(input_batch.logits_indices.shape[0])
            or int(local_logits.shape[1]) != part_size
        ):
            return None
        if int(local_logits.shape[1]) < valid_cols:
            # Unreachable while `valid_cols <= part_size`, but a `None` here
            # could split the ranks across the collective, so it is fatal.
            raise RuntimeError(
                "DSV41: TP-local prob sample shard width "
                f"{int(local_logits.shape[1])} < valid_cols {valid_cols}"
            )
        if local_logits.stride(1) != 1:
            local_logits = local_logits.contiguous()
        num_logits = int(local_logits.shape[0])
        t_dtype_code = dtype_map[local_logits.dtype]
        t_row_stride_bytes = int(local_logits.stride(0) * local_logits.element_size())
        dev = local_logits.device
        # P1-7: a foreign device would split the rank from its sampler buffers.
        if getattr(self, "device", None) is not None and dev != self.device:
            return None
        with torch.cuda.device(dev):
            from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected

            def _stream_ptr():
                # Refreshed before every launch: `all_gather_columns` is free to
                # run on a different stream than the one we entered with.
                return ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

            if not is_spec:
                idx_map = input_batch.expanded_idx_mapping
                if idx_map.dtype not in (torch.int32, torch.int64):
                    idx_map = idx_map.to(torch.int32)
                if not idx_map.is_contiguous():
                    idx_map = idx_map.contiguous()
                idx_is_i64 = 1 if idx_map.dtype == torch.int64 else 0
                pos_t = input_batch.positions[input_batch.logits_indices]
                if pos_t.dtype != torch.int64:
                    pos_t = pos_t.to(torch.int64)
                pos_t = pos_t.contiguous()
                local_pkt = torch.empty(
                    (num_logits, 4), dtype=torch.float32, device=dev
                )
                rc = lib.sm80_tp_local_gumbel_argmax_pack(
                    local_logits.data_ptr(),
                    local_pkt.data_ptr(),
                    None,
                    0,
                    0,
                    0,
                    idx_map.data_ptr(),
                    idx_is_i64,
                    temp_gpu.data_ptr(),
                    seeds_gpu.data_ptr(),
                    pos_t.data_ptr(),
                    num_logits,
                    valid_cols,
                    t_row_stride_bytes,
                    vocab_offset,
                    t_dtype_code,
                    0,
                    1,
                    _stream_ptr(),
                )
                if rc != 0:
                    raise RuntimeError(
                        f"DSV41: sm80_tp_local_gumbel_argmax_pack failed rc={rc}"
                    )
                # Same-stream allocator reuse is stream-ordered, so dropping the
                # logits here is safe and lets the AG reuse the block.
                del local_logits
                gathered_pkt = all_gather_columns(local_pkt).contiguous()
                # P2-1: an explicit raise, not an `assert`, so `python -O` /
                # `PYTHONOPTIMIZE=1` cannot strip a post-collective invariant.
                if not (
                    gathered_pkt.shape == (num_logits, tp_size * 4)
                    and gathered_pkt.dtype == torch.float32
                ):
                    raise RuntimeError(
                        "DSV41: bad prob-sample packet "
                        f"{tuple(gathered_pkt.shape)} {gathered_pkt.dtype}"
                    )
                sampled = torch.empty(
                    (num_logits, 1), dtype=torch.int64, device=dev
                )
                rc = lib.sm80_tp_ag_reduce_argmax(
                    gathered_pkt.data_ptr(),
                    sampled.data_ptr(),
                    num_logits,
                    tp_size,
                    _stream_ptr(),
                )
                if rc != 0:
                    raise RuntimeError(
                        f"DSV41: sm80_tp_ag_reduce_argmax failed rc={rc}"
                    )
                num_sampled, num_rejected = get_num_sampled_and_rejected(
                    input_batch.seq_lens.new_ones(input_batch.num_reqs),
                    input_batch.seq_lens,
                    input_batch.cu_num_logits,
                    input_batch.idx_mapping,
                    sampler.req_states.prefill_len.gpu,
                )
            else:
                from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
                    gather_draft_sampled,
                )

                draft_sampled, pos_t = gather_draft_sampled(
                    input_batch.input_ids,
                    input_batch.positions,
                    input_batch.logits_indices,
                    input_batch.expanded_idx_mapping,
                    input_batch.expanded_local_pos,
                    sampler.req_states.prefill_len.gpu,
                )
                if draft_sampled.dtype not in (torch.int32, torch.int64):
                    draft_sampled = draft_sampled.to(torch.int32)
                if not draft_sampled.is_contiguous():
                    draft_sampled = draft_sampled.contiguous()
                draft_is_i32 = 1 if draft_sampled.dtype == torch.int32 else 0
                if pos_t.dtype != torch.int64:
                    pos_t = pos_t.to(torch.int64)
                pos_t = pos_t.contiguous()
                cu_num_logits = input_batch.cu_num_logits
                if cu_num_logits.dtype != torch.int32:
                    cu_num_logits = cu_num_logits.to(torch.int32)
                cu_num_logits = cu_num_logits.contiguous()
                idx_map = input_batch.idx_mapping
                if idx_map.dtype not in (torch.int32, torch.int64):
                    idx_map = idx_map.to(torch.int32)
                if not idx_map.is_contiguous():
                    idx_map = idx_map.contiguous()
                idx_is_i64 = 1 if idx_map.dtype == torch.int64 else 0
                num_reqs = int(input_batch.num_reqs)
                local_pkt = torch.empty(
                    (num_logits, 4), dtype=torch.float32, device=dev
                )
                rc = lib.sm80_tp_prob_verify_pack(
                    local_logits.data_ptr(),
                    t_row_stride_bytes,
                    t_dtype_code,
                    None,
                    0,
                    0,
                    0,
                    draft_sampled.data_ptr(),
                    draft_is_i32,
                    cu_num_logits.data_ptr(),
                    idx_map.data_ptr(),
                    idx_is_i64,
                    temp_gpu.data_ptr(),
                    None,
                    local_pkt.data_ptr(),
                    num_logits,
                    num_reqs,
                    valid_cols,
                    vocab_offset,
                    _stream_ptr(),
                )
                if rc != 0:
                    raise RuntimeError(
                        f"DSV41: sm80_tp_prob_verify_pack failed rc={rc}"
                    )
                gathered_pkt = all_gather_columns(local_pkt).contiguous()
                if not (
                    gathered_pkt.shape == (num_logits, tp_size * 4)
                    and gathered_pkt.dtype == torch.float32
                ):
                    raise RuntimeError(
                        "DSV41: bad verify packet "
                        f"{tuple(gathered_pkt.shape)} {gathered_pkt.dtype}"
                    )
                # P1-2: deterministic `-1` tail, so `sampled[r, n:]` is identical
                # on every rank instead of uninitialised VRAM (a diff or a
                # cross-rank compare would otherwise read whatever was there).
                sampled = torch.full(
                    (num_reqs, width), -1, dtype=torch.int64, device=dev
                )
                out_num_sampled = torch.empty(
                    (num_reqs,), dtype=torch.int32, device=dev
                )
                rejected_step = torch.empty(
                    (num_reqs,), dtype=torch.int32, device=dev
                )
                target_lse = torch.empty((num_reqs,), dtype=torch.float32, device=dev)
                draft_lse = torch.empty((num_reqs,), dtype=torch.float32, device=dev)
                rc = lib.sm80_tp_prob_verify_decide(
                    gathered_pkt.data_ptr(),
                    draft_sampled.data_ptr(),
                    draft_is_i32,
                    cu_num_logits.data_ptr(),
                    idx_map.data_ptr(),
                    idx_is_i64,
                    temp_gpu.data_ptr(),
                    seeds_gpu.data_ptr(),
                    pos_t.data_ptr(),
                    None,
                    sampled.data_ptr(),
                    out_num_sampled.data_ptr(),
                    rejected_step.data_ptr(),
                    target_lse.data_ptr(),
                    draft_lse.data_ptr(),
                    num_reqs,
                    tp_size,
                    width,
                    _stream_ptr(),
                )
                if rc != 0:
                    raise RuntimeError(
                        f"DSV41: sm80_tp_prob_verify_decide failed rc={rc}"
                    )
                resample_pkt = torch.empty(
                    (num_reqs, 4), dtype=torch.float32, device=dev
                )
                rc = lib.sm80_tp_prob_resample_pack(
                    local_logits.data_ptr(),
                    t_row_stride_bytes,
                    t_dtype_code,
                    None,
                    0,
                    0,
                    0,
                    draft_sampled.data_ptr(),
                    draft_is_i32,
                    cu_num_logits.data_ptr(),
                    idx_map.data_ptr(),
                    idx_is_i64,
                    rejected_step.data_ptr(),
                    target_lse.data_ptr(),
                    draft_lse.data_ptr(),
                    temp_gpu.data_ptr(),
                    seeds_gpu.data_ptr(),
                    pos_t.data_ptr(),
                    None,
                    resample_pkt.data_ptr(),
                    num_reqs,
                    valid_cols,
                    vocab_offset,
                    _stream_ptr(),
                )
                if rc != 0:
                    raise RuntimeError(
                        f"DSV41: sm80_tp_prob_resample_pack failed rc={rc}"
                    )
                # `local_logits` MUST stay alive until `resample_pack` is done.
                del local_logits
                gathered_resample = all_gather_columns(resample_pkt).contiguous()
                if not (
                    gathered_resample.shape == (num_reqs, tp_size * 4)
                    and gathered_resample.dtype == torch.float32
                ):
                    raise RuntimeError(
                        "DSV41: bad resample packet "
                        f"{tuple(gathered_resample.shape)} {gathered_resample.dtype}"
                    )
                rc = lib.sm80_tp_prob_resample_insert(
                    gathered_resample.data_ptr(),
                    rejected_step.data_ptr(),
                    sampled.data_ptr(),
                    num_reqs,
                    tp_size,
                    width,
                    _stream_ptr(),
                )
                if rc != 0:
                    raise RuntimeError(
                        f"DSV41: sm80_tp_prob_resample_insert failed rc={rc}"
                    )
                num_sampled, num_rejected = get_num_sampled_and_rejected(
                    out_num_sampled,
                    input_batch.seq_lens,
                    input_batch.cu_num_logits,
                    input_batch.idx_mapping,
                    sampler.req_states.prefill_len.gpu,
                )
        _info = getattr(logger, "info_once", None) or logger.info
        _info(
            "DSV41: TP-local prob/mixed verification active (tp=%d, valid_cols=%d)",
            tp_size,
            valid_cols,
        )
        return (
            SamplerOutput(
                sampled_token_ids=sampled,
                logprobs_tensors=None,
                num_nans=None,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                sampling_mask_tensors=None,
            ),
            num_sampled,
            num_rejected,
        )
    # END OPT20PCT_TRACK_E_PROB_SAMPLE_METHODS
'''

PROB_CALL_BLOCK = """        # BEGIN OPT20PCT_TRACK_E_PROB_SAMPLE_CALL
        fast_prob = self._try_tp_local_prob_sample(
            hidden_states, input_batch, grammar_output
        )
        if fast_prob is not None:
            return fast_prob
        # END OPT20PCT_TRACK_E_PROB_SAMPLE_CALL
"""

AG_CHUNKED_BLOCK = """        # BEGIN OPT20PCT_TRACK_E_HIER_AG_CHUNKED
        if (
            hostshm_comm is not None
            and os.environ.get("VLLM_HIER_AG_CHUNKED", "0") == "1"
            and not hostshm_comm.disabled
            and getattr(hostshm_comm, "_hier_mode", False)
            and os.environ.get("VLLM_HIER_AG_DISABLE", "0") != "1"
            and getattr(hostshm_comm, "world_size", self.world_size)
            == self.world_size
            and getattr(hostshm_comm, "device", input_.device) == input_.device
            and input_.is_cuda
            and input_.dim() == 2
        ):
            norm_dim = dim + 2 if dim < 0 else dim
            if norm_dim == 1:
                rows, cols = input_.shape
                row_bytes = cols * input_.element_size()
                nbytes = rows * row_bytes
                ag_max = int(getattr(hostshm_comm, "hier_ag_max", 0))
                # A malformed byte cap must fail closed: raising here would
                # abort a collective (or a CUDA graph capture) mid-flight.
                try:
                    max_chunked = int(
                        os.environ.get(
                            "VLLM_HIER_AG_CHUNKED_MAX_BYTES", str(64 * 1024 * 1024)
                        )
                    )
                except (TypeError, ValueError):
                    max_chunked = 0
                # `should_host_ag` already refused this payload, so it is either
                # above the 4 MiB DMA window or misaligned; only a row-aligned
                # payload no bigger than `max_chunked` can be sliced instead.
                if (
                    rows > 0
                    and row_bytes > 0
                    and (row_bytes % 16 == 0)
                    and ag_max >= row_bytes
                    and ag_max < nbytes <= max_chunked
                ):
                    inp = input_.contiguous()
                    # `host_all_gather` allocates its staging scratch lazily;
                    # an unaligned contiguous slice would make it allocate
                    # inside CUDA graph capture, so refuse and let the caller
                    # fall through to the pre-existing path.
                    if (inp.data_ptr() & 15) == 0:
                        chunk_rows = ag_max // row_bytes
                        out = torch.empty(
                            (rows, self.world_size * cols),
                            dtype=inp.dtype,
                            device=inp.device,
                        )
                        out_view = out.view(rows, self.world_size, cols)
                        for r0 in range(0, rows, chunk_rows):
                            r1 = min(rows, r0 + chunk_rows)
                            gathered = hostshm_comm.host_all_gather(inp[r0:r1])
                            out_view[r0:r1].copy_(gathered.movedim(0, 1))
                            del gathered
                        _info = getattr(logger, "info_once", None) or logger.info
                        _info(
                            "DSV41: HierNv12 chunked AllGather active "
                            "(dtype=%s, ag_max=%d, max_chunked=%d)",
                            inp.dtype,
                            ag_max,
                            max_chunked,
                        )
                        return out
        # END OPT20PCT_TRACK_E_HIER_AG_CHUNKED
"""


def _splice(
    text: str,
    *,
    name: str,
    begin: str,
    end: str,
    anchor: str,
    block: str,
    where: str,
    pad_before: str = "",
    pad_after: str = "",
) -> tuple[str | None, str]:
    """Insert `block` at `anchor`, or upgrade the existing marker pair in place.

    Returns `(new_text_or_None, action)` with `action` in
    `{"apply", "upgrade", "skip"}`; `None` (action `skip`) means the block is
    already byte-identical, i.e. 0 edits on an idempotent re-run.
    """
    b = text.find(begin)
    e = text.find(end)
    n_b, n_e = text.count(begin), text.count(end)
    if n_b or n_e:
        if n_b != 1 or n_e != 1:
            raise RuntimeError(
                f"[FAIL] {name}: half-present or duplicate marker pair "
                f"({begin!r} found {n_b}x, {end!r} found {n_e}x)"
            )
        if e < b:
            raise RuntimeError(f"[FAIL] {name}: end marker precedes begin marker")
        line_start = text.rfind("\n", 0, b) + 1
        end_eol = text.find("\n", e)
        end_eol = len(text) if end_eol == -1 else end_eol + 1
        out = text[:line_start] + block + text[end_eol:]
        return (None, "skip") if out == text else (out, "upgrade")
    n = text.count(anchor)
    if n != 1:
        raise RuntimeError(
            f"[FAIL] {name}: expected exactly 1 anchor match, found {n} "
            f">>>{anchor.splitlines()[0][:80]}<<<"
        )
    if where == "before":
        i = text.index(anchor)
        out = text[:i] + pad_before + block + pad_after + text[i:]
    elif where == "after":
        i = text.index(anchor) + len(anchor)
        out = text[:i] + pad_before + block + pad_after + text[i:]
    else:  # pragma: no cover - programming error
        raise RuntimeError(f"unknown insert position {where!r}")
    return out, "apply"


def _write_atomic(path: str, text: str) -> None:
    """`py_compile` a sibling temp copy, keep the file mode, atomic `os.replace`."""
    parent = os.path.dirname(os.path.abspath(path))
    with tempfile.TemporaryDirectory(prefix=".te_", dir=parent) as td:
        tmp = os.path.join(td, os.path.basename(path))
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        py_compile.compile(
            tmp, cfile=os.path.join(td, "check.pyc"), doraise=True
        )
        shutil.copymode(path, tmp)
        os.replace(tmp, path)


def patch_model_runner(path: str, write: bool = True) -> int:
    """Inject `_load_hdlab_prob_sample_lib`/`_try_tp_local_prob_sample` + call."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    original = text
    for name, begin, end, anchor, block, where, pad_before, pad_after in (
        (
            "prob-sample-methods",
            BEGIN_METHODS,
            END_METHODS,
            GREEDY_METHOD_ANCHOR,
            PROB_METHODS_BLOCK,
            "before",
            "",
            "\n",
        ),
        (
            "prob-sample-call",
            BEGIN_CALL,
            END_CALL,
            GREEDY_CALL_ANCHOR,
            PROB_CALL_BLOCK,
            "after",
            "\n",
            "",
        ),
    ):
        new_text, action = _splice(
            text,
            name=name,
            begin=begin,
            end=end,
            anchor=anchor,
            block=block,
            where=where,
            pad_before=pad_before,
            pad_after=pad_after,
        )
        print(f"   {action:<8} {name}")
        if new_text is not None:
            text = new_text
    if text == original:
        return 0
    if write:
        _write_atomic(path, text)
        print(f"   py_compile   {os.path.basename(path)}")
    else:
        # A dry run still has to prove the *candidate* text compiles, otherwise
        # it would happily bless a block that explodes on the real box.
        compile(text, path, "exec")
        print(f"   dry-run      {os.path.basename(path)} (compiled, not written)")
    return 1


def patch_cuda_communicator(path: str, write: bool = True) -> int:
    """Inject the chunked HierNv12 BF16 AllGather loop."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    text, action = _splice(
        text,
        name="hier-ag-chunked",
        begin=BEGIN_AG,
        end=END_AG,
        anchor=AG_ANCHOR,
        block=AG_CHUNKED_BLOCK,
        where="after",
    )
    print(f"   {action:<8} hier-ag-chunked")
    if text is None:
        return 0
    if write:
        _write_atomic(path, text)
        print(f"   py_compile   {os.path.basename(path)}")
    else:
        compile(text, path, "exec")
        print(f"   dry-run      {os.path.basename(path)} (compiled, not written)")
    return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--overlays-dir", default=DEFAULT_OVERLAYS)
    ap.add_argument(
        "--only",
        choices=("all", "model_runner", "cuda_communicator"),
        default="all",
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    targets = []
    if args.only in ("all", "model_runner"):
        targets.append(("model_runner.py", patch_model_runner))
    if args.only in ("all", "cuda_communicator"):
        targets.append(("cuda_communicator.py", patch_cuda_communicator))

    # P2-4: all-or-nothing.  Every target must exist *before* the first write, so
    # a missing second target can never leave the first file half-upgraded while
    # the CLI exits 1.
    resolved = [(fname, fn, os.path.join(args.overlays_dir, fname)) for fname, fn in targets]
    missing = [(fname, path) for fname, _fn, path in resolved if not os.path.isfile(path)]
    if missing:
        for fname, path in missing:
            print(f"\n[ERROR] {fname}: NOT FOUND at {path}")
        print(
            f"\n[FAIL] Track E: {len(missing)} target file(s) missing, "
            "0 file(s) written (all-or-nothing: nothing was modified)."
        )
        return 1

    total = 0
    for fname, fn, path in resolved:
        print(f"\n== {path}")
        total += fn(path, write=not args.dry_run)
    print(f"\n[OK] Track E applied ({total} file(s) written).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
