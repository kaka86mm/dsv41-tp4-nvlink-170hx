#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track E patcher: exact certified TP-local `top_p` + `top_k` sampling and
speculative verification (`VLLM_OPT_TP_LOCAL_TOP_P=1`).

Injects `GPUModelRunner._load_tp_local_topp_lib()` and
`GPUModelRunner._try_tp_local_topp_sample()` into `<overlays-dir>/model_runner.py`
using BEGIN/END marker blocks (idempotent; a stale block is upgraded in place),
plus a call site immediately after the Track E prob-sample call block.

All kernels live in `OPT_TP_LOCAL_TOPP_LIB`
(default `/opt/opt20pct/libtp_local_topp_sm80.so`, built from
`opt20pct/tp_local_topp_sm80.cu`).  The fast path is 100% exact with a
fail-closed certificate: if any rank's local packet cannot certify the global
nucleus cutoff, every rank returns `None` and vLLM runs its stock fallback.

Usage:
    python3 opt20pct/patch_track_e_topp.py --overlays-dir <dir>
    python3 opt20pct/patch_track_e_topp.py --overlays-dir <dir> --dry-run
    python3 opt20pct/patch_track_e_topp.py --overlays-dir <dir> --check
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

BEGIN_METHODS = "# BEGIN OPT20PCT_TRACK_E_TOPP_METHODS"
END_METHODS = "# END OPT20PCT_TRACK_E_TOPP_METHODS"
BEGIN_CALL = "# BEGIN OPT20PCT_TRACK_E_TOPP_CALL"
END_CALL = "# END OPT20PCT_TRACK_E_TOPP_CALL"

GREEDY_METHOD_ANCHOR = "    def _try_tp_local_greedy_sample("
PROB_CALL_ANCHOR = "# END OPT20PCT_TRACK_E_PROB_SAMPLE_CALL\n"

# Exported C ABI of `tp_local_topp_sm80.cu`.  Kept in exact 1:1 order with the
# `extern "C"` declarations; `verify_track_e_topp.py --cpu-selftest` re-parses
# both the `.cu` source and the injected `_argtypes` table and asserts parity.
ARG_TYPES = {
    "sm80_tp_local_topk64_lse": (
        _ct.c_void_p,  # logits
        _ct.c_int64,  # row_stride_bytes
        _ct.c_int,  # dtype_code
        _ct.c_void_p,  # cu_num_logits_opt
        _ct.c_void_p,  # idx_mapping
        _ct.c_int,  # idx_is_i64
        _ct.c_void_p,  # temp
        _ct.c_void_p,  # pkt_out
        _ct.c_int,  # M
        _ct.c_int,  # num_reqs
        _ct.c_int,  # valid_cols
        _ct.c_int,  # vocab_offset
        _ct.c_void_p,  # stream_ptr
    ),
    "sm80_tp_topk_topp_sample": (
        _ct.c_void_p,  # gathered_pkt
        _ct.c_void_p,  # idx_mapping
        _ct.c_int,  # idx_is_i64
        _ct.c_void_p,  # temp
        _ct.c_void_p,  # top_p
        _ct.c_void_p,  # top_k
        _ct.c_void_p,  # seeds
        _ct.c_void_p,  # pos
        _ct.c_void_p,  # sampled_out
        _ct.c_void_p,  # all_certified
        _ct.c_int,  # M
        _ct.c_int,  # tp_size
        _ct.c_int,  # vocab_size
        _ct.c_void_p,  # stream_ptr
    ),
    "sm80_tp_topk_topp_sample_async": (
        _ct.c_void_p,  # gathered_pkt
        _ct.c_void_p,  # idx_mapping
        _ct.c_int,  # idx_is_i64
        _ct.c_void_p,  # temp
        _ct.c_void_p,  # top_p
        _ct.c_void_p,  # top_k
        _ct.c_void_p,  # seeds
        _ct.c_void_p,  # pos
        _ct.c_void_p,  # sampled_out
        _ct.c_void_p,  # all_certified
        _ct.c_int,  # M
        _ct.c_int,  # tp_size
        _ct.c_int,  # vocab_size
        _ct.c_void_p,  # stream_ptr
    ),
    "sm80_tp_topk_topp_verify_spec": (
        _ct.c_void_p,  # gathered_pkt
        _ct.c_void_p,  # draft_sampled
        _ct.c_int,  # draft_is_i32
        _ct.c_void_p,  # cu_num_logits
        _ct.c_void_p,  # idx_mapping
        _ct.c_int,  # idx_is_i64
        _ct.c_void_p,  # temp
        _ct.c_void_p,  # top_p
        _ct.c_void_p,  # top_k
        _ct.c_void_p,  # seeds
        _ct.c_void_p,  # pos
        _ct.c_void_p,  # sampled_out
        _ct.c_void_p,  # out_num_sampled
        _ct.c_void_p,  # all_certified
        _ct.c_int,  # num_reqs
        _ct.c_int,  # tp_size
        _ct.c_int,  # width
        _ct.c_int,  # vocab_size
        _ct.c_void_p,  # stream_ptr
    ),
    "sm80_tp_topk_topp_verify_spec_async": (
        _ct.c_void_p,  # gathered_pkt
        _ct.c_void_p,  # draft_sampled
        _ct.c_int,  # draft_is_i32
        _ct.c_void_p,  # cu_num_logits
        _ct.c_void_p,  # idx_mapping
        _ct.c_int,  # idx_is_i64
        _ct.c_void_p,  # temp
        _ct.c_void_p,  # top_p
        _ct.c_void_p,  # top_k
        _ct.c_void_p,  # seeds
        _ct.c_void_p,  # pos
        _ct.c_void_p,  # sampled_out
        _ct.c_void_p,  # out_num_sampled
        _ct.c_void_p,  # all_certified
        _ct.c_int,  # num_reqs
        _ct.c_int,  # tp_size
        _ct.c_int,  # width
        _ct.c_int,  # vocab_size
        _ct.c_void_p,  # stream_ptr
    ),
}


TOPP_METHODS_BLOCK = r'''    # BEGIN OPT20PCT_TRACK_E_TOPP_METHODS
    @classmethod
    def _load_tp_local_topp_lib(cls):
        """Bind the three Track E exact TP-local top_p/top_k kernels (fail closed).

        Cached on the class as `(so_path, lib)`; an env path change rebinds.
        A missing `.so` or a missing symbol disables the fast path instead of
        raising inside `sample()`.
        """
        import ctypes

        so_path = os.environ.get(
            "OPT_TP_LOCAL_TOPP_LIB",
            "/opt/opt20pct/libtp_local_topp_sm80.so",
        )
        state = getattr(cls, "_opt_topp_lib_state", None)
        if state is not None and state[0] == so_path:
            return state[1]
        _argtypes = {
            # logits, row_stride_bytes, dtype_code, cu_num_logits_opt,
            # idx_mapping, idx_is_i64, temp, pkt_out, M, num_reqs,
            # valid_cols, vocab_offset, stream_ptr
            "sm80_tp_local_topk64_lse": [
                ctypes.c_void_p, ctypes.c_int64, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p,
            ],
            # gathered_pkt, idx_mapping, idx_is_i64, temp, top_p, top_k,
            # seeds, pos, sampled_out, all_certified, M, tp_size, vocab_size,
            # stream_ptr
            "sm80_tp_topk_topp_sample": [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p,
            ],
            "sm80_tp_topk_topp_sample_async": [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p,
            ],
            # gathered_pkt, draft_sampled, draft_is_i32, cu_num_logits,
            # idx_mapping, idx_is_i64, temp, top_p, top_k, seeds, pos,
            # sampled_out, out_num_sampled, all_certified, num_reqs, tp_size,
            # width, vocab_size, stream_ptr
            "sm80_tp_topk_topp_verify_spec": [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p,
            ],
            "sm80_tp_topk_topp_verify_spec_async": [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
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
            _warn("DSV41: TP-local top_p/top_k disabled (%s: %s)", so_path, exc)
            cls._opt_topp_lib_state = (so_path, None)
            return None
        cls._opt_topp_lib_state = (so_path, lib)
        return lib

    def _try_tp_local_topp_sample(self, hidden_states, input_batch, grammar_output):
        """Track E: exact certified TP-local `top_p`/`top_k` sampling.

        Every guard below is rank-symmetric and runs BEFORE
        `compute_logits_local`, so an unsupported batch burns zero GEMM time and
        can never split ranks across the collective.  If the certificate fails
        (`all_certified != 1`), every rank returns `None` and vLLM runs its
        stock full-vocab fallback.
        """
        if os.environ.get("VLLM_OPT_TP_LOCAL_TOP_P", "1") != "1":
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
        if not hasattr(self.model, "compute_logits_local"):
            return None
        lm_model = (
            self.model.language_model
            if hasattr(self.model, "language_model")
            else self.model
        )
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
        try:
            _lp_scale = float(getattr(lp, "scale", 1.0))
        except (TypeError, ValueError):
            return None
        if not (0.0 < _lp_scale < float("inf")):
            return None
        if (
            hasattr(lp, "base_layer")
            or hasattr(lm_head, "base_layer")
            or getattr(self, "lora_config", None) is not None
        ):
            return None
        tp_size = getattr(lm_head, "tp_size", 1)
        try:
            tp_size = int(tp_size)
        except (TypeError, ValueError):
            return None
        if tp_size not in (2, 4, 8):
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
        if org_vocab_size <= (tp_size - 1) * part_size:
            return None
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
        valid_cols = min(num_org_elements, max(0, org_vocab_size - vocab_offset))
        if valid_cols <= 0 or valid_cols > part_size:
            return None
        idx_np = input_batch.idx_mapping_np
        ss = sampler.sampling_states
        try:
            vocab_size = int(ss.vocab_size)
        except (TypeError, ValueError, AttributeError):
            return None
        if vocab_size <= 0:
            return None
        temp_np = ss.temperature.np[idx_np]
        # `sampler.may_mask_logits` is True whenever top_p < 1.0 or top_k < V,
        # which is the exact case this path handles. Reject every OTHER logits
        # processor / thinking-budget / mask source fail-closed instead.
        _tbs = getattr(sampler, "thinking_budget_state", None)
        if _tbs is not None and getattr(_tbs, "enabled", False):
            _use_tb = getattr(_tbs, "use_thinking_budget", None)
            if _use_tb is None or bool(np.any(_use_tb[idx_np])):
                return None
        _lps = getattr(sampler, "logits_processors", None)
        if _lps is None:
            return None
        for _proc in _lps:
            _pname = type(_proc).__name__
            if _pname == "PenaltiesState":
                _up = getattr(_proc, "use_penalty", None)
                if _up is None or bool(np.any(_up[idx_np])):
                    return None
            elif _pname == "LogitBiasState":
                _ulb = getattr(_proc, "use_logit_bias", None)
                if _ulb is None or bool(np.any(_ulb[idx_np])):
                    return None
            elif _pname == "BadWordsState":
                _nbw = getattr(getattr(_proc, "num_bad_words", None), "np", None)
                if _nbw is None or bool(np.any(_nbw[idx_np] > 0)):
                    return None
            else:
                return None
        if not bool(
            np.all(np.isfinite(temp_np) & ((temp_np == 0.0) | (temp_np >= 1e-5)))
        ):
            return None
        tp_np = ss.top_p.np[idx_np]
        tk_np = ss.top_k.np[idx_np]
        if not bool(
            np.all(np.isfinite(tp_np) & (tp_np > 0.0) & (tp_np <= 1.0))
        ):
            return None
        if not bool(np.all(tk_np >= 1)):
            return None
        if not bool(np.all(ss.min_p.np[idx_np] == 0.0)):
            return None
        if sampler.get_logprobs_dims(idx_np) is not None:
            return None
        # Only take this path when at least one request actually narrows the
        # vocab; plain `top_p == 1.0 & top_k == V` belongs to the prob-sample
        # track (which already handles it without top-k/top-p metadata).
        if not (
            bool(np.any(tp_np < 1.0))
            or bool(np.any(tk_np < vocab_size))
        ):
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
        lib = self._load_tp_local_topp_lib()
        if lib is None:
            return None
        temp_gpu = ss.temperature.gpu
        seeds_gpu = ss.seeds.gpu
        top_p_gpu = ss.top_p.gpu
        top_k_gpu = ss.top_k.gpu
        if (
            not temp_gpu.is_cuda
            or temp_gpu.dtype != torch.float32
            or not temp_gpu.is_contiguous()
            or not seeds_gpu.is_cuda
            or seeds_gpu.dtype != torch.int64
            or not seeds_gpu.is_contiguous()
            or not top_p_gpu.is_cuda
            or top_p_gpu.dtype != torch.float32
            or not top_p_gpu.is_contiguous()
            or not top_k_gpu.is_cuda
            or top_k_gpu.dtype != torch.int32
            or not top_k_gpu.is_contiguous()
        ):
            return None
        if getattr(self, "device", None) is not None and (
            temp_gpu.device != self.device
            or seeds_gpu.device != self.device
            or top_p_gpu.device != self.device
            or top_k_gpu.device != self.device
        ):
            return None
        try:
            from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.columns import (  # noqa: E501
                all_gather_columns,
            )
        except ImportError:
            return None
        sample_hidden_states = hidden_states[input_batch.logits_indices]
        local_logits = self.model.compute_logits_local(sample_hidden_states)
        dtype_map = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}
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
            raise RuntimeError(
                "DSV41: TP-local top_p/top_k shard width "
                f"{int(local_logits.shape[1])} < valid_cols {valid_cols}"
            )
        if local_logits.stride(1) != 1:
            local_logits = local_logits.contiguous()
        num_logits = int(local_logits.shape[0])
        t_dtype_code = dtype_map[local_logits.dtype]
        t_row_stride_bytes = int(
            local_logits.stride(0) * local_logits.element_size()
        )
        dev = local_logits.device
        if getattr(self, "device", None) is not None and dev != self.device:
            return None
        with torch.cuda.device(dev):
            from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected

            def _stream_ptr():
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
                    (num_logits, 132), dtype=torch.float32, device=dev
                )
                rc = lib.sm80_tp_local_topk64_lse(
                    local_logits.data_ptr(),
                    t_row_stride_bytes,
                    t_dtype_code,
                    None,
                    idx_map.data_ptr(),
                    idx_is_i64,
                    temp_gpu.data_ptr(),
                    local_pkt.data_ptr(),
                    num_logits,
                    int(input_batch.num_reqs),
                    valid_cols,
                    vocab_offset,
                    _stream_ptr(),
                )
                if rc != 0:
                    raise RuntimeError(
                        f"DSV41: sm80_tp_local_topk64_lse failed rc={rc}"
                    )
                del local_logits
                gathered_pkt = all_gather_columns(local_pkt).contiguous()
                if not (
                    gathered_pkt.shape == (num_logits, tp_size * 132)
                    and gathered_pkt.dtype == torch.float32
                ):
                    raise RuntimeError(
                        "DSV41: bad top_p/top_k packet "
                        f"{tuple(gathered_pkt.shape)} {gathered_pkt.dtype}"
                    )
                sampled = torch.empty(
                    (num_logits, 1), dtype=torch.int64, device=dev
                )
                all_certified = torch.ones(
                    (1,), dtype=torch.int32, device=dev
                )
                rc = lib.sm80_tp_topk_topp_sample(
                    gathered_pkt.data_ptr(),
                    idx_map.data_ptr(),
                    idx_is_i64,
                    temp_gpu.data_ptr(),
                    top_p_gpu.data_ptr(),
                    top_k_gpu.data_ptr(),
                    seeds_gpu.data_ptr(),
                    pos_t.data_ptr(),
                    sampled.data_ptr(),
                    all_certified.data_ptr(),
                    num_logits,
                    tp_size,
                    vocab_size,
                    _stream_ptr(),
                )
                if rc != 0:
                    raise RuntimeError(
                        f"DSV41: sm80_tp_topk_topp_sample failed rc={rc}"
                    )
                if int(all_certified.item()) != 1:
                    return None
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
                    (num_logits, 132), dtype=torch.float32, device=dev
                )
                rc = lib.sm80_tp_local_topk64_lse(
                    local_logits.data_ptr(),
                    t_row_stride_bytes,
                    t_dtype_code,
                    cu_num_logits.data_ptr(),
                    idx_map.data_ptr(),
                    idx_is_i64,
                    temp_gpu.data_ptr(),
                    local_pkt.data_ptr(),
                    num_logits,
                    num_reqs,
                    valid_cols,
                    vocab_offset,
                    _stream_ptr(),
                )
                if rc != 0:
                    raise RuntimeError(
                        f"DSV41: sm80_tp_local_topk64_lse failed rc={rc}"
                    )
                del local_logits
                gathered_pkt = all_gather_columns(local_pkt).contiguous()
                if not (
                    gathered_pkt.shape == (num_logits, tp_size * 132)
                    and gathered_pkt.dtype == torch.float32
                ):
                    raise RuntimeError(
                        "DSV41: bad verify top_p/top_k packet "
                        f"{tuple(gathered_pkt.shape)} {gathered_pkt.dtype}"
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
                sampled = torch.full(
                    (num_reqs, width), -1, dtype=torch.int64, device=dev
                )
                out_num_sampled = torch.empty(
                    (num_reqs,), dtype=torch.int32, device=dev
                )
                all_certified = torch.ones(
                    (1,), dtype=torch.int32, device=dev
                )
                rc = lib.sm80_tp_topk_topp_verify_spec(
                    gathered_pkt.data_ptr(),
                    draft_sampled.data_ptr(),
                    draft_is_i32,
                    cu_num_logits.data_ptr(),
                    idx_map.data_ptr(),
                    idx_is_i64,
                    temp_gpu.data_ptr(),
                    top_p_gpu.data_ptr(),
                    top_k_gpu.data_ptr(),
                    seeds_gpu.data_ptr(),
                    pos_t.data_ptr(),
                    sampled.data_ptr(),
                    out_num_sampled.data_ptr(),
                    all_certified.data_ptr(),
                    num_reqs,
                    tp_size,
                    width,
                    vocab_size,
                    _stream_ptr(),
                )
                if rc != 0:
                    raise RuntimeError(
                        f"DSV41: sm80_tp_topk_topp_verify_spec failed rc={rc}"
                    )
                if int(all_certified.item()) != 1:
                    return None
                num_sampled, num_rejected = get_num_sampled_and_rejected(
                    out_num_sampled,
                    input_batch.seq_lens,
                    input_batch.cu_num_logits,
                    input_batch.idx_mapping,
                    sampler.req_states.prefill_len.gpu,
                )
        _info = getattr(logger, "info_once", None) or logger.info
        _info(
            "DSV41: TP-local exact top_p/top_k active (tp=%d, valid_cols=%d)",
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
    # END OPT20PCT_TRACK_E_TOPP_METHODS
'''

TOPP_CALL_BLOCK = """        # BEGIN OPT20PCT_TRACK_E_TOPP_CALL
        fast_topp = self._try_tp_local_topp_sample(
            hidden_states, input_batch, grammar_output
        )
        if fast_topp is not None:
            return fast_topp
        # END OPT20PCT_TRACK_E_TOPP_CALL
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
    else:
        raise RuntimeError(f"unknown insert position {where!r}")
    return out, "apply"


def _write_atomic(path: str, text: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    with tempfile.TemporaryDirectory(prefix=".te_topp_", dir=parent) as td:
        tmp = os.path.join(td, os.path.basename(path))
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        py_compile.compile(tmp, cfile=os.path.join(td, "check.pyc"), doraise=True)
        shutil.copymode(path, tmp)
        os.replace(tmp, path)


def patch_model_runner(path: str, write: bool = True) -> int:
    """Inject `_load_tp_local_topp_lib`/`_try_tp_local_topp_sample` + call."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    original = text
    for name, begin, end, anchor, block, where, pad_before, pad_after in (
        (
            "topp-methods",
            BEGIN_METHODS,
            END_METHODS,
            GREEDY_METHOD_ANCHOR,
            TOPP_METHODS_BLOCK,
            "before",
            "",
            "\n",
        ),
        (
            "topp-call",
            BEGIN_CALL,
            END_CALL,
            PROB_CALL_ANCHOR,
            TOPP_CALL_BLOCK,
            "after",
            "",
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
        compile(text, path, "exec")
        print(f"   dry-run      {os.path.basename(path)} (compiled, not written)")
    return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--overlays-dir", default=DEFAULT_OVERLAYS)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    if args.dry_run and args.check:
        print("[FAIL] --dry-run and --check are mutually exclusive")
        return 2

    path = os.path.join(args.overlays_dir, "model_runner.py")
    if not os.path.isfile(path):
        print(f"\n[ERROR] model_runner.py: NOT FOUND at {path}")
        print(
            "\n[FAIL] Track E topp: 1 target file(s) missing, "
            "0 file(s) written (all-or-nothing: nothing was modified)."
        )
        return 1
    print(f"\n== {path}")
    if args.check:
        n = patch_model_runner(path, write=False)
        if n == 0:
            print("[OK] Track E topp: up to date (0 edits needed).")
            return 0
        print("[FAIL] Track E topp: stale or unpatched (run patcher).")
        return 1
    total = patch_model_runner(path, write=not args.dry_run)
    print(f"\n[OK] Track E topp applied ({total} file(s) written).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
