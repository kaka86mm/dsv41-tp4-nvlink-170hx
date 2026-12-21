# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused MoE utilities for GPTQ."""

import math
from collections.abc import Callable

import torch

import vllm._custom_ops as ops
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
    apply_moe_activation,
    apply_moe_activation_masked_supported,
    apply_moe_activation_supported,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe import (
    dsv4_mxfp4_decode as _dsv4_mxfp4_decode,
)
from vllm.model_executor.layers.fused_moe.experts.lora_experts_mixin import (
    LoRAExpertsMixin,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    batched_moe_align_block_size,
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.moe_output import route_major_moe_output
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    get_marlin_workspace,
    marlin_moe_intermediate_size,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
    kInt4Static,
    kInt4Static32,
    kInt4Static32Asym,
    kInt4StaticAsym,
    kInt8Static,
    kMxfp4Static,
    kMxfp8Static,
    kNvfp4Static,
)
from vllm.platforms import current_platform
from vllm.scalar_type import ScalarType, scalar_types


def _fused_marlin_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    bias1: torch.Tensor | None,
    bias2: torch.Tensor | None,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    num_topk: int,
    quant_type: ScalarType,
    apply_router_weight_on_input: bool,
    expert_map: torch.Tensor | None,
    block_size_m: int,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    activation: MoEActivation = MoEActivation.SILU,
    activation_func: Callable[..., None] | None = None,
    topk_ids: torch.Tensor | None = None,
    global_scale1: torch.Tensor | None = None,
    global_scale2: torch.Tensor | None = None,
    w1_zeros: torch.Tensor | None = None,
    w2_zeros: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
    intermediate_cache13: torch.Tensor | None = None,
    intermediate_cache2: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    activation_config: ApplyMoEActivationConfig | None = None,
    mul_topk_weights_in_gemm2: bool = True,
    _block_lists: list | None = None,
) -> torch.Tensor:
    assert hidden_states.ndim == 2
    M, K = hidden_states.size()
    N = marlin_moe_intermediate_size(w1, w2)
    w13_num_shards = 2 if activation.is_gated else 1
    if workspace is None:
        workspace = get_marlin_workspace(hidden_states.device)

    if intermediate_cache13 is None:
        intermediate_cache13 = torch.empty(
            (M * num_topk * max(w13_num_shards * N, K),),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )

    if intermediate_cache2 is None:
        intermediate_cache2 = torch.empty(
            (M * num_topk, N),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )

    intermediate_cache1 = _resize_cache(
        intermediate_cache13, (M * num_topk, w13_num_shards * N)
    )

    intermediate_cache3 = _resize_cache(intermediate_cache13, (M * num_topk, K))

    intermediate_cache2 = _resize_cache(intermediate_cache2, (M * num_topk, N))

    import os
    from functools import partial

    gemm = ops.moe_wna16_marlin_gemm
    if _block_lists is not None:
        from vllm.model_executor.layers.fused_moe import moe_prefill as pp

        gemm = partial(pp.split_gemm, _block_lists)
    elif (
        mul_topk_weights_in_gemm2
        and os.getenv("VLLM_DSV41_MOE_PREFILL_SPLIT", "0") == "1"
        and topk_ids is not None
    ):
        from vllm.model_executor.layers.fused_moe import moe_prefill as pp

        if pp.eligible(
            hidden_states,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_ids,
            quant_type,
            bias1,
            bias2,
            expert_map,
            global_scale1=global_scale1,
            global_scale2=global_scale2,
            w1_zeros=w1_zeros,
            w2_zeros=w2_zeros,
            apply_router_weight_on_input=apply_router_weight_on_input,
        ):
            block_lists = pp.lists(topk_ids, w1.size(0), expert_map)
            if block_lists is not None:
                gemm = partial(pp.split_gemm, block_lists)

    intermediate_cache1 = gemm(
        hidden_states,
        intermediate_cache1,
        w1,
        bias1,
        w1_scale,
        global_scale1,
        w1_zeros,
        workspace,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        moe_block_size=block_size_m,
        top_k=num_topk,
        mul_topk_weights=apply_router_weight_on_input,
        b_q_type=quant_type,
        size_m=M,
        size_n=w13_num_shards * N,
        size_k=K,
        use_atomic_add=False,
        use_fp32_reduce=True,
        is_zp_float=False,
    )
    activation_input = intermediate_cache1.view(-1, w13_num_shards * N)
    if activation_func is None:
        config = (
            ApplyMoEActivationConfig()
            if activation_config is None
            else activation_config
        )
        apply_moe_activation(
            activation,
            intermediate_cache2,
            activation_input,
            activation_config=config,
            topk_ids=topk_ids,
            expert_map=expert_map,
        )
    else:
        activation_func(
            activation,
            intermediate_cache2,
            activation_input,
            topk_ids=topk_ids,
            expert_map=expert_map,
        )

    if output is None:
        output = intermediate_cache3

    output = gemm(
        intermediate_cache2,
        output,
        w2,
        bias2,
        w2_scale,
        global_scale2,
        w2_zeros,
        workspace,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        moe_block_size=block_size_m,
        top_k=1,
        mul_topk_weights=mul_topk_weights_in_gemm2 and not apply_router_weight_on_input,
        b_q_type=quant_type,
        size_m=M * num_topk,
        size_n=K,
        size_k=N,
        use_atomic_add=False,
        use_fp32_reduce=True,
        is_zp_float=False,
    )

    return output


def fused_marlin_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    bias1: torch.Tensor | None,
    bias2: torch.Tensor | None,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    quant_type_id: int,
    apply_router_weight_on_input: bool = False,
    global_num_experts: int = -1,
    activation: MoEActivation = MoEActivation.SILU,
    activation_func: Callable[..., None] | None = None,
    moe_sum: Callable[..., torch.Tensor | None] | None = None,
    expert_map: torch.Tensor | None = None,
    global_scale1: torch.Tensor | None = None,
    global_scale2: torch.Tensor | None = None,
    w1_zeros: torch.Tensor | None = None,
    w2_zeros: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
    intermediate_cache13: torch.Tensor | None = None,
    intermediate_cache2: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    activation_config: ApplyMoEActivationConfig | None = None,
    mul_topk_weights_in_gemm2: bool = True,
) -> torch.Tensor:
    """This function computes a Mixture of Experts (MoE) layer using two sets of
    weights, w1 and w2, and top-k gating mechanism.

    Args:
        hidden_states (torch.Tensor): The input tensor to the MoE layer.
        w1 (torch.Tensor): The first set of expert weights.
        w2 (torch.Tensor): The second set of expert weights.
        bias1 (torch.Tensor|None): Optional bias for the first GEMM.
        bias2 (torch.Tensor|None): Optional bias for the second GEMM.
        w1_scale (torch.Tensor): Scale to be used for w1.
        w2_scale (torch.Tensor): Scale to be used for w2.
        topk_weights (torch.Tensor): Top-k weights.
        topk_ids (torch.Tensor): Indices of topk-k elements.
        quant_type_id (int): Id of the `ScalarType` the expert weights are
            quantized to. Determines the 4- or 8-bit Marlin kernel path.
        apply_router_weight_on_input (bool): Apply the topk weights to the
            input rather than the output. Only valid when topk is 1.
        global_num_experts (int): Total number of experts across all expert
            parallel shards. -1 means the local expert count.
        activation (MoEActivation): Activation applied between the two GEMMs.
        activation_func (Callable|None): Override for the activation
            implementation.
        moe_sum (Callable|None): Override for the final reduction over the
            topk dimension. Defaults to `ops.moe_sum` / `torch.sum`.
        expert_map (torch.Tensor|None): Maps global expert indices to the
            local expert space of this expert parallel shard.
        global_scale1 (torch.Tensor|None): NVFP4 global weight scale for w1.
        global_scale2 (torch.Tensor|None): NVFP4 global weight scale for w2.
        w1_zeros (torch.Tensor|None): Optional zero points to be used for w1.
        w2_zeros (torch.Tensor|None): Optional zero points to be used for w2.
        workspace (torch.Tensor|None): Scratch buffer for the Marlin kernels.
        intermediate_cache13 (torch.Tensor|None): Scratch buffer for the
            first and third intermediate activations.
        intermediate_cache2 (torch.Tensor|None): Scratch buffer for the
            second intermediate activation.
        output (torch.Tensor|None): Tensor to write the result into. A new
            tensor is allocated when omitted.
        activation_config (ApplyMoEActivationConfig|None): Extra
            configuration forwarded to the activation.
        mul_topk_weights_in_gemm2 (bool): Apply top-k weights in GEMM2.

    Returns:
        torch.Tensor: The output tensor after applying the MoE layer.

    """
    quant_type = ScalarType.from_id(quant_type_id)
    assert quant_type in [
        scalar_types.uint4,
        scalar_types.uint8b128,
        scalar_types.uint4b8,
        scalar_types.float8_e4m3fn,
        scalar_types.float4_e2m1f,
    ]

    bit4_scalar_types = [
        scalar_types.uint4,
        scalar_types.uint4b8,
        scalar_types.float4_e2m1f,
    ]
    num_bits = 4 if quant_type in bit4_scalar_types else 8

    M, K = hidden_states.size()
    E = w1.size(0)
    topk = topk_ids.size(1)

    # Check constraints.
    assert w1.size(1) * 16 == K, "Hidden size mismatch w1"
    assert w2.size(2) // (num_bits // 2) == K, "Hidden size mismatch w2"
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    assert w1.is_contiguous(), "Expert weights1 must be contiguous"
    assert w2.is_contiguous(), "Expert weights2 must be contiguous"
    assert hidden_states.dtype in [torch.float16, torch.bfloat16]
    assert num_bits in [4, 8]
    assert topk_weights.dtype == torch.float32

    if global_num_experts == -1:
        global_num_experts = E
    else:
        # Set M to estimated valid tokens per rank
        M = math.ceil(M * E / global_num_experts)

    # M block size selection logic
    # TODO: tune this further for specific models
    # DSpark TP2 (E=128, topk=3, M=320 -> 0.9375 tokens/expert/8): BS=8 beats BS=16 by -0.44ms/2L!
    _bs_ratio = 1.0 if (E == 128 and topk == 3) else 0.9
    for block_size_m in [8, 16, 32, 48, 64]:
        if M * topk / E / block_size_m < _bs_ratio:
            break

    import os

    # <<< OPT_BF16TC_MOE_BEGIN
    # OPT_BF16TC_MOE (Track B-v2): zero-spill single-acc prescaled SM80 BF16-TC grouped MoE
    _orig_M = hidden_states.size(0)
    _ob_en = os.environ.get("VLLM_OPT_BF16TC_MOE", "0") == "1"
    _ob_pre = (
        _ob_en
        and _orig_M >= int(os.environ.get("VLLM_OPT_BF16TC_MIN_M", "256"))
        and not torch.cuda.is_current_stream_capturing()
        and quant_type == scalar_types.float4_e2m1f
        and activation == MoEActivation.SILU
        and (
            activation_func is None
            or getattr(activation_func, "__qualname__", "")
            in ("FusedMoEExpertsModular.activation", "MarlinExperts.activation")
        )
        and bias1 is None
        and bias2 is None
        and w1_zeros is None
        and w2_zeros is None
        and global_scale1 is None
        and global_scale2 is None
        and not apply_router_weight_on_input
        and mul_topk_weights_in_gemm2
        and hidden_states.dtype == torch.bfloat16
        and expert_map is None
        and global_num_experts in (-1, w1.shape[0])
        and w1_scale is not None
        and w2_scale is not None
        and w1_scale.dtype == torch.float8_e8m0fnu
        and w2_scale.dtype == torch.float8_e8m0fnu
        and w1.is_contiguous()
        and w2.is_contiguous()
        and w1_scale.is_contiguous()
        and w2_scale.is_contiguous()
        and w1.dtype == torch.int32
        and w2.dtype == torch.int32
        and (
            activation_config is None
            or (
                getattr(activation_config, "alpha", 1.0) == 1.0
                and getattr(activation_config, "beta", 0.0) == 0.0
            )
        )
    )
    _ob_scope = locals() if _ob_pre else {}
    _ob_inplace = bool(_ob_scope.get("inplace", False))
    if (
        _ob_pre
        and _ob_scope.get("g_idx1", None) is None
        and _ob_scope.get("g_idx2", None) is None
        and _ob_scope.get("sort_indices1", None) is None
        and _ob_scope.get("sort_indices2", None) is None
        and _ob_scope.get("input_dtype", None) is None
        and bool(_ob_scope.get("is_k_full", True))
    ):
        _N_inter = (w2.shape[1] * 16) if (w1.ndim == 3 and w2.ndim == 3) else 0
        _E_local = int(w1.shape[0])
        if (
            _N_inter > 0
            and K % 128 == 0
            and _N_inter % 64 == 0
            and (2 * _N_inter) % 128 == 0
            and tuple(w1.shape) == (_E_local, K // 16, 4 * _N_inter)
            and tuple(w2.shape) == (_E_local, _N_inter // 16, 2 * K)
            and tuple(w1_scale.shape) == (_E_local, K // 32, 2 * _N_inter)
            and tuple(w2_scale.shape) == (_E_local, _N_inter // 32, K)
        ):
            _blib = getattr(fused_marlin_moe, "_opt_bf16tc_lib", None)
            if _blib is None:
                import ctypes as _ct
                from vllm.logger import init_logger as _ob_init_logger
                _ob_log = _ob_init_logger(__name__)
                fused_marlin_moe._opt_bf16tc_log = _ob_log
                _bso = os.environ.get("OPT_BF16TC_MOE_LIB", "/opt/opt20pct/libmxfp4_bf16tc.so")
                _blib = False
                if not os.path.isfile(_bso):
                    _ob_log.warning(
                        "VLLM_OPT_BF16TC_MOE=1 but %s does not exist; falling back to Marlin MoE", _bso
                    )
                else:
                    try:
                        _blib = _ct.CDLL(_bso)
                    except OSError as _e:
                        _blib = False
                        _ob_log.warning(
                            "VLLM_OPT_BF16TC_MOE=1 but CDLL(%s) failed (%s); falling back to Marlin MoE",
                            _bso, _e,
                        )
                    if _blib:
                        if not (
                            hasattr(_blib, "opt_mxfp4_bf16tc_w13_swiglu")
                            and hasattr(_blib, "opt_mxfp4_bf16tc_w2")
                            and hasattr(_blib, "opt_mxfp4_bf16tc_init")
                        ):
                            _blib = False
                            _ob_log.warning(
                                "VLLM_OPT_BF16TC_MOE=1 but %s is missing the expected symbols;"
                                " falling back to Marlin MoE", _bso,
                            )
                        else:
                            _blib.opt_mxfp4_bf16tc_init.argtypes = []
                            _blib.opt_mxfp4_bf16tc_init.restype = _ct.c_int
                            _blib.opt_mxfp4_bf16tc_w13_swiglu.argtypes = [
                                _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                                _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                                _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
                                _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
                                _ct.c_float, _ct.c_void_p,
                            ]
                            _blib.opt_mxfp4_bf16tc_w13_swiglu.restype = _ct.c_int
                            _blib.opt_mxfp4_bf16tc_w2.argtypes = [
                                _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                                _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                                _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
                                _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
                                _ct.c_void_p,
                            ]
                            _blib.opt_mxfp4_bf16tc_w2.restype = _ct.c_int
                            if hasattr(_blib, "opt_mxfp4_bf16tc_w2_reduce"):
                                _blib.opt_mxfp4_bf16tc_w2_reduce.argtypes = [
                                    _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                                    _ct.c_void_p, _ct.c_void_p,
                                    _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                                    _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
                                    _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
                                    _ct.c_int, _ct.c_int,
                                    _ct.c_void_p,
                                ]
                                _blib.opt_mxfp4_bf16tc_w2_reduce.restype = _ct.c_int
                fused_marlin_moe._opt_bf16tc_lib = _blib
            if _blib:
                _ob_log = getattr(fused_marlin_moe, "_opt_bf16tc_log", None)
                _hs = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
                def _ob_overlaps(_a, _b):
                    return (
                        _a is not None
                        and _b is not None
                        and _a.device == _b.device
                        and _a.data_ptr() < _b.data_ptr() + _b.numel() * _b.element_size()
                        and _b.data_ptr() < _a.data_ptr() + _a.numel() * _a.element_size()
                    )
                _dir_inited = getattr(fused_marlin_moe, "_opt_bf16tc_inited_devs", None)
                if _dir_inited is None:
                    _dir_inited = set()
                    fused_marlin_moe._opt_bf16tc_inited_devs = _dir_inited
                _dir_failed = getattr(fused_marlin_moe, "_opt_bf16tc_failed_devs", None)
                if _dir_failed is None:
                    _dir_failed = set()
                    fused_marlin_moe._opt_bf16tc_failed_devs = _dir_failed
                _ob_dev = _hs.device.index
                if _ob_dev is None:
                    _ob_dev = torch.cuda.current_device()
                if _ob_dev not in _dir_inited and _ob_dev not in _dir_failed:
                    _ob_cap_ok = False
                    try:
                        _ob_cap_ok = tuple(torch.cuda.get_device_capability(_hs.device)) >= (8, 0)
                    except Exception:
                        _ob_cap_ok = False
                    if not _ob_cap_ok:
                        _dir_failed.add(_ob_dev)
                        if _ob_log is not None and not getattr(fused_marlin_moe, "_opt_bf16tc_warned_init", False):
                            fused_marlin_moe._opt_bf16tc_warned_init = True
                            _ob_log.warning(
                                "VLLM_OPT_BF16TC_MOE: device %d is not SM80+; disabling fast path",
                                _ob_dev,
                            )
                    else:
                        try:
                            with torch.cuda.device(_hs.device):
                                _ob_rc_init = _blib.opt_mxfp4_bf16tc_init()
                        except Exception:
                            _ob_rc_init = -1
                        if _ob_rc_init == 0:
                            _dir_inited.add(_ob_dev)
                        else:
                            _dir_failed.add(_ob_dev)
                            if _ob_log is not None and not getattr(fused_marlin_moe, "_opt_bf16tc_warned_init", False):
                                fused_marlin_moe._opt_bf16tc_warned_init = True
                                _ob_log.warning(
                                    "VLLM_OPT_BF16TC_MOE: opt_mxfp4_bf16tc_init() rc=%d on device %d",
                                    _ob_rc_init, _ob_dev,
                                )
            if _blib and _ob_dev in _dir_inited:
                _bm_env = os.environ.get("VLLM_OPT_BF16TC_BM", "").strip()
                if _bm_env in ("16", "32", "64"):
                    _bm_b = int(_bm_env)
                else:
                    _bm_b = 32 if _orig_M <= 1536 else 64
                import weakref as _wk
                _pre_cache = getattr(fused_marlin_moe, "_opt_bf16tc_prescale_cache", None)
                if _pre_cache is None:
                    _pre_cache = {}
                    fused_marlin_moe._opt_bf16tc_prescale_cache = _pre_cache
                _p1 = 0
                if w1_scale.is_contiguous() and w1_scale.numel() > 0:
                    _k1 = (w1_scale.device.index, w1_scale.data_ptr(),
                           tuple(w1_scale.shape), w1_scale._version)
                    _p1 = _pre_cache.get(_k1, None)
                    if _p1 is None:
                        _p1 = 1 if int(w1_scale.view(torch.uint8).max().item()) <= 128 else 0
                        _pre_cache[_k1] = _p1
                        _wk.finalize(w1_scale, _pre_cache.pop, _k1, None)
                _p2 = 0
                if w2_scale.is_contiguous() and w2_scale.numel() > 0:
                    _k2 = (w2_scale.device.index, w2_scale.data_ptr(),
                           tuple(w2_scale.shape), w2_scale._version)
                    _p2 = _pre_cache.get(_k2, None)
                    if _p2 is None:
                        _p2 = 1 if int(w2_scale.view(torch.uint8).max().item()) <= 128 else 0
                        _pre_cache[_k2] = _p2
                        _wk.finalize(w2_scale, _pre_cache.pop, _k2, None)
                _tids = topk_ids if topk_ids.dtype == torch.int32 and topk_ids.is_contiguous() else topk_ids.to(torch.int32).contiguous()
                _tw = topk_weights if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()) else topk_weights.to(torch.float32).contiguous()
                _s_ids, _e_ids, _npad = moe_align_block_size(
                    _tids, _bm_b, _E_local, None, ignore_invalid_experts=True
                )
                _rows = _orig_M * topk
                if intermediate_cache2 is not None and intermediate_cache2.numel() >= _rows * _N_inter:
                    _ic2 = _resize_cache(intermediate_cache2, (_rows, _N_inter))
                else:
                    _ic2 = torch.empty((_rows, _N_inter), device=_hs.device, dtype=_hs.dtype)
                _w2_fenv = os.environ.get("VLLM_OPT_BF16TC_W2_FUSED_SUM", "0").strip().lower()
                _w2_rmode = 0
                if _w2_fenv in ("bf16", "1"):
                    _w2_rmode = 1
                elif _w2_fenv in ("fp32", "2"):
                    _w2_rmode = 2
                _ob_w2_fused = False
                if (
                    _w2_rmode in (1, 2)
                    and hasattr(_blib, "opt_mxfp4_bf16tc_w2_reduce")
                    and _bm_b in (32, 64)
                    and (
                        moe_sum is None
                        or moe_sum is ops.moe_sum
                        or getattr(getattr(moe_sum, "__func__", None), "__qualname__", "") == "MarlinExperts.moe_sum"
                    )
                    and (
                        output is None
                        or (
                            output.is_contiguous()
                            and output.dtype == torch.bfloat16
                            and tuple(output.shape) == (_orig_M, K)
                            and (output.data_ptr() & 15) == 0
                        )
                    )
                    and not _ob_overlaps(output, _hs)
                    and (_w2_rmode != 1 or not _ob_overlaps(output, _ic2))
                    and (output is not None or not _ob_inplace)
                ):
                    _ob_w2_fused = True
                if not _ob_w2_fused:
                    if intermediate_cache13 is not None and intermediate_cache13.numel() >= _rows * K:
                        _ic3 = _resize_cache(intermediate_cache13, (_rows, K))
                    else:
                        _ic3 = torch.empty((_rows, K), device=_hs.device, dtype=_hs.dtype)
                _clamp = float(activation_config.clamp_limit) if (activation_config is not None and getattr(activation_config, "clamp_limit", None) is not None) else 0.0
                _st = torch.cuda.current_stream(_hs.device).cuda_stream
                _max_blks = min(int(_e_ids.shape[0]), (_rows + _E_local * (_bm_b - 1)) // _bm_b)
                _ob_output_orig = output
                with torch.cuda.device(_hs.device):
                    _rc1 = _blib.opt_mxfp4_bf16tc_w13_swiglu(
                        _hs.data_ptr(), w1.data_ptr(), w1_scale.data_ptr(), _ic2.data_ptr(),
                        _s_ids.data_ptr(), _e_ids.data_ptr(), _npad.data_ptr(),
                        int(_orig_M), int(2 * _N_inter), int(K), int(topk),
                        _bm_b, _max_blks, _E_local, _p1, _clamp, _st,
                    )
                if _rc1 == 0 and _ob_w2_fused:
                    if output is None:
                        output = torch.empty((_orig_M, K), device=_hs.device, dtype=_hs.dtype)
                    _ob_scratch_ptr = 0
                    if _w2_rmode == 2:
                        _ob_fbytes = _orig_M * K * 4
                        _c13 = intermediate_cache13
                        if (
                            _c13 is not None
                            and _c13.is_contiguous()
                            and (_c13.data_ptr() & 15) == 0
                            and _c13.numel() * _c13.element_size() >= _ob_fbytes
                            and not _ob_overlaps(_c13, output)
                            and not _ob_overlaps(_c13, _ic2)
                        ):
                            _ob_scratch = _c13.view(torch.uint8).reshape(-1)[:_ob_fbytes].view(torch.float32)
                        else:
                            _ob_f32_cache = getattr(fused_marlin_moe, "_opt_bf16tc_f32_scratch", None)
                            if _ob_f32_cache is None:
                                _ob_f32_cache = {}
                                fused_marlin_moe._opt_bf16tc_f32_scratch = _ob_f32_cache
                            _ob_f32_buf = _ob_f32_cache.get(_ob_dev)
                            if _ob_f32_buf is None or _ob_f32_buf.numel() < _orig_M * K:
                                _ob_f32_buf = torch.empty((_orig_M * K,), dtype=torch.float32, device=_hs.device)
                                _ob_f32_cache[_ob_dev] = _ob_f32_buf
                            _ob_scratch = _ob_f32_buf[:_orig_M * K]
                        _ob_scratch_ptr = _ob_scratch.data_ptr()
                    with torch.cuda.device(_hs.device):
                        _rc2 = _blib.opt_mxfp4_bf16tc_w2_reduce(
                            _ic2.data_ptr(), w2.data_ptr(), w2_scale.data_ptr(),
                            output.data_ptr(), _ob_scratch_ptr,
                            _s_ids.data_ptr(), _e_ids.data_ptr(), _npad.data_ptr(), _tw.data_ptr(),
                            int(_orig_M), int(K), int(_N_inter), int(topk),
                            1, _bm_b, _max_blks, _E_local, _p2, _w2_rmode, _st,
                        )
                elif _rc1 == 0:
                    with torch.cuda.device(_hs.device):
                        _rc2 = _blib.opt_mxfp4_bf16tc_w2(
                            _ic2.data_ptr(), w2.data_ptr(), w2_scale.data_ptr(), _ic3.data_ptr(),
                            _s_ids.data_ptr(), _e_ids.data_ptr(), _npad.data_ptr(), _tw.data_ptr(),
                            int(_orig_M), int(K), int(_N_inter), int(topk),
                            1, _bm_b, _max_blks, _E_local, _p2, _st,
                        )
                else:
                    _rc2 = _rc1
                if _rc1 != 0 or _rc2 != 0:
                    if _ob_w2_fused and _ob_output_orig is None:
                        output = None
                    if _ob_log is not None and not getattr(fused_marlin_moe, "_opt_bf16tc_warned_rc", False):
                        fused_marlin_moe._opt_bf16tc_warned_rc = True
                        _ob_log.warning(
                            "VLLM_OPT_BF16TC_MOE kernel failed (rc1=%d rc2=%d M=%d E=%d K=%d NI=%d BM=%d);"
                            " falling back to Marlin MoE",
                            _rc1, _rc2, _orig_M, _E_local, K, _N_inter, _bm_b,
                        )
                if _rc1 == 0 and _rc2 == 0:
                    if not getattr(fused_marlin_moe, "_opt_bf16tc_logged", False):
                        fused_marlin_moe._opt_bf16tc_logged = True
                        from vllm.logger import init_logger as _ob_init_logger
                        _ob_init_logger(__name__).info(
                            "VLLM_OPT_BF16TC_MOE ACTIVE: M=%d E=%d NI=%d K=%d BM=%d prescaled=(%d,%d)",
                            _orig_M, _E_local, _N_inter, K, _bm_b, _p1, _p2,
                        )
                    if _ob_w2_fused:
                        return output
                    _moe_out = _ic3.view(_orig_M, topk, K)
                    if output is None:
                        output = hidden_states if _ob_inplace else torch.empty_like(hidden_states)
                    if moe_sum is None or moe_sum is ops.moe_sum:
                        ops.moe_sum(_moe_out, output)
                        return output
                    _res = moe_sum(_moe_out, output, topk_ids, expert_map)
                    return output if _res is None else _res
    # >>> OPT_BF16TC_MOE_END
    # HDLAB_MXFP4_PREFILL: fused SM80 w13+SwiGLU + w2 Adaptive-16 prefill MoE (0 extra VRAM, 0B spill)
    _orig_M = hidden_states.size(0)
    if (
        os.environ.get("VLLM_HDLAB_MXFP4_PREFILL", "0") == "1"
        and _orig_M >= int(os.environ.get("VLLM_HDLAB_MXFP4_MIN_M", "2048"))
        and not torch.cuda.is_current_stream_capturing()
        and quant_type == scalar_types.float4_e2m1f
        and activation == MoEActivation.SILU
        and (activation_func is None or getattr(activation_func, "__name__", None) == "activation")
        and bias1 is None
        and bias2 is None
        and w1_zeros is None
        and w2_zeros is None
        and global_scale1 is None
        and global_scale2 is None
        and not apply_router_weight_on_input
        and mul_topk_weights_in_gemm2
        and hidden_states.dtype == torch.bfloat16
        and w1_scale is not None
        and w2_scale is not None
        and w1_scale.dtype == torch.float8_e8m0fnu
        and w2_scale.dtype == torch.float8_e8m0fnu
    ):
        _N_inter = w2.size(1) * 16
        _w1_n = w1.size(2) // (num_bits // 2)
        if (
            _w1_n == 2 * _N_inter
            and (2 * _N_inter) % 128 == 0
            and K % 128 == 0
            and _N_inter % 64 == 0
        ):
            _mlib = getattr(fused_marlin_moe, "_hdlab_mxfp4_lib", None)
            if _mlib is None:
                import ctypes as _ct
                _so = os.environ.get("HDLAB_SM80_KERNELS_LIB", "/opt/hdlab/libsm80_kernels.so")
                if os.path.isfile(_so):
                    _mlib = _ct.CDLL(_so)
                    if hasattr(_mlib, "sm80_mxfp4_moe_w13_swiglu") and hasattr(_mlib, "sm80_mxfp4_moe_gemm"):
                        _mlib.sm80_mxfp4_moe_w13_swiglu.argtypes = [
                            _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                            _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                            _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
                            _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_float, _ct.c_void_p,
                        ]
                        _mlib.sm80_mxfp4_moe_w13_swiglu.restype = _ct.c_int
                        _mlib.sm80_mxfp4_moe_gemm.argtypes = [
                            _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                            _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                            _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
                            _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_void_p,
                        ]
                        _mlib.sm80_mxfp4_moe_gemm.restype = _ct.c_int
                    else:
                        _mlib = False
                else:
                    _mlib = False
                fused_marlin_moe._hdlab_mxfp4_lib = _mlib
            if _mlib:
                _bm_env = os.environ.get("VLLM_HDLAB_MXFP4_BM", "").strip()
                if _bm_env in ("32", "64", "128"):
                    _bm_h = int(_bm_env)
                else:
                    _bm_h = 64
                _tids = topk_ids if topk_ids.dtype == torch.int32 and topk_ids.is_contiguous() else topk_ids.to(torch.int32).contiguous()
                _tw = topk_weights if topk_weights.is_contiguous() else topk_weights.contiguous()
                _s_ids, _e_ids, _npad = moe_align_block_size(
                    _tids, _bm_h, global_num_experts, expert_map, ignore_invalid_experts=True
                )
                if intermediate_cache2 is None:
                    _ic2 = torch.empty((_orig_M * topk, _N_inter), device=hidden_states.device, dtype=hidden_states.dtype)
                else:
                    _ic2 = _resize_cache(intermediate_cache2, (_orig_M * topk, _N_inter))
                if intermediate_cache13 is None:
                    _ic3 = torch.empty((_orig_M * topk, K), device=hidden_states.device, dtype=hidden_states.dtype)
                else:
                    _ic3 = _resize_cache(intermediate_cache13, (_orig_M * topk, K))
                _clamp = float(activation_config.clamp_limit) if (activation_config is not None and getattr(activation_config, "clamp_limit", None) is not None) else 0.0
                _st = torch.cuda.current_stream(hidden_states.device).cuda_stream
                _max_blks = min(int(_e_ids.shape[0]), (_orig_M * int(topk) + E * (_bm_h - 1)) // _bm_h)
                _rc1 = _mlib.sm80_mxfp4_moe_w13_swiglu(
                    hidden_states.data_ptr(), w1.data_ptr(), w1_scale.data_ptr(),
                    _ic2.data_ptr(), _s_ids.data_ptr(), _e_ids.data_ptr(),
                    _npad.data_ptr(), _tw.data_ptr(),
                    int(_orig_M), int(2 * _N_inter), int(K), _max_blks,
                    _bm_h, int(topk), 0, _clamp, _st,
                )
                if _rc1 == 0:
                    _rc2 = _mlib.sm80_mxfp4_moe_gemm(
                        _ic2.data_ptr(), w2.data_ptr(), w2_scale.data_ptr(),
                        _ic3.data_ptr(), _s_ids.data_ptr(), _e_ids.data_ptr(),
                        _npad.data_ptr(), _tw.data_ptr(),
                        int(_orig_M * topk), int(K), int(_N_inter), _max_blks,
                        _bm_h, 1, 1, _st,
                    )
                    if _rc2 == 0:
                        if not getattr(fused_marlin_moe, "_hdlab_mxfp4_logged", False):
                            fused_marlin_moe._hdlab_mxfp4_logged = True
                            from vllm.logger import init_logger as _hd_init_logger
                            _hd_init_logger(__name__).info(
                                "VLLM_HDLAB_MXFP4_PREFILL ACTIVE: M=%d E=%d NI=%d K=%d BM=%d",
                                _orig_M, E, _N_inter, K, _bm_h,
                            )
                        _moe_out = _ic3.view(_orig_M, topk, K)
                        if output is None:
                            output = torch.empty_like(hidden_states)
                        if moe_sum is None:
                            if expert_map is not None:
                                ops.moe_sum(_moe_out, output, _tids, expert_map)
                                return output
                            return torch.sum(_moe_out, dim=1, out=output)
                        _res = moe_sum(_moe_out, output, topk_ids, expert_map)
                        return output if _res is None else _res

    prefill_block_lists = None
    if (
        mul_topk_weights_in_gemm2
        and os.getenv("VLLM_DSV41_MOE_PREFILL_SPLIT", "0") == "1"
    ):
        from vllm.model_executor.layers.fused_moe import moe_prefill as pp

        if pp.eligible(
            hidden_states,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_ids,
            quant_type,
            bias1,
            bias2,
            expert_map,
            global_scale1=global_scale1,
            global_scale2=global_scale2,
            w1_zeros=w1_zeros,
            w2_zeros=w2_zeros,
            apply_router_weight_on_input=apply_router_weight_on_input,
        ):
            prefill_block_lists = pp.lists(topk_ids, w1.size(0), expert_map)

    use_hybrid_align = (
        prefill_block_lists is None
        and _dsv4_mxfp4_decode.will_use_hybrid(
            hidden_states,
            w1,
            w2,
            topk_ids,
            quant_type,
            expert_map,
            workspace,
        )
    )
    if prefill_block_lists is not None:
        _, sorted_token_ids, expert_ids, num_tokens_post_padded = prefill_block_lists[0]
    elif use_hybrid_align:
        # Hybrid dec2+Marlin runs its own O(S) align_hybrid_ep kernel directly.
        _dsv4_mxfp4_decode.pop_prealigned(topk_ids, E, block_size_m)
        sorted_token_ids = expert_ids = num_tokens_post_padded = None
    elif (
        pre_aligned := _dsv4_mxfp4_decode.pop_prealigned(topk_ids, E, block_size_m)
    ) is not None:
        sorted_token_ids, expert_ids, num_tokens_post_padded = pre_aligned
    else:
        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids,
            block_size_m,
            global_num_experts,
            expert_map,
            ignore_invalid_experts=True,
        )

    assert activation is not None
    moe_output = None
    if (
        prefill_block_lists is None
        and _dsv4_mxfp4_decode.enabled()
    ):
        # VLLM_DSV4_MXFP4_DECODE: weight-streaming MXFP4 decode kernels for
        # eligible small batches; None keeps the Marlin path below.
        if intermediate_cache13 is None:
            intermediate_cache13 = torch.empty(
                (hidden_states.size(0) * topk * max(2 * w2.size(1) * 16, K),),
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
        if intermediate_cache2 is None:
            intermediate_cache2 = torch.empty(
                (hidden_states.size(0) * topk * w2.size(1) * 16,),
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
        moe_output = _dsv4_mxfp4_decode.try_run(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            quant_type=quant_type,
            bias1=bias1,
            bias2=bias2,
            global_scale1=global_scale1,
            global_scale2=global_scale2,
            w1_zeros=w1_zeros,
            w2_zeros=w2_zeros,
            expert_map=expert_map,
            apply_router_weight_on_input=apply_router_weight_on_input,
            block_size_m=block_size_m,
            activation=activation,
            activation_func=activation_func,
            activation_config=activation_config,
            sorted_token_ids=sorted_token_ids,
            expert_ids=expert_ids,
            num_tokens_post_padded=num_tokens_post_padded,
            intermediate_cache13=intermediate_cache13,
            intermediate_cache2=intermediate_cache2,
            moe_sum=moe_sum,
            output=output,
            global_num_experts=global_num_experts,
            mul_topk_weights_in_gemm2=mul_topk_weights_in_gemm2,
            workspace=workspace,
        )
        if moe_output is not None:
            moe_output, summed = moe_output
            if summed:
                # v2 fused moe_sum already wrote the final [M, K] output.
                return moe_output
            moe_output = moe_output.view(-1, topk, K)
    if moe_output is None:
        if sorted_token_ids is None:
            sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
                topk_ids,
                block_size_m,
                global_num_experts,
                expert_map,
                ignore_invalid_experts=True,
            )
        moe_output = _fused_marlin_moe(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            bias1=bias1,
            bias2=bias2,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            num_topk=topk,
            quant_type=quant_type,
            apply_router_weight_on_input=apply_router_weight_on_input,
            expert_map=expert_map,
            block_size_m=block_size_m,
            sorted_token_ids=sorted_token_ids,
            expert_ids=expert_ids,
            num_tokens_post_padded=num_tokens_post_padded,
            activation=activation,
            activation_func=activation_func,
            activation_config=activation_config,
            global_scale1=global_scale1,
            global_scale2=global_scale2,
            w1_zeros=w1_zeros,
            w2_zeros=w2_zeros,
            workspace=workspace,
            intermediate_cache13=intermediate_cache13,
            intermediate_cache2=intermediate_cache2,
            output=None,
            mul_topk_weights_in_gemm2=mul_topk_weights_in_gemm2,
            _block_lists=prefill_block_lists,
        ).view(-1, topk, K)

    if output is None:
        output = torch.empty_like(hidden_states)

    if moe_sum is None:
        if expert_map is not None:
            ops.moe_sum(moe_output, output, topk_ids, expert_map)
            return output
        return torch.sum(moe_output.view(-1, topk, K), dim=1, out=output)
    else:
        res = moe_sum(moe_output, output, topk_ids, expert_map)
        return output if res is None else res


def batched_fused_marlin_moe(
    hidden_states: torch.Tensor,
    expert_num_tokens: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    bias1: torch.Tensor | None,
    bias2: torch.Tensor | None,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    quant_type_id: int,
    apply_router_weight_on_input: bool = False,
    global_num_experts: int = -1,
    activation: MoEActivation = MoEActivation.SILU,
    expert_map: torch.Tensor | None = None,
    global_scale1: torch.Tensor | None = None,
    global_scale2: torch.Tensor | None = None,
    w1_zeros: torch.Tensor | None = None,
    w2_zeros: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
    intermediate_cache13: torch.Tensor | None = None,
    intermediate_cache2: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    activation_func: Callable[..., None] | None = None,
    activation_config: ApplyMoEActivationConfig | None = None,
) -> torch.Tensor:
    """This function massages the inputs so the batched hidden_states can be
    presented as a 2D contiguous tensor that could be used with
    _fused_marlin_moe.

    Note that both batched_fused_marlin_moe and fused_marlin_moe ultimately
    use `ops.moe_wna16_marlin_gemm` for the gemm operation and
    `ops.moe_mna16_marlin_gemm` supports only 2D contiguous hidden_states.
    Note that the moe_align_block_size function indicates,
        - What rows of the A matrix (hidden_states) to access during the
        matmul, via sorted_ids output.
        - What expert_id to use for each block matmul, via expert_ids output.

    In the batched version, the tokens are already grouped/batched by experts
    they subscribe to. Due to this, we can represent the batched hidden_states
    tensor of shape [B, MAX_TOKENS_PER_BATCH, K] as a 2D tensor of shape,
    [B * MAX_TOKENS_PER_BATCH, K]. We may treat this a 2D contiguous tensor
    with topk=1 as each token (row in the tensor) subscribes to exactly one
    expert_id (which is the batch_id). With the expert_num_tokens tensor, that
    indicates how many tokens are actually valid in each batch, the
    batched_moe_align_block_size function constructs the sorted_ids and
    expert_ids tensors, so only relevant/valid rows of A (hidden_states)
    are accessed and are processed with the correct expert_ids.
    """
    assert hidden_states.ndim == 3, (
        f"hidden states must be batched. e.g. [B, MAX_TOKENS, K]."
        f"But got {hidden_states.size()}"
    )

    quant_type = ScalarType.from_id(quant_type_id)
    assert quant_type in [
        scalar_types.uint4,
        scalar_types.uint8b128,
        scalar_types.uint4b8,
        scalar_types.float8_e4m3fn,
        scalar_types.float4_e2m1f,
    ]

    bit4_scalar_types = [
        scalar_types.uint4,
        scalar_types.uint4b8,
        scalar_types.float4_e2m1f,
    ]
    num_bits = 4 if quant_type in bit4_scalar_types else 8

    B, BATCH_TOKENS_MAX, K = hidden_states.size()
    M = hidden_states.view(-1, K).size(0)
    E = w1.size(0)

    # Check constraints.
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    assert hidden_states.dtype in [torch.float16, torch.bfloat16]
    assert expert_num_tokens.size(0) == E
    assert B == E, (
        "Batch must be as big as number of experts as the tokens"
        "are sorted into the batch/expert they belong to"
    )
    assert w1.size(1) * 16 == K, "Hidden size mismatch w1"
    assert w2.size(2) // (num_bits // 2) == K, "Hidden size mismatch w2"
    assert w1.is_contiguous(), "Expert weights1 must be contiguous"
    assert w2.is_contiguous(), "Expert weights2 must be contiguous"
    assert num_bits in [4, 8]

    # Technically, the tokens are already separated by their expert ids.
    # Hidden-States can just be squeezed to have just 2 dimensions,
    # [B * MAX_TOKENS, K] and top_k can be interpreted as just 1.
    topk = 1

    # TODO(varun) : Choose a decent block size like in fused_marlin_moe
    # Tune block_size_m based on expert capacity to reduce padding overhead.
    block_size_m = 64
    for b_m in [8, 16, 32, 48, 64]:
        if BATCH_TOKENS_MAX / b_m < 0.9:
            block_size_m = b_m
            break

    sorted_token_ids, expert_ids, num_tokens_post_padded = batched_moe_align_block_size(
        max_tokens_per_batch=BATCH_TOKENS_MAX,
        block_size=block_size_m,
        expert_num_tokens=expert_num_tokens,
    )

    # TODO (varun): This can be avoided by plumbing the marlin kernel to
    # ignore topk_weights when topk_weights_ptr is a nullptr.
    topk_weights = torch.ones(
        (M, topk), device=hidden_states.device, dtype=torch.float32
    )

    assert activation is not None
    output = _fused_marlin_moe(
        hidden_states=hidden_states.view(-1, K),
        w1=w1,
        w2=w2,
        bias1=bias1,
        bias2=bias2,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        topk_weights=topk_weights,
        num_topk=topk,
        quant_type=quant_type,
        apply_router_weight_on_input=apply_router_weight_on_input,
        activation=activation,
        activation_func=activation_func,
        activation_config=activation_config,
        expert_map=expert_map,
        block_size_m=block_size_m,
        sorted_token_ids=sorted_token_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        global_scale1=global_scale1,
        global_scale2=global_scale2,
        w1_zeros=w1_zeros,
        w2_zeros=w2_zeros,
        workspace=workspace,
        intermediate_cache13=intermediate_cache13,
        intermediate_cache2=intermediate_cache2,
        output=output.view(-1, K) if output is not None else output,
    )

    output = output.view(B, BATCH_TOKENS_MAX, K)

    return output


class MarlinExpertsBase(mk.FusedMoEExpertsModular):
    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int | None = None,
        num_dispatchers: int | None = None,
    ):
        # TODO (varun) : Enable activation quantization
        assert (
            quant_config.use_mxfp4_w4a16
            or quant_config.use_nvfp4_w4a16
            or quant_config.use_int4_w4a16
            or quant_config.use_int8_w8a16
            or quant_config.use_fp8_w8a16
        ), "Supports only {mxfp,nvfp,int}4_w4a16, int8_w8a16 or fp8_w8a16"

        super().__init__(
            moe_config=moe_config,
            quant_config=quant_config,
            max_num_tokens=max_num_tokens,
            num_dispatchers=num_dispatchers,
        )

    @staticmethod
    def _supports_current_device() -> bool:
        p = current_platform
        return p.is_cuda() and p.has_device_capability((7, 5))

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def executed_activation_key(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> QuantKey | None:
        return None

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        # TODO(rob): add int4, int8 as integrations
        # are migrated to use the oracle one-by-one.
        SUPPORTED_W = [
            kFp8Static128BlockSym,
            kFp8StaticChannelSym,
            kFp8StaticTensorSym,
            kMxfp4Static,
            kMxfp8Static,
            kNvfp4Static,
            kInt4Static,
            kInt8Static,
            kInt4Static32,
            kInt4StaticAsym,
            kInt4Static32Asym,
        ]
        return weight_key in SUPPORTED_W and activation_key is None

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        # Marlin uses apply_moe_activation() callback for activation,
        # so any activation supported there can be used here.
        return apply_moe_activation_supported(activation)

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        # One-sided FI-NVL all2all pairs with MarlinExperts fine (the
        # compressed-tensors MXFP4 path runs this exact combo); only the
        # two-sided kernels are unsupported here.
        return not moe_parallel_config.use_fi_nvl_two_sided_kernels

    @property
    def quant_type_id(self) -> int:
        if self.quant_config.use_int4_w4a16:
            if self.w1_zp is not None or self.w2_zp is not None:
                return scalar_types.uint4.id
            return scalar_types.uint4b8.id
        elif self.quant_config.use_int8_w8a16:
            return scalar_types.uint8b128.id
        elif self.quant_config.use_mxfp4_w4a16 or self.quant_config.use_nvfp4_w4a16:
            return scalar_types.float4_e2m1f.id
        elif (
            self.quant_config.use_fp8_w8a16
            and current_platform.fp8_dtype() == torch.float8_e4m3fn
        ):
            return scalar_types.float8_e4m3fn.id
        else:
            raise NotImplementedError("Unsupported quantization type.")

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        assert w1.dim() == 3 and w2.dim() == 3

        E = w1.size(0)
        K = a1.size(-1)
        N = marlin_moe_intermediate_size(w1, w2)

        if a1.dim() == 2:
            # Make sure we are using the correct a1 (pre-permute).
            assert topk_ids.size(0) == a1.size(0), f"{topk_ids.size(0)} != {a1.size(0)}"
            M = a1.size(0)
        else:
            assert a1.dim() == 3
            assert a1.size(0) == E, f"{a1.size(0)} == {E}"
            M = a1.size(1)  # This is max_num_tokens

        assert topk_ids.dim() == 2
        topk = topk_ids.size(1)

        return E, M, N, K, topk


class MarlinExperts(LoRAExpertsMixin, MarlinExpertsBase):
    """Marlin-based fused MoE expert implementation."""

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    def _prefill_chunk_tokens(self, M: int) -> int:
        import os

        chunk_m = int(os.environ.get("VLLM_DSV41_MOE_PREFILL_CHUNK_TOKENS", "0"))
        if (
            chunk_m > 0
            and M > chunk_m
            and not self._uses_post_gemm2_hook(M)
            and self._lora_context is None
        ):
            return chunk_m
        return M

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        # Modular Kernel provisions output buffer from workspace1 (unless
        # output_alias is used on CUDA). Account for output (M, K) without
        # multiplying topk * K when N < K, and cap intermediate caches to
        # _prefill_chunk_tokens(M) when prefill token chunking is enabled.
        m_eff = self._prefill_chunk_tokens(M)
        workspace1 = (max(m_eff * topk * N, M * K),)
        workspace2 = (m_eff * topk * max(2 * N, K),)
        output = (M, K)

        return (workspace1, workspace2, output)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        assert self.w1_scale is not None
        assert self.w2_scale is not None

        hooked = self._uses_post_gemm2_hook(hidden_states.shape[0])
        ctx = self._lora_context
        if hooked and (apply_router_weight_on_input or ctx is not None):
            raise NotImplementedError(
                "post_gemm2_hook needs unweighted GEMM2 rows; it supports neither "
                "router weights on the input nor LoRA."
            )
        if ctx is None:

            def finalize_expert_output(input, output, topk_ids, expert_map):
                if hooked:
                    self._run_post_gemm2_hook(
                        route_major_moe_output(
                            input, topk_weights, topk_ids, expert_map
                        ),
                        output,
                    )
                    return
                self.moe_sum(input, output, topk_ids, expert_map)

            chunk_m = self._prefill_chunk_tokens(hidden_states.shape[0])
            if not hooked and hidden_states.shape[0] > chunk_m:
                M_total = hidden_states.shape[0]
                for s in range(0, M_total, chunk_m):
                    e = min(s + chunk_m, M_total)
                    fused_marlin_moe(
                        hidden_states=hidden_states[s:e],
                        w1=w1,
                        w2=w2,
                        bias1=self.w1_bias,
                        bias2=self.w2_bias,
                        w1_scale=self.w1_scale,
                        w2_scale=self.w2_scale,
                        topk_weights=topk_weights[s:e],
                        topk_ids=topk_ids[s:e],
                        global_scale1=self.g1_alphas,
                        global_scale2=self.g2_alphas,
                        w1_zeros=self.w1_zp,
                        w2_zeros=self.w2_zp,
                        quant_type_id=self.quant_type_id,
                        apply_router_weight_on_input=apply_router_weight_on_input,
                        global_num_experts=global_num_experts,
                        activation=activation,
                        activation_func=self.activation,
                        activation_config=self.activation_config,
                        moe_sum=self.moe_sum,
                        expert_map=expert_map,
                        output=output[s:e],
                        intermediate_cache13=workspace2,
                        intermediate_cache2=workspace13,
                        mul_topk_weights_in_gemm2=True,
                    )
                return

            fused_marlin_moe(
                hidden_states=hidden_states,
                w1=w1,
                w2=w2,
                bias1=self.w1_bias,
                bias2=self.w2_bias,
                w1_scale=self.w1_scale,
                w2_scale=self.w2_scale,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                global_scale1=self.g1_alphas,
                global_scale2=self.g2_alphas,
                w1_zeros=self.w1_zp,
                w2_zeros=self.w2_zp,
                quant_type_id=self.quant_type_id,
                apply_router_weight_on_input=apply_router_weight_on_input,
                global_num_experts=global_num_experts,
                activation=activation,
                activation_func=self.activation,
                activation_config=self.activation_config,
                moe_sum=finalize_expert_output if hooked else self.moe_sum,
                expert_map=expert_map,
                output=output,
                # Workspaces are swapped in workspace_shapes() to account for proper
                # output buffer allocation. Please refer to workspace_shapes().
                intermediate_cache13=workspace2,
                intermediate_cache2=workspace13,
                mul_topk_weights_in_gemm2=not hooked,
            )
            return

        # LoRA path: wrap activation_func and moe_sum to inject LoRA at the
        # two natural injection points.
        #
        # Marlin uses moe_align_block_size (same as TritonExperts) so
        # intermediate_cache1 is indexed by flat (token, expert) pair index,
        # which is compatible with add_lora_fused_moe's scatter mechanism.

        M = hidden_states.size(0)
        top_k_num = topk_ids.size(1)
        lora_state: dict = {}

        def activation_with_lora(
            act_enum: MoEActivation,
            act_output: torch.Tensor,
            act_input: torch.Tensor,
            *,
            topk_ids: torch.Tensor | None = None,
            expert_map: torch.Tensor | None = None,
        ) -> None:
            # act_input  = intermediate_cache1 (M*topk, 2N for gated)
            # act_output = intermediate_cache2 (M*topk, N)

            (
                sorted_token_ids_lora,
                expert_ids_lora,
                num_tokens_post_padded_lora,
                token_lora_mapping,
            ) = self.apply_w13_lora(
                ctx,
                y=act_input,
                x=hidden_states,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                expert_map=expert_map,
                w1=w1,
                w2=w2,
                num_tokens=M,
                top_k_num=top_k_num,
            )
            lora_state.update(
                {
                    "sorted": sorted_token_ids_lora,
                    "eids": expert_ids_lora,
                    "npad": num_tokens_post_padded_lora,
                    "tlm": token_lora_mapping,
                }
            )
            self.activation(
                act_enum,
                act_output,
                act_input,
                topk_ids=topk_ids,
                expert_map=expert_map,
            )
            lora_state["cache2"] = act_output

        def moe_sum_with_lora(
            moe_out: torch.Tensor,
            out: torch.Tensor,
            topk_ids: torch.Tensor,
            expert_map: torch.Tensor | None,
        ) -> None:
            # moe_out shape: (M, topk, K)
            self.apply_w2_lora(
                ctx,
                y=moe_out,
                x=lora_state["cache2"],
                topk_weights=topk_weights,
                sorted_token_ids_lora=lora_state["sorted"],
                expert_ids_lora=lora_state["eids"],
                num_tokens_post_padded_lora=lora_state["npad"],
                token_lora_mapping=lora_state["tlm"],
                num_tokens=M,
                w1=w1,
                w2=w2,
                top_k_num=top_k_num,
            )
            self.moe_sum(moe_out, out, topk_ids, expert_map)

        return fused_marlin_moe(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            bias1=self.w1_bias,
            bias2=self.w2_bias,
            w1_scale=self.w1_scale,
            w2_scale=self.w2_scale,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            global_scale1=self.g1_alphas,
            global_scale2=self.g2_alphas,
            w1_zeros=self.w1_zp,
            w2_zeros=self.w2_zp,
            quant_type_id=self.quant_type_id,
            apply_router_weight_on_input=apply_router_weight_on_input,
            global_num_experts=global_num_experts,
            activation=activation,
            activation_func=activation_with_lora,
            activation_config=self.activation_config,
            moe_sum=moe_sum_with_lora,
            expert_map=expert_map,
            output=output,
            intermediate_cache13=workspace2,
            intermediate_cache2=workspace13,
        )

    def moe_sum(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
    ) -> None:
        if expert_map is not None:
            ops.moe_sum(input, output, topk_ids, expert_map)
        else:
            ops.moe_sum(input, output)


class BatchedMarlinExperts(MarlinExpertsBase):
    """Batched Marlin-based fused MoE expert implementation."""

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int,
        num_dispatchers: int,
    ):
        super().__init__(
            moe_config=moe_config,
            quant_config=quant_config,
            max_num_tokens=max_num_tokens,
            num_dispatchers=num_dispatchers,
        )

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceDelegate()

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.BatchedExperts

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return apply_moe_activation_masked_supported(activation)

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        assert self.num_dispatchers is not None
        assert self.max_num_tokens is not None
        num_dispatchers = self.num_dispatchers
        num_experts = local_num_experts
        max_num_tokens = self.max_num_tokens
        workspace13 = (num_experts * max_num_tokens * num_dispatchers, max(K, N * 2))
        workspace2 = (num_experts * max_num_tokens * num_dispatchers, N)
        output = (num_experts, max_num_tokens * num_dispatchers, K)
        return (workspace13, workspace2, output)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        assert expert_tokens_meta is not None, "Num valid tokens per batch is required"

        def activation_func(
            act: MoEActivation,
            act_output: torch.Tensor,
            act_input: torch.Tensor,
            *,
            topk_ids: torch.Tensor | None = None,
            expert_map: torch.Tensor | None = None,
        ) -> None:
            num_experts, max_num_tokens = hidden_states.shape[:2]
            self.activation(
                act,
                act_output.view(num_experts, max_num_tokens, -1),
                act_input.view(num_experts, max_num_tokens, -1),
                topk_ids=topk_ids,
                expert_map=expert_map,
                valid_token_counts=expert_tokens_meta.expert_num_tokens,
            )

        return batched_fused_marlin_moe(
            hidden_states=hidden_states,
            expert_num_tokens=expert_tokens_meta.expert_num_tokens,
            w1=w1,
            w2=w2,
            bias1=self.w1_bias,
            bias2=self.w2_bias,
            w1_scale=self.w1_scale,
            w2_scale=self.w2_scale,
            quant_type_id=self.quant_type_id,
            apply_router_weight_on_input=apply_router_weight_on_input,
            global_num_experts=global_num_experts,
            activation=activation,
            expert_map=expert_map,
            output=output,
            intermediate_cache13=workspace13,
            intermediate_cache2=workspace2,
            w1_zeros=self.w1_zp,
            w2_zeros=self.w2_zp,
            activation_func=activation_func,
            activation_config=self.activation_config,
        )
