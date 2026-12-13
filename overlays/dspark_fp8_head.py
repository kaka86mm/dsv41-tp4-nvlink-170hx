# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight-only FP8 / Shared INT8-g128 Marlin lm_head for DSpark and Target.

- ``VLLM_DSPARK_DRAFT_HEAD_FP8=1``: upstream FP8 e4m3 draft-only head (+157.9 MiB/rank on TP=4).
- ``VLLM_DSV41_LM_HEAD_INT8=1``: builds ONE shared per-group-128 symmetric INT8
  (uint8b128) Marlin W8A16 head (160.3 MiB/rank; 7x lower KL than FP8: cos=0.999974,
  top1=99.61%, KL=0.003 on real DeepSeek-V4.1-Flash weights), binds it to BOTH
  target ``lm_head.quant_method`` and DSpark ``_fp8_draft_head``, and frees the
  315.6 MiB BF16 ``lm_head.weight`` (-155.3 MiB vs BF16, -313.2 MiB/GPU vs BF16+FP8).
"""

from __future__ import annotations

import logging
import os

import torch

import vllm._custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    apply_gptq_marlin_linear,
    marlin_make_workspace_new,
    marlin_permute_scales,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
    apply_fp8_marlin_linear,
    fp8_fused_exponent_bias_into_scales,
)
from vllm.scalar_type import scalar_types

logger = logging.getLogger(__name__)

FP8_MAX = 448.0
_QUANT_CHUNK_ROWS = 8192


def draft_head_fp8_enabled() -> bool:
    return os.environ.get("VLLM_DSPARK_DRAFT_HEAD_FP8", "0") == "1"


def target_lm_head_int8_enabled() -> bool:
    return os.environ.get("VLLM_DSV41_LM_HEAD_INT8", "0") == "1"


def quantize_rows_fp8(
    weight: torch.Tensor, chunk_rows: int = _QUANT_CHUNK_ROWS
) -> tuple[torch.Tensor, torch.Tensor]:
    assert weight.dim() == 2
    n, k = weight.shape
    q = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=weight.device)
    scale = torch.empty((n,), dtype=weight.dtype, device=weight.device)
    for s in range(0, n, chunk_rows):
        e = min(n, s + chunk_rows)
        w = weight[s:e].float()
        amax = w.abs().amax(dim=1).clamp_min(1e-12)
        sc = (amax / FP8_MAX).to(weight.dtype)
        sc = torch.where(sc == 0, torch.ones_like(sc), sc)
        scf = sc.float()
        q[s:e] = (w / scf[:, None]).clamp_(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        scale[s:e] = sc
        del w
    return q, scale


class Fp8DraftHead:
    """Marlin W8A16 (per-channel FP8) projection [M, K] bf16 -> [M, N] bf16."""

    def __init__(self, weight: torch.Tensor) -> None:
        n, k = weight.shape
        if n % 64 != 0 or k % 128 != 0:
            raise ValueError(
                f"VLLM_DSPARK_DRAFT_HEAD_FP8: lm_head shape {tuple(weight.shape)} "
                "is not Marlin tile aligned (N%64, K%128)"
            )
        if weight.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"VLLM_DSPARK_DRAFT_HEAD_FP8: unsupported lm_head dtype {weight.dtype}"
            )
        self.size_n, self.size_k = n, k
        self.dtype = weight.dtype
        q, scale = quantize_rows_fp8(weight)
        packed = q.view(torch.int32).T.contiguous()
        del q
        self.qweight = ops.gptq_marlin_repack(
            b_q_weight=packed, size_k=k, size_n=n, num_bits=8
        )
        del packed
        s = marlin_permute_scales(
            s=scale.view(1, n), size_k=k, size_n=n, group_size=-1
        )
        self.scale = fp8_fused_exponent_bias_into_scales(s)
        self.row_scale = scale
        self.workspace = marlin_make_workspace_new(weight.device)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dtype == self.dtype, (x.dtype, self.dtype)
        return apply_fp8_marlin_linear(
            input=x,
            weight=self.qweight,
            weight_scale=self.scale,
            workspace=self.workspace,
            size_n=self.size_n,
            size_k=self.size_k,
            bias=None,
        )

    def nbytes(self) -> int:
        return (
            self.qweight.numel() * self.qweight.element_size()
            + self.scale.numel() * self.scale.element_size()
        )


class Int8G128Head:
    """Marlin W8A16 (per-group-128 symmetric INT8 uint8b128) lm_head."""

    def __init__(self, weight: torch.Tensor, group_size: int = 128) -> None:
        n, k = weight.shape
        if n % 64 != 0 or k % 128 != 0 or k % group_size != 0:
            raise ValueError(
                f"VLLM_DSV41_LM_HEAD_INT8: lm_head shape {tuple(weight.shape)} "
                f"not aligned for Marlin group_size={group_size}"
            )
        if weight.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"VLLM_DSV41_LM_HEAD_INT8: unsupported lm_head dtype {weight.dtype}"
            )
        self.size_n, self.size_k = n, k
        self.dtype = weight.dtype
        self.group_size = group_size
        ng = k // group_size
        dev = weight.device
        q_u8 = torch.empty((n, k), dtype=torch.uint8, device=dev)
        scales_kn = torch.empty((ng, n), dtype=weight.dtype, device=dev)
        for s in range(0, n, _QUANT_CHUNK_ROWS):
            e = min(n, s + _QUANT_CHUNK_ROWS)
            wg = weight[s:e].float().view(e - s, ng, group_size)
            amax = wg.abs().amax(dim=2, keepdim=True).clamp_min(1e-12)
            sc = (amax / 127.0).to(weight.dtype)
            sc = torch.where(sc == 0, torch.ones_like(sc), sc)
            q_s8 = torch.round(wg / sc.float()).clamp_(-128.0, 127.0).to(torch.int32)
            q_u8[s:e] = (q_s8 + 128).to(torch.uint8).view(e - s, k)
            scales_kn[:, s:e] = sc.squeeze(2).T
            del wg, amax, sc, q_s8
        packed = q_u8.view(torch.int32).T.contiguous()
        del q_u8
        self.qweight = ops.gptq_marlin_repack(
            b_q_weight=packed, size_k=k, size_n=n, num_bits=8
        )
        del packed
        self.scale = marlin_permute_scales(
            s=scales_kn, size_k=k, size_n=n, group_size=group_size
        )
        del scales_kn
        self.workspace = marlin_make_workspace_new(dev)
        self.empty_zp = torch.empty(0, dtype=torch.int32, device=dev)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dtype == self.dtype, (x.dtype, self.dtype)
        return apply_gptq_marlin_linear(
            input=x,
            weight=self.qweight,
            weight_scale=self.scale,
            weight_zp=self.empty_zp,
            workspace=self.workspace,
            wtype=scalar_types.uint8b128,
            output_size_per_partition=self.size_n,
            input_size_per_partition=self.size_k,
            bias=None,
        )

    def nbytes(self) -> int:
        return (
            self.qweight.numel() * self.qweight.element_size()
            + self.scale.numel() * self.scale.element_size()
        )


class _SharedInt8HeadQuantMethod:
    """Drop-in replacement for lm_head.quant_method routing through Int8G128Head."""

    def __init__(self, head: Int8G128Head) -> None:
        self.head = head

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self.head(x)
        if bias is not None:
            out = out + bias
        return out


def bind_shared_int8_lm_head(
    lm_head: torch.nn.Module,
    *,
    embed_weight: torch.Tensor | None = None,
) -> Int8G128Head:
    """Quantize lm_head once to Int8G128Head, bind target+draft, and free BF16 weight."""
    existing = getattr(lm_head, "_shared_int8_head", None)
    if existing is not None:
        return existing
    if getattr(lm_head, "bias", None) is not None:
        raise ValueError("VLLM_DSV41_LM_HEAD_INT8: lm_head with bias is not supported")
    w = getattr(lm_head, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim != 2 or w.numel() == 0:
        raise ValueError(
            f"VLLM_DSV41_LM_HEAD_INT8: expected non-empty 2D lm_head.weight, got "
            f"{None if w is None else tuple(w.shape)}"
        )
    if (
        embed_weight is not None
        and embed_weight.numel() > 0
        and w.data_ptr() == embed_weight.data_ptr()
    ):
        raise ValueError(
            "VLLM_DSV41_LM_HEAD_INT8: refusing to free lm_head.weight tied to embed_tokens"
        )
    bf16_bytes = w.numel() * w.element_size()
    dtype = w.dtype
    dev = w.device
    head = Int8G128Head(w.data, group_size=128)
    fp8_bytes = (bf16_bytes // 2) + (head.size_n * dtype.itemsize)
    lm_head._shared_int8_head = head
    lm_head.quant_method = _SharedInt8HeadQuantMethod(head)
    # Free the BF16 weight tensor before draft load, KV allocation, and graph capture
    lm_head.weight = torch.nn.Parameter(
        torch.empty(0, dtype=dtype, device=dev), requires_grad=False
    )
    del w
    torch.cuda.empty_cache()
    logger.info(
        "VLLM_DSV41_LM_HEAD_INT8: shared INT8-g128 Marlin lm_head bound (target+dspark): "
        "%.1f MiB BF16 freed -> %.1f MiB INT8 (net -%.1f MiB vs BF16, -%.1f MiB vs BF16+FP8).",
        bf16_bytes / (1 << 20),
        head.nbytes() / (1 << 20),
        (bf16_bytes - head.nbytes()) / (1 << 20),
        (bf16_bytes + fp8_bytes - head.nbytes()) / (1 << 20),
    )
    return head
