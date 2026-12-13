#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify & benchmark Track D-v2 (`CoefficientsMmaBf16`) on GPU 0 (122 SMs).

Post-review hardening of this test (v2):
  * An **80-tensor rotating `fn` pool** (`fn_0 .. fn_79`) instead of replaying one
    tensor 80x: each 80-boundary step now streams `157 MB` FP32 / `78.6 MB` BF16
    out of HBM, so the measurement can no longer sit in L2.
  * Both `has_post=True` (`x, pm, cm` tensors) and the **active Track C production
    path `has_post=False`** (`x=None, pm=None, cm=None`).
  * Odd and boundary `M` values: `(1, 3, 6, 12, 17, 48, 96, 192)`.
  * Finite / `max_abs` / `cos >= 0.9999` gates on all three outputs
    (`post`, `comb`, `pre`) against the FP32 `CoefficientsMma` reference.
  * Zero BF16 cache misses during `torch.cuda.graph` capture after eager warmup
    (`_FN_BF16_MISS_LOGGED is False` and `len(_FN_BF16_CACHE) >= 80`).
"""

from __future__ import annotations

import os
import torch
import torch.nn.functional as F

from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import mhc as amhc

H, HC, MIXES = 5120, 4, 24
BOUNDARIES = 80  # one `fn` per mHC boundary per step (matches the 40L x 2 layout)
M_CASES = (1, 3, 6, 12, 17, 48, 96, 192)
COS_MIN = 0.9999
MAX_ABS_TOL = 0.01  # relative to max(|reference|)


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()
    )


def max_abs_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def make_fn_pool(dev: torch.device, gen: torch.Generator) -> list[torch.Tensor]:
    """`BOUNDARIES` independent FP32 `fn` tensors = 157 MB of weight traffic."""
    return [
        (torch.randn((MIXES, HC * H), generator=gen, dtype=torch.float32) * 0.05).to(dev)
        for _ in range(BOUNDARIES)
    ]


def make_inputs(M, dev, gen, has_post):
    res = (torch.randn((M, HC, H), generator=gen, dtype=torch.bfloat16) * 0.5).to(dev)
    if not has_post:
        return None, res, None, None
    x = (torch.randn((M, H), generator=gen, dtype=torch.bfloat16) * 0.5).to(dev)
    pm = torch.rand((M, HC), generator=gen, dtype=torch.float32).to(dev)
    cm = torch.softmax(
        torch.randn((M, HC, HC), generator=gen, dtype=torch.float32), dim=-1
    ).to(dev)
    return x, res, pm, cm


def _call(x, res, pm, cm, fn, hc_scale, hc_base, has_post):
    return amhc.mhc_coefficients(
        x, res, pm, cm, fn, hc_scale, hc_base, 1e-6, 1e-6, 1e-6, 2.0, 20
    )


def bench_graph(run, warmup=3, iters=10):
    """ms per `run()`; `run()` itself executes all `BOUNDARIES` rotating `fn`."""
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run()
    torch.cuda.synchronize()
    for _ in range(2):
        g.replay()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters  # ms for `BOUNDARIES` boundaries


def check_outputs(M, ref, out, has_post):
    names = ("post", "comb", "pre")
    for i, name in enumerate(names):
        r, o = ref[i], out[i]
        assert torch.isfinite(o).all(), f"{name} not finite (M={M}, has_post={has_post})"
        scale = max(1.0, float(r.float().abs().max().item()))
        err = max_abs_err(o, r)
        assert err <= MAX_ABS_TOL * scale, (
            f"{name} max_abs={err:.6f} > {MAX_ABS_TOL * scale:.6f} "
            f"(M={M}, has_post={has_post})"
        )
        c = cos(o, r)
        assert c >= COS_MIN, f"{name} cos={c:.7f} < {COS_MIN} (M={M}, has_post={has_post})"
    return [cos(out[i], ref[i]) for i in range(3)]


def main():
    dev = torch.device("cuda:0")
    os.environ["VLLM_OPT_MHC_BF16_FN"] = "1"
    amhc.prepare(0, H)

    gen = torch.Generator(device="cpu").manual_seed(77)
    pool = make_fn_pool(dev, gen)
    hc_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=dev)
    hc_base = torch.randn((MIXES,), generator=gen, dtype=torch.float32).to(dev) * 0.2

    print("=== Track D-v2: CoefficientsMmaBf16 vs FP32 (80-tensor fn pool) ===")
    print(f"fp32 fn pool = {BOUNDARIES * MIXES * HC * H * 4 / 1e6:.1f} MB"
          f" / bf16 = {BOUNDARIES * MIXES * HC * H * 2 / 1e6:.1f} MB per 80-boundary step")
    print(
        f"{'post':>5} {'M':>4} | {'cos(post)':>10} {'cos(comb)':>10} {'cos(pre)':>10}"
        f" | {'FP32(ms)':>9} {'BF16(ms)':>9} {'save(ms)':>9}"
    )
    print("-" * 84)

    for has_post in (True, False):
        for M in M_CASES:
            x, res, pm, cm = make_inputs(M, dev, gen, has_post)

            os.environ["VLLM_OPT_MHC_BF16_FN"] = "0"
            ref = _call(x, res, pm, cm, pool[0], hc_scale, hc_base, has_post)
            os.environ["VLLM_OPT_MHC_BF16_FN"] = "1"
            out = _call(x, res, pm, cm, pool[0], hc_scale, hc_base, has_post)
            torch.cuda.synchronize()
            cp, cc, cr = check_outputs(M, ref, out, has_post)

            os.environ["VLLM_OPT_MHC_BF16_FN"] = "0"
            t_fp32 = bench_graph(
                lambda: [
                    _call(x, res, pm, cm, fn, hc_scale, hc_base, has_post) for fn in pool
                ]
            )
            os.environ["VLLM_OPT_MHC_BF16_FN"] = "1"
            t_bf16 = bench_graph(
                lambda: [
                    _call(x, res, pm, cm, fn, hc_scale, hc_base, has_post) for fn in pool
                ]
            )
            print(
                f"{str(has_post):>5} {M:4d} | {cp:10.7f} {cc:10.7f} {cr:10.7f}"
                f" | {t_fp32:8.3f}ms {t_bf16:8.3f}ms {t_fp32 - t_bf16:+8.3f}ms"
            )

    # --- capture-time cache-miss gate: eager warmup must pre-populate all 80 ---
    x, res, pm, cm = make_inputs(6, dev, gen, True)
    os.environ["VLLM_OPT_MHC_BF16_FN"] = "1"
    for fn in pool:
        _call(x, res, pm, cm, fn, hc_scale, hc_base, True)
    torch.cuda.synchronize()
    assert getattr(amhc, "_FN_BF16_MISS_LOGGED", False) is False, (
        "BF16 fn cache missed during eager warmup"
    )
    assert len(amhc._FN_BF16_CACHE) >= BOUNDARIES, (
        f"cache holds {len(amhc._FN_BF16_CACHE)} < {BOUNDARIES}"
    )

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for fn in pool:
            _call(x, res, pm, cm, fn, hc_scale, hc_base, True)
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    assert getattr(amhc, "_FN_BF16_MISS_LOGGED", False) is False, (
        "BF16 fn cache missed inside CUDA graph capture"
    )
    assert len(amhc._FN_BF16_CACHE) >= BOUNDARIES
    print(
        f"\n[capture] 0 cache misses, {len(amhc._FN_BF16_CACHE)} BF16 fn entries "
        f"({len(amhc._FN_BF16_CACHE) * MIXES * HC * H * 2 / 1e6:.1f} MB)"
    )

    print("\n[ALL PASS] Track D-v2 CoefficientsMmaBf16 verified (has_post both, M odd+boundary)!")


if __name__ == "__main__":
    main()
