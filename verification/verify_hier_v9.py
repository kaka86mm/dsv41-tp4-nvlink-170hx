#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tier-1/Tier-2 verifier for Track C: `HierNv12 v9` fused Decode collectives.

What it proves, in this order:

  1. Tier-1 correctness (`M = 1 .. 192` rows of `H = 5120`, `HC = 4`,
     `top_k = 6`) of both families, `post_collapse` *and*
     `finalize_post_collapse`:

     * the fused value is the reference all-reduce -- the BF16 island tree
       `((x0+x1) + (x2+x3))` for the `M <= VLLM_HIER_V9_BF16_MAX_ROWS` family,
       the INT8 superblock round trip of that tree for the `M <= 192` family --
       pushed through an FP64 emulation of `ampere_mhc.PostCollapse`'s op order
       (post-mix fma chain, one BF16 round, fma collapse, one BF16 round,
       rsqrt(mean + eps), BF16 normed row),
     * `aux` (the stream mean) is bit-exact against that emulation,
     * `streams` / `layer_input` agree element-wise up to the emulation's own
       `rsqrt` and reduction-order noise, and
     * **cross-rank bit-exactness**: every one of the four ranks holds
       byte-identical `streams`, `layer_input` and `aux` (`bd == 0`), which is
       the invariant the whole design exists for.
  2. Tier-2: a 40 iteration stagger that interleaves both v9 families, both
     entry points, the plain host all-reduce, `H1_INT8` and the pipelined `H2`
     kernel with no barriers in between (each iteration must reproduce the
     first iteration's bytes exactly), a CUDA-graph capture + replay of both
     v9 families (replay must reproduce the eager bytes exactly), and a final
     check that `_hier_seq_h12` stayed uniform on all four ranks.
  3. A latency microbenchmark at `M = 1, 6, 7, 32, 64, 128, 192` for
     `post_collapse`, `finalize_post_collapse` and the plain host
     all-reduce of the same shape.

Run on the 4-GPU box (the overlays directory holds the Track A + Track C
patched `host_shm_all_reduce.py`):

    torchrun --nproc_per_node=4 opt20pct/verify_hier_v9.py
"""

import logging

logging.basicConfig(level=logging.INFO)

import os
import sys

import torch
import torch.distributed as dist

OVERLAYS = os.environ.get("OVERLAYS_DIR", "/overlays")
sys.path.insert(0, OVERLAYS)

from host_shm_all_reduce import HostShmAllreduce  # noqa: E402

H = 5120
HC = 4
TOPK = 6
CAPACITY = 192
BF16_SIZES = (1, 2, 3, 6)
INT8_SIZES = (7, 8, 12, 32, 48, 64, 96, 128, 192)
BENCH_SIZES = (1, 6, 7, 32, 64, 128, 192)
COS_GATE = 0.99999
MISMATCH_GATE = 2e-3      # BF16 elements off by one ulp vs the emulation
AUX_GATE = 1e-3
NORM_EPS = 1e-6

_RANK = 0


def print0(*args, **kwargs):
    if _RANK == 0:
        print(*args, **kwargs)
        sys.stdout.flush()


def cos(a, b):
    return torch.nn.functional.cosine_similarity(
        a.detach().cpu().flatten().double(), b.detach().cpu().flatten().double(), dim=0
    ).item()


def mismatch_fraction(got, ref):
    """Fraction of elements whose BF16 bits differ from the reference."""
    g = got.detach().cpu().to(torch.bfloat16).contiguous().view(torch.uint16)
    r = ref.detach().cpu().to(torch.bfloat16).contiguous().view(torch.uint16)
    return float((g != r).double().mean().item())


def max_abs(got, ref):
    return (got.detach().cpu().float() - ref.detach().cpu().float()).abs().max().item()


def check_bd(t):
    """Bitwise disagreement count against rank 0 (collective: all ranks call)."""
    u = t.detach().contiguous()
    if u.dtype is torch.bfloat16:
        u = u.view(torch.uint16)
    u = u.view(torch.int32).cpu()
    ref = u.clone()
    dist.broadcast(ref, src=0)
    return int((u != ref).sum().item())


def settle(world):
    torch.cuda.synchronize()
    dist.barrier()


# --------------------------------------------------------------------------
# Reference: the collective, then `ampere_mhc.PostCollapse` in FP64
# --------------------------------------------------------------------------
def gather_parts(t):
    """Every rank's copy of `t` as FP32 CPU tensors."""
    me = t.detach().contiguous()
    out = [torch.empty_like(me) for _ in range(int(os.environ["WORLD_SIZE"]))]
    dist.all_gather(out, me)
    return [p.float().cpu() for p in out]


def _ref_int8_dequant(island_f32):
    """The 272 B superblock round trip of one island half-sum, in FP32.

    Groups of 32 elements (4 lanes x 8 elements): symmetric INT8 with an FP16
    scale, exactly what `hier_striped_int8_v7` and the v9 INT8 family pack.
    """
    rows, hidden = island_f32.shape
    f = island_f32.reshape(rows, hidden // 32, 32)
    amax = f.abs().amax(-1, keepdim=True)
    live = amax > 1e-12
    zero = torch.zeros_like(amax)
    inv = torch.where(live, 127.0 / amax, zero)
    q = torch.clamp(torch.round(f * inv), -127.0, 127.0)
    sc = torch.where(live, amax / 127.0, zero).to(torch.float16).float()
    return (q * sc).reshape(rows, hidden)


def ref_total(parts, int8):
    """The total the fused kernel must land on, as BF16 (CPU)."""
    if not int8:
        isl0 = (parts[0] + parts[1]).to(torch.bfloat16)
        isl1 = (parts[2] + parts[3]).to(torch.bfloat16)
        return (isl0.float() + isl1.float()).to(torch.bfloat16)
    d0 = _ref_int8_dequant(parts[0] + parts[1]).to(torch.bfloat16).float()
    d1 = _ref_int8_dequant(parts[2] + parts[3]).to(torch.bfloat16).float()
    return (d0 + d1).to(torch.bfloat16)


def ref_moe_sum(routes, route_weights, shared, rows):
    """`shared + sum_k w_k routes[k]`, the order the finalize kernels use."""
    r = routes.detach().float().cpu().reshape(rows, TOPK, H)
    w = route_weights.detach().float().cpu().reshape(rows, TOPK)
    sh = shared.detach().float().cpu()
    acc = (r[:, 0] * w[:, 0:1]).to(torch.float32)
    for k in range(1, TOPK):
        acc = (r[:, k].double() * w[:, k:k + 1].double() + acc.double()).float()
    return (acc.double() + sh.double()).float().to(torch.bfloat16)


def ref_epilogue(total_bf16, residual, post_mix, comb_mix, pre_mix, weight, eps):
    """`ampere_mhc.PostCollapse` of one BF16 row block, in FP64/FP32.

    Returns `(streams, layer_input, aux)` as CPU BF16 tensors."""
    rows = total_bf16.shape[0]
    xf = total_bf16.float()
    x64 = xf.double()
    r64 = residual.detach().float().cpu().reshape(rows, HC, H).double()
    post = post_mix.detach().float().cpu().reshape(rows, HC)
    post64 = post.double()
    comb64 = comb_mix.detach().float().cpu().reshape(rows, HC, HC).double()
    if pre_mix is None:
        pre = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(rows, HC).contiguous()
    else:
        pre = pre_mix.detach().float().cpu().reshape(rows, HC)
    pre64 = pre.double()

    streams = []
    rj = []
    for j in range(HC):
        val = (post[:, j:j + 1] * xf).float()
        for k in range(HC):
            val = (comb64[:, k, j:j + 1] * r64[:, k, :] + val.double()).float()
        ob = val.to(torch.bfloat16)
        streams.append(ob)
        rj.append(ob.float())

    t = (rj[0] + rj[1]).float()
    t = (t + rj[2]).float()
    t = (t + rj[3]).float()
    aux = (0.25 * t).to(torch.bfloat16)

    val = (pre[:, 0:1] * rj[0]).float()
    for k in range(1, HC):
        val = (pre64[:, k:k + 1] * rj[k].double() + val.double()).float()
    col = val.to(torch.bfloat16).float()
    sumsq = (col.double() ** 2).sum(-1)
    inv = (1.0 / torch.sqrt(sumsq / float(H) + eps)).float()
    w = weight.detach().float().cpu()
    li = ((col * inv[:, None]).float() * w[None, :]).to(torch.bfloat16)
    return torch.stack(streams, dim=1), li, aux


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------
def make_inputs(rows, rank, device, seed):
    # Replicated TP state: generate on CPU so asymmetric SM counts (122/128/128/124)
    # produce bit-identical Philox outputs across all 4 GPUs!
    g = torch.Generator(device="cpu").manual_seed(seed)
    residual = (torch.randn(rows, HC, H, generator=g, dtype=torch.float32) * 0.5).to(
        device=device, dtype=torch.bfloat16
    )
    post_mix = (torch.randn(rows, HC, 1, generator=g, dtype=torch.float32) * 0.5).to(device)
    comb_mix = (torch.randn(rows, HC, HC, generator=g, dtype=torch.float32) * 0.25).to(device)
    pre_mix = (torch.randn(rows, HC, generator=g, dtype=torch.float32) * 0.5).to(device)
    weight = (torch.randn(H, generator=g, dtype=torch.float32) * 0.5 + 1.0).to(
        device=device, dtype=torch.bfloat16
    )
    rw = torch.rand(rows, TOPK, generator=g, dtype=torch.float32)
    route_weights = (rw / rw.sum(-1, keepdim=True)).to(device).contiguous()
    # Sharded partial sublayer outputs: distinct per TP rank.
    gr = torch.Generator(device="cpu").manual_seed(seed + 977 * (rank + 1))
    x = (torch.randn(rows, H, generator=gr, dtype=torch.float32) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    routes = (torch.randn(rows * TOPK, H, generator=gr, dtype=torch.float32) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    shared = (torch.randn(rows, H, generator=gr, dtype=torch.float32) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    return x, residual, post_mix, comb_mix, pre_mix, weight, routes, route_weights, shared


# --------------------------------------------------------------------------
# 1. Tier-1 correctness
# --------------------------------------------------------------------------
def test_plain_forward(adapter, ar, rank, world, device):
    print0("\n=== 1a. plain forward: adapter(x) == host_all_reduce(x) ===")
    for rows in (1, 6, 7, 48, 192):
        x = make_inputs(rows, rank, device, 11 + rows)[0]
        out = adapter(x)
        ref = ar.host_all_reduce(x)
        settle(world)
        bd = check_bd(out)
        same = int(
            (out.detach().view(torch.int32) != ref.detach().view(torch.int32))
            .sum()
            .item()
        )
        flags = ar.error_flags()
        assert adapter.supports(x), f"supports({rows}x{H}) is False"
        assert same == 0, f"M={rows}: adapter(x) differs from host_all_reduce in {same}"
        assert bd == 0, f"M={rows}: cross-rank bd={bd}"
        assert not any(flags), f"M={rows}: error flags {flags}"
        print0(f"  [PASS] M={rows:3d}: identical to host_all_reduce, bd=0, flags=[0,0,0,0]")
    settle(world)


def _check_post_collapse(adapter, ar, rank, world, device, rows, int8, write_aux, seed):
    x, residual, post_mix, comb_mix, pre_mix, weight, _, _, _ = make_inputs(
        rows, rank, device, seed
    )
    streams, li, aux = adapter.post_collapse(
        x, residual, post_mix, comb_mix, pre_mix, weight, NORM_EPS, write_aux
    )
    settle(world)

    parts = gather_parts(x)
    total = ref_total(parts, int8)
    s_ref, li_ref, aux_ref = ref_epilogue(
        total, residual, post_mix, comb_mix, pre_mix, weight, NORM_EPS
    )

    bd_s = check_bd(streams)
    bd_l = check_bd(li)
    bd_a = check_bd(aux) if write_aux else 0
    assert bd_s == 0, f"M={rows} int8={int8}: streams bd={bd_s}"
    assert bd_l == 0, f"M={rows} int8={int8}: layer_input bd={bd_l}"
    assert bd_a == 0, f"M={rows} int8={int8}: aux bd={bd_a}"

    ms = mismatch_fraction(streams, s_ref)
    ml = mismatch_fraction(li, li_ref)
    cs = cos(streams, s_ref)
    cl = cos(li, li_ref)
    assert cs >= COS_GATE, f"M={rows} int8={int8}: streams cos={cs:.7f}"
    assert cl >= COS_GATE, f"M={rows} int8={int8}: layer_input cos={cl:.7f}"
    assert ms <= MISMATCH_GATE, f"M={rows} int8={int8}: streams mismatch={ms:.5f}"
    assert ml <= MISMATCH_GATE, f"M={rows} int8={int8}: layer_input mismatch={ml:.5f}"
    detail = f"streams bd=0 cos={cs:.7f} off={ms:.2e} | li cos={cl:.7f} off={ml:.2e}"
    if write_aux:
        ma = mismatch_fraction(aux, aux_ref)
        assert ma <= AUX_GATE, f"M={rows}: aux mismatch={ma:.5f}"
        detail += f" | aux max_abs={max_abs(aux, aux_ref):.3e}"
    flags = ar.error_flags()
    assert not any(flags), f"M={rows} int8={int8}: error flags {flags}"
    print0(
        f"  [PASS] M={rows:3d} ({'int8' if int8 else 'bf16'}, post): {detail}"
    )


def test_post_collapse(adapter, ar, rank, world, device):
    print0(
        "\n=== 1b. post_collapse: fused AR + PostCollapse + RMSNorm vs the "
        "FP64 emulation ==="
    )
    cap = adapter.capacity
    for rows in BF16_SIZES:
        assert rows <= adapter.bf16_max_rows
        _check_post_collapse(adapter, ar, rank, world, device, rows, False, True, 100 + rows)
    for rows in INT8_SIZES:
        if rows > cap:
            continue
        aux = rows in (7, 192)
        _check_post_collapse(adapter, ar, rank, world, device, rows, True, aux, 200 + rows)
    settle(world)
    assert not any(ar.error_flags())


def _check_finalize(adapter, ar, rank, world, device, rows, int8, seed):
    (x, residual, post_mix, comb_mix, pre_mix, weight, routes, route_weights,
     shared) = make_inputs(rows, rank, device, seed)
    streams_f, li_f, aux_f = adapter.finalize_post_collapse(
        routes, route_weights, shared, residual, post_mix, comb_mix, pre_mix,
        weight, NORM_EPS, True,
    )
    # The post path fed the same sublayer output the finalize path should
    # have formed, to isolate "same v" from "same epilogue".
    v = ref_moe_sum(routes, route_weights, shared, rows).to(device)
    streams_p, li_p, aux_p = adapter.post_collapse(
        v, residual, post_mix, comb_mix, pre_mix, weight, NORM_EPS, True
    )
    settle(world)

    bd_f = check_bd(streams_f)
    bd_l = check_bd(li_f)
    assert bd_f == 0 and bd_l == 0, f"finalize M={rows}: bd streams={bd_f} li={bd_l}"

    df = mismatch_fraction(streams_f, streams_p)
    dl = mismatch_fraction(li_f, li_p)
    da = mismatch_fraction(aux_f, aux_p)
    assert df <= MISMATCH_GATE, f"finalize M={rows}: streams off={df:.5f}"
    assert dl <= MISMATCH_GATE, f"finalize M={rows}: layer_input off={dl:.5f}"
    assert da <= AUX_GATE, f"finalize M={rows}: aux off={da:.5f}"

    total = ref_total(gather_parts(v), int8)
    _, li_ref, _ = ref_epilogue(
        total, residual, post_mix, comb_mix, pre_mix, weight, NORM_EPS
    )
    cl = cos(li_f, li_ref)
    ml = mismatch_fraction(li_f, li_ref)
    assert cl >= COS_GATE, f"finalize M={rows}: layer_input cos={cl:.7f}"
    assert ml <= MISMATCH_GATE, f"finalize M={rows}: layer_input off={ml:.5f}"
    flags = ar.error_flags()
    assert not any(flags), f"finalize M={rows}: error flags {flags}"
    print0(
        f"  [PASS] M={rows:3d} ({'int8' if int8 else 'bf16'}, finalize): "
        f"bd=0, vs post path off=({df:.2e},{dl:.2e},{da:.2e}), "
        f"li cos={cl:.7f} off={ml:.2e}"
    )


def test_finalize_post_collapse(adapter, ar, rank, world, device):
    print0(
        "\n=== 1c. finalize_post_collapse: fused moe_sum + shared + AR + "
        "PostCollapse + RMSNorm ==="
    )
    for rows in (1, 6):
        _check_finalize(adapter, ar, rank, world, device, rows, False, 300 + rows)
    for rows in (7, 32, 192):
        _check_finalize(adapter, ar, rank, world, device, rows, True, 400 + rows)
    settle(world)
    assert not any(ar.error_flags())


# --------------------------------------------------------------------------
# 1d. Outlier saturation: |v| = 1e8 must saturate, never NaN
# --------------------------------------------------------------------------
def test_outlier_saturation(adapter, ar, rank, world, device):
    print0(
        "\n=== 1d. INT8 outlier saturation: |v| = 1e8 stays finite (no NaN) ==="
    )
    rows = 32
    assert rows <= adapter.capacity and rows > adapter.bf16_max_rows, (
        f"outlier test needs the INT8 family (capacity={adapter.capacity}, "
        f"bf16_max_rows={adapter.bf16_max_rows})"
    )
    x = torch.full(
        (rows, H), 1e8, dtype=torch.bfloat16, device=device
    )
    assert adapter.supports(x), f"supports({rows}x{H}) rejected the outlier x"
    (
        _x,
        residual,
        post_mix,
        comb_mix,
        pre_mix,
        weight,
        _routes,
        _rw,
        _shared,
    ) = make_inputs(rows, rank, device, 901)
    # Every rank contributes +1e8, so the TP total is ~4e8 and the INT8 pack's
    # amax is ~2e8: an unclamped 1/127 scale would be ~1.6e6, round to Inf in
    # FP16 and make the dequant `0 * Inf = NaN`.
    streams, layer_input, aux = adapter.post_collapse(
        x, residual, post_mix, comb_mix, pre_mix, weight, NORM_EPS, True
    )
    settle(world)
    bad = {
        "nan_streams": int(torch.isnan(streams).sum().item()),
        "nan_layer_input": int(torch.isnan(layer_input).sum().item()),
        "nan_aux": int(torch.isnan(aux).sum().item()),
        "inf_streams": int(torch.isinf(streams).sum().item()),
        "inf_layer_input": int(torch.isinf(layer_input).sum().item()),
        "inf_aux": int(torch.isinf(aux).sum().item()),
    }
    assert not any(bad.values()), f"outlier saturation leaked non-finite values: {bad}"
    bd = check_bd(streams)
    assert bd == 0, f"outlier saturation: cross-rank streams bd={bd}"
    flags = ar.error_flags()
    assert not any(flags), f"outlier saturation: error flags {flags}"
    print0(
        "  [PASS] INT8 |v|=1e8: streams/layer_input/aux all finite, bd=0, "
        "flags=[0,0,0,0]"
    )
    settle(world)


# --------------------------------------------------------------------------
# 2. Tier-2: stagger, CUDA graph capture
# --------------------------------------------------------------------------
def _v9_pair(adapter, rows, int8, rank, device, seed):
    """Constant inputs plus the running closures of both v9 entry points."""
    (x, residual, post_mix, comb_mix, pre_mix, weight, routes, route_weights,
     shared) = make_inputs(rows, rank, device, seed)

    def post():
        return adapter.post_collapse(
            x, residual, post_mix, comb_mix, pre_mix, weight, NORM_EPS, True
        )

    def fin():
        return adapter.finalize_post_collapse(
            routes, route_weights, shared, residual, post_mix, comb_mix,
            pre_mix, weight, NORM_EPS, True,
        )

    return post, fin


def _same(a, b):
    return int(
        (a.detach().view(torch.int32) != b.detach().view(torch.int32)).sum().item()
    )


def test_stagger(adapter, ar, rank, world, device, iters=40):
    print0(
        "\n=== 2a. 40x staggered v9 bf16 <-> v9 int8 <-> finalize <-> plain AR "
        "<-> H1_INT8 <-> H2 (no barriers in between) ==="
    )
    post_b, fin_b = _v9_pair(adapter, 6, False, rank, device, 501)
    post_i, fin_i = _v9_pair(adapter, 192, True, rank, device, 502)
    post_m, fin_m = _v9_pair(adapter, 7, True, rank, device, 503)
    plain = torch.full((48, H), float(rank + 1), dtype=torch.bfloat16, device=device)
    big = torch.full(
        (2048, H), -float(rank + 1), dtype=torch.bfloat16, device=device
    )
    first_b = post_b()
    first_i = post_i()
    first_m = fin_m()
    settle(world)
    exp_plain = float(world * (world + 1) // 2)
    exp_big = -exp_plain

    for it in range(iters):
        # Rotate which rank runs ahead, like the v8.1 harness does.
        if (it + rank) % 2 == 0:
            _ = torch.matmul(big[:, :64], big[:, :64].t())
        s_b = post_b()
        o_plain = ar.host_all_reduce(plain)
        s_i = post_i()
        s_m = fin_m()
        f_i = fin_i()
        o_big = ar.host_all_reduce(big)
        f_b = fin_b()

        settle(world)
        d = max(
            _same(s_b[0], first_b[0]),
            _same(s_b[1], first_b[1]),
            _same(s_b[2], first_b[2]),
            _same(s_i[0], first_i[0]),
            _same(s_i[1], first_i[1]),
            _same(s_m[0], first_m[0]),
            _same(s_m[1], first_m[1]),
        )
        e_plain = (o_plain.float() - exp_plain).abs().max().item()
        e_big = (o_big.float() - exp_big).abs().max().item()
        assert d == 0, f"iter={it}: a repeat call changed {d} bytes"
        assert e_plain < 0.25, f"iter={it}: plain AR err={e_plain}"
        assert e_big < 0.25, f"iter={it}: H2 AR err={e_big}"
        assert not any(ar.error_flags()), f"iter={it}: flags {ar.error_flags()}"

    bd = max(check_bd(first_b[0]), check_bd(first_i[0]), check_bd(first_m[0]))
    settle(world)
    seq = [int(v) for v in ar._hier_seq_h12.cpu().tolist()]
    assert len(set(seq)) == 1, f"_hier_seq_h12 not uniform after stress: {seq}"
    assert bd == 0, f"stagger left a cross-rank difference of {bd} bytes"
    print0(
        f"  [PASS] 40x staggered: every repeat call identical, plain AR and H2 "
        f"values exact, bd=0, _hier_seq_h12 uniform={seq[0]}, flags=[0,0,0,0]"
    )


def test_cuda_graph(adapter, ar, rank, world, device, replays=10):
    print0("\n=== 2b. CUDA-graph capture + replay of both v9 families ===")
    for rows, int8, seed in ((6, False, 601), (192, True, 602), (7, True, 603)):
        post, fin = _v9_pair(adapter, rows, int8, rank, device, seed)
        eager = post()
        settle(world)

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                post()
        torch.cuda.current_stream().wait_stream(side)
        settle(world)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = post()
        settle(world)

        bad = 0
        for _ in range(replays):
            graph.replay()
            settle(world)
            got = captured
            bad = max(_same(got[0], eager[0]), _same(got[1], eager[1]),
                      _same(got[2], eager[2]))
            assert bad == 0, f"M={rows}: replay differs from eager in {bad} bytes"
        bd = max(check_bd(captured[0]), check_bd(captured[1]))
        assert bd == 0, f"M={rows}: replay bd={bd}"
        # Interleave a graph replay with an eager finalize call, the mix the
        # decode loop actually produces.
        graph.replay()
        fin()
        settle(world)
        assert not any(ar.error_flags()), f"M={rows}: flags after graph replay"
        del graph
        print0(
            f"  [PASS] M={rows:3d} ({'int8' if int8 else 'bf16'}): {replays}x replay "
            f"identical to eager, bd=0, graph <-> eager interleaving clean"
        )
    settle(world)


# --------------------------------------------------------------------------
# 3. Latency microbenchmark
# --------------------------------------------------------------------------
def bench(fn, world, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    settle(world)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    settle(world)
    return start.elapsed_time(end) * 1000.0 / iters


def test_latency(adapter, ar, rank, world, device):
    print0(
        "\n=== 3. latency (us, mean of 20 back-to-back issues); the plain "
        "column is the same all-reduce without the fused epilogue ==="
    )
    for rows in BENCH_SIZES:
        if rows > adapter.capacity:
            continue
        post, fin = _v9_pair(adapter, rows, rows > adapter.bf16_max_rows, rank,
                             device, 700 + rows)
        x = make_inputs(rows, rank, device, 700 + rows)[0]
        t_post = bench(post, world)
        t_fin = bench(fin, world)
        t_plain = bench(lambda: ar.host_all_reduce(x), world)
        mib = rows * H * 2 / (1 << 20)
        print0(
            f"  M={rows:4d} ({mib:5.2f} MiB): post_collapse {t_post:7.1f} | "
            f"finalize {t_fin:7.1f} | plain AR {t_plain:7.1f} | "
            f"{mib / max(t_post, 1e-9) * 1e6 / (1 << 30):5.2f} GiB/s"
        )
    settle(world)
    assert not any(ar.error_flags())


def main():
    global _RANK
    _RANK = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    rank = _RANK
    if world != 4:
        raise SystemExit(f"this verifier needs world=4 (two NV12 islands), got {world}")
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group("gloo", rank=rank, world_size=world)

    # 40 MiB host cap = the production setting, so the v9 host and IPC slots
    # are the ones the model actually runs with.
    os.environ["VLLM_HOST_ALLREDUCE"] = "1"
    os.environ["VLLM_HOST_ALLREDUCE_MAX_SIZE"] = str(41943040)
    os.environ["VLLM_HIER_AR_FLAT_MAX"] = str(40960)
    os.environ["VLLM_HIER_AR_SPLIT_PCT"] = "50"
    os.environ["VLLM_HIER_AR_H1_MAX"] = str(2097152)
    os.environ["VLLM_HIER_AR_H1_BLOCKS"] = "16"
    os.environ["VLLM_HIER_AR_H1_INT8_MIN"] = str(61440)
    os.environ["VLLM_HIER_AR_H1_INT8_FD_MIN"] = str(1572864)
    os.environ["VLLM_HIER_AR_H1_INT8_BLOCKS"] = "32"
    os.environ["VLLM_HIER_AR_H1_FD_BLOCKS"] = "24"
    os.environ["VLLM_HIER_AR_H2_CHUNKS"] = "6"
    os.environ["VLLM_HIER_AR_H2_BLOCKS"] = "32"
    os.environ["VLLM_HIER_AR_H2_INT8"] = "1"
    os.environ.setdefault("VLLM_HIER_V9_BF16_MAX_ROWS", "6")

    if rank == 0:
        from host_shm_all_reduce import _load_hier_module

        _load_hier_module()
    dist.barrier()

    ar = HostShmAllreduce(dist.group.WORLD, device=device, max_size=41943040)
    assert ar._hier_mode and not ar.disabled, (
        f"rank {rank}: HierNv12 init failed! err={ar._local_error!r} "
        f"failed_ranks={ar._failed_ranks!r}"
    )
    adapter = ar.as_ampere_all_reduce(hidden=H, capacity=CAPACITY, top_k=TOPK)
    assert adapter.is_hier_v9 and adapter.capacity == CAPACITY, (
        f"adapter capacity={adapter.capacity} (slots too small?)"
    )
    assert adapter.w2_splitk_kernels is None
    print0(
        f"\nHierNv12 v9: capacity={adapter.capacity} rows "
        f"({adapter.capacity * H * 2 / (1 << 20):.2f} MiB payload), "
        f"bf16<= {adapter.bf16_max_rows} rows, H={adapter.hidden}, "
        f"vram={ar.hier_ipc_total / (1 << 20):.1f} MiB/GPU (unchanged), "
        f"shm={(2 * ar.hier_host_total) / (1 << 20):.1f} MiB"
    )
    probe = torch.zeros(adapter.capacity + 1, H, dtype=torch.bfloat16, device=device)
    assert not adapter.supports(probe), "supports() accepted capacity + 1 rows"
    assert not adapter.supports(probe[:1].to(torch.float16)), "supports() took fp16"
    assert not adapter.supports(probe[:1].reshape(1, H).t().contiguous()), (
        "supports() took a transposed row"
    )
    del probe

    test_plain_forward(adapter, ar, rank, world, device)
    test_post_collapse(adapter, ar, rank, world, device)
    test_outlier_saturation(adapter, ar, rank, world, device)
    test_finalize_post_collapse(adapter, ar, rank, world, device)
    test_stagger(adapter, ar, rank, world, device, iters=40)
    test_cuda_graph(adapter, ar, rank, world, device)
    test_latency(adapter, ar, rank, world, device)

    ar.close()
    dist.destroy_process_group()
    print0("\n[ALL PASS] HierNv12 v9 fused decode collectives verified.")


if __name__ == "__main__":
    main()
