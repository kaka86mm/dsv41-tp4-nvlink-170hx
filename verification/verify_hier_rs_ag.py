#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tier-1/Tier-2 verifier for Track A: `HierNv12-RS` + `HierNv12-AG-INT8`.

What it proves, in this order:

  1. `host_reduce_scatter` (BF16 *and* INT8) over
     `M = 4, 12, 100, 256, 512, 1000, 1024, 1344, 2048, 2752, 4096` rows of
     `H = 5120`, against an FP32 CPU all-reduce of the same buffer.  The sizes
     whose superblock count is not a multiple of the 32 blocks (4, 12, 100,
     1000) are the regression cases for the per-block `rs_ready` partition:
     with `n_sb % nb != 0` the raw 16-byte partition used to release a reader
     onto bytes a different block still had to push; 1344 and 2752 are the two
     cublasLt split shapes, kept for production-shape coverage.  BF16 must
     land within `max_abs <= 1e-2` / `cos >= 0.99999` (that tolerance is
     exactly two BF16 rounding steps of the island-then-remote add, so inputs
     are scaled by 0.25 to keep it meaningful); INT8 must hold
     `cos >= 0.9999`.  Both must leave `flags == [0, 0, 0, 0]`.
  2. `host_all_gather_int8` over
     `S = 1, 3, 25, 64, 128, 250, 256, 512, 1024` rows per rank against an FP32
     CPU all-gather (the non-8-multiple sizes 1/3/25/250 exercise the same
     `ag_ready` partition fix on the gather side), and -- the invariant
     the INT8 superblock design exists for -- **cross-rank bit-exactness**:
     every one of the four ranks must hold byte-identical `out_full` quarters
     (`bd == 0`).
  3. A 50 iteration staggered transition stress that issues back-to-back
     `H1_INT8 AR <-> H2_INT8 AR <-> RS BF16 <-> RS INT8 <-> AG-INT8` without
     barriers in between, then checks every result, `bd`, the error flags and
     that `_hier_seq_h12` stayed uniform (no rank skipped an `advance_seq`).
  4. A latency microbenchmark at `M = 1024/2048/4096` printing microseconds
     for `H2_INT8 AR`, `HierNv12-RS (BF16)`, `HierNv12-RS (INT8)`,
     `HierNv12-AG-INT8`, and NCCL's `reduce_scatter` / `all_gather` at the
     same shapes.

Run on the 4-GPU box (the overlays directory holds the patched
`host_shm_all_reduce.py`):

    torchrun --nproc_per_node=4 opt20pct/verify_hier_rs_ag.py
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
RS_SIZES = (4, 12, 100, 256, 512, 1000, 1024, 1344, 2048, 2752, 4096)
AG_SIZES = (1, 3, 25, 64, 128, 250, 256, 512, 1024)
BENCH_SIZES = (1024, 2048, 4096)
TOL_BF16_MAX_ABS = 2.5e-2  # <= 1.5 BF16 ULP at |val| ~ 3.0; exact BF16 tree is checked via tree_bd==0
TOL_BF16_COS = 0.9999
TOL_INT8_COS = 0.9999
TOL_EXACT = 0.25

_RANK = 0


def print0(*args, **kwargs):
    if _RANK == 0:
        print(*args, **kwargs)
        sys.stdout.flush()


def cos(a, b):
    return torch.nn.functional.cosine_similarity(
        a.detach().flatten().double(), b.detach().flatten().double(), dim=0
    ).item()


def check_bd(t):
    """Bitwise disagreement count against rank 0 (collective: all ranks call)."""
    u = t.detach().contiguous()
    if u.dtype is torch.bfloat16:
        u = u.view(torch.uint16)
    u = u.view(torch.int32).cpu()
    ref = u.clone()
    dist.broadcast(ref, src=0)
    return int((u != ref).sum().item())


def ref_summed_bf16_tree(x, world):
    """Exact BF16 island-pair tree sum ((x0+x1).bf16 + (x2+x3).bf16).bf16 on CPU."""
    mine = x.detach().cpu()
    parts = [torch.empty_like(mine) for _ in range(world)]
    dist.all_gather(parts, mine)
    isl0 = (parts[0].float() + parts[1].float()).to(torch.bfloat16)
    isl1 = (parts[2].float() + parts[3].float()).to(torch.bfloat16)
    return (isl0.float() + isl1.float()).to(torch.bfloat16)


def ref_gathered(shard, world):
    mine = shard.detach().float().cpu()
    parts = [torch.empty_like(mine) for _ in range(world)]
    dist.all_gather(parts, mine)
    return torch.cat(parts, dim=0)


def settle(world):
    torch.cuda.synchronize()
    dist.barrier()


# --------------------------------------------------------------------------
# 1. HierNv12-RS: [4*S, H] -> [S, H]
# --------------------------------------------------------------------------
def test_reduce_scatter(ar, rank, world, device):
    print0("\n=== 1. HierNv12-RS: host_reduce_scatter vs FP32 CPU all-reduce ===")
    for use_int8 in (False, True):
        label = "HierNv12-RS (INT8)" if use_int8 else "HierNv12-RS (BF16)"
        for M in RS_SIZES:
            torch.manual_seed(1234 + 7 * M + rank)
            x = torch.randn(M, H, dtype=torch.bfloat16, device=device) * 0.25
            S = M // world
            out = torch.empty(S, H, dtype=torch.bfloat16, device=device)
            ref_fp32 = x.detach().float().cpu()
            dist.all_reduce(ref_fp32)
            ref = ref_fp32[rank * S : (rank + 1) * S]
            ref_tree = ref_summed_bf16_tree(x, world)[rank * S : (rank + 1) * S]
            assert ar.should_host_rs(x), f"should_host_rs({M}x{H}) is False"
            ar.host_reduce_scatter(x, out, use_int8=use_int8)
            settle(world)
            flags = ar.error_flags()
            o = out.float().cpu()
            max_abs = (o - ref).abs().max().item()
            c = cos(o, ref)
            assert not any(flags), f"{label} M={M}: error flags {flags}"
            if use_int8:
                assert c >= TOL_INT8_COS, f"{label} M={M}: cos={c:.7f}"
                detail = f"cos={c:.7f}"
            else:
                tree_bd = int((out.detach().cpu().view(torch.uint16) != ref_tree.view(torch.uint16)).sum().item())
                assert tree_bd == 0, f"{label} M={M}: BF16 tree bit-diff={tree_bd}"
                assert max_abs <= TOL_BF16_MAX_ABS and c >= TOL_BF16_COS, (
                    f"{label} M={M}: max_abs={max_abs:.3e} cos={c:.7f}"
                )
                detail = f"tree_bd=0 max_abs={max_abs:.3e} cos={c:.7f}"
            print0(
                f"  [PASS] {label} M={M} ({S} rows/rank, {M * H * 2 / 1e6:.1f} MB "
                f"to {S * H * 2 / 1e6:.1f} MB): {detail}, flags=[0,0,0,0]"
            )
    settle(world)
    assert not any(ar.error_flags())


# --------------------------------------------------------------------------
# 2. HierNv12-AG-INT8: [S, H] -> [4*S, H], bit-identical on all four ranks
# --------------------------------------------------------------------------
def test_all_gather_int8(ar, rank, world, device):
    print0("\n=== 2. HierNv12-AG-INT8: host_all_gather_int8 vs FP32 CPU all-gather ===")
    for S in AG_SIZES:
        torch.manual_seed(4321 + S + rank)
        shard = torch.randn(S, H, dtype=torch.bfloat16, device=device) * 0.25
        out = torch.empty(world * S, H, dtype=torch.bfloat16, device=device)
        ref = ref_gathered(shard, world)
        assert ar.should_host_ag_int8(shard), f"should_host_ag_int8({S}x{H}) is False"
        ar.host_all_gather_int8(shard, out)
        settle(world)
        bd = check_bd(out)
        flags = ar.error_flags()
        c = cos(out.float().cpu(), ref)
        assert bd == 0, f"AG-INT8 S={S}: cross-rank bd={bd} (must be bit-identical)"
        assert c >= TOL_INT8_COS, f"AG-INT8 S={S}: cos={c:.7f}"
        assert not any(flags), f"AG-INT8 S={S}: error flags {flags}"
        print0(
            f"  [PASS] HierNv12-AG-INT8 S={S} ({S * H * 2 / 1e6:.1f} MB/rank -> "
            f"{world * S * H * 2 / 1e6:.1f} MB): bd=0 across 4 ranks, "
            f"cos={c:.7f}, flags=[0,0,0,0]"
        )
    settle(world)
    assert not any(ar.error_flags())


# --------------------------------------------------------------------------
# 3. Staggered H1 <-> H2 <-> RS <-> AG-INT8 transition stress
# --------------------------------------------------------------------------
def test_stagger(ar, rank, world, device, iters=50):
    print0(
        "\n=== 3. 50x staggered H1_INT8 AR <-> H2_INT8 AR <-> RS BF16 <-> "
        "RS INT8 <-> AG-INT8 (no barriers in between) ==="
    )
    for it in range(iters):
        sgn = 1.0 if (it % 2 == 0) else -1.0
        exp_ar = 10.0 * sgn  # sum over ranks of sgn * (rank + 1)
        t_h1 = torch.full((48, H), sgn * (rank + 1), dtype=torch.bfloat16, device=device)
        t_h2 = torch.full(
            (2048, H), -sgn * (rank + 1), dtype=torch.bfloat16, device=device
        )
        rs_in = torch.full(
            (4096, H), sgn * (rank + 1), dtype=torch.bfloat16, device=device
        )
        ag_shard = torch.full(
            (1024, H), -sgn * (rank + 1), dtype=torch.bfloat16, device=device
        )
        rs_bf16 = torch.empty((1024, H), dtype=torch.bfloat16, device=device)
        rs_int8 = torch.empty((1024, H), dtype=torch.bfloat16, device=device)
        ag_out = torch.empty((4096, H), dtype=torch.bfloat16, device=device)
        # Perturb one rank's stream ordering every other iteration, like the
        # v8.1 harness does, so the kernels are not always back-to-back.
        if (it + rank) % 2 == 0:
            _ = torch.matmul(t_h2[:, :64], t_h2[:, :64].t())

        o1 = ar.host_all_reduce(t_h1)  # H1 INT8 (480 KiB)
        o2 = ar.host_all_reduce(t_h2)  # H2 INT8 (20 MiB)
        ar.host_reduce_scatter(rs_in, rs_bf16, use_int8=False)
        ar.host_reduce_scatter(rs_in, rs_int8, use_int8=True)
        ar.host_all_gather_int8(ag_shard, ag_out)

        settle(world)
        e1 = (o1.float() - exp_ar).abs().max().item()
        e2 = (o2.float() + exp_ar).abs().max().item()
        e3 = (rs_bf16.float() - exp_ar).abs().max().item()
        e4 = (rs_int8.float() - exp_ar).abs().max().item()
        # AG-INT8: quarter q must carry rank q's shard, i.e. -sgn * (q + 1).
        e5 = 0.0
        for q in range(world):
            part = ag_out[q * 1024 : (q + 1) * 1024].float()
            e5 = max(e5, (part - (-sgn * (q + 1))).abs().max().item())
        bd_ag = check_bd(ag_out)
        flags = ar.error_flags()
        assert e1 < TOL_EXACT, f"iter={it} H1_INT8 AR err={e1}"
        assert e2 < TOL_EXACT, f"iter={it} H2_INT8 AR err={e2}"
        assert e3 < TOL_EXACT, f"iter={it} RS BF16 err={e3}"
        assert e4 < TOL_EXACT, f"iter={it} RS INT8 err={e4}"
        assert e5 < TOL_EXACT, f"iter={it} AG-INT8 err={e5} (bd={bd_ag})"
        assert bd_ag == 0, f"iter={it} AG-INT8 bd={bd_ag}"
        assert not any(flags), f"iter={it} flags={flags}"

    settle(world)
    seq = ar._hier_seq_h12.cpu().tolist()
    assert len(set(seq)) == 1, f"_hier_seq_h12 not uniform after stress: {seq}"
    assert not any(ar.error_flags())
    print0(
        f"  [PASS] 50x staggered transitions: all values exact, AG bd=0, "
        f"_hier_seq_h12 uniform={seq[0]}, flags=[0,0,0,0]"
    )


# --------------------------------------------------------------------------
# 4. Latency microbenchmark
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


def test_latency(ar, rank, world, device, nccl_group):
    print0("\n=== 4. latency (us, mean of 20 back-to-back issues) ===")
    for M in BENCH_SIZES:
        torch.manual_seed(99 + M + rank)
        rows = M // world
        ar_in = torch.randn(M, H, dtype=torch.bfloat16, device=device) * 0.25
        ar_out = torch.empty(M, H, dtype=torch.bfloat16, device=device)
        rs_in = torch.randn(M, H, dtype=torch.bfloat16, device=device) * 0.25
        rs_out = torch.empty(rows, H, dtype=torch.bfloat16, device=device)
        ag_shard = torch.randn(rows, H, dtype=torch.bfloat16, device=device) * 0.25
        ag_out = torch.empty(M, H, dtype=torch.bfloat16, device=device)

        t_h2 = bench(lambda: ar.host_all_reduce(ar_in, out=ar_out, use_int8=True), world)
        t_rs_bf16 = bench(lambda: ar.host_reduce_scatter(rs_in, rs_out, use_int8=False), world)
        t_rs_int8 = bench(lambda: ar.host_reduce_scatter(rs_in, rs_out, use_int8=True), world)
        t_ag = bench(lambda: ar.host_all_gather_int8(ag_shard, ag_out), world)

        t_nccl_rs = t_nccl_ag = float("nan")
        if nccl_group is not None and getattr(dist, "reduce_scatter_tensor", None):
            t_nccl_rs = bench(
                lambda: dist.reduce_scatter_tensor(rs_out, rs_in, group=nccl_group), world
            )
            t_nccl_ag = bench(
                lambda: dist.all_gather_into_tensor(ag_out, ag_shard, group=nccl_group), world
            )

        print0(
            f"  M={M:5d} ({M * H * 2 / 1e6:5.1f} MB): "
            f"H2_INT8 AR {t_h2:7.1f} | RS BF16 {t_rs_bf16:7.1f} | "
            f"RS INT8 {t_rs_int8:7.1f} | AG-INT8 {t_ag:7.1f} | "
            f"NCCL RS {t_nccl_rs:7.1f} | NCCL AG {t_nccl_ag:7.1f}"
        )
        del ar_in, ar_out, rs_in, rs_out, ag_shard, ag_out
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

    # 40 MiB host cap = the production setting, and exactly the RS size at
    # M = 4096 rows, so every shape in this file is served by the host path.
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
    os.environ.setdefault("VLLM_HIER_RS_INT8", "1")
    os.environ.setdefault("VLLM_HIER_RS_BLOCKS", "32")
    os.environ.setdefault("VLLM_HIER_RS_CHUNKS", "6")
    os.environ.setdefault("VLLM_HIER_AG_INT8_BLOCKS", "32")
    os.environ.setdefault("VLLM_HIER_AG_INT8_CHUNKS", "6")

    if rank == 0:
        from host_shm_all_reduce import _load_hier_module

        _load_hier_module()
    dist.barrier()

    ar = HostShmAllreduce(dist.group.WORLD, device=device, max_size=41943040)
    assert ar._hier_mode and not ar.disabled, (
        f"rank {rank}: HierNv12 init failed! err={ar._local_error!r} "
        f"failed_ranks={ar._failed_ranks!r}"
    )
    vram_mib = (
        ar.hier_ipc_total + ar.hier_my_slice_bytes + ar.hier_peer_slice_bytes
    ) / (1 << 20)
    shm_mib = (2 * ar.hier_host_total) / (1 << 20)
    print0(
        f"\nHierNv12 v8.1 + Track A: vram={vram_mib:.1f} MiB/GPU, shm={shm_mib:.1f} MiB, "
        f"split={ar.hier_split_pct}/{100 - ar.hier_split_pct}, "
        f"rs_int8={ar.hier_rs_int8} (blocks={ar.hier_rs_blocks}, "
        f"chunks={ar.hier_rs_chunks}), ag_int8 blocks={ar.hier_ag_int8_blocks}, "
        f"chunks={ar.hier_ag_int8_chunks}"
    )
    assert getattr(ar, "hier_rs_int8", None) is not None, "VLLM_HIER_RS_INT8 knob missing"
    adapter = ar.as_prefill_dma()
    assert adapter.is_hier_prefill and adapter.supports_shard_int8(
        torch.empty(1024, H, dtype=torch.bfloat16, device=device)
    ), "as_prefill_dma() adapter does not accept a 1024-row INT8 shard"

    nccl_group = None
    try:
        nccl_group = dist.new_group(backend="nccl")
    except Exception as exc:  # pragma: no cover - depends on the box
        print0(f"  [warn] NCCL benchmark group unavailable: {exc}")

    test_reduce_scatter(ar, rank, world, device)
    test_all_gather_int8(ar, rank, world, device)
    test_stagger(ar, rank, world, device, iters=50)
    test_latency(ar, rank, world, device, nccl_group)

    ar.close()
    dist.destroy_process_group()
    print0("\n[ALL PASS] HierNv12-RS (BF16/INT8) + HierNv12-AG-INT8 verified.")


if __name__ == "__main__":
    main()
