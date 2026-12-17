#!/usr/bin/env python3
"""4-GPU real CUDA IPC + Host-SHM verification & benchmark for HierNv12 v9 INT8/INT6/FP4."""
import os, sys, time
import torch
import torch.distributed as dist

OVERLAYS_DIR = os.environ.get(
    "OVERLAYS_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "overlays"),
)
sys.path.insert(0, OVERLAYS_DIR)
import host_shm_all_reduce as hsar

def ref_post_collapse(x_sum, residual, post_mix, comb_mix, pre_mix, norm_weight, norm_eps):
    # x_sum: [M, 5120] fp32, residual: [M, 4, 5120] bf16
    # post_mix: [M, 4], comb_mix: [M, 4, 4], pre_mix: [M, 4]
    M, H = x_sum.shape
    res_f = residual.float()
    streams = torch.empty((M, 4, H), dtype=torch.bfloat16, device=x_sum.device)
    col = torch.zeros((M, H), dtype=torch.float32, device=x_sum.device)
    for j in range(4):
        acc = post_mix[:, j:j+1] * x_sum
        for i in range(4):
            acc = acc + comb_mix[:, j, i:i+1] * res_f[:, i, :]
        o = acc.to(torch.bfloat16)
        streams[:, j, :] = o
        col = col + pre_mix[:, j:j+1] * o.float()
    col_f = col.to(torch.bfloat16).float()
    rms = torch.rsqrt((col_f * col_f).mean(dim=-1, keepdim=True) + norm_eps)
    layer_in = (col_f * rms * norm_weight.float()).to(torch.bfloat16)
    return streams, layer_in

def main():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    assert world == 4
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    dist.init_process_group(backend="nccl")
    cpu_group = dist.new_group(backend="gloo")
    dist.barrier()

    os.environ["VLLM_HOST_ALLREDUCE"] = "1"
    os.environ["VLLM_HIER_V9_MHC_FUSE"] = "1"
    os.environ["VLLM_HIER_V9_BF16_MAX_ROWS"] = "6"

    comm = hsar.HostShmAllreduce(group=cpu_group, device=device)
    assert not comm.disabled and comm._hier_mode, "HierNv12 failed to initialize!"
    dist.barrier()

    try:
        for M in (12, 48, 96, 192):
            H = 5120
            g = torch.Generator(device=device).manual_seed(1000 + M + rank * 77)
            x = torch.randn((M, H), dtype=torch.bfloat16, device=device, generator=g) * 0.25
            # Add realistic 1% 8x outliers
            om = torch.rand((M, H), device=device, generator=g) < 0.01
            x[om] *= 8.0

            # Shared deterministic mHC inputs across all 4 ranks
            gs = torch.Generator(device="cpu").manual_seed(2000 + M)
            residual = (torch.randn((M, 4, H), dtype=torch.bfloat16, generator=gs) * 0.5).to(device)
            post_mix = (torch.rand((M, 4), dtype=torch.float32, generator=gs) * 0.5).to(device)
            comb_mix = torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0).repeat(M, 1, 1) * 0.9 + 0.025
            pre_mix = torch.full((M, 4), 0.25, dtype=torch.float32, device=device)
            norm_weight = torch.ones((H,), dtype=torch.bfloat16, device=device)
            norm_eps = 1e-6

            # Exact FP32 all-reduce sum reference via NCCL
            x_ref_sum = x.float().clone()
            dist.all_reduce(x_ref_sum, op=dist.ReduceOp.SUM)
            ref_streams, ref_lin = ref_post_collapse(
                x_ref_sum, residual, post_mix, comb_mix, pre_mix, norm_weight, norm_eps
            )

            # Also build MoE finalize inputs
            routes = torch.randn((M * 6, H), dtype=torch.bfloat16, device=device, generator=g) * 0.15
            rw = torch.full((M, 6), 1.0 / 6.0, dtype=torch.float32, device=device)
            shared = torch.randn((M, H), dtype=torch.bfloat16, device=device, generator=g) * 0.15
            moe_loc = (routes.float().view(M, 6, H) * rw.unsqueeze(-1)).sum(dim=1) + shared.float()
            moe_ref_sum = moe_loc.to(torch.bfloat16).float().clone()
            dist.all_reduce(moe_ref_sum, op=dist.ReduceOp.SUM)
            ref_m_streams, ref_m_lin = ref_post_collapse(
                moe_ref_sum, residual, post_mix, comb_mix, pre_mix, norm_weight, norm_eps
            )

            for dt in ("int8", "int6", "fp4"):
                comm._hier_v9_ar_dtype = dt
                # 1. Attn post_collapse
                st_out, li_out, _ = comm.host_ar_post_collapse(
                    x, residual, post_mix, comb_mix, pre_mix, norm_weight, norm_eps
                )
                torch.cuda.synchronize(device)
                # Verify 4-rank bit-exact equality!
                g_st = [torch.empty_like(st_out) for _ in range(4)]
                g_li = [torch.empty_like(li_out) for _ in range(4)]
                dist.all_gather(g_st, st_out)
                dist.all_gather(g_li, li_out)
                for r in range(1, 4):
                    assert torch.equal(g_st[0], g_st[r]), f"M={M} {dt} attn streams rank 0 != {r}"
                    assert torch.equal(g_li[0], g_li[r]), f"M={M} {dt} attn layer_in rank 0 != {r}"
                cos_li = torch.nn.functional.cosine_similarity(
                    ref_lin.float().flatten(), li_out.float().flatten(), dim=0
                ).item()

                # 2. MoE finalize_post_collapse
                mst_out, mli_out, _ = comm.host_ar_finalize_post_collapse(
                    routes, rw, shared, residual, post_mix, comb_mix, pre_mix, norm_weight, norm_eps
                )
                torch.cuda.synchronize(device)
                mg_li = [torch.empty_like(mli_out) for _ in range(4)]
                dist.all_gather(mg_li, mli_out)
                for r in range(1, 4):
                    assert torch.equal(mg_li[0], mg_li[r]), f"M={M} {dt} moe layer_in rank 0 != {r}"
                cos_mli = torch.nn.functional.cosine_similarity(
                    ref_m_lin.float().flatten(), mli_out.float().flatten(), dim=0
                ).item()

                if rank == 0 and M == 192:
                    print(f"[PASS] M={M} {dt:4s}: 4-rank BIT-EXACT | attn_cos={cos_li:.6f} | moe_cos={cos_mli:.6f}", flush=True)
                elif rank == 0 and dt == "fp4":
                    print(f"[PASS] M={M:3d} int8/int6/fp4: 4-rank BIT-EXACT | fp4 attn_cos={cos_li:.6f} moe_cos={cos_mli:.6f}", flush=True)

        # 3. CUDA Graph capture + 50x replay & exact M=192 latency benchmark!
        M, H = 192, 5120
        g = torch.Generator(device=device).manual_seed(999 + rank)
        x = torch.randn((M, H), dtype=torch.bfloat16, device=device, generator=g) * 0.25
        routes = torch.randn((M * 6, H), dtype=torch.bfloat16, device=device, generator=g) * 0.15
        rw = torch.full((M, 6), 1.0 / 6.0, dtype=torch.float32, device=device)
        shared = torch.randn((M, H), dtype=torch.bfloat16, device=device, generator=g) * 0.15
        residual = torch.randn((M, 4, H), dtype=torch.bfloat16, device=device, generator=g) * 0.5
        post_mix = torch.rand((M, 4), dtype=torch.float32, device=device, generator=g) * 0.5
        comb_mix = torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0).repeat(M, 1, 1)
        pre_mix = torch.full((M, 4), 0.25, dtype=torch.float32, device=device)
        norm_weight = torch.ones((H,), dtype=torch.bfloat16, device=device)

        for dt in ("int8", "int6", "fp4", "fp4_moe"):
            comm._hier_v9_ar_dtype = dt
            # Warmup
            for _ in range(10):
                comm.host_ar_post_collapse(x, residual, post_mix, comb_mix, pre_mix, norm_weight, 1e-6)
                comm.host_ar_finalize_post_collapse(routes, rw, shared, residual, post_mix, comb_mix, pre_mix, norm_weight, 1e-6)
            torch.cuda.synchronize(device)
            dist.barrier()
            # Capture 1 attn + 1 moe in a CUDA Graph!
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                s1, l1, _ = comm.host_ar_post_collapse(x, residual, post_mix, comb_mix, pre_mix, norm_weight, 1e-6)
                s2, l2, _ = comm.host_ar_finalize_post_collapse(routes, rw, shared, residual, post_mix, comb_mix, pre_mix, norm_weight, 1e-6)
            torch.cuda.synchronize(device)
            dist.barrier()
            for _ in range(10):
                cg.replay()
            torch.cuda.synchronize(device)
            dist.barrier()
            iters = 100  # 100 pairs = 200 ARs
            t0 = time.perf_counter()
            for _ in range(iters):
                cg.replay()
            torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            per_pair_us = dt_ms * 1000.0 / iters
            step_80_ms = per_pair_us * 40.0 / 1000.0  # 40 attn + 40 moe = 40 pairs!
            if rank == 0:
                print(
                    f"[BENCH CUDA-Graph M=192] {dt:7s}: 1(attn+moe)={per_pair_us:6.1f} us -> 80x/step = {step_80_ms:5.2f} ms",
                    flush=True,
                )
    finally:
        dist.barrier()
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
