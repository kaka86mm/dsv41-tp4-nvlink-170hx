#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track 4 harness for the SM80 BF16-TC MXFP4 MoE kernel.

Modes:
  --cpu-selftest (default): static source checks, ABI parity with
      patch_track_b_v2.py, SMEM/occupancy math, and a pure-torch Marlin
      MXFP4 pack/unpack roundtrip (no CUDA required).
  --gpu-test --lib-ctas3 <so3> --lib-ctas4 <so4>: accuracy vs FP32
      reference, bitwise ctas3==ctas4 parity, and latency sweeps on GPU 0.
  --bench-dense-sel [--overlays-dir <dir>]: optional dense MXFP8
      VLLM_OPT_DENSE_HDLAB_SEL=0/1 microbenchmark.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import os
import re
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CU_PATH = HERE.parent / "kernels" / "mxfp4_bf16tc_sm80.cu"
PATCH_PATH = HERE.parent / "overlays" / "marlin_moe.py"

E2M1_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

DENSE_SHAPES = (
    (5120, 1792),
    (1280, 8192),
    (1280, 12288),
    (2048, 5120),
    (5120, 1152),
    (576, 5120),
)


# ---------------------------------------------------------------------------
# Pure-torch Marlin MXFP4 packing (matches mxfp4_bf16tc_sm80.cu / vLLM layout)
# ---------------------------------------------------------------------------
def pack_marlin_mxfp4(nibbles: torch.Tensor, scales: torch.Tensor):
    """Pack logical E2M1 nibbles [E, N, K] and e8m0 scales [E, K//32, N].

    Returns:
      w_marlin [E, K//16, 2*N] int32 (4-bit Marlin layout)
      s_marlin [E, K//32, N] uint8 (Marlin-permuted e8m0 groups)
    """
    E, N, K = nibbles.shape
    assert N % 64 == 0 and K % 32 == 0, (N, K)
    B = N // 64
    R = K // 16
    KG = K // 32

    # Logical axes: [E, B, W_hi(2), W_lo(2), F(2), G(8), R, Reg(2), T(4), Par(2)]
    x = nibbles.reshape(E, B, 2, 2, 2, 8, R, 2, 4, 2)
    # Target int32 column = B*128 + G*16 + T*4 + W_hi*2 + W_lo
    # Target nibble slot = Par*4 + F*2 + Reg
    x = x.permute(0, 6, 1, 5, 8, 2, 3, 9, 4, 7).reshape(E, R, 2 * N, 8)
    xi = x.to(torch.int64)
    w_i64 = (
        xi[..., 0]
        | (xi[..., 1] << 4)
        | (xi[..., 2] << 8)
        | (xi[..., 3] << 12)
        | (xi[..., 4] << 16)
        | (xi[..., 5] << 20)
        | (xi[..., 6] << 24)
        | (xi[..., 7] << 28)
    )
    w_marlin = w_i64.to(torch.int32).contiguous()

    # Scale byte offset within each 64-column tile:
    # 8*G + 4*W_hi + 2*F + W_lo
    s = scales.reshape(E, KG, B, 2, 2, 2, 8)
    s = s.permute(0, 1, 2, 6, 3, 5, 4).reshape(E, KG, N).contiguous()
    return w_marlin, s


def unpack_marlin_mxfp4(w_marlin: torch.Tensor, s_marlin: torch.Tensor, N: int, K: int):
    """Inverse of pack_marlin_mxfp4 -> logical nibbles [E,N,K], scales [E,K//32,N]."""
    E = w_marlin.shape[0]
    B = N // 64
    R = K // 16
    KG = K // 32
    wi = w_marlin.to(torch.int64) & 0xFFFFFFFF
    parts = [((wi >> (4 * i)) & 0xF).to(torch.uint8) for i in range(8)]
    x = torch.stack(parts, dim=-1).reshape(E, R, B, 8, 4, 2, 2, 2, 2, 2)
    # target axes after flatten: [E,R,B,G,T,W_hi,W_lo,Par,F,Reg]
    # desired logical: [E,B,W_hi,W_lo,F,G,R,Reg,T,Par]
    x = x.permute(0, 2, 5, 6, 8, 3, 1, 9, 4, 7).reshape(E, N, K).contiguous()

    s = s_marlin.reshape(E, KG, B, 8, 2, 2, 2)
    # axes [E,KG,B,G,W_hi,F,W_lo] -> [E,KG,B,W_hi,W_lo,F,G]
    s = s.permute(0, 1, 2, 4, 6, 5, 3).reshape(E, KG, N).contiguous()
    return x, s


# ---------------------------------------------------------------------------
# CPU selftest
# ---------------------------------------------------------------------------
def _extract_extern_c_body(text: str) -> str:
    m = re.search(r'extern\s+"C"\s*\{', text)
    if m is None:
        raise AssertionError('extern "C" block not found')
    start = m.end()
    depth = 1
    i = start
    while i < len(text) and depth:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        raise AssertionError('unterminated extern "C" block')
    return text[start : i - 1]


def _parse_c_args(body: str, name: str) -> list[str]:
    m = re.search(r"\bint\s+" + re.escape(name) + r"\s*\(", body)
    if m is None:
        raise AssertionError(f"C function {name} not found")
    i = m.end()
    depth = 1
    j = i
    while j < len(body) and depth:
        if body[j] == "(":
            depth += 1
        elif body[j] == ")":
            depth -= 1
        j += 1
    args_text = body[i : j - 1].strip()
    if not args_text or args_text == "void":
        return []
    out = []
    for raw in args_text.split(","):
        arg = raw.strip()
        arg = re.sub(r"\s+[A-Za-z_][A-Za-z0-9_]*$", "", arg).strip()
        if "void" in arg and "*" in arg:
            out.append("c_void_p")
        elif arg == "int":
            out.append("c_int")
        elif arg == "float":
            out.append("c_float")
        else:
            raise AssertionError(f"unrecognized arg type in {name}: {raw!r}")
    return out


def _parse_patch_argtypes(text: str, name: str) -> list[str]:
    m = re.search(
        r"opt_mxfp4_bf16tc_" + re.escape(name) + r"\.argtypes\s*=\s*\[(.*?)\]",
        text,
        re.S,
    )
    if m is None:
        raise AssertionError(f"argtypes for {name} not found in patch")
    body = "\n".join(line.split("#", 1)[0] for line in m.group(1).splitlines())
    out = []
    for tok in re.findall(r"ctypes\.(c_void_p|c_int|c_float|c_double|c_size_t)|_ct\.(c_void_p|c_int|c_float|c_double|c_size_t)|_vp|_ci|_cf", body):
        if isinstance(tok, tuple):
            t = next(x for x in tok if x)
            out.append(t)
        elif tok == "_vp":
            out.append("c_void_p")
        elif tok == "_ci":
            out.append("c_int")
        elif tok == "_cf":
            out.append("c_float")
    # The patch uses _ct.c_void_p directly.
    if not out:
        out = re.findall(r".*?(c_void_p|c_int|c_float)", body)
    return out


def tile_stats(bm: int, ctas64: int = 4) -> dict[str, int]:
    threads = 128
    min_ctas = ctas64 if bm == 64 else 4
    stages = 3 if bm == 64 else 4
    meta_bytes = ((bm * 12 + (bm // 16) * 4 + 127) // 128) * 128
    a_bytes = bm * 64 * 2
    b_bytes = 4 * 2 * 32 * 16
    scale_bytes = 2 * 128
    stage_bytes = a_bytes + b_bytes + scale_bytes
    shared_bytes = meta_bytes + stages * stage_bytes
    return {
        "threads": threads,
        "min_ctas": min_ctas,
        "stages": stages,
        "meta_bytes": meta_bytes,
        "a_bytes": a_bytes,
        "b_bytes": b_bytes,
        "scale_bytes": scale_bytes,
        "shared_bytes": shared_bytes,
    }


def run_cpu_selftest(cu_path: str = str(CU_PATH), patch_path: str = str(PATCH_PATH)) -> None:
    cu = open(cu_path, "r", encoding="utf-8").read()
    patch = open(patch_path, "r", encoding="utf-8").read()
    errors: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    # 1. Occupancy selector & static_assert.
    m = re.search(
        r"#ifndef\s+OPT_BF16TC_BM64_CTAS\s*\n\s*#define\s+OPT_BF16TC_BM64_CTAS\s+(\d+)",
        cu,
    )
    check(m is not None and m.group(1) == "4",
          "OPT_BF16TC_BM64_CTAS must be defined and default to 4")
    check(re.search(
        r"OPT_BF16TC_BM64_CTAS\s*==\s*3\s*\|\|\s*OPT_BF16TC_BM64_CTAS\s*==\s*4",
        cu), "missing static_assert restricting OPT_BF16TC_BM64_CTAS to 3 or 4")
    check(re.search(
        r"min_ctas\s*=\s*\n?\s*\(\s*BM\s*==\s*64\s*\)\s*\?\s*(?:\(\s*FUSE_SWIGLU\s*\?\s*3\s*:\s*OPT_BF16TC_BM64_CTAS\s*\)|OPT_BF16TC_BM64_CTAS)\s*:\s*4",
        cu), "Bf16Tile min_ctas must select OPT_BF16TC_BM64_CTAS for BM=64")
    check(re.search(
        r"stages\s*=\s*\(\s*BM\s*==\s*64\s*\)\s*\?\s*3\s*:\s*4",
        cu), "Bf16Tile stages must be 3 for BM=64 and 4 otherwise")
    check(re.search(
        r"\(\s*ROWS_PER_COPY\s*&\s*7\s*\)\s*==\s*0", cu) is not None and
        re.search(r"ROWS_PER_COPY\s*\*\s*BK\s*\*\s*2\s*==\s*\(\s*1\s*<<\s*11\s*\)", cu) is not None,
        "ROWS_PER_COPY stride static_assert missing")

    # 2. Register squeeze invariants.
    for tok in ("a_ptrs[", "a_bytes[", "s_A_dst["):
        check(tok not in cu, f"old array {tok} still present in CUDA source")
    for tok in ("a_valid_mask", "s_A_dst0", "A_k"):
        check(tok in cu, f"expected register-squeezed symbol {tok} missing")
    check("s_off1" not in cu, "s_off1 live register should be removed")

    # 3. SMEM arithmetic.
    stats = {bm: tile_stats(bm) for bm in (16, 32, 64)}
    check(stats[64]["shared_bytes"] == 38528,
          f"BM=64 shared_bytes expected 38528, got {stats[64]['shared_bytes']}")
    check(stats[64]["min_ctas"] == 4, "BM=64 min_ctas expected 4")
    check(4 * stats[64]["shared_bytes"] == 154112,
          "4 CTAs/SM for BM=64 expected 154112 bytes")
    check(4 * stats[64]["shared_bytes"] <= 167936,
          "BM=64 x4 CTAs exceeds 164 KiB SMEM carveout")

    # 4. ABI comparison with the patch argtypes.
    try:
        body = _extract_extern_c_body(cu)
        c_signatures = {
            "init": _parse_c_args(body, "opt_mxfp4_bf16tc_init"),
            "w13_swiglu": _parse_c_args(body, "opt_mxfp4_bf16tc_w13_swiglu"),
            "w2": _parse_c_args(body, "opt_mxfp4_bf16tc_w2"),
        }
        patch_signatures = {
            n: _parse_patch_argtypes(patch, n) for n in ("init", "w13_swiglu", "w2")
        }
        expected_counts = {"init": 0, "w13_swiglu": 17, "w2": 18}
        for n, cnt in expected_counts.items():
            check(len(c_signatures[n]) == cnt,
                  f"{n}: C signature has {len(c_signatures[n])} args, expected {cnt}")
            check(len(patch_signatures[n]) == cnt,
                  f"{n}: patch argtypes has {len(patch_signatures[n])} args, expected {cnt}")
            check(c_signatures[n] == patch_signatures[n],
                  f"{n}: ABI mismatch C={c_signatures[n]} patch={patch_signatures[n]}")
    except AssertionError as exc:
        check(False, f"ABI parse error: {exc}")

    # 5. Pure-Python pack/unpack roundtrip.
    try:
        g = torch.Generator().manual_seed(123)
        nib = torch.randint(0, 16, (1, 128, 64), generator=g, dtype=torch.uint8)
        sc = torch.randint(1, 140, (1, 2, 128), generator=g, dtype=torch.uint8)
        w, s = pack_marlin_mxfp4(nib, sc)
        nib2, sc2 = unpack_marlin_mxfp4(w, s, 128, 64)
        check(torch.equal(nib, nib2), "Marlin MXFP4 pack/unpack nibble mismatch")
        check(torch.equal(sc, sc2), "Marlin MXFP4 pack/unpack scale mismatch")
    except AssertionError as exc:
        check(False, f"pack/unpack roundtrip failed: {exc}")

    if errors:
        print("[cpu-selftest] FAIL")
        for e in errors:
            print("  - " + e)
        raise SystemExit(1)
    print("[cpu-selftest] PASS")
    for bm in (16, 32, 64):
        st = stats[bm]
        print(
            f"  BM={bm:2d}: stages={st['stages']} min_ctas={st['min_ctas']} "
            f"meta={st['meta_bytes']} a={st['a_bytes']} b={st['b_bytes']} "
            f"scale={st['scale_bytes']} shared={st['shared_bytes']} "
            f"ctas_shared={st['min_ctas'] * st['shared_bytes']}"
        )


# ---------------------------------------------------------------------------
# GPU harness
# ---------------------------------------------------------------------------
def load_bf16tc_lib(path: str):
    lib = ctypes.CDLL(path)
    lib.opt_mxfp4_bf16tc_init.argtypes = []
    lib.opt_mxfp4_bf16tc_init.restype = ctypes.c_int
    lib.opt_mxfp4_bf16tc_w13_swiglu.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.opt_mxfp4_bf16tc_w13_swiglu.restype = ctypes.c_int
    lib.opt_mxfp4_bf16tc_w2.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p,
    ]
    lib.opt_mxfp4_bf16tc_w2.restype = ctypes.c_int
    return lib


def make_routing(M: int, E: int, topk: int, device, seed: int):
    g = torch.Generator(device=device).manual_seed(seed)
    logits = torch.rand((M, E), device=device, generator=g)
    topk_ids = torch.topk(logits, topk, dim=1).indices.to(torch.int32).contiguous()
    tw = torch.rand((M, topk), device=device, generator=g, dtype=torch.float32)
    tw = (tw / tw.sum(dim=1, keepdim=True)).contiguous()
    return topk_ids, tw


def align_block_size(topk_ids: torch.Tensor, bm: int, E: int):
    """Equivalent sorted-token/block layout used by the MoE kernel."""
    M, topk = topk_ids.shape
    valid = M * topk
    flat = topk_ids.reshape(-1).to(torch.int64).cpu()
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=E).tolist()
    flat_sorted = flat[order].tolist()
    sorted_ids = []
    expert_ids = []
    pos = 0
    for e in range(E):
        c = int(counts[e])
        if c == 0:
            continue
        nblocks = (c + bm - 1) // bm
        padded = flat_sorted[pos : pos + c]
        sorted_ids.extend(padded)
        sorted_ids.extend([valid] * (nblocks * bm - c))
        expert_ids.extend([e] * nblocks)
        pos += c
    s = torch.tensor(sorted_ids, dtype=torch.int32, device=topk_ids.device)
    ex = torch.tensor(expert_ids, dtype=torch.int32, device=topk_ids.device)
    npad = torch.tensor([s.numel()], dtype=torch.int32, device=topk_ids.device)
    return s, ex, npad


def build_weights(E: int, H: int, INTER: int, prescaled: int, device, seed: int):
    """Returns marlin-packed w13/w2 + their exact bf16 logical dequantized copies."""
    lut = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=device)
    lo = 118
    hi = 129 if prescaled else 131

    def build_one(N: int, K: int, sd: int):
        g = torch.Generator(device=device).manual_seed(sd)
        w_m = torch.empty((E, K // 16, 2 * N), dtype=torch.int32, device=device)
        s_m = torch.empty((E, K // 32, N), dtype=torch.uint8, device=device)
        w_ref = torch.empty((E, N, K), dtype=torch.bfloat16, device=device)
        chunk = 4
        for e0 in range(0, E, chunk):
            e1 = min(E, e0 + chunk)
            n = e1 - e0
            nib = torch.randint(0, 16, (n, N, K), device=device, generator=g, dtype=torch.uint8)
            sc = torch.randint(lo, hi, (n, K // 32, N), device=device, generator=g, dtype=torch.uint8)
            pw, ps = pack_marlin_mxfp4(nib, sc)
            w_m[e0:e1] = pw
            s_m[e0:e1] = ps
            vals = lut[nib.to(torch.int64)]
            sf = torch.pow(2.0, sc.to(torch.float32) - 127.0).repeat_interleave(32, dim=1)
            w_ref[e0:e1] = (vals * sf.transpose(1, 2)).to(torch.bfloat16)
        return w_m, s_m, w_ref

    w13, s13, w13_ref = build_one(2 * INTER, H, seed)
    w2, s2, w2_ref = build_one(H, INTER, seed + 1)
    return w13, s13, w13_ref, w2, s2, w2_ref


def reference_moe(x, w13_ref, w2_ref, topk_ids, tw, INTER):
    M, H = x.shape
    topk = topk_ids.shape[1]
    mid_ref = torch.zeros((M * topk, INTER), dtype=torch.float32, device=x.device)
    out_ref = torch.zeros((M * topk, H), dtype=torch.float32, device=x.device)
    slot_ids = torch.arange(M * topk, device=x.device).reshape(M, topk)
    for e in torch.unique(topk_ids).tolist():
        mask = topk_ids == e
        tok_idx = mask.nonzero(as_tuple=False)[:, 0]
        slot_idx = slot_ids[mask]
        xe = x[tok_idx].to(torch.float32)
        w13 = w13_ref[e].to(torch.float32)
        gate = xe @ w13[:INTER].T
        up = xe @ w13[INTER:].T
        mid = (gate / (1.0 + torch.exp(-gate))) * up
        mid_bf = mid.to(torch.bfloat16)
        mid_ref[slot_idx] = mid_bf.to(torch.float32)
        w2 = w2_ref[e].to(torch.float32)
        out = (mid_bf.to(torch.float32) @ w2.T) * tw.reshape(-1)[slot_idx, None]
        out_ref[slot_idx] = out
    return mid_ref, out_ref


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.to(torch.float32).reshape(-1)
    bf = b.to(torch.float32).reshape(-1)
    return float((af * bf).sum() / (af.norm() * bf.norm() + 1e-30))


def call_kernels(lib, x, w13, s13, w2, s2, s_ids, e_ids, npad, tw, mid, out, bm, prescaled):
    M, H = x.shape
    topk = tw.shape[1]
    INTER = mid.shape[1]
    max_blks = int(e_ids.numel())
    stream = torch.cuda.current_stream(x.device).cuda_stream
    rc1 = lib.opt_mxfp4_bf16tc_w13_swiglu(
        x.data_ptr(), w13.data_ptr(), s13.data_ptr(), mid.data_ptr(),
        s_ids.data_ptr(), e_ids.data_ptr(), npad.data_ptr(),
        int(M), int(2 * INTER), int(H), int(topk),
        int(bm), int(max_blks), int(w13.shape[0]), int(prescaled),
        0.0, stream,
    )
    rc2 = lib.opt_mxfp4_bf16tc_w2(
        mid.data_ptr(), w2.data_ptr(), s2.data_ptr(), out.data_ptr(),
        s_ids.data_ptr(), e_ids.data_ptr(), npad.data_ptr(), tw.data_ptr(),
        int(M), int(H), int(INTER), int(topk),
        1, int(bm), int(max_blks), int(w2.shape[0]), int(prescaled), stream,
    )
    return rc1, rc2


def median_ms(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    vals = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return vals[len(vals) // 2]


def run_gpu_test(args):
    if not torch.cuda.is_available():
        raise SystemExit("[FAIL] --gpu-test requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = False
    os.environ["VLLM_OPT_BF16TC_MOE"] = "0"
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    from vllm.scalar_type import scalar_types

    device = torch.device("cuda:0")
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    print(f"[gpu-test] device: {props.name} ({props.multi_processor_count} SMs)")

    libs = {
        "ctas3": load_bf16tc_lib(args.lib_ctas3),
        "ctas4": load_bf16tc_lib(args.lib_ctas4),
    }
    for name, lib in libs.items():
        rc = lib.opt_mxfp4_bf16tc_init()
        assert rc == 0, f"{name}: opt_mxfp4_bf16tc_init rc={rc}"

    E, topk, H, INTER = args.e, args.topk, args.hidden, args.inter
    max_M = max(max(args.acc_ms), max(args.bm_ms), max(args.bench_ms))
    mid_buf = torch.empty((max_M * topk, INTER), dtype=torch.bfloat16, device=device)
    out_buf = torch.empty((max_M * topk, H), dtype=torch.bfloat16, device=device)
    sum_buf = torch.empty((max_M, H), dtype=torch.bfloat16, device=device)

    # ---- Accuracy + bit-exact ctas3/ctas4 check vs live fused_marlin_moe ----
    kept = None
    for prescaled in (0, 1):
        print(f"\n=== Accuracy: prescaled={prescaled} E={E} H={H} INTER={INTER} topk={topk} ===")
        g = torch.Generator(device=device).manual_seed(7000 + prescaled * 100)
        w13 = torch.randint(-2**31, 2**31 - 1, (E, H // 16, 4 * INTER), dtype=torch.int32, device=device, generator=g).contiguous()
        w2 = torch.randint(-2**31, 2**31 - 1, (E, INTER // 16, 2 * H), dtype=torch.int32, device=device, generator=g).contiguous()
        hi = 127 if prescaled else 131
        s13 = torch.randint(115, hi, (E, H // 32, 2 * INTER), dtype=torch.uint8, device=device, generator=g).contiguous()
        s2 = torch.randint(115, hi, (E, INTER // 32, H), dtype=torch.uint8, device=device, generator=g).contiguous()
        s13_e8 = s13.view(torch.float8_e8m0fnu)
        s2_e8 = s2.view(torch.float8_e8m0fnu)

        for M in args.acc_ms:
            gen = torch.Generator(device=device).manual_seed(9000 + M)
            x = (torch.randn((M, H), device=device, generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16).contiguous()
            topk_ids, tw = make_routing(M, E, topk, device, seed=9500 + M)
            out_ref = fused_marlin_moe(
                x, w13, w2, None, None, s13_e8, s2_e8, tw, topk_ids,
                quant_type_id=scalar_types.float4_e2m1f.id,
                apply_router_weight_on_input=False,
                global_num_experts=E,
            )
            for bm in (16, 32, 64):
                s_ids, e_ids, npad = moe_align_block_size(topk_ids, bm, E, None, ignore_invalid_experts=True)
                mid = mid_buf[: M * topk]
                out = out_buf[: M * topk]
                res_sum = sum_buf[:M]
                result = {}
                for name, lib in libs.items():
                    mid.zero_()
                    out.zero_()
                    res_sum.zero_()
                    rc1, rc2 = call_kernels(
                        lib, x, w13, s13, w2, s2, s_ids, e_ids, npad, tw,
                        mid, out, bm, prescaled
                    )
                    assert rc1 == 0 and rc2 == 0, (
                        f"{name} prescaled={prescaled} BM={bm} M={M} rc=({rc1},{rc2})"
                    )
                    ops.moe_sum(out.view(M, topk, H), res_sum)
                    assert torch.isfinite(mid).all(), f"{name} mid has non-finite (M={M})"
                    assert torch.isfinite(res_sum).all(), f"{name} out has non-finite (M={M})"
                    cout = cos_sim(res_sum, out_ref)
                    assert cout >= 0.9998, (
                        f"{name} prescaled={prescaled} BM={bm} M={M}: out cos={cout:.7f}"
                    )
                    result[name] = (mid.clone(), res_sum.clone(), cout)
                d_mid = float((result["ctas3"][0].float() - result["ctas4"][0].float()).abs().max())
                d_out = float((result["ctas3"][1].float() - result["ctas4"][1].float()).abs().max())
                assert d_mid == 0.0 and d_out == 0.0, (
                    f"ctas3 vs ctas4 not bit-exact: prescaled={prescaled} BM={bm} M={M} "
                    f"max_diff mid={d_mid} out={d_out}"
                )
                print(
                    f"  PASS prescaled={prescaled} BM={bm:2d} M={M:4d} "
                    f"out_cos={result['ctas3'][2]:.7f} ctas3==ctas4 (max_diff=0.0)"
                )
        if prescaled == 0:
            del w13, s13, w2, s2, s13_e8, s2_e8
        else:
            kept = (w13, s13, w2, s2, s13_e8, s2_e8)

    w13, s13, w2, s2, s13_e8, s2_e8 = kept

    # ---- Latency: ctas3 vs ctas4 at BM=64 ----
    print(f"\n=== Latency BM=64: ctas3 vs ctas4 (ms, median of {args.iters} after {args.warmup} warmup) ===")
    print(
        f"{'M':>5} | {'w13_3':>8} {'w13_4':>8} {'spd13':>6} | "
        f"{'w2_3':>8} {'w2_4':>8} {'spd2':>6} | {'tot3':>8} {'tot4':>8} {'spdT':>6}"
    )
    for M in args.bench_ms:
        gen = torch.Generator(device=device).manual_seed(11000 + M)
        x = (torch.randn((M, H), device=device, generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16).contiguous()
        topk_ids, tw = make_routing(M, E, topk, device, seed=12000 + M)
        s_ids, e_ids, npad = moe_align_block_size(topk_ids, 64, E, None, ignore_invalid_experts=True)
        max_blks = min(int(e_ids.shape[0]), (M * topk + E * 63 + 63) // 64)
        mid = mid_buf[: M * topk]
        out = out_buf[: M * topk]
        stream = torch.cuda.current_stream(device).cuda_stream
        times = {}
        for name, lib in libs.items():
            def f13(lib=lib):
                return lib.opt_mxfp4_bf16tc_w13_swiglu(
                    x.data_ptr(), w13.data_ptr(), s13.data_ptr(), mid.data_ptr(),
                    s_ids.data_ptr(), e_ids.data_ptr(), npad.data_ptr(),
                    M, 2 * INTER, H, topk, 64, max_blks, E, 1, 0.0, stream,
                )
            def f2(lib=lib):
                return lib.opt_mxfp4_bf16tc_w2(
                    mid.data_ptr(), w2.data_ptr(), s2.data_ptr(), out.data_ptr(),
                    s_ids.data_ptr(), e_ids.data_ptr(), npad.data_ptr(), tw.data_ptr(),
                    M, H, INTER, topk, 1, 64, max_blks, E, 1, stream,
                )
            def fboth(lib=lib):
                r1 = lib.opt_mxfp4_bf16tc_w13_swiglu(
                    x.data_ptr(), w13.data_ptr(), s13.data_ptr(), mid.data_ptr(),
                    s_ids.data_ptr(), e_ids.data_ptr(), npad.data_ptr(),
                    M, 2 * INTER, H, topk, 64, max_blks, E, 1, 0.0, stream,
                )
                r2 = lib.opt_mxfp4_bf16tc_w2(
                    mid.data_ptr(), w2.data_ptr(), s2.data_ptr(), out.data_ptr(),
                    s_ids.data_ptr(), e_ids.data_ptr(), npad.data_ptr(), tw.data_ptr(),
                    M, H, INTER, topk, 1, 64, max_blks, E, 1, stream,
                )
                assert r1 == 0 and r2 == 0
            for fn in (f13, f2, fboth):
                rc = fn()
                if rc is not None:
                    assert rc == 0
            times[name] = (
                median_ms(f13, args.warmup, args.iters),
                median_ms(f2, args.warmup, args.iters),
                median_ms(fboth, args.warmup, args.iters),
            )
        a = times["ctas3"]
        b = times["ctas4"]
        print(
            f"{M:5d} | {a[0]:8.3f} {b[0]:8.3f} {a[0]/max(b[0],1e-9):6.3f} | "
            f"{a[1]:8.3f} {b[1]:8.3f} {a[1]/max(b[1],1e-9):6.3f} | "
            f"{a[2]:8.3f} {b[2]:8.3f} {a[2]/max(b[2],1e-9):6.3f}"
        )

    # ---- Latency: BM=16/32/64 comparison (ctas4) ----
    print(f"\n=== Latency BM sweep (ctas4, ms median) ===")
    print(f"{'M':>5} | {'BM16':>8} {'BM32':>8} {'BM64':>8} | {'best':>4}")
    for M in args.bm_ms:
        gen = torch.Generator(device=device).manual_seed(13000 + M)
        x = (torch.randn((M, H), device=device, generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16).contiguous()
        topk_ids, tw = make_routing(M, E, topk, device, seed=14000 + M)
        mid = mid_buf[: M * topk]
        out = out_buf[: M * topk]
        stream = torch.cuda.current_stream(device).cuda_stream
        bm_times = {}
        for bm in (16, 32, 64):
            s_ids, e_ids, npad = moe_align_block_size(topk_ids, bm, E, None, ignore_invalid_experts=True)
            max_blks = min(int(e_ids.shape[0]), (M * topk + E * (bm - 1) + bm - 1) // bm)
            def fboth(bm=bm, s_ids=s_ids, e_ids=e_ids, npad=npad, max_blks=max_blks):
                r1 = libs["ctas4"].opt_mxfp4_bf16tc_w13_swiglu(
                    x.data_ptr(), w13.data_ptr(), s13.data_ptr(), mid.data_ptr(),
                    s_ids.data_ptr(), e_ids.data_ptr(), npad.data_ptr(),
                    M, 2 * INTER, H, topk, bm, max_blks, E, 1, 0.0, stream,
                )
                r2 = libs["ctas4"].opt_mxfp4_bf16tc_w2(
                    mid.data_ptr(), w2.data_ptr(), s2.data_ptr(), out.data_ptr(),
                    s_ids.data_ptr(), e_ids.data_ptr(), npad.data_ptr(), tw.data_ptr(),
                    M, H, INTER, topk, 1, bm, max_blks, E, 1, stream,
                )
                assert r1 == 0 and r2 == 0
            bm_times[bm] = median_ms(fboth, args.warmup, args.iters)
        best = min(bm_times, key=bm_times.get)
        print(
            f"{M:5d} | {bm_times[16]:8.3f} {bm_times[32]:8.3f} {bm_times[64]:8.3f} | BM{best}"
        )

    if args.bench_dense_sel:
        bench_dense_sel(args.overlays_dir, args.warmup, args.iters)


# ---------------------------------------------------------------------------
# Optional dense SEL benchmark
# ---------------------------------------------------------------------------
def bench_dense_sel(overlays_dir: str, warmup: int, iters: int) -> None:
    path = os.path.join(overlays_dir, "dsv41_dense_mxfp8.py")
    if not os.path.isfile(path):
        print(f"\n[dense-sel] SKIP: {path} not found")
        return
    try:
        if overlays_dir not in sys.path:
            sys.path.insert(0, overlays_dir)
        spec = importlib.util.spec_from_file_location("dsv41_dense_mxfp8_bench", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception as exc:
        print(f"\n[dense-sel] SKIP: import failed: {exc}")
        return

    device = torch.device("cuda:0")
    torch.cuda.set_device(0)
    os.environ.setdefault("VLLM_DSV41_DENSE_MXFP8_DECODE", "1")
    print("\n=== Dense Hdlab SEL benchmark (dsv41_dense_mxfp8.try_apply) ===")
    print(f"{'K':>5} {'N':>6} {'M':>4} | {'sel0 us':>9} {'sel1 us':>9} | {'cos':>9} {'speedup':>7}")
    old_env = os.environ.get("VLLM_OPT_DENSE_HDLAB_SEL")
    try:
        for K, N in DENSE_SHAPES:
            gen = torch.Generator(device=device).manual_seed(K * 131 + N)
            # Marlin MXFP8 layout: int32 [K/16, N*4] and e8m0 scales [K/32, N].
            w = torch.randint(
                -2**31, 2**31 - 1, (K // 16, N * 4), dtype=torch.int32,
                device=device, generator=gen,
            ).contiguous()
            sc = torch.randint(
                118, 129, (K // 32, N), dtype=torch.uint8,
                device=device, generator=gen,
            ).contiguous()
            layer = type("FakeLayer", (), {})()
            layer.weight = w
            layer.weight_scale = sc
            layer._dense_mxfp8_ok = True
            try:
                mod._alloc_scratch_on_stream(device, torch.cuda.current_stream(device))
            except Exception:
                pass
            for M in (1, 6, 12, 48, 96, 192):
                x = (
                    torch.randn((M, K), device=device, generator=gen, dtype=torch.float32) * 0.1
                ).to(torch.bfloat16).contiguous()
                outs = {}
                ts = {}
                ok = True
                for sel in ("0", "1"):
                    os.environ["VLLM_OPT_DENSE_HDLAB_SEL"] = sel
                    try:
                        o = mod.try_apply(x, layer, N, K, None)
                        if o is None:
                            ok = False
                            break
                        outs[sel] = o.clone()
                        ts[sel] = median_ms(
                            lambda sel=sel: mod.try_apply(x, layer, N, K, None),
                            warmup, iters,
                        ) * 1000.0
                    except Exception as exc:
                        print(f"{K:5d} {N:6d} {M:4d} | sel={sel} failed: {exc}")
                        ok = False
                        break
                if not ok:
                    continue
                cos = cos_sim(outs["0"], outs["1"])
                print(
                    f"{K:5d} {N:6d} {M:4d} | {ts['0']:9.2f} {ts['1']:9.2f} | "
                    f"{cos:9.6f} {ts['0'] / max(ts['1'], 1e-9):7.2f}x"
                )
    finally:
        if old_env is None:
            os.environ.pop("VLLM_OPT_DENSE_HDLAB_SEL", None)
        else:
            os.environ["VLLM_OPT_DENSE_HDLAB_SEL"] = old_env


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu-selftest", action="store_true",
                    help="run static source/ABI/SMEM checks (default)")
    ap.add_argument("--gpu-test", action="store_true",
                    help="run GPU accuracy + latency benchmark")
    ap.add_argument("--lib-ctas3", default=None, help="path to BM64 CTAS=3 .so")
    ap.add_argument("--lib-ctas4", default=None, help="path to BM64 CTAS=4 .so")
    ap.add_argument("--bench-dense-sel", action="store_true",
                    help="also A/B dense dsv41_dense_mxfp8.try_apply SEL 0 vs 1")
    ap.add_argument("--overlays-dir", default=str((HERE.parent / "overlays").resolve()))
    ap.add_argument("--e", type=int, default=384)
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=5120)
    ap.add_argument("--inter", type=int, default=576)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--iters", type=int, default=40)
    args = ap.parse_args()

    if args.gpu_test or args.bench_dense_sel:
        if args.gpu_test and (not args.lib_ctas3 or not args.lib_ctas4):
            ap.error("--gpu-test requires --lib-ctas3 and --lib-ctas4")
        if args.cpu_selftest or not args.gpu_test:
            run_cpu_selftest()
        if args.gpu_test:
            args.acc_ms = (1, 7, 17, 33, 65, 193, 512)
            args.bench_ms = (193, 256, 384, 512, 1024, 2048, 4096)
            args.bm_ms = (64, 128, 193, 256, 384, 512, 1024)
            run_gpu_test(args)
        elif args.bench_dense_sel:
            bench_dense_sel(args.overlays_dir, args.warmup, args.iters)
    else:
        run_cpu_selftest()


if __name__ == "__main__":
    main()
