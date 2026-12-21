#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track W2: GPU-0 Cold-L2 CUDA-Graph sweeps for Hybrid MoE and native dec2
at 122-SM / 270W CMP 170HX.

Modes
-----
  --hybrid-sweep
      Hybrid MoE (`_try_run_v2` cold/hot split) M in (80,96,112,128,160,192),
      THRESH in (4,5,6), cold_w13 in ("c11","c1"), cold_w2 in
      ("c2","c11","c12","c13"), realistic Zipf routing profiles
      ("count" concentrated, "code" spread), Cold-L2 rotated weights in CUDA
      Graph, measuring align + cold dec2 + concurrent hot BF16-TC + moe_sum.
      Accuracy is checked against native dec2 (cos >= 0.9995).

  --dec2-sweep
      Native dec2 `_tp4_w13_cfg` (c1,c2,c4,c10,c11,c13) and `_tp4_w2_cfg`
      (c2,c4,c5,c11,c12,c13) at M in (6,12,24,32,48,56,64,72), Cold-L2 rotated
      weights in CUDA Graph using `VLLM_DSV4_MXFP4_TP4_W13_CFG` /
      `VLLM_DSV4_MXFP4_TP4_W2_CFG`, accuracy vs stock defaults.  Emits JSON
      directly consumable by `patch_tp4_hybrid_moe.py --dec2-table-json`.

  --cpu-selftest
      No-CUDA checks: Zipf routing generator, schema validation, table
      export/parsing roundtrip with patch_tp4_hybrid_moe.py, and CLI flags.
"""

from __future__ import annotations

import argparse
import ast
import ctypes
import importlib.util
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_OVERLAYS = str(
    (
        REPO / "overlays-1214"
        if (REPO / "overlays-1214").is_dir()
        else REPO / "overlays"
    ).resolve()
)
DEFAULT_PATCHER = str((HERE / "patch_tp4_hybrid_moe.py").resolve())

DEC2_MS = (6, 12, 24, 32, 48, 56, 64, 72)
HYBRID_MS = (80, 96, 112, 128, 160, 192)
HYBRID_THRESHS = (4, 5, 6)
COLD_W13_CFGS = ("c11", "c1")
COLD_W2_CFGS = ("c2", "c11", "c12", "c13")
W13_CANDIDATES = (1, 2, 4, 10, 11, 13)
W2_CANDIDATES = (2, 4, 5, 11, 12, 13)
W13_CFG_KS = {1: 2, 2: 4, 4: 4, 10: 4, 11: 5, 13: 1}
COLD_W13_MAP = {"c1": (1, 2), "c11": (11, 5), "c13": (13, 1)}
COLD_W2_MAP = {"c2": 2, "c4": 4, "c5": 5, "c11": 11, "c12": 12, "c13": 13}
ROUTING_ALPHAS = {"count": 1.5, "code": 0.6, "mid": 1.1}
DEFAULT_PROFILES = "count,code"
MIN_COS_HYBRID = 0.9995
MIN_COS_DEC2 = 0.9999
MIN_SPEEDUP = 1.005
E_DEFAULT = 384
TOPK_DEFAULT = 6
H_DEFAULT = 5120
NI_DEFAULT = 576

HYBRID_ARG_TYPES_W13 = ["c_void_p"] * 7 + ["c_int"] * 8 + ["c_float", "c_void_p"]
HYBRID_ARG_TYPES_W2 = ["c_void_p"] * 8 + ["c_int"] * 9 + ["c_void_p"]
HYBRID_ARG_TYPES_ALIGN = (
    ["c_void_p"] + ["c_int"] * 5 + ["c_void_p"] * 6 + ["c_int64"]
)


def make_zipf_routing(M: int, E: int, topk: int, device, seed: int,
                      alpha: float = 1.1):
    """Zipf-skewed top-k routing (realistic hot/cold expert imbalance)."""
    import torch
    g = torch.Generator(device=device).manual_seed(int(seed))
    ranks = torch.arange(1, E + 1, device=device, dtype=torch.float32)
    logp = -float(alpha) * torch.log(ranks)
    logp = logp - torch.logsumexp(logp, dim=0)
    u = torch.rand((M, E), device=device, generator=g).clamp_(1e-6, 1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(u))
    scores = logp.unsqueeze(0) + gumbel
    vals, ids = torch.topk(scores, topk, dim=1)
    tw = torch.softmax(vals, dim=1).to(torch.float32).contiguous()
    return ids.to(torch.int32).contiguous(), tw


def _tier_int(key) -> int | None:
    s = str(key).strip()
    if s.startswith("M"):
        s = s[1:]
    if not s.isdigit():
        return None
    return int(s)


def validate_dec2_blob(blob: dict) -> list[str]:
    errs: list[str] = []
    if not isinstance(blob, dict):
        return ["blob is not a dict"]
    if blob.get("version") != 1:
        errs.append("version != 1")
    if blob.get("kind") != "dec2_270w":
        errs.append("kind != dec2_270w")
    for sec, allowed in (("w13", set(W13_CFG_KS)), ("w2", set(W2_CANDIDATES))):
        data = blob.get(sec)
        if not isinstance(data, dict):
            errs.append(f"missing section {sec}")
            continue
        for tier, row in data.items():
            t = _tier_int(tier)
            if t is None or t <= 0:
                errs.append(f"{sec}.{tier}: bad tier key")
                continue
            if not isinstance(row, dict):
                errs.append(f"{sec}.{tier}: row not dict")
                continue
            cfg = row.get("cfg")
            if not isinstance(cfg, int) or cfg not in allowed:
                errs.append(f"{sec}.{tier}: invalid cfg {cfg!r}")
                continue
            if sec == "w13" and "part_ks" in row:
                try:
                    if int(row["part_ks"]) != W13_CFG_KS[cfg]:
                        errs.append(f"{sec}.{tier}: part_ks mismatch")
                except Exception:
                    errs.append(f"{sec}.{tier}: bad part_ks")
            for fld in ("base_us", "best_us"):
                try:
                    v = float(row.get(fld))
                except Exception:
                    errs.append(f"{sec}.{tier}: {fld} not float")
                    continue
                if not math.isfinite(v) or v <= 0.0:
                    errs.append(f"{sec}.{tier}: bad {fld}")
            try:
                cos = float(row.get("cos", 0.0))
            except Exception:
                cos = 0.0
            if not math.isfinite(cos) or cos + 1e-12 < MIN_COS_DEC2:
                errs.append(f"{sec}.{tier}: cos < {MIN_COS_DEC2}")
            try:
                sp = float(row.get("speedup", 0.0))
            except Exception:
                sp = 0.0
            if not math.isfinite(sp) or sp + 1e-9 < MIN_SPEEDUP:
                errs.append(f"{sec}.{tier}: speedup < {MIN_SPEEDUP}")
    return errs


def validate_hybrid_blob(blob: dict) -> list[str]:
    errs: list[str] = []
    if not isinstance(blob, dict):
        return ["blob is not a dict"]
    if blob.get("version") != 1:
        errs.append("version != 1")
    if blob.get("kind") != "hybrid_270w":
        errs.append("kind != hybrid_270w")
    rows = blob.get("rows")
    if not isinstance(rows, list):
        errs.append("rows not list")
        return errs
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            errs.append(f"rows[{idx}] not dict")
            continue
        for fld in ("M", "thresh", "bm"):
            if not isinstance(row.get(fld), int):
                errs.append(f"rows[{idx}] {fld} not int")
        if row.get("profile") not in ROUTING_ALPHAS:
            errs.append(f"rows[{idx}] bad profile")
        if row.get("cold_w13") not in COLD_W13_MAP:
            errs.append(f"rows[{idx}] bad cold_w13")
        if row.get("cold_w2") not in COLD_W2_MAP:
            errs.append(f"rows[{idx}] bad cold_w2")
        try:
            cos = float(row.get("cos", 0.0))
        except Exception:
            cos = 0.0
        if not math.isfinite(cos) or cos + 1e-12 < MIN_COS_HYBRID:
            errs.append(f"rows[{idx}] cos < {MIN_COS_HYBRID}")
        for fld in ("us", "base_us"):
            try:
                v = float(row.get(fld))
            except Exception:
                errs.append(f"rows[{idx}] {fld} not float")
                continue
            if not math.isfinite(v) or v <= 0.0:
                errs.append(f"rows[{idx}] bad {fld}")
    best = blob.get("best")
    if best is not None and not isinstance(best, dict):
        errs.append("best not dict")
    return errs


def _load_decode_overlay(overlays_dir: str):
    try:
        from vllm.model_executor.layers.fused_moe import (
            dsv4_mxfp4_decode as mod,
        )
        return mod
    except Exception:
        pass
    path = os.path.join(overlays_dir, "dsv4_mxfp4_decode.py")
    if not os.path.isfile(path):
        raise SystemExit(f"[FAIL] missing overlay {path}")
    if overlays_dir not in sys.path:
        sys.path.insert(0, overlays_dir)
    spec = importlib.util.spec_from_file_location(
        "dsv4_mxfp4_decode_w090_sweep", path
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_bf16tc_lib(path: str):
    if not path or not os.path.isfile(path):
        raise SystemExit(f"[FAIL] missing libmxfp4_bf16tc.so: {path}")
    lib = ctypes.CDLL(path)
    conv = {
        "c_void_p": ctypes.c_void_p,
        "c_int": ctypes.c_int,
        "c_int64": ctypes.c_int64,
        "c_float": ctypes.c_float,
    }
    for name in ("sm80_align_hybrid_tp4", "opt_mxfp4_bf16tc_w13_swiglu",
                 "opt_mxfp4_bf16tc_w2", "opt_mxfp4_bf16tc_init"):
        if not hasattr(lib, name):
            raise SystemExit(f"[FAIL] {path} missing symbol {name}")
    lib.opt_mxfp4_bf16tc_init.argtypes = []
    lib.opt_mxfp4_bf16tc_init.restype = ctypes.c_int
    lib.opt_mxfp4_bf16tc_w13_swiglu.argtypes = [
        conv[t] for t in HYBRID_ARG_TYPES_W13
    ]
    lib.opt_mxfp4_bf16tc_w13_swiglu.restype = ctypes.c_int
    lib.opt_mxfp4_bf16tc_w2.argtypes = [conv[t] for t in HYBRID_ARG_TYPES_W2]
    lib.opt_mxfp4_bf16tc_w2.restype = ctypes.c_int
    lib.sm80_align_hybrid_tp4.argtypes = [
        conv[t] for t in HYBRID_ARG_TYPES_ALIGN
    ]
    lib.sm80_align_hybrid_tp4.restype = ctypes.c_int
    return lib


def _cos(a, b) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    den = float(af.norm().item() * bf.norm().item())
    return float((af * bf).sum().item() / max(den, 1e-20))


def _finite(t) -> bool:
    return bool(t.isfinite().all().item()) and not bool(t.isnan().any().item())


def _capture(fn):
    import torch
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    return g


def _time_cold(graphs, flush, warmup: int, iters: int) -> float:
    import torch
    for g in graphs:
        for _ in range(warmup):
            g.replay()
    torch.cuda.synchronize()
    vals = []
    for i in range(iters):
        g = graphs[i % len(graphs)]
        flush.zero_()
        st = torch.cuda.Event(enable_timing=True)
        en = torch.cuda.Event(enable_timing=True)
        st.record()
        g.replay()
        en.record()
        torch.cuda.synchronize()
        vals.append(st.elapsed_time(en) * 1000.0)
    vals.sort()
    return vals[len(vals) // 2]


def _alloc_weight_replicas(E: int, H: int, NI: int, device, replicas: int,
                           seed: int = 4742):
    import torch
    g = torch.Generator(device=device).manual_seed(seed)
    w1 = torch.randint(-2**31, 2**31 - 1, (E, H // 16, 4 * NI),
                       dtype=torch.int32, device=device, generator=g).contiguous()
    w2 = torch.randint(-2**31, 2**31 - 1, (E, NI // 16, 2 * H),
                       dtype=torch.int32, device=device, generator=g).contiguous()
    s1 = torch.randint(115, 128, (E, H // 32, 2 * NI),
                       dtype=torch.uint8, device=device, generator=g).contiguous()
    s2 = torch.randint(115, 128, (E, NI // 32, H),
                       dtype=torch.uint8, device=device, generator=g).contiguous()
    n = max(1, int(replicas))
    w1_rep = [w1] + [w1.clone() for _ in range(n - 1)]
    w2_rep = [w2] + [w2.clone() for _ in range(n - 1)]
    s1_rep = [s1] + [s1.clone() for _ in range(n - 1)]
    s2_rep = [s2] + [s2.clone() for _ in range(n - 1)]
    return w1_rep, w2_rep, s1_rep, s2_rep


def _env_int(name, default):
    try:
        raw = os.environ.get(name, "")
        return int(raw) if raw.strip() != "" else int(default)
    except Exception:
        return int(default)


def _write_json(path: str, blob: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(blob, f, indent=2, sort_keys=True)
    print(f"[sweep] wrote {path}")


def run_dec2_sweep(args) -> int:
    import torch
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    ov = _load_decode_overlay(args.overlays_dir)
    ops2 = ov._ops2()
    if ops2 is None:
        raise SystemExit("[FAIL] could not load _dsv4_moe2")
    ctr = ov._counters(device)
    sync = ov._sync(device)
    if ctr is None or sync is None:
        raise SystemExit("[FAIL] dec2 counters/sync unavailable")
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    E, topk, H, NI = args.e, args.topk, args.hidden, args.inter
    if NI != 576 or H != 5120:
        raise SystemExit(f"[FAIL] expects H=5120 NI=576, got H={H} NI={NI}")
    ms = [int(v) for v in args.dec2_ms.split(",") if v.strip()]
    w13_cfgs = [int(v) for v in args.w13_cfgs.split(",") if v.strip()]
    w2_cfgs = [int(v) for v in args.w2_cfgs.split(",") if v.strip()]
    replicas = max(1, int(args.replicas))
    flush = torch.empty(16 * 1024 * 1024, dtype=torch.float32, device=device)
    w1_rep, w2_rep, s1_rep, s2_rep = _alloc_weight_replicas(
        E, H, NI, device, replicas, seed=4742
    )
    dummy = torch.empty(0, dtype=torch.bfloat16, device=device)
    limit = float(args.limit)

    blob = {
        "version": 1,
        "kind": "dec2_270w",
        "gpu": torch.cuda.get_device_name(0),
        "sm_count": int(torch.cuda.get_device_properties(0).multi_processor_count),
        "w13": {},
        "w2": {},
        "w13_rejected": {},
        "w2_rejected": {},
    }
    env_keys = (
        "VLLM_DSV4_MXFP4_TP4_W13_CFG",
        "VLLM_DSV4_MXFP4_TP4_W2_CFG",
        "VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M",
    )
    saved = {k: os.environ.get(k) for k in env_keys}
    try:
        for k in env_keys:
            os.environ.pop(k, None)

        def build_native(M, x, tw_flat, aligned, w1, w2, w1s, w2s,
                         part, mid, out, sum_out, w13_cfg, w13_ks, w2_cfg):
            s_nat, e_nat, npad = aligned
            slots = M * topk

            def fn():
                ops2.gemm(
                    x, w1, w1s, s_nat, e_nat, npad, tw_flat,
                    topk, slots, H, 2 * NI, True, int(w13_cfg), 0, True,
                    limit, 0, ctr, sync, part, mid,
                )
                ops2.gemm(
                    mid, w2, w2s, s_nat, e_nat, npad, tw_flat,
                    topk, slots, NI, H, False, int(w2_cfg), 0, False,
                    0.0, 0, ctr, sync, out, dummy,
                )
                ops.moe_sum(out.view(M, topk, H), sum_out)

            return fn

        for M in ms:
            slots = M * topk
            gen = torch.Generator(device=device).manual_seed(48000 + M)
            x = (torch.randn((M, H), device=device, generator=gen,
                             dtype=torch.float32) * 0.25
                 ).to(torch.bfloat16).contiguous()
            topk_ids, tw = make_zipf_routing(
                M, E, topk, device, seed=47000 + M, alpha=1.1
            )
            tw_flat = tw.view(-1).contiguous()
            aligned = moe_align_block_size(
                topk_ids, 8, E, None, ignore_invalid_experts=True
            )
            mid_buf = torch.empty((slots, NI), dtype=torch.bfloat16, device=device)
            out_buf = torch.empty((slots, H), dtype=torch.bfloat16, device=device)
            sum_buf = torch.empty((M, H), dtype=torch.bfloat16, device=device)
            part_buf = torch.empty(
                (5 * slots * 2 * NI,), dtype=torch.float32, device=device
            )
            base_w13, base_ks13 = ov._tp4_w13_cfg(M, 0, True)
            base_w13, base_ks13 = int(base_w13), int(base_ks13)
            base_w2 = int(ov._tp4_w2_cfg(M))
            base_part = part_buf[: max(1, base_ks13) * slots * 2 * NI]
            base_fn = build_native(
                M, x, tw_flat, aligned,
                w1_rep[0], w2_rep[0], s1_rep[0], s2_rep[0],
                base_part, mid_buf, out_buf, sum_buf,
                base_w13, base_ks13, base_w2,
            )
            base_fn()
            torch.cuda.synchronize()
            if not _finite(sum_buf):
                raise SystemExit(f"[FAIL] dec2 baseline non-finite at M={M}")
            ref = sum_buf.clone()
            base_graphs = [
                _capture(build_native(
                    M, x, tw_flat, aligned,
                    w1_rep[i], w2_rep[i], s1_rep[i], s2_rep[i],
                    base_part, mid_buf, out_buf, sum_buf,
                    base_w13, base_ks13, base_w2,
                ))
                for i in range(replicas)
            ]
            base_us = _time_cold(base_graphs, flush, args.warmup, args.iters)
            del base_graphs
            print(f"\n[dec2] M={M} stock w13={base_w13}/ks{base_ks13} "
                  f"w2={base_w2} base={base_us:.2f}us")

            tier = f"M{M}"
            # W13 sweep (W2 held at stock cfg).
            best13 = None
            for c in w13_cfgs:
                ks = W13_CFG_KS[int(c)]
                os.environ["VLLM_DSV4_MXFP4_TP4_W13_CFG"] = str(int(c))
                # Exercise the overlay env hook (result ks may be generic;
                # timing uses the canonical cfg -> part_ks mapping).
                _ = ov._tp4_w13_cfg(M, 0, True)
                part = part_buf[: max(1, ks) * slots * 2 * NI]
                try:
                    fn0 = build_native(
                        M, x, tw_flat, aligned,
                        w1_rep[0], w2_rep[0], s1_rep[0], s2_rep[0],
                        part, mid_buf, out_buf, sum_buf,
                        c, ks, base_w2,
                    )
                    fn0()
                    torch.cuda.synchronize()
                    if not _finite(sum_buf):
                        continue
                    cos = _cos(sum_buf, ref)
                    max_abs = float(
                        (sum_buf.float() - ref.float()).abs().max().item()
                    )
                    if not math.isfinite(cos) or cos + 1e-12 < MIN_COS_DEC2:
                        print(f"  [rej-cos] w13 c{c}: cos={cos:.6f}")
                        continue
                    graphs = [
                        _capture(build_native(
                            M, x, tw_flat, aligned,
                            w1_rep[i], w2_rep[i], s1_rep[i], s2_rep[i],
                            part, mid_buf, out_buf, sum_buf,
                            c, ks, base_w2,
                        ))
                        for i in range(replicas)
                    ]
                    us = _time_cold(graphs, flush, args.warmup, args.iters)
                    del graphs
                except Exception as exc:
                    print(f"  [err] dec2 w13 c{c} M={M}: {exc}")
                    continue
                finally:
                    os.environ.pop("VLLM_DSV4_MXFP4_TP4_W13_CFG", None)
                sp = base_us / max(us, 1e-9)
                row = {
                    "cfg": int(c), "part_ks": int(ks),
                    "base_cfg": base_w13, "base_ks": base_ks13,
                    "base_us": round(base_us, 3), "best_us": round(us, 3),
                    "speedup": round(sp, 4), "cos": round(cos, 6),
                    "max_abs": round(max_abs, 6),
                }
                print(f"  w13 c{c:2d}/ks{ks} {us:8.2f}us x{sp:.3f} "
                      f"cos={cos:.6f}")
                if best13 is None or us < best13[0]:
                    best13 = (us, row)
            if best13 is not None and best13[1]["speedup"] + 1e-9 >= args.min_speedup:
                blob["w13"][tier] = best13[1]
            elif best13 is not None:
                blob["w13_rejected"][tier] = best13[1]

            # W2 sweep (W13 held at stock cfg).
            best2 = None
            for c in w2_cfgs:
                os.environ["VLLM_DSV4_MXFP4_TP4_W2_CFG"] = str(int(c))
                _ = ov._tp4_w2_cfg(M)
                try:
                    fn0 = build_native(
                        M, x, tw_flat, aligned,
                        w1_rep[0], w2_rep[0], s1_rep[0], s2_rep[0],
                        base_part, mid_buf, out_buf, sum_buf,
                        base_w13, base_ks13, c,
                    )
                    fn0()
                    torch.cuda.synchronize()
                    if not _finite(sum_buf):
                        continue
                    cos = _cos(sum_buf, ref)
                    max_abs = float(
                        (sum_buf.float() - ref.float()).abs().max().item()
                    )
                    if not math.isfinite(cos) or cos + 1e-12 < MIN_COS_DEC2:
                        print(f"  [rej-cos] w2 c{c}: cos={cos:.6f}")
                        continue
                    graphs = [
                        _capture(build_native(
                            M, x, tw_flat, aligned,
                            w1_rep[i], w2_rep[i], s1_rep[i], s2_rep[i],
                            base_part, mid_buf, out_buf, sum_buf,
                            base_w13, base_ks13, c,
                        ))
                        for i in range(replicas)
                    ]
                    us = _time_cold(graphs, flush, args.warmup, args.iters)
                    del graphs
                except Exception as exc:
                    print(f"  [err] dec2 w2 c{c} M={M}: {exc}")
                    continue
                finally:
                    os.environ.pop("VLLM_DSV4_MXFP4_TP4_W2_CFG", None)
                sp = base_us / max(us, 1e-9)
                row = {
                    "cfg": int(c),
                    "base_cfg": base_w2,
                    "base_us": round(base_us, 3), "best_us": round(us, 3),
                    "speedup": round(sp, 4), "cos": round(cos, 6),
                    "max_abs": round(max_abs, 6),
                }
                print(f"  w2  c{c:2d}     {us:8.2f}us x{sp:.3f} "
                      f"cos={cos:.6f}")
                if best2 is None or us < best2[0]:
                    best2 = (us, row)
            if best2 is not None and best2[1]["speedup"] + 1e-9 >= args.min_speedup:
                blob["w2"][tier] = best2[1]
            elif best2 is not None:
                blob["w2_rejected"][tier] = best2[1]
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    errs = validate_dec2_blob(blob)
    if errs:
        print("[sweep] dec2 schema errors:", errs[:8])
    _write_json(args.out_json, blob)
    return 0


def run_hybrid_sweep(args) -> int:
    import torch
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    if not args.lib_bf16tc:
        raise SystemExit("[FAIL] --hybrid-sweep requires --lib-bf16tc")
    lib = _load_bf16tc_lib(args.lib_bf16tc)
    rc = lib.opt_mxfp4_bf16tc_init()
    if rc != 0:
        raise SystemExit(f"[FAIL] opt_mxfp4_bf16tc_init rc={rc}")
    ov = _load_decode_overlay(args.overlays_dir)
    ops2 = ov._ops2()
    if ops2 is None:
        raise SystemExit("[FAIL] could not load _dsv4_moe2")
    ctr = ov._counters(device)
    sync = ov._sync(device)
    if ctr is None or sync is None:
        raise SystemExit("[FAIL] dec2 counters/sync unavailable")
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    E, topk, H, NI = args.e, args.topk, args.hidden, args.inter
    if NI != 576 or H != 5120:
        raise SystemExit(f"[FAIL] expects H=5120 NI=576, got H={H} NI={NI}")
    ms = [int(v) for v in args.hybrid_ms.split(",") if v.strip()]
    threshs = [int(v) for v in args.hybrid_threshs.split(",") if v.strip()]
    cold_w13_list = [v.strip() for v in args.cold_w13.split(",") if v.strip()]
    cold_w2_list = [v.strip() for v in args.cold_w2.split(",") if v.strip()]
    profiles = [v.strip() for v in args.profiles.split(",") if v.strip()]
    bm = int(args.hybrid_bm)
    if bm not in (16, 32):
        raise SystemExit(f"[FAIL] --hybrid-bm must be 16 or 32, got {bm}")
    replicas = max(1, int(args.replicas))
    flush = torch.empty(16 * 1024 * 1024, dtype=torch.float32, device=device)
    w1_rep, w2_rep, s1_rep, s2_rep = _alloc_weight_replicas(
        E, H, NI, device, replicas, seed=4242
    )
    dummy = torch.empty(0, dtype=torch.bfloat16, device=device)
    limit = float(args.limit)
    aux = ov._hybrid_stream(device)
    use_conc_possible = aux is not None

    blob = {
        "version": 1,
        "kind": "hybrid_270w",
        "gpu": torch.cuda.get_device_name(0),
        "sm_count": int(torch.cuda.get_device_properties(0).multi_processor_count),
        "rows": [],
        "best": {},
    }
    env_keys = (
        "VLLM_DSV4_MXFP4_TP4_W13_CFG",
        "VLLM_DSV4_MXFP4_TP4_W2_CFG",
        "VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M",
        "VLLM_OPT_TP4_HYBRID_COLD_W13_CFG",
        "VLLM_OPT_TP4_HYBRID_COLD_W2_CFG",
    )
    saved = {k: os.environ.get(k) for k in env_keys}
    try:
        for k in env_keys:
            os.environ.pop(k, None)

        def build_native(M, x, tw_flat, aligned, w1, w2, w1s, w2s,
                         part, mid, out, sum_out, w13_cfg, w13_ks, w2_cfg):
            s_nat, e_nat, npad = aligned
            slots = M * topk

            def fn():
                ops2.gemm(
                    x, w1, w1s, s_nat, e_nat, npad, tw_flat,
                    topk, slots, H, 2 * NI, True, int(w13_cfg), 0, True,
                    limit, 0, ctr, sync, part, mid,
                )
                ops2.gemm(
                    mid, w2, w2s, s_nat, e_nat, npad, tw_flat,
                    topk, slots, NI, H, False, int(w2_cfg), 0, False,
                    0.0, 0, ctr, sync, out, dummy,
                )
                ops.moe_sum(out.view(M, topk, H), sum_out)

            return fn

        for profile in profiles:
            if profile not in ROUTING_ALPHAS:
                raise SystemExit(f"[FAIL] unknown routing profile {profile!r}")
            alpha = ROUTING_ALPHAS[profile]
            prof_off = sum(ord(c) for c in profile) * 17
            for M in ms:
                slots = M * topk
                gen = torch.Generator(device=device).manual_seed(48000 + M)
                x = (torch.randn((M, H), device=device, generator=gen,
                                 dtype=torch.float32) * 0.25
                     ).to(torch.bfloat16).contiguous()
                topk_ids, tw = make_zipf_routing(
                    M, E, topk, device, seed=47000 + M + prof_off,
                    alpha=alpha,
                )
                tw_flat = tw.view(-1).contiguous()
                tid_ptr = topk_ids.data_ptr()
                aligned = moe_align_block_size(
                    topk_ids, 8, E, None, ignore_invalid_experts=True
                )
                mid_buf = torch.empty(
                    (slots, NI), dtype=torch.bfloat16, device=device
                )
                out_buf = torch.empty(
                    (slots, H), dtype=torch.bfloat16, device=device
                )
                sum_buf = torch.empty(
                    (M, H), dtype=torch.bfloat16, device=device
                )
                part_buf = torch.empty(
                    (5 * slots * 2 * NI,), dtype=torch.float32, device=device
                )
                base_w13, base_ks13 = ov._tp4_w13_cfg(M, 0, True)
                base_w13, base_ks13 = int(base_w13), int(base_ks13)
                base_w2 = int(ov._tp4_w2_cfg(M))
                base_part = part_buf[: max(1, base_ks13) * slots * 2 * NI]
                base_fn = build_native(
                    M, x, tw_flat, aligned,
                    w1_rep[0], w2_rep[0], s1_rep[0], s2_rep[0],
                    base_part, mid_buf, out_buf, sum_buf,
                    base_w13, base_ks13, base_w2,
                )
                base_fn()
                torch.cuda.synchronize()
                if not _finite(sum_buf):
                    raise SystemExit(
                        f"[FAIL] hybrid baseline non-finite M={M} {profile}"
                    )
                ref = sum_buf.clone()
                base_graphs = [
                    _capture(build_native(
                        M, x, tw_flat, aligned,
                        w1_rep[i], w2_rep[i], s1_rep[i], s2_rep[i],
                        base_part, mid_buf, out_buf, sum_buf,
                        base_w13, base_ks13, base_w2,
                    ))
                    for i in range(replicas)
                ]
                base_us = _time_cold(
                    base_graphs, flush, args.warmup, args.iters
                )
                del base_graphs
                print(f"\n[hybrid] profile={profile} alpha={alpha} M={M} "
                      f"native={base_us:.2f}us")
                key = f"{profile}:M{M}"
                best = None
                for th in threshs:
                    max_sm = (slots + E * 7) // 8 + 2
                    max_lg_e = min(E, slots // max(th + 1, 1))
                    max_lg = (slots + max_lg_e * (bm - 1)) // bm + 2
                    s_sm = torch.empty(
                        max_sm * 8, dtype=torch.int32, device=device
                    )
                    e_sm = torch.empty(
                        max_sm, dtype=torch.int32, device=device
                    )
                    n_sm = torch.empty(1, dtype=torch.int32, device=device)
                    s_lg = torch.empty(
                        max_lg * bm, dtype=torch.int32, device=device
                    )
                    e_lg = torch.empty(
                        max_lg, dtype=torch.int32, device=device
                    )
                    n_lg = torch.empty(1, dtype=torch.int32, device=device)
                    for cw13 in cold_w13_list:
                        if cw13 not in COLD_W13_MAP:
                            continue
                        w13_cfg, w13_ks = COLD_W13_MAP[cw13]
                        part = part_buf[
                            : max(1, w13_ks) * slots * 2 * NI
                        ]
                        for cw2 in cold_w2_list:
                            if cw2 not in COLD_W2_MAP:
                                continue
                            w2_cfg = COLD_W2_MAP[cw2]
                            for conc in (
                                (0, 1) if use_conc_possible else (0,)
                            ):
                                use_conc = bool(conc) and use_conc_possible

                                def build_hybrid(
                                    w1, w2, w1s_, w2s_,
                                    ev_start=None, ev_done=None,
                                ):
                                    def fn():
                                        cur = torch.cuda.current_stream(device)
                                        rc_a = int(lib.sm80_align_hybrid_tp4(
                                            tid_ptr, int(slots), int(E),
                                            int(th), 8, int(bm),
                                            s_sm.data_ptr(), e_sm.data_ptr(),
                                            n_sm.data_ptr(), s_lg.data_ptr(),
                                            e_lg.data_ptr(), n_lg.data_ptr(),
                                            cur.cuda_stream,
                                        ))
                                        assert rc_a == 0, rc_a
                                        if use_conc:
                                            ev_start.record(cur)
                                        ops2.gemm(
                                            x, w1, w1s_, s_sm, e_sm, n_sm,
                                            tw_flat, topk, slots, H, 2 * NI,
                                            True, int(w13_cfg), 0, True,
                                            limit, 0, ctr, sync, part,
                                            mid_buf,
                                        )
                                        ops2.gemm(
                                            mid_buf, w2, w2s_, s_sm, e_sm,
                                            n_sm, tw_flat, topk, slots, NI, H,
                                            False, int(w2_cfg), 0, False,
                                            0.0, 0, ctr, sync, out_buf, dummy,
                                        )
                                        if use_conc:
                                            with torch.cuda.stream(aux):
                                                aux.wait_event(ev_start)
                                                r1 = int(
                                                    lib.opt_mxfp4_bf16tc_w13_swiglu(
                                                        x.data_ptr(),
                                                        w1.data_ptr(),
                                                        w1s_.data_ptr(),
                                                        mid_buf.data_ptr(),
                                                        s_lg.data_ptr(),
                                                        e_lg.data_ptr(),
                                                        n_lg.data_ptr(),
                                                        int(M), int(2 * NI),
                                                        int(H), int(topk),
                                                        int(bm), int(max_lg),
                                                        int(E), 1, limit,
                                                        aux.cuda_stream,
                                                    )
                                                )
                                                r2 = int(
                                                    lib.opt_mxfp4_bf16tc_w2(
                                                        mid_buf.data_ptr(),
                                                        w2.data_ptr(),
                                                        w2s_.data_ptr(),
                                                        out_buf.data_ptr(),
                                                        s_lg.data_ptr(),
                                                        e_lg.data_ptr(),
                                                        n_lg.data_ptr(),
                                                        tw_flat.data_ptr(),
                                                        int(M), int(H),
                                                        int(NI), int(topk), 1,
                                                        int(bm), int(max_lg),
                                                        int(E), 1,
                                                        aux.cuda_stream,
                                                    )
                                                )
                                                assert r1 == 0 and r2 == 0, (
                                                    r1, r2
                                                )
                                                ev_done.record(aux)
                                            cur.wait_event(ev_done)
                                        else:
                                            r1 = int(
                                                lib.opt_mxfp4_bf16tc_w13_swiglu(
                                                    x.data_ptr(),
                                                    w1.data_ptr(),
                                                    w1s_.data_ptr(),
                                                    mid_buf.data_ptr(),
                                                    s_lg.data_ptr(),
                                                    e_lg.data_ptr(),
                                                    n_lg.data_ptr(), int(M),
                                                    int(2 * NI), int(H),
                                                    int(topk), int(bm),
                                                    int(max_lg), int(E), 1,
                                                    limit, cur.cuda_stream,
                                                )
                                            )
                                            r2 = int(
                                                lib.opt_mxfp4_bf16tc_w2(
                                                    mid_buf.data_ptr(),
                                                    w2.data_ptr(),
                                                    w2s_.data_ptr(),
                                                    out_buf.data_ptr(),
                                                    s_lg.data_ptr(),
                                                    e_lg.data_ptr(),
                                                    n_lg.data_ptr(),
                                                    tw_flat.data_ptr(), int(M),
                                                    int(H), int(NI), int(topk),
                                                    1, int(bm), int(max_lg),
                                                    int(E), 1,
                                                    cur.cuda_stream,
                                                )
                                            )
                                            assert r1 == 0 and r2 == 0, (r1, r2)
                                        ops.moe_sum(
                                            out_buf.view(M, topk, H), sum_buf
                                        )

                                    return fn

                                try:
                                    if use_conc:
                                        ev0 = torch.cuda.Event()
                                        ev1 = torch.cuda.Event()
                                        fn0 = build_hybrid(
                                            w1_rep[0], w2_rep[0],
                                            s1_rep[0], s2_rep[0], ev0, ev1,
                                        )
                                    else:
                                        fn0 = build_hybrid(
                                            w1_rep[0], w2_rep[0],
                                            s1_rep[0], s2_rep[0],
                                        )
                                    fn0()
                                    torch.cuda.synchronize()
                                    if not _finite(sum_buf):
                                        continue
                                    cos = _cos(sum_buf, ref)
                                    max_abs = float(
                                        (sum_buf.float() - ref.float())
                                        .abs().max().item()
                                    )
                                    if (not math.isfinite(cos) or
                                            cos + 1e-12 < MIN_COS_HYBRID):
                                        print(
                                            f"  [rej-cos] {profile} M={M} "
                                            f"th={th} {cw13}/{cw2} "
                                            f"cos={cos:.6f}"
                                        )
                                        continue
                                    graphs = []
                                    for i in range(replicas):
                                        if use_conc:
                                            ev0 = torch.cuda.Event()
                                            ev1 = torch.cuda.Event()
                                            graphs.append(_capture(build_hybrid(
                                                w1_rep[i], w2_rep[i],
                                                s1_rep[i], s2_rep[i],
                                                ev0, ev1,
                                            )))
                                        else:
                                            graphs.append(_capture(build_hybrid(
                                                w1_rep[i], w2_rep[i],
                                                s1_rep[i], s2_rep[i],
                                            )))
                                    us = _time_cold(
                                        graphs, flush, args.warmup,
                                        args.iters,
                                    )
                                    del graphs
                                except Exception as exc:
                                    print(
                                        f"  [err] {profile} M={M} th={th} "
                                        f"{cw13}/{cw2} conc={conc}: {exc}"
                                    )
                                    continue
                                sp = base_us / max(us, 1e-9)
                                row = {
                                    "M": int(M),
                                    "profile": profile,
                                    "alpha": alpha,
                                    "thresh": int(th),
                                    "bm": int(bm),
                                    "cold_w13": cw13,
                                    "cold_w2": cw2,
                                    "concurrent": int(use_conc),
                                    "us": round(us, 2),
                                    "base_us": round(base_us, 2),
                                    "speedup": round(sp, 4),
                                    "cos": round(cos, 6),
                                    "max_abs": round(max_abs, 6),
                                }
                                blob["rows"].append(row)
                                print(
                                    f"  th={th} {cw13}/{cw2} "
                                    f"conc={int(use_conc)} {us:8.2f}us "
                                    f"x{sp:.3f} cos={cos:.6f}"
                                )
                                if best is None or us < best[0]:
                                    best = (us, row)
                if best is not None:
                    blob["best"][key] = best[1]
                    print(f"  -> best {key}: {best[1]}")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    errs = validate_hybrid_blob(blob)
    if errs:
        print("[sweep] hybrid schema errors:", errs[:8])
    _write_json(args.hybrid_out_json, blob)
    return 0


def _load_patcher(path: str):
    spec = importlib.util.spec_from_file_location(
        "patch_tp4_hybrid_moe_roundtrip", path
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_cpu_selftest() -> None:
    import torch

    errors: list[str] = []
    n = [0]

    def check(cond: bool, msg: str) -> None:
        n[0] += 1
        if not cond:
            errors.append(msg)

    check(DEC2_MS == (6, 12, 24, 32, 48, 56, 64, 72), "DEC2_MS mismatch")
    check(HYBRID_MS == (80, 96, 112, 128, 160, 192), "HYBRID_MS mismatch")
    check(HYBRID_THRESHS == (4, 5, 6), "HYBRID_THRESHS mismatch")
    check(COLD_W13_CFGS == ("c11", "c1"), "COLD_W13_CFGS mismatch")
    check(COLD_W2_CFGS == ("c2", "c11", "c12", "c13"),
          "COLD_W2_CFGS mismatch")
    check(W13_CANDIDATES == (1, 2, 4, 10, 11, 13),
          "W13_CANDIDATES mismatch")
    check(W2_CANDIDATES == (2, 4, 5, 11, 12, 13),
          "W2_CANDIDATES mismatch")
    check(W13_CFG_KS == {1: 2, 2: 4, 4: 4, 10: 4, 11: 5, 13: 1},
          "W13_CFG_KS mismatch")
    check(COLD_W13_MAP == {"c1": (1, 2), "c11": (11, 5), "c13": (13, 1)},
          "COLD_W13_MAP mismatch")
    check(COLD_W2_MAP == {"c2": 2, "c4": 4, "c5": 5, "c11": 11,
                          "c12": 12, "c13": 13},
          "COLD_W2_MAP mismatch")
    check(abs(MIN_COS_HYBRID - 0.9995) < 1e-12, "MIN_COS_HYBRID mismatch")
    check("count" in ROUTING_ALPHAS and "code" in ROUTING_ALPHAS,
          "routing profiles missing")
    check(ROUTING_ALPHAS["count"] > ROUTING_ALPHAS["code"],
          "count profile must be more concentrated than code")

    # Zipf routing generator on CPU.
    ids, tw = make_zipf_routing(32, 384, 6, torch.device("cpu"),
                                seed=47032, alpha=1.1)
    check(tuple(ids.shape) == (32, 6) and ids.dtype == torch.int32,
          f"zipf ids shape/dtype wrong: {ids.shape} {ids.dtype}")
    check(bool(ids.is_contiguous()) and bool(tw.is_contiguous()),
          "zipf outputs must be contiguous")
    check(tuple(tw.shape) == (32, 6) and tw.dtype == torch.float32,
          "zipf tw shape/dtype wrong")
    check(int(ids.min().item()) >= 0 and int(ids.max().item()) < 384,
          "zipf ids out of range")
    check(bool((tw > 0).all().item()) and
          float((tw.sum(dim=1) - 1.0).abs().max().item()) < 1e-5,
          "zipf weights not normalized positive")
    uniq = [len(set(row.tolist())) for row in ids]
    check(all(u == 6 for u in uniq), "zipf ids per row must be unique")
    ids2, tw2 = make_zipf_routing(32, 384, 6, torch.device("cpu"),
                                 seed=47032, alpha=1.1)
    check(bool(torch.equal(ids, ids2)) and bool(torch.equal(tw, tw2)),
          "zipf generator must be deterministic for same seed")
    ids3, _ = make_zipf_routing(32, 384, 6, torch.device("cpu"),
                                seed=47033, alpha=1.1)
    check(not bool(torch.equal(ids, ids3)),
          "zipf generator must vary with seed")

    # Skewness ordering on a large batch.
    ids_hi, _ = make_zipf_routing(128, 384, 6, torch.device("cpu"),
                                  seed=1, alpha=ROUTING_ALPHAS["count"])
    ids_lo, _ = make_zipf_routing(128, 384, 6, torch.device("cpu"),
                                  seed=1, alpha=ROUTING_ALPHAS["code"])
    c_hi = torch.bincount(ids_hi.view(-1), minlength=384)
    c_lo = torch.bincount(ids_lo.view(-1), minlength=384)
    check(int(c_hi.max().item()) > int(c_lo.max().item()),
          "count (high alpha) routing must concentrate more than code")

    # Dec2 schema validation.
    good_dec2 = {
        "version": 1,
        "kind": "dec2_270w",
        "gpu": "cpu",
        "sm_count": 122,
        "w13": {
            "M6": {"cfg": 11, "part_ks": 5, "base_cfg": 11, "base_ks": 5,
                   "base_us": 10.0, "best_us": 9.0, "speedup": 1.1111,
                   "cos": 0.99999, "max_abs": 0.01},
            "M24": {"cfg": 13, "part_ks": 1, "base_cfg": 11, "base_ks": 5,
                    "base_us": 12.0, "best_us": 10.0, "speedup": 1.2,
                    "cos": 0.99999, "max_abs": 0.02},
        },
        "w2": {
            "M6": {"cfg": 13, "base_cfg": 11, "base_us": 6.0,
                   "best_us": 5.0, "speedup": 1.2, "cos": 0.99999,
                   "max_abs": 0.01},
        },
        "w13_rejected": {},
        "w2_rejected": {},
    }
    check(validate_dec2_blob(good_dec2) == [],
          f"valid dec2 blob rejected: {validate_dec2_blob(good_dec2)}")
    bad = json.loads(json.dumps(good_dec2))
    bad["w13"]["M6"]["part_ks"] = 2
    check(len(validate_dec2_blob(bad)) > 0, "w13 part_ks mismatch not caught")
    bad = json.loads(json.dumps(good_dec2))
    bad["w2"]["M6"]["cfg"] = 99
    check(len(validate_dec2_blob(bad)) > 0, "bad w2 cfg not caught")
    bad = json.loads(json.dumps(good_dec2))
    bad["w13"]["M6"]["cos"] = 0.5
    check(len(validate_dec2_blob(bad)) > 0, "low dec2 cos not caught")
    bad = json.loads(json.dumps(good_dec2))
    bad["w13"]["M6"]["speedup"] = 0.9
    check(len(validate_dec2_blob(bad)) > 0, "low dec2 speedup not caught")
    bad = json.loads(json.dumps(good_dec2))
    bad["kind"] = "hybrid_270w"
    check(len(validate_dec2_blob(bad)) > 0, "bad dec2 kind not caught")

    # Hybrid schema validation.
    good_row = {
        "M": 128, "profile": "count", "alpha": 1.5, "thresh": 5, "bm": 16,
        "cold_w13": "c11", "cold_w2": "c12", "concurrent": 1,
        "us": 2500.0, "base_us": 2800.0, "speedup": 1.12,
        "cos": 0.99999, "max_abs": 0.01,
    }
    good_hybrid = {
        "version": 1, "kind": "hybrid_270w", "gpu": "cpu", "sm_count": 122,
        "rows": [good_row], "best": {"count:M128": good_row},
    }
    check(validate_hybrid_blob(good_hybrid) == [],
          f"valid hybrid blob rejected: {validate_hybrid_blob(good_hybrid)}")
    bad = json.loads(json.dumps(good_hybrid))
    bad["rows"][0]["cos"] = 0.9
    check(len(validate_hybrid_blob(bad)) > 0, "low hybrid cos not caught")
    bad = json.loads(json.dumps(good_hybrid))
    bad["rows"][0]["profile"] = "bogus"
    check(len(validate_hybrid_blob(bad)) > 0, "bad hybrid profile not caught")
    bad = json.loads(json.dumps(good_hybrid))
    bad["version"] = 2
    check(len(validate_hybrid_blob(bad)) > 0, "bad hybrid version not caught")

    # Table export/parsing roundtrip with patch_tp4_hybrid_moe.py.
    try:
        patcher = _load_patcher(DEFAULT_PATCHER)
        clean, warns = patcher.sanitize_dec2_table(good_dec2)
        check(clean == {"w13": {6: 11, 24: 13}, "w2": {6: 13}} and not warns,
              f"patcher roundtrip sanitize mismatch: {clean} {warns}")
        with tempfile.TemporaryDirectory(prefix="w090_moe_rt_") as td:
            blob_path = os.path.join(td, "dec2.json")
            with open(blob_path, "w", encoding="utf-8") as f:
                json.dump(good_dec2, f)
            with open(blob_path, "r", encoding="utf-8") as f:
                parsed = json.load(f)
            clean2, warns2 = patcher.sanitize_dec2_table(parsed)
            check(clean2 == clean and not warns2,
                  "dec2 JSON file roundtrip failed")
            overlay_src = os.path.join(
                DEFAULT_OVERLAYS, "dsv4_mxfp4_decode.py"
            )
            check(os.path.isfile(overlay_src),
                  f"overlay source missing: {overlay_src}")
            if os.path.isfile(overlay_src):
                text = open(overlay_src, encoding="utf-8").read()
                r13, _ = patcher.revert_dec2_270w_w13_block(text)
                if r13 is not None:
                    text = r13
                r2, _ = patcher.revert_dec2_270w_w2_block(text)
                if r2 is not None:
                    text = r2
                p13, s13 = patcher.apply_dec2_270w_w13_block(
                    text, patcher.render_dec2_270w_w13_block(clean2["w13"])
                )
                check(s13 == "apply" and p13 is not None,
                      "roundtrip apply W13 failed")
                p2, s2 = patcher.apply_dec2_270w_w2_block(
                    p13 if p13 is not None else text,
                    patcher.render_dec2_270w_w2_block(clean2["w2"]),
                )
                check(s2 == "apply" and p2 is not None,
                      "roundtrip apply W2 failed")
                if p2 is not None:
                    check(patcher.BEGIN_DEC2_W13 in p2 and
                          patcher.END_DEC2_W13 in p2 and
                          patcher.BEGIN_DEC2_W2 in p2 and
                          patcher.END_DEC2_W2 in p2,
                          "roundtrip markers missing")
                    check("(6, 11, 5)" in p2 and "(6, 13)" in p2,
                          "roundtrip table values missing")
                    rt_path = os.path.join(td, "dsv4_mxfp4_decode.py")
                    with open(rt_path, "w", encoding="utf-8") as f:
                        f.write(p2)
                    import py_compile
                    py_compile.compile(
                        rt_path, cfile=os.path.join(td, "rt.pyc"),
                        doraise=True,
                    )
                    check(True, "roundtrip patched overlay py_compile ok")
    except Exception as exc:
        check(False, f"patcher roundtrip test failed: {exc}")

    # CLI flags + defaults.
    script_src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(script_src)
    main_fn = next((node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "main"),
                   None)
    check(main_fn is not None, "main() not found")
    flags = set()
    defaults = {}
    if main_fn is not None:
        for node in ast.walk(main_fn):
            if (isinstance(node, ast.Call) and
                    isinstance(node.func, ast.Attribute) and
                    node.func.attr == "add_argument" and node.args and
                    isinstance(node.args[0], ast.Constant) and
                    isinstance(node.args[0].value, str)):
                flag = node.args[0].value
                flags.add(flag)
                kw = {k.arg: k.value for k in node.keywords}
                if "default" in kw:
                    if isinstance(kw["default"], ast.Constant):
                        defaults[flag] = kw["default"].value
                    elif isinstance(kw["default"], ast.Name):
                        defaults[flag] = globals().get(kw["default"].id)
    for flag in ("--cpu-selftest", "--hybrid-sweep", "--dec2-sweep",
                 "--overlays-dir", "--lib-bf16tc", "--replicas",
                 "--warmup", "--iters", "--out-json",
                 "--hybrid-out-json", "--dec2-ms", "--hybrid-ms",
                 "--profiles"):
        check(flag in flags, f"main() missing flag {flag}")
    check(defaults.get("--replicas") == 3,
          "main() --replicas default must be 3")
    check(defaults.get("--warmup") == 5,
          "main() --warmup default must be 5")
    check(defaults.get("--iters") == 20,
          "main() --iters default must be 20")
    check(defaults.get("--profiles") == DEFAULT_PROFILES,
          "main() --profiles default mismatch")
    check(defaults.get("--e") == E_DEFAULT and
          defaults.get("--topk") == TOPK_DEFAULT and
          defaults.get("--hidden") == H_DEFAULT and
          defaults.get("--inter") == NI_DEFAULT,
          "main() model dimension defaults mismatch")
    # Patcher must expose --dec2-table-json.
    if os.path.isfile(DEFAULT_PATCHER):
        ptxt = Path(DEFAULT_PATCHER).read_text(encoding="utf-8")
        check("\"--dec2-table-json\"" in ptxt,
              "patch_tp4_hybrid_moe.py missing --dec2-table-json")

    if errors:
        print("[cpu-selftest] FAIL")
        for e in errors:
            print("  -", e)
        raise SystemExit(1)
    print(f"[cpu-selftest] PASS ({n[0]} checks)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu-selftest", action="store_true")
    ap.add_argument("--hybrid-sweep", action="store_true")
    ap.add_argument("--dec2-sweep", action="store_true")
    ap.add_argument("--overlays-dir", default=DEFAULT_OVERLAYS)
    ap.add_argument("--lib-bf16tc", default=None)
    ap.add_argument("--out-json", default="tp4_moe_270w_dec2.json")
    ap.add_argument("--hybrid-out-json", default="tp4_moe_270w_hybrid.json")
    ap.add_argument("--e", type=int, default=E_DEFAULT)
    ap.add_argument("--topk", type=int, default=TOPK_DEFAULT)
    ap.add_argument("--hidden", type=int, default=H_DEFAULT)
    ap.add_argument("--inter", type=int, default=NI_DEFAULT)
    ap.add_argument("--limit", type=float, default=10.0)
    ap.add_argument("--dec2-ms", default=",".join(str(x) for x in DEC2_MS))
    ap.add_argument("--w13-cfgs", default=",".join(str(x) for x in W13_CANDIDATES))
    ap.add_argument("--w2-cfgs", default=",".join(str(x) for x in W2_CANDIDATES))
    ap.add_argument("--hybrid-ms", default=",".join(str(x) for x in HYBRID_MS))
    ap.add_argument("--hybrid-threshs",
                    default=",".join(str(x) for x in HYBRID_THRESHS))
    ap.add_argument("--cold-w13", default=",".join(COLD_W13_CFGS))
    ap.add_argument("--cold-w2", default=",".join(COLD_W2_CFGS))
    ap.add_argument("--hybrid-bm", type=int, default=16, choices=(16, 32))
    ap.add_argument("--profiles", default=DEFAULT_PROFILES)
    ap.add_argument("--replicas", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--min-speedup", type=float, default=MIN_SPEEDUP)
    args = ap.parse_args()
    if args.cpu_selftest:
        run_cpu_selftest()
        return 0
    if not args.hybrid_sweep and not args.dec2_sweep:
        ap.error("select at least one of --hybrid-sweep / --dec2-sweep or --cpu-selftest")
    if args.dec2_sweep:
        run_dec2_sweep(args)
    if args.hybrid_sweep:
        run_hybrid_sweep(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
