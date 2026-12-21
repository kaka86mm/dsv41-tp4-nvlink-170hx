#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track W2: GPU-0 cold-L2 CUDA-Graph sweep of wide split-K configs for TP=4
dense MXFP8 GEMMs at M = 65..192.

The stock `_T.SPLITK_WIDE_TIERS` table was tuned on 108-SM GA100 and exhibits
wave-tail cliffs on 122-SM CMP 170HX (for example `(5120, 1792)` at M=192
selects `(84, S=6)` = 168 CTAs = 1.38 waves).  This script sweeps all six
compiled `splitk_wide` config ids (`82, 84, 122, 124, 162, 164`) over
`S in (1, 2, 3, 4, 5, 6, 8, 10)` for:

  * normal `ops.splitk_wide`: (5120,1792), (1280,8192), (2048,5120),
    (6144,6400), (576,5120)
  * split `ops.splitk_wide_split`: (1280,12288), size_n0=8192, size_n1=4096
    (falls back to `ops.splitk_wide` if the split op is absent)
  * SwiGLU `ops.splitk_wide_swiglu`: (5120,1152), limit=7.0, S >= 2

Measurement is cold-L2 CUDA Graph replay with `--replicas` distinct weight /
scale copies rotated across replays, timed with CUDA events (median us/call).
Accuracy is checked against the stock `select(M, K, N, sm_count)` baseline
(`cos >= 0.99998`, finite outputs).  A cell is accepted only when
`speedup >= --min-speedup` (default 1.015).  The emitted JSON is consumed by
`patch_dense_splitk_wide.py --table-json`.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_OVERLAYS = str((HERE.parent / "overlays-1214").resolve())

WIDE_MS = (72, 80, 96, 112, 128, 144, 160, 176, 192)
NORMAL_SHAPES = (
    (5120, 1792),
    (1280, 8192),
    (2048, 5120),
    (6144, 6400),
    (576, 5120),
)
SPLIT_SHAPE = (1280, 12288)
SPLIT_N0 = 8192
SPLIT_N1 = 4096
SWIGLU_SHAPE = (5120, 1152)
SWIGLU_LIMIT = 7.0

CANDIDATE_CFGS = (82, 84, 122, 124, 162, 164)
CANDIDATE_SPLITS = (1, 2, 3, 4, 5, 6, 8, 10)
SCRATCH_FLOATS_DEFAULT = 6553600
MIN_COS = 0.99998
MIN_SPEEDUP = 1.015


def tier_name(M: int) -> str:
    return f"M{int(M)}"


def tier_for_m(M: int, tiers=WIDE_MS):
    for t in tiers:
        if M <= t:
            return int(t)
    return None


def scratch_fits(split: int, M: int, N: int, scratch_floats: int) -> bool:
    """Match the overlay's wide split-K workspace precondition."""
    if int(split) <= 1:
        return True
    return int(split) * int(M) * int(N) <= int(scratch_floats)


def filter_candidates(cfgs, splits, M: int, N: int, scratch_floats: int,
                      swiglu: bool = False):
    out = []
    for cfg in cfgs:
        for s in splits:
            if swiglu and int(s) < 2:
                continue
            if not scratch_fits(int(s), M, N, scratch_floats):
                continue
            out.append((int(cfg), int(s)))
    return out


def candidate_pairs(section: str, M: int, scratch_floats: int,
                    cfgs=CANDIDATE_CFGS, splits=CANDIDATE_SPLITS):
    if section == "normal":
        return [(k, n, filter_candidates(cfgs, splits, M, n, scratch_floats))
                for k, n in NORMAL_SHAPES]
    if section == "split":
        k, n = SPLIT_SHAPE
        return [(k, n, filter_candidates(cfgs, splits, M, n, scratch_floats))]
    if section == "swiglu":
        k, n = SWIGLU_SHAPE
        return [(k, n, filter_candidates(cfgs, splits, M, n, scratch_floats,
                                         swiglu=True))]
    raise ValueError(section)


def validate_blob(blob: dict) -> list[str]:
    errs: list[str] = []
    if not isinstance(blob, dict):
        return ["blob is not a dict"]
    if blob.get("version") != 1:
        errs.append("version != 1")
    if blob.get("kind") != "splitk_wide":
        errs.append("kind != splitk_wide")
    for sec in ("normal", "split", "swiglu"):
        data = blob.get(sec)
        if not isinstance(data, dict):
            errs.append(f"missing section {sec}")
            continue
        for tier, cells in data.items():
            ts = str(tier)
            if ts.startswith("M"):
                ts = ts[1:]
            if not ts.isdigit():
                errs.append(f"{sec}.{tier} bad tier key")
                continue
            if not isinstance(cells, dict) or not cells:
                errs.append(f"{sec}.{tier} empty")
                continue
            for key, row in cells.items():
                if not re.match(r"^\d+,\d+$", str(key)):
                    errs.append(f"{sec}.{tier}.{key} bad shape key")
                    continue
                if not isinstance(row, dict):
                    errs.append(f"{sec}.{tier}.{key} not dict")
                    continue
                cfg = row.get("cfg")
                split = row.get("split")
                if not isinstance(cfg, int) or cfg not in CANDIDATE_CFGS:
                    errs.append(f"{sec}.{tier}.{key} invalid cfg {cfg!r}")
                if not isinstance(split, int) or split not in CANDIDATE_SPLITS:
                    errs.append(f"{sec}.{tier}.{key} invalid split {split!r}")
                elif sec == "swiglu" and split < 2:
                    errs.append(f"{sec}.{tier}.{key} swiglu split < 2")
                for fld in ("base_cfg", "base_split"):
                    if not isinstance(row.get(fld), int):
                        errs.append(f"{sec}.{tier}.{key} {fld} not int")
                for fld in ("base_us", "best_us"):
                    try:
                        v = float(row.get(fld))
                    except Exception:
                        errs.append(f"{sec}.{tier}.{key} {fld} not float")
                        continue
                    if not math.isfinite(v) or v <= 0.0:
                        errs.append(f"{sec}.{tier}.{key} {fld} not finite > 0")
                try:
                    sp = float(row.get("speedup", 0.0))
                except Exception:
                    sp = 0.0
                if not math.isfinite(sp) or sp + 1e-9 < MIN_SPEEDUP:
                    errs.append(f"{sec}.{tier}.{key} speedup < {MIN_SPEEDUP}")
                try:
                    cos = float(row.get("cos", 0.0))
                except Exception:
                    cos = 0.0
                if not math.isfinite(cos) or cos + 1e-12 < MIN_COS:
                    errs.append(f"{sec}.{tier}.{key} cos < {MIN_COS}")
    return errs


def lookup_row(blob: dict, section: str, M: int, K: int, N: int):
    """First tier t >= M in `section` that contains (K, N); mirrors patcher."""
    data = (blob or {}).get(section) or {}
    tiers = []
    for ts in data:
        s = str(ts)
        if s.startswith("M"):
            s = s[1:]
        if s.isdigit():
            tiers.append((int(s), ts))
    for t, ts in sorted(tiers):
        if M <= t:
            cells = data.get(ts) or {}
            row = cells.get(f"{K},{N}")
            if row is not None:
                return row
    return None


def _load_overlay(overlays_dir: str):
    path = os.path.join(overlays_dir, "dsv41_dense_mxfp8.py")
    try:
        from vllm.model_executor.kernels.linear.mxfp8 import (
            dsv41_dense_mxfp8 as mod,
        )
        return mod
    except Exception:
        if overlays_dir not in sys.path:
            sys.path.insert(0, overlays_dir)
        spec = importlib.util.spec_from_file_location(
            "dsv41_dense_mxfp8_wide_sweep", path
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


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


class _FakeLayer:
    def __init__(self, w, s, k, n):
        self.weight = w
        self.weight_scale = s
        self.input_size_per_partition = k
        self.output_size_per_partition = n
        self._dense_mxfp8_ok = True
        self.bias = None
        self.gather_output = False


def _make_mxfp8_weights(K: int, N: int, device, seed: int):
    import torch
    g = torch.Generator(device=device).manual_seed(seed)
    w = (
        torch.randint(0, 120, (K // 16, N * 4 * 4), dtype=torch.uint8,
                      device=device, generator=g)
        .view(torch.int32)
        .reshape(K // 16, N * 4)
        .contiguous()
    )
    sc = torch.randint(118, 129, (K // 32, N),
                       dtype=torch.uint8, device=device, generator=g)
    return w, sc


def run_gpu_sweep(args) -> int:
    import torch
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    mod = _load_overlay(args.overlays_dir)
    ops = mod._ops()
    if not hasattr(ops, "splitk_wide"):
        raise SystemExit("[FAIL] missing splitk_wide op")
    scr = mod.scratch(device)
    part4 = scr[2] if scr is not None and len(scr) > 2 else torch.empty(
        max(int(getattr(mod._T, "SCRATCH_FLOATS", SCRATCH_FLOATS_DEFAULT)), 1),
        dtype=torch.float32, device=device,
    )
    scratch_floats = int(
        getattr(mod._T, "SCRATCH_FLOATS", part4.numel())
    )
    flush = torch.empty(16 * 1024 * 1024, dtype=torch.float32, device=device)

    blob = {
        "version": 1,
        "kind": "splitk_wide",
        "gpu": torch.cuda.get_device_name(0),
        "sm_count": int(torch.cuda.get_device_properties(0).multi_processor_count),
        "normal": {},
        "split": {},
        "swiglu": {},
    }
    keys = (
        "VLLM_DSV41_DENSE_MXFP8_DECODE",
        "VLLM_OPT_TP4_SPLITK_WIDE",
        "VLLM_OPT_DENSE_HDLAB_SEL",
    )
    saved = {k: os.environ.get(k) for k in keys}
    try:
        os.environ["VLLM_DSV41_DENSE_MXFP8_DECODE"] = "1"
        os.environ["VLLM_OPT_TP4_SPLITK_WIDE"] = "0"  # force stock select()
        os.environ["VLLM_OPT_DENSE_HDLAB_SEL"] = "0"
        # Stabilize GPU clocks before timing.
        _wu = torch.randn((2048, 2048), dtype=torch.bfloat16, device=device)
        for _ in range(40):
            _ = _wu @ _wu
        torch.cuda.synchronize()
        del _wu
        print(f"[sweep] GPU0={blob['gpu']} sm_count={blob['sm_count']} "
              f"scratch_floats={scratch_floats}")

        ms = tuple(int(x) for x in args.ms.split(",") if x.strip()) \
            if args.ms else WIDE_MS
        cfgs = tuple(int(x) for x in args.cfgs.split(",") if x.strip()) \
            if args.cfgs else CANDIDATE_CFGS
        splits = tuple(int(x) for x in args.splits.split(",") if x.strip()) \
            if args.splits else CANDIDATE_SPLITS
        replicas = max(1, int(args.replicas))
        sections = tuple(s.strip() for s in args.sections.split(",") if s.strip())

        def measure_section(sec: str, K: int, N: int, is_swiglu: bool,
                            is_split: bool):
            w, sc = _make_mxfp8_weights(K, N, device, K * 131 + N)
            w_rep = [w] + [w.clone() for _ in range(replicas - 1)]
            sc_rep = [sc] + [sc.clone() for _ in range(replicas - 1)]
            has_split_op = hasattr(ops, "splitk_wide_split")
            use_split_op = is_split and has_split_op
            for M in ms:
                x = (torch.randn((M, K), device=device,
                                 generator=torch.Generator(device=device)
                                 .manual_seed(M * 97 + K)) * 0.1
                     ).to(torch.bfloat16).contiguous()
                sm = blob["sm_count"]
                sel = mod.select(M, K, N, sm)
                if sel is None or sel[0] != "splitk_wide":
                    print(f"  [skip] {sec} {K}x{N} M={M}: stock select={sel}")
                    continue
                _, base_cfg, base_split = sel
                base_cfg, base_split = int(base_cfg), int(base_split)

                # Baseline stock op and reference output (on replica 0).
                if use_split_op:
                    base_o0 = torch.empty((M, SPLIT_N0), dtype=torch.bfloat16,
                                          device=device)
                    base_o1 = torch.empty((M, SPLIT_N1), dtype=torch.bfloat16,
                                          device=device)

                    def base_launch(wb, sb):
                        return ops.splitk_wide_split(
                            x, wb, sb, base_o0, base_o1, part4,
                            base_cfg, base_split)
                else:
                    base_o = torch.empty((M, N), dtype=torch.bfloat16,
                                         device=device)

                    def base_launch(wb, sb):
                        return ops.splitk_wide(
                            x, wb, sb, base_o, part4, base_cfg, base_split)

                rc = base_launch(w_rep[0], sc_rep[0])
                if rc not in (None, 0):
                    print(f"  [skip] {sec} {K}x{N} M={M}: baseline rc={rc}")
                    continue
                torch.cuda.synchronize()
                if use_split_op:
                    refs = (base_o0.clone(), base_o1.clone())
                    if not (_finite(refs[0]) and _finite(refs[1])):
                        continue
                else:
                    refs = (base_o.clone(),)
                    if not _finite(refs[0]):
                        continue
                base_graphs = [
                    _capture(lambda wb=wb, sb=sb: base_launch(wb, sb))
                    for wb, sb in zip(w_rep, sc_rep)
                ]
                base_us = _time_cold(base_graphs, flush, args.warmup, args.iters)
                del base_graphs

                pairs = filter_candidates(
                    cfgs, splits, M, N, scratch_floats, swiglu=is_swiglu
                )
                best = None
                best_us_raw = None
                for cfg, S in pairs:
                    if use_split_op:
                        o0 = torch.empty((M, SPLIT_N0), dtype=torch.bfloat16,
                                         device=device)
                        o1 = torch.empty((M, SPLIT_N1), dtype=torch.bfloat16,
                                         device=device)

                        def launch(wb, sb, cfg=cfg, S=S, o0=o0, o1=o1):
                            return ops.splitk_wide_split(
                                x, wb, sb, o0, o1, part4, cfg, S)
                    else:
                        o = torch.empty((M, N), dtype=torch.bfloat16,
                                        device=device)

                        def launch(wb, sb, cfg=cfg, S=S, o=o):
                            return ops.splitk_wide(
                                x, wb, sb, o, part4, cfg, S)
                    try:
                        rc = launch(w_rep[0], sc_rep[0])
                        if rc not in (None, 0):
                            continue
                        torch.cuda.synchronize()
                        if use_split_op:
                            if not (_finite(o0) and _finite(o1)):
                                continue
                            cs = [min(_cos(o0, refs[0]), _cos(o1, refs[1]))]
                        else:
                            if not _finite(o):
                                continue
                            if is_split:
                                # fallback path: compare both halves of the full buffer
                                cs = [min(_cos(o[:, :SPLIT_N0], refs[0][:, :SPLIT_N0]),
                                          _cos(o[:, SPLIT_N0:], refs[0][:, SPLIT_N0:]))]
                            else:
                                cs = [_cos(o, refs[0])]
                        cos = float(min(cs))
                        if not math.isfinite(cos) or cos + 1e-12 < MIN_COS:
                            continue
                        graphs = [
                            _capture(
                                lambda wb=wb, sb=sb, launch=launch: launch(wb, sb)
                            )
                            for wb, sb in zip(w_rep, sc_rep)
                        ]
                        us = _time_cold(graphs, flush, args.warmup, args.iters)
                        del graphs
                    except Exception as exc:
                        print(f"  [err] {sec} {K}x{N} M={M} cfg={cfg} "
                              f"S={S}: {type(exc).__name__}: {exc}")
                        continue
                    speedup = base_us / max(us, 1e-9)
                    row = {
                        "cfg": int(cfg),
                        "split": int(S),
                        "base_cfg": base_cfg,
                        "base_split": base_split,
                        "base_us": round(base_us, 3),
                        "best_us": round(us, 3),
                        "speedup": round(speedup, 4),
                        "cos": round(cos, 6),
                    }
                    if best_us_raw is None or us < best_us_raw:
                        best_us_raw = us
                        best = row
                tier = tier_name(M)
                if best is not None and best["speedup"] + 1e-9 >= args.min_speedup:
                    blob[sec].setdefault(tier, {})[f"{K},{N}"] = best
                    print(f"  [win] {sec:6s} {K:5d}x{N:<5d} M={M:3d} "
                          f"cfg={best['cfg']:3d} S={best['split']:2d} "
                          f"{best['best_us']:7.2f}us vs {best['base_us']:7.2f}us "
                          f"x{best['speedup']:.3f} cos={best['cos']:.6f}")
                else:
                    blob.setdefault(f"{sec}_rejected", {}).setdefault(tier, {})[
                        f"{K},{N}"] = best or {"cfg": None, "note": "none valid"}
                    print(f"  [rej] {sec:6s} {K:5d}x{N:<5d} M={M:3d} best={best}")

        if "normal" in sections:
            for K, N in NORMAL_SHAPES:
                measure_section("normal", K, N, False, False)
        if "split" in sections:
            K, N = SPLIT_SHAPE
            measure_section("split", K, N, False, True)
        if "swiglu" in sections:
            K, N = SWIGLU_SHAPE
            w, sc = _make_mxfp8_weights(K, N, device, 7777)
            w_rep = [w] + [w.clone() for _ in range(replicas - 1)]
            sc_rep = [sc] + [sc.clone() for _ in range(replicas - 1)]
            for M in ms:
                x = (torch.randn((M, K), device=device,
                                 generator=torch.Generator(device=device)
                                 .manual_seed(M * 101 + K)) * 0.1
                     ).to(torch.bfloat16).contiguous()
                sm = blob["sm_count"]
                sel = mod.select(M, K, N, sm)
                if sel is None or sel[0] != "splitk_wide":
                    print(f"  [skip] swiglu M={M}: stock select={sel}")
                    continue
                _, base_cfg, base_split = sel
                base_cfg, base_split = int(base_cfg), int(base_split)
                out_shape = (M, N // 2)
                base_o = torch.empty(out_shape, dtype=torch.bfloat16,
                                     device=device)

                def base_sw(wb, sb):
                    return ops.splitk_wide_swiglu(
                        x, wb, sb, base_o, part4, base_cfg, base_split,
                        float(SWIGLU_LIMIT))

                try:
                    rc = base_sw(w_rep[0], sc_rep[0])
                    if rc not in (None, 0):
                        continue
                    torch.cuda.synchronize()
                    if not _finite(base_o):
                        continue
                    ref = base_o.clone()
                    base_graphs = [
                        _capture(lambda wb=wb, sb=sb: base_sw(wb, sb))
                        for wb, sb in zip(w_rep, sc_rep)
                    ]
                    base_us = _time_cold(
                        base_graphs, flush, args.warmup, args.iters)
                    del base_graphs
                except Exception as exc:
                    print(f"  [err] swiglu baseline M={M}: {exc}")
                    continue
                best = None
                best_us_raw = None
                for cfg, S in filter_candidates(
                    cfgs, splits, M, N, scratch_floats, swiglu=True
                ):
                    o = torch.empty(out_shape, dtype=torch.bfloat16,
                                    device=device)

                    def launch(wb, sb, cfg=cfg, S=S, o=o):
                        return ops.splitk_wide_swiglu(
                            x, wb, sb, o, part4, cfg, S,
                            float(SWIGLU_LIMIT))
                    try:
                        rc = launch(w_rep[0], sc_rep[0])
                        if rc not in (None, 0):
                            continue
                        torch.cuda.synchronize()
                        if not _finite(o):
                            continue
                        cos = _cos(o, ref)
                        if not math.isfinite(cos) or cos + 1e-12 < MIN_COS:
                            continue
                        graphs = [
                            _capture(
                                lambda wb=wb, sb=sb, launch=launch: launch(wb, sb)
                            )
                            for wb, sb in zip(w_rep, sc_rep)
                        ]
                        us = _time_cold(graphs, flush, args.warmup, args.iters)
                        del graphs
                    except Exception as exc:
                        print(f"  [err] swiglu M={M} cfg={cfg} S={S}: "
                              f"{type(exc).__name__}: {exc}")
                        continue
                    speedup = base_us / max(us, 1e-9)
                    row = {
                        "cfg": int(cfg),
                        "split": int(S),
                        "base_cfg": base_cfg,
                        "base_split": base_split,
                        "base_us": round(base_us, 3),
                        "best_us": round(us, 3),
                        "speedup": round(speedup, 4),
                        "cos": round(cos, 6),
                    }
                    if best_us_raw is None or us < best_us_raw:
                        best_us_raw = us
                        best = row
                tier = tier_name(M)
                if best is not None and best["speedup"] + 1e-9 >= args.min_speedup:
                    blob["swiglu"].setdefault(tier, {})[f"{K},{N}"] = best
                    print(f"  [win] swiglu {K:5d}x{N:<5d} M={M:3d} "
                          f"cfg={best['cfg']:3d} S={best['split']:2d} "
                          f"{best['best_us']:7.2f}us vs {best['base_us']:7.2f}us "
                          f"x{best['speedup']:.3f} cos={best['cos']:.6f}")
                else:
                    blob.setdefault("swiglu_rejected", {}).setdefault(tier, {})[
                        f"{K},{N}"] = best or {"cfg": None, "note": "none valid"}
                    print(f"  [rej] swiglu M={M:3d} best={best}")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    errs = validate_blob(blob)
    if errs:
        print("[sweep] schema errors:", errs[:8])
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(blob, f, indent=2, sort_keys=True)
    print(f"[sweep] wrote {args.out_json}")
    return 0


def run_cpu_selftest() -> None:
    errors: list[str] = []
    n = [0]

    def check(cond: bool, msg: str) -> None:
        n[0] += 1
        if not cond:
            errors.append(msg)

    check(WIDE_MS == (72, 80, 96, 112, 128, 144, 160, 176, 192),
          "WIDE_MS mismatch")
    check(CANDIDATE_CFGS == (82, 84, 122, 124, 162, 164),
          "CANDIDATE_CFGS mismatch")
    check(CANDIDATE_SPLITS == (1, 2, 3, 4, 5, 6, 8, 10),
          "CANDIDATE_SPLITS mismatch")
    check(NORMAL_SHAPES == ((5120, 1792), (1280, 8192), (2048, 5120),
                            (6144, 6400), (576, 5120)),
          "normal shapes mismatch")
    check((SPLIT_SHAPE, SPLIT_N0, SPLIT_N1) == ((1280, 12288), 8192, 4096),
          "split shape/partition mismatch")
    check(SWIGLU_SHAPE == (5120, 1152) and SWIGLU_LIMIT == 7.0,
          "swiglu shape/limit mismatch")
    check(abs(MIN_COS - 0.99998) < 1e-12, "MIN_COS mismatch")
    check(abs(MIN_SPEEDUP - 1.015) < 1e-12, "MIN_SPEEDUP mismatch")

    # Scratch guard: S*M*N <= 6,553,600 (S=1 always allowed).
    sf = SCRATCH_FLOATS_DEFAULT
    check(scratch_fits(1, 192, 384000, sf), "S=1 must always bypass scratch guard")
    check(scratch_fits(2, 192, 12288, sf), "2*192*12288 should fit")
    check(not scratch_fits(3, 192, 12288, sf), "3*192*12288 must not fit")
    check(scratch_fits(5, 192, 6400, sf), "5*192*6400 should fit")
    check(not scratch_fits(6, 192, 6400, sf), "6*192*6400 must overflow")
    check(scratch_fits(6, 160, 6400, sf),
          "scratch guard must use actual M (160), not tier M (192)")

    # Candidate filtering.
    norm_pairs = filter_candidates(
        CANDIDATE_CFGS, CANDIDATE_SPLITS, 192, 12288, sf, swiglu=False)
    cmap = {s for _, s in norm_pairs}
    check(1 in cmap and 2 in cmap and 3 not in cmap and 10 not in cmap,
          f"normal split filtering wrong: {sorted(cmap)}")
    check(len(norm_pairs) == len(CANDIDATE_CFGS) * 2,
          "normal candidate count mismatch")
    sw_pairs = filter_candidates(
        CANDIDATE_CFGS, CANDIDATE_SPLITS, 192, 1152, sf, swiglu=True)
    scmap = sorted({s for _, s in sw_pairs})
    check(1 not in scmap and scmap[0] == 2 and 10 in scmap,
          f"swiglu must require S>=2: {scmap}")
    check(len(candidate_pairs("normal", 192, sf)) == len(NORMAL_SHAPES),
          "candidate_pairs normal shape count")
    check(len(candidate_pairs("split", 192, sf)) == 1,
          "candidate_pairs split shape count")
    check(len(candidate_pairs("swiglu", 192, sf)) == 1,
          "candidate_pairs swiglu shape count")

    # Tier lookup helpers.
    check(tier_for_m(65) == 72 and tier_for_m(72) == 72 and
          tier_for_m(192) == 192 and tier_for_m(193) is None,
          "tier_for_m mismatch")
    row72 = {"cfg": 124, "split": 5, "base_cfg": 124, "base_split": 10,
             "base_us": 30.0, "best_us": 25.0, "speedup": 1.2, "cos": 0.99999}
    row192 = {"cfg": 84, "split": 6, "base_cfg": 84, "base_split": 6,
              "base_us": 40.0, "best_us": 38.0, "speedup": 1.0526,
              "cos": 0.99999}
    blob = {
        "version": 1,
        "kind": "splitk_wide",
        "gpu": "cpu",
        "sm_count": 122,
        "normal": {
            "M72": {"5120,1792": row72},
            "M192": {"5120,1792": row192},
        },
        "split": {
            "M128": {"1280,12288": {
                "cfg": 122, "split": 1, "base_cfg": 122, "base_split": 2,
                "base_us": 50.0, "best_us": 45.0, "speedup": 1.1111,
                "cos": 0.99999}},
        },
        "swiglu": {
            "M96": {"5120,1152": {
                "cfg": 82, "split": 8, "base_cfg": 84, "base_split": 8,
                "base_us": 20.0, "best_us": 18.0, "speedup": 1.1111,
                "cos": 0.99999}},
        },
    }
    check(validate_blob(blob) == [], f"valid blob rejected: {validate_blob(blob)}")
    check(lookup_row(blob, "normal", 65, 5120, 1792)["cfg"] == 124,
          "lookup M=65 should pick first tier >=65 (M72)")
    check(lookup_row(blob, "normal", 128, 5120, 1792)["cfg"] == 84,
          "lookup M=128 should pick first tier >=128 that has shape (M192)")
    check(lookup_row(blob, "normal", 193, 5120, 1792) is None,
          "lookup M=193 must return None")
    check(lookup_row(blob, "normal", 72, 576, 5120) is None,
          "lookup missing shape must return None")

    bad = json.loads(json.dumps(blob))
    bad["normal"]["M72"]["5120,1792"]["speedup"] = 1.001
    check(len(validate_blob(bad)) > 0, "slow speedup must be rejected")
    bad = json.loads(json.dumps(blob))
    bad["swiglu"]["M96"]["5120,1152"]["split"] = 1
    check(len(validate_blob(bad)) > 0, "swiglu split=1 must be rejected")
    bad = json.loads(json.dumps(blob))
    bad["swiglu"]["M96"]["5120,1152"]["cos"] = 0.99
    check(len(validate_blob(bad)) > 0, "low cos must be rejected")
    bad = json.loads(json.dumps(blob))
    bad["normal"]["M72"]["5120,1792"]["cfg"] = 999
    check(len(validate_blob(bad)) > 0, "invalid cfg must be rejected")
    bad = json.loads(json.dumps(blob))
    bad["kind"] = "ksplit"
    check(len(validate_blob(bad)) > 0, "bad kind must be rejected")
    bad = json.loads(json.dumps(blob))
    bad["version"] = 2
    check(len(validate_blob(bad)) > 0, "bad version must be rejected")
    bad = json.loads(json.dumps(blob))
    del bad["split"]
    check(len(validate_blob(bad)) > 0, "missing section must be rejected")

    # argparse defaults in main().
    script_src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(script_src)
    main_fn = next((node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "main"),
                   None)
    check(main_fn is not None, "main() not found")
    defaults = {}
    flags = set()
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
                if "default" in kw and isinstance(kw["default"], ast.Constant):
                    defaults[flag] = kw["default"].value
    check(defaults.get("--replicas") == 4, "main() --replicas default must be 4")
    check(defaults.get("--warmup") == 5, "main() --warmup default must be 5")
    check(defaults.get("--iters") == 20, "main() --iters default must be 20")
    check(abs(float(defaults.get("--min-speedup", 0.0)) - 1.015) < 1e-12,
          "main() --min-speedup default must be 1.015")
    check("--out-json" in flags, "main() missing --out-json")
    check("--overlays-dir" in flags, "main() missing --overlays-dir")

    # JSON roundtrip through a temp file.
    with tempfile.TemporaryDirectory(prefix="splitk_wide_test_") as td:
        jp = os.path.join(td, "out.json")
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(blob, f)
        with open(jp, "r", encoding="utf-8") as f:
            check(validate_blob(json.load(f)) == [], "JSON roundtrip failed")

    if errors:
        print("[cpu-selftest] FAIL")
        for e in errors:
            print("  -", e)
        raise SystemExit(1)
    print(f"[cpu-selftest] PASS ({n[0]} checks)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu-selftest", action="store_true")
    ap.add_argument("--out-json", default="tp4_dense_splitk_wide.json")
    ap.add_argument("--overlays-dir", default=str(DEFAULT_OVERLAYS))
    ap.add_argument("--ms", default="")
    ap.add_argument("--cfgs", default="")
    ap.add_argument("--splits", default="")
    ap.add_argument("--sections", default="normal,split,swiglu")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--replicas", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--min-speedup", type=float, default=1.015)
    args = ap.parse_args()
    if args.cpu_selftest:
        run_cpu_selftest()
        return 0
    return run_gpu_sweep(args)


if __name__ == "__main__":
    raise SystemExit(main())
