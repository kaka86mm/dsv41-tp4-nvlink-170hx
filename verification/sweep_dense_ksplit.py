#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track #2: GPU-0 sweep of lock-free KSPLIT_NOBAR configs for TP=4 dense GEMMs.

Sweeps lock-free (S=1) KSPLIT_NOBAR configs in `_dsv41_dense_mxfp8.so` for the
five TP=4 shapes at M in (24,32,48,64) and try_apply_swiglu (5120,1152) at
M in (1,6,8,12,16,24,32,48,64), checks cos >= 0.99998 vs splitk+reduce/Marlin
reference, benchmarks CUDA-graph replays with cold-L2 rotated weights, and
selects a config only when it beats baseline by >= 1.5%.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
_OVR = HERE.parent / "overlays" if (HERE.parent / "overlays").is_dir() else HERE.parent / "overlays-1214"
DEFAULT_OVERLAYS = str(_OVR.resolve())

TP4_SHAPES = (
    (2048, 5120),
    (1280, 8192),
    (1280, 12288),
    (576, 5120),
    (5120, 1152),
)
NORMAL_MS = (24, 32, 48, 64)
SWIGLU_SHAPE = (5120, 1152)
SWIGLU_MS = (1, 6, 8, 12, 16, 24, 32, 48, 64)
MIN_COS = 0.99998
MIN_SPEEDUP = 1.015


def validate_blob(blob: dict) -> list[str]:
    errs = []
    if blob.get("version") != 1:
        errs.append("version != 1")
    for sec in ("normal", "swiglu"):
        data = blob.get(sec)
        if not isinstance(data, dict):
            errs.append(f"missing section {sec}")
            continue
        for tier, cells in data.items():
            if not isinstance(cells, dict) or not cells:
                errs.append(f"{sec}.{tier} empty")
                continue
            for key, row in cells.items():
                if not re.match(r"^\d+,\d+$", key):
                    errs.append(f"{sec}.{tier}.{key} bad shape key")
                    continue
                if not isinstance(row, dict):
                    errs.append(f"{sec}.{tier}.{key} not dict")
                    continue
                if not isinstance(row.get("cfg"), int):
                    errs.append(f"{sec}.{tier}.{key} cfg not int")
                if float(row.get("cos", 0.0)) < MIN_COS:
                    errs.append(f"{sec}.{tier}.{key} cos < {MIN_COS}")
                if float(row.get("speedup", 0.0)) < MIN_SPEEDUP:
                    errs.append(f"{sec}.{tier}.{key} speedup < {MIN_SPEEDUP}")
    return errs


def _parse_table(src: str, name: str) -> dict[tuple[int, int], int]:
    m = re.search(re.escape(name) + r"\s*=\s*\{(.*?)\n\}", src, re.S)
    out: dict[tuple[int, int], int] = {}
    if not m:
        return out
    for k, n, cfg in re.findall(r"\((\d+),\s*(\d+)\)\s*:\s*(\d+)", m.group(1)):
        out[(int(k), int(n))] = int(cfg)
    return out


def _parse_spin(src: str, name: str) -> set[int]:
    m = re.search(re.escape(name) + r"\s*:\s*dict\[int,\s*tuple\[int,\s*int\]\]\s*=\s*\{(.*?)\n\}", src, re.S)
    if not m:
        return set()
    return {int(x) for x in re.findall(r"^\s*(\d+)\s*:", m.group(1), re.M)}


def candidate_cfgs(overlay_path: str, kind: str) -> list[int]:
    """Compiled config ids in [0, 96): lock-free S=1 for normal shapes (safe on
    aux_stream() for shared_w2), and proven co-resident spin+lock-free for SwiGLU."""
    src = Path(overlay_path).read_text(encoding="utf-8")
    if kind == "swiglu":
        return list(range(0, 96))
    spin = _parse_spin(src, "_KSPLIT_NOBAR_SPIN")
    return [c for c in range(0, 96) if c not in spin]


def _load_overlay(overlays_dir: str):
    path = os.path.join(overlays_dir, "dsv41_dense_mxfp8.py")
    try:
        from vllm.model_executor.kernels.linear.mxfp8 import dsv41_dense_mxfp8 as mod
        return mod
    except Exception:
        if overlays_dir not in sys.path:
            sys.path.insert(0, overlays_dir)
        spec = importlib.util.spec_from_file_location("dsv41_dense_mxfp8_sweep", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def _cos(a, b) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float((af * bf).sum().item() / max(float(af.norm().item() * bf.norm().item()), 1e-20))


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


def _time_cold(graphs, warmup: int, iters: int) -> float:
    import torch
    flush = torch.empty(16 * 1024 * 1024, dtype=torch.float32, device="cuda:0")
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


def run_gpu_sweep(args, normal_cfgs: list[int], swiglu_cfgs: list[int],
                  normal_ms, swiglu_ms, swiglu_shape) -> int:
    import torch
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    mod = _load_overlay(args.overlays_dir)
    ops = mod._ops()
    if not hasattr(ops, "ksplit_nobarrier"):
        raise SystemExit("[FAIL] missing ksplit_nobarrier op")
    part = mod.scratch(device)[0]
    try:
        from vllm.model_executor.layers.fused_moe.dsv4_mxfp4_decode import _ops_r2
        r2 = _ops_r2()
    except Exception:
        r2 = None

    blob = {
        "version": 1,
        "device": torch.cuda.get_device_name(0),
        "sm_count": int(torch.cuda.get_device_properties(0).multi_processor_count),
        "shapes": [list(s) for s in TP4_SHAPES],
        "normal": {},
        "swiglu": {},
    }
    keys = ("VLLM_DSV41_DENSE_MXFP8_DECODE", "VLLM_DSV41_DENSE_KSPLIT_NOBAR",
            "VLLM_OPT_TP4_KSPLIT_NOBAR", "VLLM_OPT_DENSE_HDLAB_SEL")
    saved = {k: os.environ.get(k) for k in keys}
    try:
        os.environ["VLLM_DSV41_DENSE_MXFP8_DECODE"] = "1"
        os.environ["VLLM_DSV41_DENSE_KSPLIT_NOBAR"] = "1"
        os.environ["VLLM_OPT_TP4_KSPLIT_NOBAR"] = "0"
        os.environ["VLLM_OPT_DENSE_HDLAB_SEL"] = "0"
        # Stabilize GPU clocks before timing.
        _wu = torch.randn((2048, 2048), dtype=torch.bfloat16, device=device)
        for _ in range(40):
            _ = _wu @ _wu
        torch.cuda.synchronize()
        del _wu
        print(f"[sweep] GPU0={blob['device']} sm_count={blob['sm_count']} "
              f"normal_cfgs={normal_cfgs} swiglu_cfgs={swiglu_cfgs}")

        # ---- Normal dense shapes ----
        for K, N in TP4_SHAPES:
            g = torch.Generator(device=device).manual_seed(K * 131 + N)
            w = (
                torch.randint(0, 120, (K // 16, N * 4 * 4), dtype=torch.uint8,
                              device=device, generator=g)
                .view(torch.int32)
                .reshape(K // 16, N * 4)
                .contiguous()
            )
            sc = torch.randint(118, 129, (K // 32, N),
                               dtype=torch.uint8, device=device, generator=g)
            w_rep = [w] + [w.clone() for _ in range(max(1, args.replicas) - 1)]
            sc_rep = [sc] + [sc.clone() for _ in range(max(1, args.replicas) - 1)]
            layer = _FakeLayer(w, sc, K, N)
            for M in normal_ms:
                x = (torch.randn((M, K), device=device, generator=g) * 0.1
                     ).to(torch.bfloat16).contiguous()
                base_out = mod.try_apply(x, layer, N, K, None)
                if base_out is None:
                    print(f"  [skip] {K}x{N} M={M}: no splitk/streamk baseline")
                    continue
                ref = None
                if r2 is not None and hasattr(r2, "dequant_marlin_mxfp8"):
                    try:
                        wb = torch.empty((N, K), dtype=torch.bfloat16, device=device)
                        r2.dequant_marlin_mxfp8(w, sc, wb, N, K)
                        ref = (x.float() @ wb.float().T).to(torch.bfloat16)
                    except Exception:
                        ref = None
                base_graphs = []
                for wi, si in zip(w_rep, sc_rep):
                    lr = _FakeLayer(wi, si, K, N)
                    base_graphs.append(_capture(
                        lambda lr=lr: mod.try_apply(x, lr, N, K, None)))
                base_us = _time_cold(base_graphs, args.warmup, args.iters)
                best = None
                for cfg in normal_cfgs:
                    if hasattr(mod, "_ksplit_nobar_fits") and \
                            not mod._ksplit_nobar_fits(cfg, N, blob["sm_count"]):
                        continue
                    out = torch.empty((M, N), dtype=torch.bfloat16, device=device)
                    try:
                        rc = ops.ksplit_nobarrier(x, w, sc, out, part, int(cfg))
                    except Exception:
                        continue
                    if rc not in (None, 0):
                        continue
                    c_base = _cos(out, base_out)
                    c_ref = _cos(out, ref) if ref is not None else c_base
                    if not (c_base == c_base and c_ref == c_ref):
                        continue
                    if min(c_base, c_ref) < MIN_COS:
                        continue
                    graphs = []
                    for wi, si in zip(w_rep, sc_rep):
                        graphs.append(_capture(
                            lambda wi=wi, si=si: ops.ksplit_nobarrier(
                                x, wi, si, out, part, int(cfg))))
                    us = _time_cold(graphs, args.warmup, args.iters)
                    speedup = base_us / max(us, 1e-9)
                    row = {"cfg": int(cfg), "us": round(us, 2),
                           "base_us": round(base_us, 2),
                           "speedup": round(speedup, 4),
                           "cos": round(c_base, 6), "cos_ref": round(c_ref, 6)}
                    if best is None or us < best["us"]:
                        best = row
                tier = f"M{M}"
                if best is not None and best["speedup"] >= MIN_SPEEDUP:
                    blob["normal"].setdefault(tier, {})[f"{K},{N}"] = best
                    print(f"  [win] {K:5d}x{N:<5d} M={M:2d} cfg={best['cfg']:2d} "
                          f"{best['us']:7.2f}us vs {best['base_us']:7.2f}us "
                          f"x{best['speedup']:.3f}")
                else:
                    blob.setdefault("normal_rejected", {}).setdefault(tier, {})[
                        f"{K},{N}"] = best or {"cfg": None, "note": "none valid"}
                    print(f"  [rej] {K:5d}x{N:<5d} M={M:2d} best={best}")

        # ---- SwiGLU (5120, 1152) ----
        K, N = swiglu_shape
        g = torch.Generator(device=device).manual_seed(7777)
        w = (
            torch.randint(0, 120, (K // 16, N * 4 * 4), dtype=torch.uint8,
                          device=device, generator=g)
            .view(torch.int32)
            .reshape(K // 16, N * 4)
            .contiguous()
        )
        sc = torch.randint(118, 129, (K // 32, N),
                           dtype=torch.uint8, device=device, generator=g)
        w_rep = [w] + [w.clone() for _ in range(max(1, args.replicas) - 1)]
        sc_rep = [sc] + [sc.clone() for _ in range(max(1, args.replicas) - 1)]
        layer = _FakeLayer(w, sc, K, N)
        for M in swiglu_ms:
            x = (torch.randn((M, K), device=device, generator=g) * 0.1
                 ).to(torch.bfloat16).contiguous()
            base_out = mod.try_apply_swiglu(x, layer, 0.0)
            if base_out is None:
                print(f"  [skip] swiglu M={M}: baseline None")
                continue
            base_graphs = []
            for wi, si in zip(w_rep, sc_rep):
                lr = _FakeLayer(wi, si, K, N)
                base_graphs.append(_capture(
                    lambda lr=lr: mod.try_apply_swiglu(x, lr, 0.0)))
            base_us = _time_cold(base_graphs, args.warmup, args.iters)
            best = None
            for cfg in swiglu_cfgs:
                if hasattr(mod, "_ksplit_nobar_swiglu_fits") and \
                        not mod._ksplit_nobar_swiglu_fits(cfg, N, blob["sm_count"]):
                    continue
                out = torch.empty((M, N // 2), dtype=torch.bfloat16, device=device)
                try:
                    rc = ops.ksplit_nobarrier_swiglu(x, w, sc, out, part, int(cfg), 0.0)
                except Exception:
                    continue
                if rc not in (None, 0):
                    continue
                c_base = _cos(out, base_out)
                if not (c_base == c_base) or c_base < MIN_COS:
                    continue
                graphs = []
                for wi, si in zip(w_rep, sc_rep):
                    graphs.append(_capture(
                        lambda wi=wi, si=si: ops.ksplit_nobarrier_swiglu(
                            x, wi, si, out, part, int(cfg), 0.0)))
                us = _time_cold(graphs, args.warmup, args.iters)
                speedup = base_us / max(us, 1e-9)
                row = {"cfg": int(cfg), "us": round(us, 2),
                       "base_us": round(base_us, 2),
                       "speedup": round(speedup, 4), "cos": round(c_base, 6)}
                if best is None or us < best["us"]:
                    best = row
            tier = f"M{M}"
            if best is not None and best["speedup"] >= MIN_SPEEDUP:
                blob["swiglu"].setdefault(tier, {})[f"{K},{N}"] = best
                print(f"  [win] swiglu M={M:2d} cfg={best['cfg']:2d} "
                      f"{best['us']:7.2f}us vs {best['base_us']:7.2f}us "
                      f"x{best['speedup']:.3f}")
            else:
                blob.setdefault("swiglu_rejected", {}).setdefault(tier, {})[
                    f"{K},{N}"] = best or {"cfg": None, "note": "none valid"}
                print(f"  [rej] swiglu M={M:2d} best={best}")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    errs = validate_blob(blob)
    if errs:
        print("[sweep] schema warnings:", errs[:5])
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(blob, f, indent=2, sort_keys=True)
    print(f"[sweep] wrote {args.out_json}")
    return 0


def run_cpu_selftest(overlay_path: str) -> None:
    errors: list[str] = []
    n = [0]

    def check(cond: bool, msg: str) -> None:
        n[0] += 1
        if not cond:
            errors.append(msg)

    check(TP4_SHAPES == ((2048, 5120), (1280, 8192), (1280, 12288),
                         (576, 5120), (5120, 1152)), "TP4 shape list mismatch")
    check(NORMAL_MS == (24, 32, 48, 64), "normal M list mismatch")
    check(SWIGLU_MS == (1, 6, 8, 12, 16, 24, 32, 48, 64), "swiglu M list mismatch")
    check(abs(MIN_SPEEDUP - 1.015) < 1e-12, "MIN_SPEEDUP != 1.015")
    check(MIN_COS == 0.99998, "COS threshold mismatch")
    # P0: verify main() argparse exposes --replicas/--warmup and no legacy var.
    import ast
    script_src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(script_src)
    main_fn = next((n for n in tree.body
                    if isinstance(n, ast.FunctionDef) and n.name == "main"), None)
    check(main_fn is not None, "main() not found")
    defaults = {}
    if main_fn is not None:
        for node in ast.walk(main_fn):
            if (isinstance(node, ast.Call) and
                    isinstance(node.func, ast.Attribute) and
                    node.func.attr == "add_argument" and node.args and
                    isinstance(node.args[0], ast.Constant) and
                    isinstance(node.args[0].value, str)):
                flag = node.args[0].value
                kw = {k.arg: k.value for k in node.keywords}
                if "default" in kw and isinstance(kw["default"], ast.Constant):
                    defaults[flag] = kw["default"].value
    check("--replicas" in defaults and defaults["--replicas"] == 4,
          "main() --replicas default must be 4")
    check("--warmup" in defaults and defaults["--warmup"] == 5,
          "main() --warmup default must be 5")
    check(("old_" + "env") not in script_src, "legacy environment variable reference must be removed")
    check("saved.items()" in script_src, "finally must use saved.items()")
    if os.path.isfile(overlay_path):
        nf = candidate_cfgs(overlay_path, "normal")
        sf = candidate_cfgs(overlay_path, "swiglu")
        spin = _parse_spin(open(overlay_path).read(), "_KSPLIT_NOBAR_SPIN")
        check(nf == [c for c in range(0, 96) if c not in spin],
              "normal candidates must cover lock-free ids 0..95")
        check(sf == list(range(0, 96)),
              "swiglu candidates must cover all config ids 0..95")
    blob = {
        "version": 1,
        "normal": {"M24": {"2048,5120": {
            "cfg": 5, "us": 10.0, "base_us": 11.0,
            "speedup": 1.1, "cos": 0.99999, "cos_ref": 0.99999}}},
        "swiglu": {"M24": {"5120,1152": {
            "cfg": 5, "us": 8.0, "base_us": 9.0,
            "speedup": 1.125, "cos": 0.99999}}},
    }
    check(validate_blob(blob) == [], "valid dry-run blob rejected")
    bad = json.loads(json.dumps(blob))
    bad["normal"]["M24"]["2048,5120"]["speedup"] = 1.0
    check(len(validate_blob(bad)) > 0, "slow config must be rejected")
    bad2 = json.loads(json.dumps(blob))
    bad2["swiglu"]["M24"]["5120,1152"]["cos"] = 0.99
    check(len(validate_blob(bad2)) > 0, "bad cos must be rejected")
    with tempfile.TemporaryDirectory(prefix="ksplit_test_") as td:
        jp = os.path.join(td, "out.json")
        with open(jp, "w") as f:
            json.dump(blob, f)
        with open(jp) as f:
            check(validate_blob(json.load(f)) == [], "dry-run JSON roundtrip failed")
    if errors:
        print("[cpu-selftest] FAIL")
        for e in errors:
            print("  -", e)
        raise SystemExit(1)
    print(f"[cpu-selftest] PASS ({n[0]} checks)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu-selftest", action="store_true")
    ap.add_argument("--out-json", default="tp4_dense_ksplit.json")
    ap.add_argument("--overlays-dir", default=str(DEFAULT_OVERLAYS))
    ap.add_argument("--cfgs", default="")
    ap.add_argument("--cfgs-swiglu", default="")
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--replicas", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()
    if args.cpu_selftest:
        run_cpu_selftest(os.path.join(args.overlays_dir, "dsv41_dense_mxfp8.py"))
        return 0
    overlay = os.path.join(args.overlays_dir, "dsv41_dense_mxfp8.py")
    normal_cfgs = ([int(x) for x in args.cfgs.split(",") if x.strip()]
                   if args.cfgs else candidate_cfgs(overlay, "normal"))
    swiglu_cfgs = ([int(x) for x in args.cfgs_swiglu.split(",") if x.strip()]
                   if args.cfgs_swiglu else candidate_cfgs(overlay, "swiglu"))
    return run_gpu_sweep(args, normal_cfgs, swiglu_cfgs, NORMAL_MS, SWIGLU_MS, SWIGLU_SHAPE)


if __name__ == "__main__":
    raise SystemExit(main())
