# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""stream-K/split-K/wide split-K dense MXFP8 decode GEMMs (Marlin 8-bit layout, e8m0 group-32), M <= 192.

Default OFF.  Enable with VLLM_DSV41_DENSE_MXFP8_DECODE=1 (or VLLM_DSV41_DENSE_MXFP8=1;
and VLLM_DSV41_DENSE_MXFP8_LIB=/path/_dsv41_dense_mxfp8.so if the op is not in an
already-loaded extension).

Dispatch (tables in dispatch_table.py, generated from the final per-M cold-L2
A/B scan on one GPU by gen_dispatch.py):
  * M <= 8      : stream-K  (warp stream-K, per-warp activations)  -- unchanged since v1
  * 9 .. 64     : split-K  (CTA-shared activations, static split-K + fixed-order reduce)
  * 65 .. 192   : wide split-K  (two warps per 64-col tile -> one dequantisation serves up
                       to 128 tokens; balanced row chunks; split-K + reduce)
  Our kernel is used only for M inside RANGES[(K, N)] -- intervals whose scanned
  end points were both >= 1.03x Marlin; every other M (and M > 192) uses Marlin.
Common preconditions: bf16 input (row stride % 8 == 0, 16 B aligned), no bias,
a tuned (K, N), and the load-time check (all e8m0 scale bytes in [1, 134] ->
folded scale 2^(S-7) is a normal bf16, dequantised weights bit-identical to
Marlin's).

CUDA-graph & multi-stream safety: scratch is allocated per `(device.index, cuda_stream)`
OUTSIDE capture (in `prepare`, including `aux_stream()` so SharedExperts on `aux_stream()`
never shares scratch with concurrent default-stream kernels).  stream-K's scratch is
sentinel-filled and re-armed by the kernel; the split-K/wide split-K partial buffer is
fully rewritten every call.  Deterministic: all reductions run in a fixed order.
"""

import os

import torch

try:
    from . import dispatch_table as _T
except ImportError:  # standalone use
    import dispatch_table as _T  # type: ignore[no-redef]

_HERE = os.path.dirname(os.path.abspath(__file__))
_CANDIDATE_LIBS = (
    os.path.join(_HERE, "..", "..", "..", "..", "_dsv41_dense_mxfp8.so"),
    os.path.join(_HERE, "..", "..", "..", "..", "..", "_dsv41_dense_mxfp8.so"),
    os.path.join(_HERE, "_dsv41_dense_mxfp8.so"),
    "/workspace/_dsv41_dense_mxfp8.so",
)
_loaded = False

# ---- M <= 8: stream-K (K, N) -> (cfg, ctas)
TUNED = {
    (5120, 1792): (3, 108),   # qkv_a (replicated across TP; tuned for 108-SM GA100)
    (1280, 32768): (3, 64),   # q_b
    (1280, 4096): (3, 64),    # indexer.wq_b (ShadowSource / unfused)
    (1280, 36864): (3, 72),   # fused wq_b + indexer.wq_b
    (8192, 5120): (3, 70),    # o
    (5120, 4608): (3, 72),    # shared w13
    (2304, 5120): (3, 70),    # shared w2
    # TP=4 shapes (tuned for 108-SM bottleneck rank GPU 3)
    (1280, 8192): (3, 96),    # q_b (TP=4)
    (1280, 12288): (3, 96),   # fused wq_b + indexer.wq_b (TP=4; streamk_split takes cfg 3 only)
    (2048, 5120): (3, 108),   # o (TP=4)
    (5120, 1152): (2, 72),    # shared w13 (TP=4; N/64=18 requires W=2)
    (576, 5120): (2, 64),     # shared w2 (TP=4)
    # DSpark draft projections (replicated on TP=4)
    (15360, 5120): (1, 108),  # DSpark main_proj
    (5120, 1536): (3, 72),    # DSpark context_wkv_proj
    (6144, 6400): (1, 100),   # Engram wkv (TP=4)
    # TP=2 shapes (tuned for 108-SM GA100, cold-L2)
    (1280, 16384): (1, 64),   # q_b (TP=2)
    (1280, 20480): (1, 80),   # fused wq_b + indexer.wq_b (TP=2)
    (4096, 5120): (1, 80),    # o (TP=2)
    (5120, 2304): (1, 64),    # DSpark shared w13 (TP=2)
    (1152, 5120): (2, 80),    # DSpark shared w2 (TP=2)
    (6144, 12800): (1, 96),   # Engram wkv (TP=2)
}
# Shapes where static split-K beats stream-K even at M <= 8 (cold-L2 on 108-SM GA100):
SPLITK_M8 = {
    (5120, 1792): (21, 10),   # 12.24 vs 13.23 us (-1.0 us x 43 layers!)
    (15360, 5120): (22, 10),  # 47.13 vs 50.10 us
    (5120, 1536): (21, 10),   # 11.85 vs 12.28 us
}
# Round 8 no-barrier warp K-split (M <= 8, 16-layer cold-L2 CUDA Graph on 108-SM GA100):
#   qkv_a 15.26->10.11us, wo_b 13.75->9.05us, wq_b+idx 14.75->12.10us,
#   shared_w13 12.43->7.39us, shared_w2 7.05->4.80us (-0.63ms/step, 0 extra HBM!)
KSPLIT_NOBAR_M8 = {
    (5120, 1792): 0,   # qkv_a: W8 TP1 ST3 GPU1 S=2 (56 CTAs)
    (5120, 1536): 8,   # context_wkv_proj: W8 TP1 ST3 GPU1 S=5 (120 CTAs on 126 SMs)
    (2048, 5120): 5,   # wo_b: W8 TP1 ST3 GPU1 S=1 (80 CTAs, 0-part, -0.60us vs c1)
    (1280, 12288): 2,  # wq_b+idx: W4 TP2 ST3 GPU2 S=1 (96 CTAs, 0-part, supports SPLIT)
    (1280, 8192): 1,   # wq_b: W4 TP1 ST4 GPU1 S=1 (128 CTAs on 126 SMs, 0-part; M<=4 uses cfg=9)
    (5120, 1152): 7,   # shared_w13: W4 TP1 ST4 GPU1 S=2 (36 CTAs, low W13 contention)
    (576, 5120): 1,    # shared_w2: W4 TP1 ST4 GPU1 S=1 (80 CTAs, 0-part)
    (6144, 6400): 5,   # engram_wkv: W8 TP1 ST3 GPU1 S=1 (100 CTAs, 0-part, 1685 GB/s!)
    (15360, 5120): 5,  # main_proj: W8 TP1 ST3 GPU1 S=1 (80 CTAs, 0-part)
    # TP=2 / SP=True shapes (cold-L2 GA100: 2.8x-5.9x vs Marlin)
    (1280, 16384): 2,  # wq_b (TP=2): 25.6us vs 81.9us Marlin
    (1280, 20480): 2,  # wq_b+idx (TP=2, supports SPLIT): 29.7us vs 81.9us Marlin
    (4096, 5120): 5,   # wo_b (TP=2): 25.6us vs 79.9us Marlin
    (5120, 4608): 5,   # shared_w13 (SP=True): 28.7us vs 79.9us Marlin
    (2304, 5120): 1,   # shared_w2 (SP=True): 17.4us vs 82.9us Marlin
    (5120, 2304): 3,   # DSpark shared_w13 (TP=2): 19.5us vs 78.9us Marlin
    (1152, 5120): 1,   # DSpark shared_w2 (TP=2): 13.3us vs 78.9us Marlin
    (6144, 12800): 2,  # engram_wkv (TP=2): 60.4us vs 85.0us Marlin
}
# Round 12 TB=2 no-barrier warp K-split (M = 9..16, cold-L2 A/B on 126-SM GA100):
#   qkv_a 16.3->11.6us, wo_b 15.5->11.2us, wq_b+idx 19.5->14.7us,
#   wq_b 16.8->13.3us, shared_w2 9.9->6.6us, shared_w13 15.6->12.6us (-0.95ms/step!)
KSPLIT_NOBAR_M16 = {
    (5120, 1792): 14,   # qkv_a: W8 TP1 ST3 GPU1 S=4 TB=2 (112 CTAs)
    (5120, 1536): 15,   # context_wkv_proj: W8 TP1 ST3 GPU1 S=5 TB=2 (120 CTAs)
    (2048, 5120): 13,   # wo_b: W8 TP1 ST3 GPU1 S=1 TB=2 (80 CTAs, 0-part)
    (1280, 12288): 12,  # wq_b+idx: W4 TP2 ST3 GPU2 S=1 TB=2 (96 CTAs, 0-part, supports SPLIT)
    (1280, 8192): 17,   # wq_b: W4 TP1 ST3 GPU1 S=1 TB=2 (128 CTAs, 0-part)
    (576, 5120): 17,    # shared_w2: W4 TP1 ST3 GPU1 S=1 TB=2 (80 CTAs, 0-part)
    (6144, 6400): 13,   # engram_wkv: W8 TP1 ST3 GPU1 S=1 TB=2 (100 CTAs, 0-part)
    (15360, 5120): 13,  # main_proj: W8 TP1 ST3 GPU1 S=1 TB=2 (80 CTAs, 0-part)
    # TP=2 / SP=True shapes (M=9..16)
    (1280, 16384): 17,  # wq_b (TP=2): 20.68us
    (1280, 20480): 19,  # wq_b+idx (TP=2, supports SPLIT): 25.01us
    (4096, 5120): 13,   # wo_b (TP=2, 8W S=1): 16.55us (-3.62us!)
    (2304, 5120): 13,   # shared_w2 (SP=True, 8W S=1 lock-free!): 13.36us (-4.84us!)
    (5120, 2304): 10,   # DSpark shared_w13 (TP=2): 19.5us
    (1152, 5120): 17,   # DSpark shared_w2 (TP=2, S=1): 8.85us
    (6144, 12800): 12,  # engram_wkv (TP=2): 60.4us
}
# Wave 39 TB=3/4/6/8 no-barrier warp K-split (M=17..64, cold-L2 tuned on 126-SM GA100):
# Eliminates 130x/step splitk_reduce + FP32 partial HBM roundtrips (-0.5 to -1.1ms/step!).
# Note: shared_w2 (2304, 5120) uses S=1 (0-part, 100% lock-free on aux_stream()).
KSPLIT_NOBAR_M24 = {
    (5120, 1792): 35,   # qkv_a: 11.86us vs 16.64us splitk (-4.78us!)
    (4096, 5120): 39,   # wo_b (8W S=1): 18.39us vs 21.26us (-2.87us!)
    (1280, 16384): 36,  # wq_b (4W ST4 S=1): 23.52us vs 32.01us (-8.48us!)
    (1280, 20480): 38,  # wq_b+idx (4W TP2 S=1, supports SPLIT): 26.04us vs 30.90us (-4.86us!)
    (2304, 5120): 39,   # shared_w2 (8W S=1 lock-free): 13.92us vs 20.80us (-6.88us!)
    (5120, 1536): 37,   # DSpark ctx (S=5): 13.06us vs 20.76us (-7.70us!)
    (1152, 5120): 36,   # DSpark w2 (S=1): 8.79us vs 14.28us (-5.49us!)
}
KSPLIT_NOBAR_M32 = {
    (5120, 1792): 40,   # qkv_a: 14.72us vs 18.65us (-3.93us!)
    (4096, 5120): 49,   # wo_b (8W S=1): 22.98us vs 26.21us (-3.24us!)
    (1280, 16384): 44,  # wq_b (4W ST4 S=1): 28.4us vs 29.2us c46
    (1280, 20480): 48,  # wq_b+idx (4W TP2 S=1 split): 28.2us vs 37.4us (-9.2us!)
    (2304, 5120): 49,   # shared_w2 (8W S=1 lock-free): 15.14us vs 19.84us (-4.70us!)
    (15360, 5120): 49,  # DSpark main (8W S=1): 85.62us vs 90.16us (-4.54us!)
    (5120, 1536): 47,   # DSpark ctx (S=5): 15.01us vs 20.72us (-5.71us!)
    (1152, 5120): 41,   # DSpark w2 (S=1): 10.16us vs 15.30us (-5.14us!)
}
KSPLIT_NOBAR_M48 = {
    (5120, 1792): 60,   # qkv_a: 17.02us vs 19.77us (-2.76us!)
    (4096, 5120): 64,   # wo_b (8W S=1): 29.14us vs 31.24us (-2.10us!)
    (1280, 16384): 61,  # wq_b (4W S=1): 28.96us vs 37.25us (-8.29us!)
    (2304, 5120): 64,   # shared_w2 (8W S=1 lock-free): 18.89us vs 23.88us (-4.98us!)
}
KSPLIT_NOBAR_M64 = {
    (5120, 1792): 80,   # qkv_a: 20.55us vs 20.66us (1 kernel)
    (4096, 5120): 84,   # wo_b (8W S=1): 32.46us vs 36.58us (-4.13us!)
    (1280, 16384): 81,  # wq_b (4W S=1): 37.74us vs 38.63us (-0.89us!)
    (2304, 5120): 84,   # shared_w2 (8W S=1 lock-free): 20.45us vs 25.03us (-4.58us!)
    (5120, 1536): 87,   # DSpark ctx (S=5): 20.17us
    (1152, 5120): 81,   # DSpark w2 (S=1): 12.42us vs 16.74us (-4.33us!)
}
MAX_WARPS = 128 * 2 * 4
_SM_COUNTS: dict[int, int] = {}

# Spin-wait (S > 1) no-barrier K-split configs: cfg -> (S, min_resident_ctas_per_sm).
# Co-residency requires (N // 64) * S <= min_resident_ctas_per_sm * sm_count;
# otherwise select() falls back to lock-free splitk / SM-clamped streamk so GPUs
# with fewer SMs (e.g. 70-SM CMP 170HX or <108-SM GA100-ROM) can never deadlock.
_KSPLIT_NOBAR_SPIN: dict[int, tuple[int, int]] = {
    0: (4, 3),
    3: (6, 3),
    6: (4, 3),
    7: (2, 3),
    8: (5, 2),
    9: (2, 4),
    10: (4, 3),
    14: (4, 2),
    15: (5, 2),
    16: (4, 3),
    18: (2, 3),
    30: (4, 2),
    33: (2, 2),
    35: (4, 2),
    37: (5, 2),
    40: (4, 2),
    43: (2, 2),
    45: (4, 2),
    47: (5, 2),
    60: (4, 2),
    63: (2, 2),
    65: (4, 2),
    67: (5, 2),
    68: (2, 2),
    80: (4, 2),
    83: (2, 2),
    85: (4, 2),
    87: (5, 2),
    88: (2, 2),
}

_KSPLIT_NOBAR_SWIGLU_SPIN: dict[int, tuple[int, int]] = {
    0: (4, 2),
    1: (2, 2),
    2: (8, 4),
    3: (4, 2),
    10: (4, 2),
    11: (2, 2),
    12: (8, 4),
    13: (4, 2),
    14: (4, 2),
    17: (2, 2),
    32: (2, 2),
    33: (4, 2),
    42: (2, 2),
    43: (4, 2),
    62: (2, 2),
    63: (4, 2),
    82: (2, 2),
    83: (4, 2),
}


# <<< OPT_TP4_KSPLIT_TABLES_BEGIN
OPT_TP4_KSPLIT_M24 = {(1280, 8192): 31, (1280, 12288): 32, (2048, 5120): 49}
OPT_TP4_KSPLIT_M32 = {(576, 5120): 86, (1280, 8192): 48, (1280, 12288): 42, (2048, 5120): 46}
OPT_TP4_KSPLIT_M48 = {(1280, 8192): 66, (1280, 12288): 62, (2048, 5120): 61}
OPT_TP4_KSPLIT_M64 = {(576, 5120): 86, (1280, 8192): 86, (1280, 12288): 82, (2048, 5120): 81}
OPT_TP4_KSPLIT_SWIGLU = {8: 13}

def _opt_tp4_ksplit_enabled() -> bool:
    return os.environ.get("VLLM_OPT_TP4_KSPLIT_NOBAR", "1") == "1"

def _opt_tp4_ksplit_lookup(M: int, K: int, N: int):
    if not _opt_tp4_ksplit_enabled() or M <= 16 or M > 64:
        return None
    if M <= 24:
        tbl = OPT_TP4_KSPLIT_M24
    elif M <= 32:
        tbl = OPT_TP4_KSPLIT_M32
    elif M <= 48:
        tbl = OPT_TP4_KSPLIT_M48
    else:
        tbl = OPT_TP4_KSPLIT_M64
    return tbl.get((K, N))

def _opt_tp4_ksplit_swiglu_lookup(M: int):
    if not _opt_tp4_ksplit_enabled() or M < 1 or M > 64:
        return None
    if M <= 8:
        bucket = 8
    elif M <= 16:
        bucket = 16
    elif M <= 24:
        bucket = 24
    elif M <= 32:
        bucket = 32
    elif M <= 48:
        bucket = 48
    else:
        bucket = 64
    return OPT_TP4_KSPLIT_SWIGLU.get(bucket)
# >>> OPT_TP4_KSPLIT_TABLES_END
def _sm_count(device: torch.device | None) -> int:
    if device is None or device.type != "cuda":
        return 0
    idx = device.index if device.index is not None else torch.cuda.current_device()
    n = _SM_COUNTS.get(idx)
    if n is None:
        n = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNTS[idx] = n
    return n


def _ksplit_nobar_fits(cfg: int, size_n: int, sm_count: int) -> bool:
    if sm_count <= 0:
        return True
    spin = _KSPLIT_NOBAR_SPIN.get(cfg)
    if spin is None:
        return True  # S == 1: lock-free
    s_slices, min_occ = spin
    return (size_n // 64) * s_slices <= min_occ * sm_count


def _ksplit_nobar_swiglu_fits(cfg: int, size_n: int, sm_count: int) -> bool:
    if sm_count <= 0:
        return True
    spin = _KSPLIT_NOBAR_SWIGLU_SPIN.get(cfg)
    if spin is None:
        return True  # S == 1: lock-free
    s_slices, min_occ = spin
    return (size_n // 128) * s_slices <= min_occ * sm_count
_SCRATCH: dict[tuple[int | None, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_CAPTURE_ROOT_SCRATCH: dict[int | None, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def enabled() -> bool:
    if "VLLM_DSV41_DENSE_MXFP8_DECODE" in os.environ:
        return os.environ["VLLM_DSV41_DENSE_MXFP8_DECODE"] == "1"
    return os.environ.get("VLLM_DSV41_DENSE_MXFP8", "0") == "1"


def _ops():
    global _loaded
    if not _loaded:
        env_lib = os.environ.get("VLLM_DSV41_DENSE_MXFP8_LIB", "")
        candidates = (env_lib,) + _CANDIDATE_LIBS if env_lib else _CANDIDATE_LIBS
        for lib in candidates:
            if lib and os.path.exists(lib):
                torch.ops.load_library(lib)
                break
        _loaded = True
    return torch.ops._dsv41_dense_mxfp8


def layer_ok(weight_scale: torch.Tensor) -> bool:
    """Load-time check (host sync allowed here, never during capture)."""
    s = weight_scale.view(torch.uint8)
    return bool(((s >= 1) & (s <= 134)).all().item())


def _make_scratch_buffers(device: torch.device, stream: torch.cuda.Stream):
    with torch.cuda.stream(stream):
        part = torch.empty(max(MAX_WARPS * 32 * 16, 1048576), dtype=torch.float32, device=device)
        part.view(torch.int32).fill_(-1)  # stream-K sentinel; re-armed by the kernel after use
        cnt = torch.zeros(1024, dtype=torch.int32, device=device)  # reserved
        part4 = torch.empty(max(_T.SCRATCH_FLOATS, 1), dtype=torch.float32, device=device)
    return (part, cnt, part4)


def _alloc_scratch_on_stream(device: torch.device, stream: torch.cuda.Stream):
    key = (device.index, stream.cuda_stream)
    t = _SCRATCH.get(key)
    if t is None:
        assert not torch.cuda.is_current_stream_capturing(), (
            "allocate dense_mxfp8 scratch before CUDA graph capture"
        )
        t = _SCRATCH[key] = _make_scratch_buffers(device, stream)
    return t


def scratch(device: torch.device):
    stream = torch.cuda.current_stream(device)
    key = (device.index, stream.cuda_stream)
    t = _SCRATCH.get(key)
    if t is not None:
        return t
    if torch.cuda.is_current_stream_capturing():
        # Unseen private capture stream (e.g. `with torch.cuda.graph(g):`);
        # aux_stream() already has its own disjoint entry in _SCRATCH.
        return _CAPTURE_ROOT_SCRATCH.get(device.index)
    return _alloc_scratch_on_stream(device, stream)


# <<< OPT_TP4_SPLITK_WIDE_TABLE_BEGIN
# Track W2: 122-SM / 270W wide split-K table (M = 65..192), fail-closed.
_OPT_TP4_SPLITK_WIDE: dict[int, dict[tuple[int, int], tuple[int, int]]] = {
    72: {
        (1280, 8192): (122, 2),
        (5120, 1792): (164, 8),
        (6144, 6400): (122, 5),
    },
    80: {
        (1280, 8192): (122, 2),
        (1280, 12288): (122, 1),
    },
    96: {
        (1280, 8192): (162, 2),
        (1280, 12288): (122, 1),
    },
    112: {
        (1280, 8192): (82, 1),
        (2048, 5120): (84, 3),
        (5120, 1792): (82, 8),
        (6144, 6400): (162, 5),
        (5120, 1152): (82, 6),
    },
    128: {
        (576, 5120): (164, 3),
        (2048, 5120): (82, 3),
        (5120, 1792): (82, 8),
        (6144, 6400): (164, 5),
    },
    144: {
        (576, 5120): (84, 1),
        (1280, 8192): (122, 1),
        (5120, 1792): (82, 6),
        (6144, 6400): (122, 5),
    },
    160: {
        (576, 5120): (84, 1),
        (1280, 8192): (122, 1),
        (6144, 6400): (122, 5),
    },
    176: {
        (1280, 8192): (122, 1),
        (5120, 1152): (84, 8),
    },
    192: {
        (1280, 8192): (122, 1),
        (5120, 1152): (122, 6),
    },
}

def _opt_tp4_splitk_wide_enabled() -> bool:
    return os.environ.get("VLLM_OPT_TP4_SPLITK_WIDE", "1") == "1"

def _opt_tp4_splitk_wide_lookup(M: int, K: int, N: int):
    if not _opt_tp4_splitk_wide_enabled() or M <= 64 or M > 192:
        return None
    for _t in sorted(_OPT_TP4_SPLITK_WIDE):
        if M <= _t:
            _cells = _OPT_TP4_SPLITK_WIDE[_t]
            _e = _cells.get((K, N))
            if _e is None:
                return None
            _cfg, _arg = int(_e[0]), int(_e[1])
            if (K, N) == (5120, 1152) and _arg < 2:
                return None
            if _arg != 1 and _arg * M * N > _T.SCRATCH_FLOATS:
                return None
            return (_cfg, _arg)
    return None
# >>> OPT_TP4_SPLITK_WIDE_TABLE_END
def select(M: int, K: int, N: int, sm_count: int = 0):
    """-> ("ksplit_nobar"|"streamk"|"splitk"|"splitk_wide", cfg, arg) or None (use Marlin)."""
    if not any(lo <= M <= hi for lo, hi in _T.RANGES.get((K, N), ())):
        return None
    if M <= 8:
        kn = KSPLIT_NOBAR_M8.get((K, N))
        if kn is not None and os.environ.get("VLLM_DSV41_DENSE_KSPLIT_NOBAR", "0") == "1":
            if K == 1280 and N == 8192 and M <= 4:
                kn = 9
            if _ksplit_nobar_fits(kn, N, sm_count):
                return ("ksplit_nobar", kn, 0)
        sp8 = SPLITK_M8.get((K, N))
        if sp8 is not None and os.environ.get("VLLM_DSV41_DENSE_SPLITK_M8", "1") == "1":
            return ("splitk",) + sp8
        e = TUNED.get((K, N))
        if e:
            cfg, ctas = e
            if sm_count > 0 and ctas > sm_count:
                ctas = sm_count
            return ("streamk", cfg, ctas)
        return None
    # <<< OPT_TP4_KSPLIT_SELECT_BEGIN
    if _opt_tp4_ksplit_enabled():
        _tp4_kn = _opt_tp4_ksplit_lookup(M, K, N)
        if _tp4_kn is not None and _ksplit_nobar_fits(_tp4_kn, N, sm_count):
            return ("ksplit_nobar", _tp4_kn, 0)
    # >>> OPT_TP4_KSPLIT_SELECT_END
    if M <= 64 and os.environ.get("VLLM_DSV41_DENSE_KSPLIT_NOBAR", "0") == "1":
        if M <= 16:
            kn = KSPLIT_NOBAR_M16.get((K, N))
        elif M <= 24:
            kn = KSPLIT_NOBAR_M24.get((K, N))
        elif M <= 32:
            kn = KSPLIT_NOBAR_M32.get((K, N))
        elif M <= 48:
            kn = KSPLIT_NOBAR_M48.get((K, N))
        else:
            kn = KSPLIT_NOBAR_M64.get((K, N))
        if kn is not None and _ksplit_nobar_fits(kn, N, sm_count):
            return ("ksplit_nobar", kn, 0)
    # <<< OPT_TP4_SPLITK_WIDE_SELECT_BEGIN
    if M > 64 and _opt_tp4_splitk_wide_enabled():
        _tp4_sw = _opt_tp4_splitk_wide_lookup(M, K, N)
        if _tp4_sw is not None:
            return ("splitk_wide", _tp4_sw[0], _tp4_sw[1])
    # >>> OPT_TP4_SPLITK_WIDE_SELECT_END
    tab, kind = (_T.SPLITK_TIERS, "splitk") if M <= 64 else (_T.SPLITK_WIDE_TIERS, "splitk_wide")
    for t in sorted(tab):
        if M <= t:
            e = tab[t].get((K, N))
            if not e:
                return None
            return tuple(e) if len(e) == 3 else (kind,) + tuple(e)
    return None


def prepare(layer) -> None:
    """Call once after prepare_mxfp8_layer_for_marlin(layer)."""
    K, N = layer.input_size_per_partition, layer.output_size_per_partition
    try:
        from vllm.model_executor.layers.fused_moe import dsv4_mxfp4_decode

        dsv4_mxfp4_decode.warmup_device(layer.weight.device)
    except Exception:
        pass
    layer._dense_mxfp8_ok = enabled() and (K, N) in _T.RANGES and layer_ok(layer.weight_scale)
    if layer._dense_mxfp8_ok:
        dev = layer.weight.device
        cur = torch.cuda.current_stream(dev)
        _alloc_scratch_on_stream(dev, cur)
        if os.environ.get("VLLM_OPT_DENSE_HDLAB_SEL", "0") == "1":
            # Eagerly load CDLL outside CUDA graph capture; all active
            # _hdlab_dense_sel_match cells use split_k=1 (0 B workspace).
            _get_hdlab_dense_lib()
        if dev.index not in _CAPTURE_ROOT_SCRATCH:
            _CAPTURE_ROOT_SCRATCH[dev.index] = _make_scratch_buffers(dev, cur)
        # Pre-allocate on vLLM's global aux_stream() as well so SharedExperts
        # (MULTI_STREAM_OVERLAPPED) has its own race-free scratch before graph capture.
        try:
            from vllm.utils.torch_utils import aux_stream

            aux = aux_stream()
            if aux is not None and aux.device == dev:
                _alloc_scratch_on_stream(dev, aux)
                # Note: aux_stream only runs shared_w2 (576, 5120) which uses
                # split_k=1 (0 B workspace), so skip allocating a second 16 MiB ws.
        except Exception:
            pass



# ---- Track D-v2: Selective GPU-0 (122-SM) winning hdlab sm80_mxfp8_decode_gemm
_HDLAB_DENSE_LIB = None
_HDLAB_WS: dict[tuple[int, int], torch.Tensor] = {}
_HDLAB_CAPTURE_WS: dict[int, torch.Tensor] = {}
# Exactly one private capture stream per device owns `_HDLAB_CAPTURE_WS[dev]`.
_HDLAB_CAPTURE_STREAM: dict[int, int] = {}
_HDLAB_WS_BYTES = 64 * 1024 + 16 * 1024 * 1024  # exact 16.06 MiB (single default stream)


def _get_hdlab_dense_lib():
    global _HDLAB_DENSE_LIB
    if _HDLAB_DENSE_LIB is not None:
        return _HDLAB_DENSE_LIB
    import ctypes as _ct
    _so = os.environ.get("HDLAB_SM80_KERNELS_LIB", "/opt/hdlab/libsm80_kernels.so")
    if os.path.isfile(_so):
        try:
            lib = _ct.CDLL(_so)
            if hasattr(lib, "sm80_mxfp8_decode_gemm"):
                for _name in ("sm80_mxfp8_decode_gemm", "sm80_mxfp8_decode_gemm_replicated"):
                    if not hasattr(lib, _name):
                        continue
                    _k = getattr(lib, _name)
                    _k.argtypes = [
                        _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                        _ct.c_void_p, _ct.c_void_p,
                        _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
                        _ct.c_void_p,
                    ]
                    _k.restype = _ct.c_int
                if hasattr(lib, "sm80_mxfp8_decode_workspace_bytes"):
                    lib.sm80_mxfp8_decode_workspace_bytes.argtypes = [
                        _ct.c_int, _ct.c_int,
                    ]
                    lib.sm80_mxfp8_decode_workspace_bytes.restype = _ct.c_size_t
                _HDLAB_DENSE_LIB = lib
                return lib
        except Exception:
            pass
    _HDLAB_DENSE_LIB = False
    return False


def _alloc_hdlab_ws(
    device: torch.device,
    stream: torch.cuda.Stream,
    allow_capture_default: bool = True,
) -> torch.Tensor:
    # Eagerly register the fatbin/CDLL **outside** capture. `ctypes.CDLL` (and the
    # module init it triggers) is illegal inside a CUDA graph capture window.
    _get_hdlab_dense_lib()
    key = (device.index, stream.cuda_stream)
    ws = _HDLAB_WS.get(key)
    if ws is None:
        with torch.cuda.stream(stream):
            ws = torch.zeros(_HDLAB_WS_BYTES, dtype=torch.uint8, device=device)
        _HDLAB_WS[key] = ws
    # Only the primary (`cur`) workspace may become the capture fallback; the aux
    # stream work-alike (`ws_aux`) must never be aliased by a captured kernel.
    if allow_capture_default and device.index not in _HDLAB_CAPTURE_WS:
        _HDLAB_CAPTURE_WS[device.index] = ws
    return ws


def _get_hdlab_ws(device: torch.device) -> torch.Tensor | None:
    cur = torch.cuda.current_stream(device)
    # 1) A workspace dedicated to this exact stream always wins (`aux` -> `ws_aux`).
    ws = _HDLAB_WS.get((device.index, cur.cuda_stream))
    if ws is not None:
        return ws
    # 2) Inside capture, only the single private capture stream may borrow the
    #    zeroed default workspace; a second distinct stream gets `None` so the
    #    caller falls back to `canoziia` instead of aliasing a live workspace.
    if torch.cuda.is_current_stream_capturing():
        sid = cur.cuda_stream
        bound = _HDLAB_CAPTURE_STREAM.get(device.index)
        if bound is None:
            _HDLAB_CAPTURE_STREAM[device.index] = sid
            return _HDLAB_CAPTURE_WS.get(device.index)
        if bound == sid:
            return _HDLAB_CAPTURE_WS.get(device.index)
        return None
    _HDLAB_CAPTURE_STREAM.pop(device.index, None)
    return _alloc_hdlab_ws(device, cur)


def _hdlab_dense_sel_match(M: int, K: int, N: int) -> bool:
    """Empirically proven GPU-0 (122-SM) winning split_k==1 (0 B ws) cells
    for hdlab decode GEMM where canoziia KSPLIT_NOBAR=1 has no TP4 entry.
    M<=32 stays on canoziia KSPLIT_NOBAR=1 (which matches/beats hdlab with 0 B ws)."""
    if M < 33 or M > 192:
        return False
    if (K, N) == (576, 5120):
        return True
    if (K, N) == (2048, 5120) and (M <= 48 or M >= 129):
        return True
    return False


def _hdlab_dense_needs_ws(M: int, K: int, N: int) -> bool:
    """Shapes/M-ranges whose mxfp8_sm80 tuned plan uses split_k == 1 never touch
    `workspace` (bounded_splits returns 1 for nullptr), so they need 0 B ws and
    can run race-free on any stream including aux_stream()."""
    if (K, N) == (576, 5120):
        return False
    if (K, N) == (2048, 5120) and M >= 33:
        return False
    return True


def try_apply(x: torch.Tensor, layer, size_n: int, size_k: int, bias):
    """Returns the output or None (caller falls back to Marlin)."""
    if not getattr(layer, "_dense_mxfp8_ok", False) or bias is not None:
        return None
    x2 = x.reshape(-1, x.shape[-1])
    M = x2.size(0)
    if (
        M < 1
        or x2.dtype != torch.bfloat16
        or x2.stride(1) != 1
        or x2.stride(0) % 8
        or x2.data_ptr() % 16
    ):
        return None
    sel = select(M, size_k, size_n, _sm_count(x2.device))
    if sel is None:
        return None
    kind, cfg, arg = sel
    scr = scratch(x2.device)
    if scr is None:
        return None
    part, cnt, part4 = scr
    if kind != "streamk" and arg > 1 and part4.numel() < arg * M * size_n:
        return None
    ops = _ops()
    if not hasattr(ops, "streamk"):
        return None
    out = torch.empty(M, size_n, dtype=torch.bfloat16, device=x2.device)
    w, s = layer.weight, layer.weight_scale.view(torch.uint8)
    if (
        os.environ.get("VLLM_OPT_DENSE_HDLAB_SEL", "0") == "1"
        and M >= 1
        and _hdlab_dense_sel_match(M, size_k, size_n)
        and bias is None
        and w.is_contiguous()
        and s.is_contiguous()
        and x2.is_contiguous()
        and (x2.data_ptr() & 15) == 0
        and (size_n & 63) == 0
        and (size_k & 63) == 0
        # Exact Marlin MXFP8 layout proves padded_k == size_k, padded_n == size_n.
        and w.ndim == 2
        and w.dtype == torch.int32
        and w.size(1) == size_n * 4
        and w.size(0) * 16 == size_k
    ):
        _hlib = _get_hdlab_dense_lib()
        _rep = (size_k, size_n) == (5120, 1792)
        _kfn = None
        if _hlib:
            _kfn = getattr(
                _hlib,
                "sm80_mxfp8_decode_gemm_replicated"
                if _rep
                else "sm80_mxfp8_decode_gemm",
                None,
            )
            # Fail closed: `qkv_a` (5120, 1792) is padded/replicated and MUST NOT be
            # served by the non-replicated kernel; and never dispatch without the
            # exact workspace-byte query (a guessed 0 would silently OOB).
            if _kfn is None or not hasattr(
                _hlib, "sm80_mxfp8_decode_workspace_bytes"
            ):
                _hlib = False
        _needs_ws = _hdlab_dense_needs_ws(M, size_k, size_n)
        _hws = _get_hdlab_ws(x2.device) if (_hlib and _needs_ws) else None
        if _hlib and _kfn is not None and (not _needs_ws or _hws is not None):
            _ws_ok = True
            _ws_ptr = 0
            if _needs_ws:
                _need = int(_hlib.sm80_mxfp8_decode_workspace_bytes(M, size_n))
                _ws_ok = _hws is not None and _hws.numel() >= _need
                if _ws_ok:
                    _ws_ptr = _hws.data_ptr()
            if _ws_ok:
                _rc = _kfn(
                    x2.data_ptr(), w.data_ptr(), s.data_ptr(), 0,
                    out.data_ptr(), _ws_ptr,
                    M, size_n, size_k, size_n, size_k,
                    torch.cuda.current_stream(x2.device).cuda_stream,
                )
                if _rc == 0:
                    if not getattr(try_apply, "_hdlab_dense_sel_logged", False):
                        try_apply._hdlab_dense_sel_logged = True
                        import logging as _logging
                        _logging.getLogger(__name__).info(
                            "VLLM_OPT_DENSE_HDLAB_SEL ACTIVE: M=%d K=%d N=%d %s (0B split_k=1)",
                            M, size_k, size_n,
                            "replicated" if _rep else "plain",
                        )
                    return out.reshape(*x.shape[:-1], size_n)
    if kind == "ksplit_nobar" and hasattr(ops, "ksplit_nobarrier"):
        ops.ksplit_nobarrier(x2, w, s, out, part, cfg)
    elif kind == "streamk":
        ops.streamk(x2, w, s, out, part, cnt, cfg, arg)
    elif kind == "splitk":
        ops.splitk(x2, w, s, out, part4, cfg, arg)
    else:
        ops.splitk_wide(x2, w, s, out, part4, cfg, arg)
    return out.reshape(*x.shape[:-1], size_n)




def try_apply_swiglu(x: torch.Tensor, layer, limit: float = 0.0) -> torch.Tensor | None:
    """Fused gate_up_proj + SiluAndMul(WithClamp) writing [..., N//2] directly."""
    if (
        not getattr(layer, "_dense_mxfp8_ok", False)
        or getattr(layer, "bias", None) is not None
        or getattr(layer, "gather_output", False)
    ):
        return None
    size_k = layer.input_size_per_partition
    size_n = layer.output_size_per_partition
    if size_n % 128 != 0:
        return None
    x2 = x.reshape(-1, x.shape[-1])
    M = x2.size(0)
    if (
        M < 1
        or M > 384
        or x2.dtype != torch.bfloat16
        or x2.stride(1) != 1
        or x2.stride(0) % 8
        or x2.data_ptr() % 16
    ):
        return None
    ops = _ops()
    scr = scratch(x2.device)
    if scr is None:
        return None
    part, _cnt, part4 = scr
    w, s = layer.weight, layer.weight_scale.view(torch.uint8)
    # <<< OPT_TP4_KSPLIT_SWIGLU_BEGIN
    if (
        _opt_tp4_ksplit_enabled()
        and size_k == 5120
        and size_n == 1152
    ):
        _tp4_sw = _opt_tp4_ksplit_swiglu_lookup(M)
        if (
            _tp4_sw is not None
            and hasattr(ops, "ksplit_nobarrier_swiglu")
            and _ksplit_nobar_swiglu_fits(_tp4_sw, size_n, _sm_count(x2.device))
        ):
            _tp4_sw_out = torch.empty(M, size_n // 2, dtype=torch.bfloat16, device=x2.device)
            ops.ksplit_nobarrier_swiglu(x2, w, s, _tp4_sw_out, part, _tp4_sw, float(limit))
            return _tp4_sw_out.reshape(*x.shape[:-1], size_n // 2)
    # >>> OPT_TP4_KSPLIT_SWIGLU_END
    half_n = size_n // 2
    if M <= 32:
        # On SP=True backbone (5120, 4608), shared_w13 runs on aux_stream()
        # concurrently with mxfp4_dec2; at M > 8 fall through to lock-free
        # splitk_swiglu. For DSpark (5120, 2304) on main stream, ksplit_nobarrier
        # swiglu wins up to M=32.
        _sw_cfgs = {
            (5120, 1152): (0, 13, None, None),  # TP=4 shared_w13
            (5120, 2304): (3, 13, 33, 43),      # TP=2 DSpark shared_w13 (M<=32)
            (5120, 4608): (2, None, None, None),  # SP=True backbone shared_w13 (M<=8 only)
        }
        sw_quad = _sw_cfgs.get((size_k, size_n))
        if sw_quad is not None and hasattr(ops, "ksplit_nobarrier_swiglu"):
            idx = 0 if M <= 8 else (1 if M <= 16 else (2 if M <= 24 else 3))
            cfg_sw = sw_quad[idx]
            if cfg_sw is not None and _ksplit_nobar_swiglu_fits(
                cfg_sw, size_n, _sm_count(x2.device)
            ):
                out = torch.empty(M, half_n, dtype=torch.bfloat16, device=x2.device)
                ops.ksplit_nobarrier_swiglu(x2, w, s, out, part, cfg_sw, float(limit))
                return out.reshape(*x.shape[:-1], half_n)
        if M <= 8:
            return None
    sel = select(M, size_k, size_n, _sm_count(x2.device))
    if sel is None:
        return None
    kind, cfg, arg = sel
    if arg < 2 or part4.numel() < arg * M * size_n:
        return None
    if kind == "splitk" and hasattr(ops, "splitk_swiglu"):
        out = torch.empty(M, half_n, dtype=torch.bfloat16, device=x2.device)
        ops.splitk_swiglu(x2, w, s, out, part4, cfg, arg, float(limit))
        return out.reshape(*x.shape[:-1], half_n)
    if kind == "splitk_wide" and hasattr(ops, "splitk_wide_swiglu"):
        out = torch.empty(M, half_n, dtype=torch.bfloat16, device=x2.device)
        ops.splitk_wide_swiglu(x2, w, s, out, part4, cfg, arg, float(limit))
        return out.reshape(*x.shape[:-1], half_n)
    return None


def try_apply_split(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    size_n0: int,
    size_n1: int,
    size_k: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused GEMM writing two contiguous outputs ([..., size_n0], [..., size_n1]) directly."""
    size_n = size_n0 + size_n1
    x2 = x.reshape(-1, x.shape[-1])
    M = x2.size(0)
    if (
        M < 1
        or x2.dtype != torch.bfloat16
        or x2.stride(1) != 1
        or x2.stride(0) % 8
        or x2.data_ptr() % 16
        or size_n0 % 64 != 0
        or size_n1 % 64 != 0
    ):
        return None
    sel = select(M, size_k, size_n, _sm_count(x2.device))
    if sel is None:
        return None
    kind, cfg, arg = sel
    scr = scratch(x2.device)
    if scr is None:
        return None
    part, cnt, part4 = scr
    if kind != "streamk" and arg > 1 and part4.numel() < arg * M * size_n:
        return None
    ops = _ops()
    if not hasattr(ops, "streamk"):
        return None
    s = weight_scale.view(torch.uint8)
    lead = x.shape[:-1]
    if M == 1 or not hasattr(ops, "streamk_split"):
        out = torch.empty(M, size_n, dtype=torch.bfloat16, device=x2.device)
        if kind == "ksplit_nobar" and hasattr(ops, "ksplit_nobarrier"):
            ops.ksplit_nobarrier(x2, weight, s, out, part, cfg)
        elif kind == "streamk":
            ops.streamk(x2, weight, s, out, part, cnt, cfg, arg)
        elif kind == "splitk":
            ops.splitk(x2, weight, s, out, part4, cfg, arg)
        else:
            ops.splitk_wide(x2, weight, s, out, part4, cfg, arg)
        o0 = out[:, :size_n0].contiguous().reshape(*lead, size_n0)
        o1 = out[:, size_n0:].contiguous().reshape(*lead, size_n1)
        return o0, o1
    out0 = torch.empty(M, size_n0, dtype=torch.bfloat16, device=x2.device)
    out1 = torch.empty(M, size_n1, dtype=torch.bfloat16, device=x2.device)
    if kind == "ksplit_nobar" and hasattr(ops, "ksplit_nobarrier_split"):
        ops.ksplit_nobarrier_split(x2, weight, s, out0, out1, part, cfg)
    elif kind == "streamk":
        ops.streamk_split(x2, weight, s, out0, out1, part, cnt, cfg, arg)
    elif kind == "splitk":
        ops.splitk_split(x2, weight, s, out0, out1, part4, cfg, arg)
    else:
        ops.splitk_wide_split(x2, weight, s, out0, out1, part4, cfg, arg)
    return out0.reshape(*lead, size_n0), out1.reshape(*lead, size_n1)


# ---- Optional bitwise-identical MoE router fast path (VLLM_DSV41_FAST_GATE_TOPK=1, default off)
def fast_gate_topk_enabled() -> bool:
    return os.environ.get("VLLM_DSV41_FAST_GATE_TOPK", "0") == "1"


def try_gate_gemv(x: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype | None):
    """Bitwise-identical CUDA replacement for Triton bf16_gemv on M=1..6."""
    if not fast_gate_topk_enabled() or out_dtype != torch.float32:
        return None
    if x.ndim != 2 or weight.ndim != 2 or not x.is_cuda or not weight.is_cuda:
        return None
    M, K = x.shape
    E, Kw = weight.shape
    if (
        M < 1
        or M > 6
        or K < 8
        or K % 8 != 0
        or Kw != K
        or E < 1
        or x.device != weight.device
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or x.data_ptr() % 16 != 0
        or weight.data_ptr() % 16 != 0
    ):
        return None
    ops = _ops()
    if not hasattr(ops, "gate_gemv"):
        return None
    out = torch.empty(M, E, dtype=torch.float32, device=x.device)
    ops.gate_gemv(x, weight, out)
    return out


def try_dsv4_topk(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    indices_dtype: torch.dtype,
    routed_scaling_factor: float,
    input_ids: torch.Tensor | None = None,
    bias_vl: torch.Tensor | None = None,
    image_sentinel_lo: int = 0,
):
    """Bitwise-identical CUDA replacement for Triton dsv4_topk."""
    if not fast_gate_topk_enabled():
        return None
    if (
        gating_output.ndim != 2
        or not gating_output.is_cuda
        or not correction_bias.is_cuda
        or gating_output.device != correction_bias.device
        or gating_output.dtype != torch.float32
        or correction_bias.dtype != torch.float32
        or not gating_output.is_contiguous()
        or not correction_bias.is_contiguous()
        or indices_dtype not in (torch.int32, torch.uint32, torch.int64)
    ):
        return None
    M, E = gating_output.shape
    if (
        M < 1
        or E not in (256, 384)
        or correction_bias.shape != (E,)
        or gating_output.data_ptr() % 16 != 0
        or correction_bias.data_ptr() % 16 != 0
    ):
        return None
    if bias_vl is not None and image_sentinel_lo > 0:
        if (
            input_ids is None
            or not input_ids.is_cuda
            or not bias_vl.is_cuda
            or input_ids.device != gating_output.device
            or bias_vl.device != gating_output.device
            or input_ids.dtype not in (torch.int32, torch.int64)
            or not input_ids.is_contiguous()
            or input_ids.numel() < M
            or bias_vl.dtype != torch.float32
            or not bias_vl.is_contiguous()
            or bias_vl.shape != (E,)
            or bias_vl.data_ptr() % 16 != 0
        ):
            return None
    ops = _ops()
    if not hasattr(ops, "dsv4_topk"):
        return None
    topk_weights = gating_output.new_empty((M, 6), dtype=torch.float32)
    topk_ids = gating_output.new_empty((M, 6), dtype=indices_dtype)
    ops.dsv4_topk(
        gating_output,
        correction_bias,
        topk_weights,
        topk_ids,
        float(routed_scaling_factor),
        input_ids,
        bias_vl,
        int(image_sentinel_lo),
    )
    return topk_weights, topk_ids
