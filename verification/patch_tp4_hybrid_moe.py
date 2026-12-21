#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track #7: Pure TP=4 Hybrid Hot/Cold MoE overlay patcher.

Targets `dsv4_mxfp4_decode.py` (`_try_run_v2`) and injects an idempotent
BEGIN/END block gated by `VLLM_OPT_TP4_HYBRID_MOE=1` (default 0, fail-closed
to the native dsv4_mxfp4_decode path):

  * `sm80_align_hybrid_tp4` partitions slots per expert:
      - cold  experts (0 < cnt <= thresh): native ops2.gemm W13 + W2 on main_s
      - hot   experts (cnt > thresh)     : libmxfp4_bf16tc.so
        opt_mxfp4_bf16tc_w13_swiglu + opt_mxfp4_bf16tc_w2 on aux_s
  * Both streams write disjoint slot rows into `out`; aux_s joins main_s via
    CUDA events. Zero host sync / zero allocations that require capture-time
    host work; the library and dynamic-SMEM attributes are loaded/initialised
    eagerly outside capture.
  * Output semantics mirror native `_try_run_v2`: when `fsum` is active the
    block finalises moe_sum into `output` and returns `(y, True)`; otherwise it
    returns `(out, False)` so the caller runs the normal finalize path.

Env knobs:
  VLLM_OPT_TP4_HYBRID_MOE=1
  VLLM_OPT_TP4_HYBRID_MIN_M=128
  VLLM_OPT_TP4_HYBRID_THRESH=8
  VLLM_OPT_TP4_HYBRID_BM=16|32
  VLLM_OPT_TP4_HYBRID_CONCURRENT=1
  VLLM_OPT_TP4_HYBRID_MID_MIN_M=128 (<=0 disables the Mid-M bucket)
  VLLM_OPT_TP4_HYBRID_MID_THRESH=8
  VLLM_OPT_TP4_HYBRID_MID_BM=16|32
  VLLM_OPT_TP4_HYBRID_E128_THRESH=0 (if >0 overrides thresh for E=128)
  VLLM_OPT_TP4_HYBRID_COLD_W13_CFG="" (c1|c11|c13 overrides cold W13 cfg/ks)
  VLLM_OPT_TP4_HYBRID_COLD_W2_CFG="" (c2|c4|c5|c11|c12|c13 or numeric
                                     overrides cold W2 cfg; invalid/empty fails
                                     closed to _tp4_w2_cfg(M))
  VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M=128
  VLLM_OPT_TP4_DEC2_270W_TABLE=1 (gates optional --dec2-table-json overrides
                                 inside _tp4_w13_cfg/_tp4_w2_cfg; only emitted
                                 when --dec2-table-json is supplied)
  VLLM_OPT_TP4_HYBRID_LIB=/opt/opt20pct/libmxfp4_bf16tc.so
  VLLM_OPT_DEFER_COEFF_FIX=1 (fires pending mhc coefficients at try_run top)

Also injects an idempotent OPT_TP4_HYBRID_WILL_USE marker region into
`will_use_hybrid()` so `marlin_moe.py` skips the redundant per-layer
`moe_align_block_size` for eligible Pure TP=4 (expert_map is None) calls,
and an OPT_DEFER_COEFF_FIX marker region at the top of `try_run()` so
`fire_pending_mhc_coeff(dev)` overlaps CoefficientsMmaBf16 behind MoE for
all M <= 192 (both E=384 and E=128).

Finally, injects an OPT_TP4_HYBRID_SCALES_OK marker region replacing
`_scales_ok`: an eager `_scales_ok(s, 254)` call now populates both
`(ptr, 254)` and `ptr` (`<= 128`) cache entries from a single host sync so
CUDA-graph capture queries always hit cache, and an uncached capture-time
`_scales_ok(s, 128)` miss logs a fallback warning when the hybrid flag is on.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import py_compile
import re
import shutil
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SRC = str(
    (
        Path(__file__).resolve().parent.parent / "overlays-1214" / "dsv4_mxfp4_decode.py"
        if (Path(__file__).resolve().parent.parent / "overlays-1214" / "dsv4_mxfp4_decode.py").is_file()
        else Path(__file__).resolve().parent.parent / "overlays" / "dsv4_mxfp4_decode.py"
    )
)
CU_PATH = os.path.join(HERE, "mxfp4_bf16tc_sm80.cu")
if not os.path.isfile(CU_PATH):
    CU_PATH = os.path.join(HERE, "..", "kernels", "mxfp4_bf16tc_sm80.cu")

BEGIN_MARK = "# <<< OPT_TP4_HYBRID_MOE_BEGIN"
END_MARK = "# >>> OPT_TP4_HYBRID_MOE_END"

BEGIN_C13 = "# <<< OPT_TP4_W13_C13_MIN_M_BEGIN"
END_C13 = "# >>> OPT_TP4_W13_C13_MIN_M_END"
C13_ANCHOR = "    if M <= 127:\n"
C13_REPLACEMENT = '    if M < int(os.environ.get("VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M", "128")):\n'

BEGIN_WILL_USE = "# <<< OPT_TP4_HYBRID_WILL_USE_BEGIN"
END_WILL_USE = "# >>> OPT_TP4_HYBRID_WILL_USE_END"
WILL_USE_ANCHOR = (
    "    if not (enabled() and hybrid_marlin_enabled()):\n"
    "        return False\n"
)

BEGIN_DEFER = "# <<< OPT_DEFER_COEFF_FIX_BEGIN"
END_DEFER = "# >>> OPT_DEFER_COEFF_FIX_END"
DEFER_ANCHOR = (
    "    summed=False: tensor is the [M*topk, K] w2 output (caller runs moe_sum);\n"
    "    summed=True: tensor is the final [M, K] output (fused moe_sum, v2 only).\n"
    '    """\n'
)
DEFER_BLOCK = (
    "    # <<< OPT_DEFER_COEFF_FIX_BEGIN\n"
    "    if (\n"
    '        os.environ.get("VLLM_OPT_DEFER_COEFF_FIX", "1") == "1"\n'
    "        and hidden_states is not None\n"
    "        and hidden_states.is_cuda\n"
    "    ):\n"
    "        fire_pending_mhc_coeff(hidden_states.device)\n"
    "    # >>> OPT_DEFER_COEFF_FIX_END\n"
)

BEGIN_COLD_W2 = "# <<< OPT_TP4_HYBRID_COLD_W2_BEGIN"
END_COLD_W2 = "# >>> OPT_TP4_HYBRID_COLD_W2_END"
COLD_W2_ANCHOR = "                _h_w2_cfg = _tp4_w2_cfg(M)\n"
COLD_W2_BLOCK = "\n".join([
    "                # <<< OPT_TP4_HYBRID_COLD_W2_BEGIN",
    "                _h_w2_cfg = _tp4_w2_cfg(M)",
    "                _h_cold_w2 = os.environ.get(",
    '                    "VLLM_OPT_TP4_HYBRID_COLD_W2_CFG", ""',
    "                ).strip().lower()",
    "                if _h_cold_w2:",
    "                    _h_cold_w2_map = {",
    '                        "c2": 2, "2": 2,',
    '                        "c4": 4, "4": 4,',
    '                        "c5": 5, "5": 5,',
    '                        "c11": 11, "11": 11,',
    '                        "c12": 12, "12": 12,',
    '                        "c13": 13, "13": 13,',
    "                    }",
    "                    _h_cold_w2_id = _h_cold_w2_map.get(_h_cold_w2)",
    "                    if _h_cold_w2_id is not None:",
    "                        _h_w2_cfg = _h_cold_w2_id",
    "                # >>> OPT_TP4_HYBRID_COLD_W2_END",
]) + "\n"

BEGIN_DEC2_W2 = "    # <<< OPT_TP4_DEC2_270W_W2_BEGIN"
END_DEC2_W2 = "    # >>> OPT_TP4_DEC2_270W_W2_END"
DEC2_W2_ANCHOR = (
    '    env = os.environ.get("VLLM_DSV4_MXFP4_TP4_W2_CFG")\n'
    '    if env is not None:\n'
    '        return int(env)\n'
)
BEGIN_DEC2_W13 = "    # <<< OPT_TP4_DEC2_270W_W13_BEGIN"
END_DEC2_W13 = "    # >>> OPT_TP4_DEC2_270W_W13_END"
DEC2_W13_ANCHOR = (
    '    if dq not in (0, 3):\n'
    '        return 4, 4\n'
    '    if M == 1:\n'
    '        return 4, 4\n'
)
DEC2_W13_CFG_KS = {1: 2, 2: 4, 4: 4, 10: 4, 11: 5, 13: 1}
DEC2_W13_CFGS = set(DEC2_W13_CFG_KS)
DEC2_W2_CFGS = {2, 4, 5, 11, 12, 13}
MIN_DEC2_COS = 0.9995
MIN_DEC2_SPEEDUP = 1.005

BEGIN_SCALES_OK = "# <<< OPT_TP4_HYBRID_SCALES_OK_BEGIN"
END_SCALES_OK = "# >>> OPT_TP4_HYBRID_SCALES_OK_END"
SCALES_OK_ANCHOR = (
    "def _scales_ok(s: torch.Tensor, limit: int = 128) -> bool | None:\n"
    "    key = s.data_ptr() if limit == 128 else (s.data_ptr(), limit)\n"
    "    ok = _SCALE_OK.get(key)\n"
    "    if ok is None:\n"
    "        if torch.cuda.is_current_stream_capturing():\n"
    "            return None\n"
    "        ok = int(s.view(torch.uint8).max().item()) <= limit\n"
    "        _SCALE_OK[key] = ok\n"
    "        if not ok:\n"
    "            logger.warning(\n"
    '                "VLLM_DSV4_MXFP4_DECODE: a layer has e8m0 scales > %d; "\n'
    '                "it keeps the Marlin path",\n'
    "                limit,\n"
    "            )\n"
    "    return ok\n"
)
SCALES_OK_BODY = (
    "def _scales_ok(s: torch.Tensor, limit: int = 128) -> bool | None:\n"
    "    key = s.data_ptr() if limit == 128 else (s.data_ptr(), limit)\n"
    "    ok = _SCALE_OK.get(key)\n"
    "    if ok is None:\n"
    "        if torch.cuda.is_current_stream_capturing():\n"
    "            if (\n"
    "                limit == 128\n"
    '                and os.environ.get("VLLM_OPT_TP4_HYBRID_MOE", "0") == "1"\n'
    "            ):\n"
    "                logger.warning_once(\n"
    '                    "VLLM_OPT_TP4_HYBRID_MOE: _scales_ok(..., 128) missed cache "\n'
    '                    "during CUDA graph capture; falling back to dec2"\n'
    "                )\n"
    "            return None\n"
    "        max_val = int(s.view(torch.uint8).max().item())\n"
    "        ok = max_val <= limit\n"
    "        _SCALE_OK[key] = ok\n"
    "        if limit != 128 and s.data_ptr() not in _SCALE_OK:\n"
    "            _SCALE_OK[s.data_ptr()] = max_val <= 128\n"
    "        elif limit == 128 and (s.data_ptr(), 254) not in _SCALE_OK:\n"
    "            _SCALE_OK[(s.data_ptr(), 254)] = max_val <= 254\n"
    "        if not ok:\n"
    "            logger.warning(\n"
    '                "VLLM_DSV4_MXFP4_DECODE: a layer has e8m0 scales > %d; "\n'
    '                "using fallback path",\n'
    "                limit,\n"
    "            )\n"
    "    return ok\n"
)

ANCHOR = "    # Wave 35a Hybrid small/large MoE path for EP=6 NI=2304 (M >= 192):"

ARG_INIT = []
ARG_W13 = [
    "c_void_p", "c_void_p", "c_void_p", "c_void_p",
    "c_void_p", "c_void_p", "c_void_p",
    "c_int", "c_int", "c_int", "c_int",
    "c_int", "c_int", "c_int", "c_int",
    "c_float", "c_void_p",
]
ARG_W2 = [
    "c_void_p", "c_void_p", "c_void_p", "c_void_p",
    "c_void_p", "c_void_p", "c_void_p", "c_void_p",
    "c_int", "c_int", "c_int", "c_int",
    "c_int", "c_int", "c_int", "c_int",
    "c_int", "c_void_p",
]
ARG_ALIGN = [
    "c_void_p", "c_int", "c_int", "c_int", "c_int", "c_int",
    "c_void_p", "c_void_p", "c_void_p",
    "c_void_p", "c_void_p", "c_void_p", "c_int64",
]


def _render_argtypes(names: list[str], prefix: str) -> str:
    return ", ".join(f"{prefix}.{n}" for n in names)


def render_block() -> str:
    init_at = _render_argtypes(ARG_INIT, "_hct")
    w13_at = _render_argtypes(ARG_W13, "_hct")
    w2_at = _render_argtypes(ARG_W2, "_hct")
    al_at = _render_argtypes(ARG_ALIGN, "_hct")
    block = r'''    # <<< OPT_TP4_HYBRID_MOE_BEGIN
    # Track #7: Pure TP=4 hybrid hot/cold MoE (fail-closed to native dec2).
    # bias1/bias2 are already guaranteed None by try_run() before _try_run_v2.
    def _h_env_int(_name, _default):
        try:
            _raw = os.environ.get(_name, "")
            return int(_raw) if _raw.strip() != "" else int(_default)
        except Exception:
            return int(_default)
    _h_min_m = _h_env_int("VLLM_OPT_TP4_HYBRID_MIN_M", 128)
    _h_mid_raw = _h_env_int("VLLM_OPT_TP4_HYBRID_MID_MIN_M", 128)
    _h_eff_min = min(_h_min_m, _h_mid_raw) if _h_mid_raw > 0 else _h_min_m
    if (
        os.environ.get("VLLM_OPT_TP4_HYBRID_MOE", "0") == "1"
        and ni == 576
        and expert_map is None
        and limit is not None
        and dq in (0, 3)
        and M >= _h_eff_min
        and M <= _max_tokens()
        and slots <= 4096
        and 1 <= int(w1.size(0)) <= 512
        and tuple(w1.shape) == (int(w1.size(0)), _K // 16, 4 * ni)
        and tuple(w2.shape) == (int(w1.size(0)), ni // 16, 2 * _K)
        and w1.dtype == torch.int32
        and w2.dtype == torch.int32
        and w1_scale.is_contiguous()
        and w2_scale.is_contiguous()
        and topk_weights.dtype == torch.float32
        and topk_weights.is_contiguous()
    ):
        _h_lib = getattr(_try_run_v2, "_opt_tp4_hybrid_lib", None)
        _h_devs = getattr(_try_run_v2, "_opt_tp4_hybrid_devs", None)
        if _h_devs is None:
            _h_devs = set()
            _try_run_v2._opt_tp4_hybrid_devs = _h_devs
        if _h_lib is None:
            if torch.cuda.is_current_stream_capturing():
                _h_lib = False
            else:
                import ctypes as _hct
                _h_path = (
                    os.environ.get("VLLM_OPT_TP4_HYBRID_LIB")
                    or os.environ.get("OPT_BF16TC_MOE_LIB")
                    or os.environ.get("VLLM_OPT_BF16TC_MOE_LIB")
                    or "/opt/opt20pct/libmxfp4_bf16tc.so"
                )
                _h_lib = False
                try:
                    if os.path.isfile(_h_path):
                        _h_cdll = _hct.CDLL(_h_path)
                        if all(
                            hasattr(_h_cdll, _n)
                            for _n in (
                                "sm80_align_hybrid_tp4",
                                "opt_mxfp4_bf16tc_init",
                                "opt_mxfp4_bf16tc_w13_swiglu",
                                "opt_mxfp4_bf16tc_w2",
                            )
                        ):
                            _h_cdll.opt_mxfp4_bf16tc_init.argtypes = [__INIT_AT__]
                            _h_cdll.opt_mxfp4_bf16tc_init.restype = _hct.c_int
                            _h_cdll.opt_mxfp4_bf16tc_w13_swiglu.argtypes = [__W13_AT__]
                            _h_cdll.opt_mxfp4_bf16tc_w13_swiglu.restype = _hct.c_int
                            _h_cdll.opt_mxfp4_bf16tc_w2.argtypes = [__W2_AT__]
                            _h_cdll.opt_mxfp4_bf16tc_w2.restype = _hct.c_int
                            _h_cdll.sm80_align_hybrid_tp4.argtypes = [__AL_AT__]
                            _h_cdll.sm80_align_hybrid_tp4.restype = _hct.c_int
                            _h_lib = _h_cdll
                except Exception:
                    _h_lib = False
                _try_run_v2._opt_tp4_hybrid_lib = _h_lib
        if (
            _h_lib
            and dev.index not in _h_devs
            and not torch.cuda.is_current_stream_capturing()
        ):
            try:
                with torch.cuda.device(dev):
                    _h_init_rc = int(_h_lib.opt_mxfp4_bf16tc_init())
                if _h_init_rc == 0:
                    _h_devs.add(dev.index)
            except Exception:
                pass
        if (
            _h_lib
            and dev.index in _h_devs
            and _scales_ok(w1_scale, 128) is True
            and _scales_ok(w2_scale, 128) is True
        ):
            _h_e = int(w1.size(0))
            if _h_mid_raw > 0 and _h_mid_raw <= M < _h_min_m:
                _h_thresh = _h_env_int("VLLM_OPT_TP4_HYBRID_MID_THRESH", 8)
                _h_bm = _h_env_int("VLLM_OPT_TP4_HYBRID_MID_BM", 16)
            else:
                _h_thresh = _h_env_int("VLLM_OPT_TP4_HYBRID_THRESH", 8)
                _h_bm = _h_env_int("VLLM_OPT_TP4_HYBRID_BM", 16)
            _h_e128_th = _h_env_int("VLLM_OPT_TP4_HYBRID_E128_THRESH", 0)
            if _h_e == 128 and _h_e128_th > 0:
                _h_thresh = _h_e128_th
            if _h_bm not in (16, 32):
                _h_bm = 16
            _h_tid = (
                topk_ids if topk_ids.dtype == torch.int32
                else topk_ids.to(torch.int32)
            )
            if not _h_tid.is_contiguous():
                _h_tid = _h_tid.contiguous()
            _h_max_sm = (slots + _h_e * 7) // 8 + 2
            _h_max_lg_e = min(_h_e, slots // max(_h_thresh + 1, 1))
            _h_max_lg = (slots + _h_max_lg_e * (_h_bm - 1)) // _h_bm + 2
            _h_s_sm = torch.empty(_h_max_sm * 8, dtype=torch.int32, device=dev)
            _h_e_sm = torch.empty(_h_max_sm, dtype=torch.int32, device=dev)
            _h_n_sm = torch.empty(1, dtype=torch.int32, device=dev)
            _h_s_lg = torch.empty(_h_max_lg * _h_bm, dtype=torch.int32, device=dev)
            _h_e_lg = torch.empty(_h_max_lg, dtype=torch.int32, device=dev)
            _h_n_lg = torch.empty(1, dtype=torch.int32, device=dev)
            _h_main = torch.cuda.current_stream(dev)
            with torch.cuda.device(dev):
                _h_rc = int(_h_lib.sm80_align_hybrid_tp4(
                    _h_tid.data_ptr(), int(slots), _h_e, _h_thresh, 8, _h_bm,
                    _h_s_sm.data_ptr(), _h_e_sm.data_ptr(), _h_n_sm.data_ptr(),
                    _h_s_lg.data_ptr(), _h_e_lg.data_ptr(), _h_n_lg.data_ptr(),
                    _h_main.cuda_stream,
                ))
            if _h_rc == 0:
                _h_mid = intermediate_cache2.reshape(-1)[: slots * ni].view(slots, ni)
                _h_out = intermediate_cache13.reshape(-1)[: slots * _K].view(slots, _K)
                _h_tw = topk_weights.view(-1)
                _h_tw_w2 = (
                    _h_tw if mul_topk_weights_in_gemm2
                    else torch.empty(0, dtype=torch.float32, device=dev)
                )
                _h_mul_tw = 1 if mul_topk_weights_in_gemm2 else 0
                _h_tw_ptr = _h_tw.data_ptr() if mul_topk_weights_in_gemm2 else 0
                _h_w1s = w1_scale.view(torch.uint8)
                _h_w2s = w2_scale.view(torch.uint8)
                _h_w13_cfg, _h_w13_ks = _tp4_w13_cfg(M, dq, True)
                _h_cold_w13 = os.environ.get(
                    "VLLM_OPT_TP4_HYBRID_COLD_W13_CFG", ""
                ).strip().lower()
                if _h_cold_w13 in ("c1", "c11", "c13"):
                    # Exact native (cfg_id, part_ks) at fused_act=True per
                    # _tp4_w13_cfg(): c1=(1,2), c11=(11,5), c13=(13,1).
                    _h_w13_cfg, _h_w13_ks = {
                        "c1": (1, 2),
                        "c11": (11, 5),
                        "c13": (13, 1),
                    }[_h_cold_w13]
                # Empty/unrecognized values fail closed to _tp4_w13_cfg().
__COLD_W2_BLOCK__                _h_part = (
                    torch.empty(1, dtype=torch.float32, device=dev)
                    if _h_w13_ks <= 1
                    else torch.empty(
                        max(int(_h_w13_ks), 1) * slots * 2 * ni,
                        dtype=torch.float32, device=dev,
                    )
                )
                _h_dummy = torch.empty(0, dtype=torch.bfloat16, device=dev)
                _h_use_conc = (
                    os.environ.get("VLLM_OPT_TP4_HYBRID_CONCURRENT", "1") == "1"
                    and _hybrid_stream(dev) is not None
                )
                if _h_use_conc:
                    _h_aux = _hybrid_stream(dev)
                    ev_start = torch.cuda.Event()
                    ev_done = torch.cuda.Event()
                    ev_start.record(_h_main)
                # 2. Cold experts (0 < cnt <= thresh) -> native dec2 on main_s.
                ops2.gemm(
                    hidden_states,
                    w1,
                    _h_w1s,
                    _h_s_sm,
                    _h_e_sm,
                    _h_n_sm,
                    _h_tw,
                    topk,
                    slots,
                    _K,
                    2 * ni,
                    True,
                    _h_w13_cfg,
                    dq,
                    True,
                    limit,
                    0,
                    ctr,
                    sync,
                    _h_part,
                    _h_mid,
                )
                ops2.gemm(
                    _h_mid,
                    w2,
                    _h_w2s,
                    _h_s_sm,
                    _h_e_sm,
                    _h_n_sm,
                    _h_tw_w2,
                    topk,
                    slots,
                    ni,
                    _K,
                    False,
                    _h_w2_cfg,
                    dq,
                    False,
                    0.0,
                    0,
                    ctr,
                    sync,
                    _h_out,
                    _h_dummy,
                )
                # 3. Hot experts (cnt > thresh) -> BF16-TC w13(SwiGLU)+w2.
                if _h_use_conc:
                    with torch.cuda.stream(_h_aux):
                        _h_aux.wait_event(ev_start)
                        _h_rc = int(_h_lib.opt_mxfp4_bf16tc_w13_swiglu(
                            hidden_states.data_ptr(),
                            w1.data_ptr(),
                            _h_w1s.data_ptr(),
                            _h_mid.data_ptr(),
                            _h_s_lg.data_ptr(),
                            _h_e_lg.data_ptr(),
                            _h_n_lg.data_ptr(),
                            int(M),
                            int(2 * ni),
                            int(_K),
                            int(topk),
                            int(_h_bm),
                            int(_h_max_lg),
                            int(_h_e),
                            1,
                            float(limit),
                            _h_aux.cuda_stream,
                        ))
                        if _h_rc == 0:
                            _h_rc = int(_h_lib.opt_mxfp4_bf16tc_w2(
                                _h_mid.data_ptr(),
                                w2.data_ptr(),
                                _h_w2s.data_ptr(),
                                _h_out.data_ptr(),
                                _h_s_lg.data_ptr(),
                                _h_e_lg.data_ptr(),
                                _h_n_lg.data_ptr(),
                                _h_tw_ptr,
                                int(M),
                                int(_K),
                                int(ni),
                                int(topk),
                                _h_mul_tw,
                                int(_h_bm),
                                int(_h_max_lg),
                                int(_h_e),
                                1,
                                _h_aux.cuda_stream,
                            ))
                        ev_done.record(_h_aux)
                    _h_main.wait_event(ev_done)
                    if not torch.cuda.is_current_stream_capturing():
                        for _t in (
                            hidden_states, _h_mid, _h_out, _h_s_lg, _h_e_lg,
                            _h_n_lg, _h_tw, w1, w2, w1_scale, w2_scale,
                        ):
                            _t.record_stream(_h_aux)
                else:
                    with torch.cuda.device(dev):
                        _h_rc = int(_h_lib.opt_mxfp4_bf16tc_w13_swiglu(
                            hidden_states.data_ptr(),
                            w1.data_ptr(),
                            _h_w1s.data_ptr(),
                            _h_mid.data_ptr(),
                            _h_s_lg.data_ptr(),
                            _h_e_lg.data_ptr(),
                            _h_n_lg.data_ptr(),
                            int(M),
                            int(2 * ni),
                            int(_K),
                            int(topk),
                            int(_h_bm),
                            int(_h_max_lg),
                            int(_h_e),
                            1,
                            float(limit),
                            _h_main.cuda_stream,
                        ))
                        if _h_rc == 0:
                            _h_rc = int(_h_lib.opt_mxfp4_bf16tc_w2(
                                _h_mid.data_ptr(),
                                w2.data_ptr(),
                                _h_w2s.data_ptr(),
                                _h_out.data_ptr(),
                                _h_s_lg.data_ptr(),
                                _h_e_lg.data_ptr(),
                                _h_n_lg.data_ptr(),
                                _h_tw_ptr,
                                int(M),
                                int(_K),
                                int(ni),
                                int(topk),
                                _h_mul_tw,
                                int(_h_bm),
                                int(_h_max_lg),
                                int(_h_e),
                                1,
                                _h_main.cuda_stream,
                            ))
                if _h_rc == 0:
                    _h_log_set = getattr(_try_run_v2, "_opt_tp4_hybrid_logged", None)
                    if not isinstance(_h_log_set, set):
                        _h_log_set = set()
                        _try_run_v2._opt_tp4_hybrid_logged = _h_log_set
                    _h_log_key = (_h_e, bool(mul_topk_weights_in_gemm2))
                    if _h_log_key not in _h_log_set:
                        _h_log_set.add(_h_log_key)
                        logger.info(
                            "VLLM_OPT_TP4_HYBRID_MOE ACTIVE: M=%d slots=%d E=%d "
                            "mul_tw=%s thresh=%d bm=%d concurrent=%s",
                            M, slots, _h_e, bool(mul_topk_weights_in_gemm2),
                            _h_thresh, _h_bm, _h_use_conc,
                        )
                    # 4. Finalize (fsum) or defer to caller's moe_sum path.
                    if fsum and mul_topk_weights_in_gemm2:
                        _h_y = (
                            output if output is not None
                            else torch.empty_like(hidden_states)
                        )
                        _h_ms = _h_out.view(M, topk, _K)
                        from vllm import _custom_ops as _h_vops
                        _h_vops.moe_sum(_h_ms, _h_y)
                        return _h_y, True
                    return _h_out, False
    # Fail-closed guard: if will_use_hybrid() skipped moe_align_block_size
    # (sorted_token_ids is None) but the hybrid path declined, build the
    # block-8 alignment here so execution falls back to native dec2 (NOT Marlin).
    if sorted_token_ids is None and expert_map is None and ni == 576:
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
            moe_align_block_size as _h_fallback_align,
        )
        sorted_token_ids, expert_ids, num_tokens_post_padded = _h_fallback_align(
            topk_ids, 8, global_e, expert_map, ignore_invalid_experts=True,
        )
    # >>> OPT_TP4_HYBRID_MOE_END
'''
    return (
        block.replace("__INIT_AT__", init_at)
        .replace("__W13_AT__", w13_at)
        .replace("__W2_AT__", w2_at)
        .replace("__AL_AT__", al_at)
        .replace("__COLD_W2_BLOCK__", COLD_W2_BLOCK)
    )


def apply_block(text: str, block: str) -> tuple[str | None, str]:
    begin = text.find(BEGIN_MARK)
    if begin != -1:
        end = text.find(END_MARK, begin)
        if end == -1:
            raise SystemExit(f"[FAIL] {BEGIN_MARK!r} without matching END marker")
        end_eol = text.find("\n", end)
        end_eol = len(text) if end_eol == -1 else end_eol + 1
        line_start = text.rfind("\n", 0, begin) + 1
        out = text[:line_start] + block + text[end_eol:]
        return (None if out == text else out), "upgrade"
    n = text.count(ANCHOR)
    if n != 1:
        raise SystemExit(f"[FAIL] anchor matched {n}x (expected 1)")
    return text.replace(ANCHOR, block + ANCHOR, 1), "apply"


def revert_block(text: str) -> tuple[str | None, str]:
    begin = text.find(BEGIN_MARK)
    if begin == -1:
        return None, "absent"
    end = text.find(END_MARK, begin)
    if end == -1:
        raise SystemExit(f"[FAIL] {BEGIN_MARK!r} without matching END marker")
    end_eol = text.find("\n", end)
    end_eol = len(text) if end_eol == -1 else end_eol + 1
    line_start = text.rfind("\n", 0, begin) + 1
    return text[:line_start] + text[end_eol:], "reverted"


def render_c13_block() -> str:
    return f"    {BEGIN_C13}\n{C13_REPLACEMENT}    {END_C13}\n"


def apply_c13_block(text: str, block: str) -> tuple[str | None, str]:
    begin = text.find(BEGIN_C13)
    if begin != -1:
        end = text.find(END_C13, begin)
        if end == -1:
            raise SystemExit(f"[FAIL] {BEGIN_C13!r} without matching END marker")
        end_eol = text.find("\n", end)
        end_eol = len(text) if end_eol == -1 else end_eol + 1
        line_start = text.rfind("\n", 0, begin) + 1
        out = text[:line_start] + block + text[end_eol:]
        return (None if out == text else out), "upgrade"
    n = text.count(C13_ANCHOR)
    if n != 1:
        raise SystemExit(f"[FAIL] _tp4_w13_cfg anchor matched {n}x (expected 1)")
    return text.replace(C13_ANCHOR, block, 1), "apply"


def revert_c13_block(text: str) -> tuple[str | None, str]:
    begin = text.find(BEGIN_C13)
    if begin == -1:
        return None, "absent"
    end = text.find(END_C13, begin)
    if end == -1:
        raise SystemExit(f"[FAIL] {BEGIN_C13!r} without matching END marker")
    end_eol = text.find("\n", end)
    end_eol = len(text) if end_eol == -1 else end_eol + 1
    line_start = text.rfind("\n", 0, begin) + 1
    return text[:line_start] + C13_ANCHOR + text[end_eol:], "reverted"

def render_will_use_block() -> str:
    block = r'''    # <<< OPT_TP4_HYBRID_WILL_USE_BEGIN
    # Pure TP=4 (expert_map is None) fast pre-check: lets marlin_moe.py skip
    # the redundant moe_align_block_size before the hybrid dec2 path.
    if (
        enabled()
        and expert_map is None
        and os.environ.get("VLLM_OPT_TP4_HYBRID_MOE", "0") == "1"
    ):
        def _h_env_int(_n, _d):
            try:
                _v = os.environ.get(_n, "")
                return int(_v) if _v.strip() != "" else int(_d)
            except Exception:
                return int(_d)
        _h_min_m = _h_env_int("VLLM_OPT_TP4_HYBRID_MIN_M", 128)
        _h_mid_raw = _h_env_int("VLLM_OPT_TP4_HYBRID_MID_MIN_M", 128)
        _h_eff_min = min(_h_min_m, _h_mid_raw) if _h_mid_raw > 0 else _h_min_m
        _h_M, _h_K = hidden_states.shape
        _h_ni = w2.size(1) * 16
        _h_slots = _h_M * topk_ids.size(1)
        _h_E = int(w1.size(0))
        _h_lib = getattr(_try_run_v2, "_opt_tp4_hybrid_lib", None)
        _h_path = (
            os.environ.get("VLLM_OPT_TP4_HYBRID_LIB")
            or os.environ.get("OPT_BF16TC_MOE_LIB")
            or os.environ.get("VLLM_OPT_BF16TC_MOE_LIB")
            or "/opt/opt20pct/libmxfp4_bf16tc.so"
        )
        _h_lib_ok = (
            _h_lib is not False
            and (_h_lib is not None or os.path.isfile(_h_path))
        )
        _h_stypes = None
        try:
            from vllm.scalar_type import scalar_types as _h_stypes
        except Exception:
            _h_stypes = None
        if (
            _h_lib_ok
            and _h_K == _K
            and _h_ni == 576
            and _h_M >= _h_eff_min
            and _h_M <= _max_tokens()
            and _h_slots <= 4096
            and 1 <= _h_E <= 512
            and w1.dtype == torch.int32
            and w2.dtype == torch.int32
            and tuple(w1.shape) == (_h_E, _K // 16, 4 * _h_ni)
            and tuple(w2.shape) == (_h_E, _h_ni // 16, 2 * _K)
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_cuda
            and _h_stypes is not None
            and quant_type == _h_stypes.float4_e2m1f
            and torch.cuda.get_device_capability(hidden_states.device) == (8, 0)
            and _ops2() is not None
        ):
            return True
    # >>> OPT_TP4_HYBRID_WILL_USE_END
'''
    return block


def apply_will_use_block(text: str, block: str) -> tuple[str | None, str]:
    begin = text.find(BEGIN_WILL_USE)
    if begin != -1:
        end = text.find(END_WILL_USE, begin)
        if end == -1:
            raise SystemExit(f"[FAIL] {BEGIN_WILL_USE!r} without matching END marker")
        end_eol = text.find("\n", end)
        end_eol = len(text) if end_eol == -1 else end_eol + 1
        line_start = text.rfind("\n", 0, begin) + 1
        out = text[:line_start] + block + text[end_eol:]
        return (None if out == text else out), "upgrade"
    n = text.count(WILL_USE_ANCHOR)
    if n != 1:
        raise SystemExit(f"[FAIL] will_use_hybrid anchor matched {n}x (expected 1)")
    return text.replace(WILL_USE_ANCHOR, block + WILL_USE_ANCHOR, 1), "apply"


def revert_will_use_block(text: str) -> tuple[str | None, str]:
    begin = text.find(BEGIN_WILL_USE)
    if begin == -1:
        return None, "absent"
    end = text.find(END_WILL_USE, begin)
    if end == -1:
        raise SystemExit(f"[FAIL] {BEGIN_WILL_USE!r} without matching END marker")
    end_eol = text.find("\n", end)
    end_eol = len(text) if end_eol == -1 else end_eol + 1
    line_start = text.rfind("\n", 0, begin) + 1
    return text[:line_start] + text[end_eol:], "reverted"


def apply_defer_block(text: str, block: str) -> tuple[str | None, str]:
    nb = text.count(BEGIN_DEFER)
    ne = text.count(END_DEFER)
    if nb == 0 and ne == 0:
        n = text.count(DEFER_ANCHOR)
        if n != 1:
            raise SystemExit(f"[FAIL] defer_coeff anchor matched {n}x (expected 1)")
        return text.replace(DEFER_ANCHOR, DEFER_ANCHOR + block, 1), "apply"
    if nb != 1 or ne != 1:
        raise SystemExit("[FAIL] malformed OPT_DEFER_COEFF_FIX markers")
    begin = text.find(BEGIN_DEFER)
    end = text.find(END_DEFER)
    if end < begin:
        raise SystemExit("[FAIL] malformed OPT_DEFER_COEFF_FIX marker order")
    end_eol = text.find("\n", end)
    end_eol = len(text) if end_eol == -1 else end_eol + 1
    line_start = text.rfind("\n", 0, begin) + 1
    out = text[:line_start] + block + text[end_eol:]
    return (None if out == text else out), "upgrade"


def revert_defer_block(text: str) -> tuple[str | None, str]:
    nb = text.count(BEGIN_DEFER)
    ne = text.count(END_DEFER)
    if nb == 0 and ne == 0:
        return None, "absent"
    if nb != 1 or ne != 1:
        raise SystemExit("[FAIL] malformed OPT_DEFER_COEFF_FIX markers")
    begin = text.find(BEGIN_DEFER)
    end = text.find(END_DEFER)
    if end < begin:
        raise SystemExit("[FAIL] malformed OPT_DEFER_COEFF_FIX marker order")
    end_eol = text.find("\n", end)
    end_eol = len(text) if end_eol == -1 else end_eol + 1
    line_start = text.rfind("\n", 0, begin) + 1
    return text[:line_start] + text[end_eol:], "reverted"


def render_defer_block() -> str:
    return DEFER_BLOCK


def render_scales_ok_block() -> str:
    return f"{BEGIN_SCALES_OK}\n{SCALES_OK_BODY}{END_SCALES_OK}\n"


def apply_scales_ok_block(text: str, block: str) -> tuple[str | None, str]:
    nb = text.count(BEGIN_SCALES_OK)
    ne = text.count(END_SCALES_OK)
    if nb == 0 and ne == 0:
        n = text.count(SCALES_OK_ANCHOR)
        if n != 1:
            raise SystemExit(
                f"[FAIL] _scales_ok anchor matched {n}x (expected 1)"
            )
        return text.replace(SCALES_OK_ANCHOR, block, 1), "apply"
    if nb != 1 or ne != 1:
        raise SystemExit("[FAIL] malformed OPT_TP4_HYBRID_SCALES_OK markers")
    begin = text.find(BEGIN_SCALES_OK)
    end = text.find(END_SCALES_OK)
    if end < begin:
        raise SystemExit("[FAIL] malformed OPT_TP4_HYBRID_SCALES_OK marker order")
    end_eol = text.find("\n", end)
    end_eol = len(text) if end_eol == -1 else end_eol + 1
    line_start = text.rfind("\n", 0, begin) + 1
    out = text[:line_start] + block + text[end_eol:]
    return (None if out == text else out), "upgrade"


def revert_scales_ok_block(text: str) -> tuple[str | None, str]:
    nb = text.count(BEGIN_SCALES_OK)
    ne = text.count(END_SCALES_OK)
    if nb == 0 and ne == 0:
        return None, "absent"
    if nb != 1 or ne != 1:
        raise SystemExit("[FAIL] malformed OPT_TP4_HYBRID_SCALES_OK markers")
    begin = text.find(BEGIN_SCALES_OK)
    end = text.find(END_SCALES_OK)
    if end < begin:
        raise SystemExit("[FAIL] malformed OPT_TP4_HYBRID_SCALES_OK marker order")
    end_eol = text.find("\n", end)
    end_eol = len(text) if end_eol == -1 else end_eol + 1
    line_start = text.rfind("\n", 0, begin) + 1
    return text[:line_start] + SCALES_OK_ANCHOR + text[end_eol:], "reverted"


# Naming aliases for callers that prefer the shorter region name.
apply_scales_block = apply_scales_ok_block
revert_scales_block = revert_scales_ok_block
render_scales_block = render_scales_ok_block


def render_cold_w2_block() -> str:
    return COLD_W2_BLOCK


def _replace_marked_region(text: str, begin: str, end: str, block: str,
                           label: str) -> tuple[str | None, str]:
    nb = text.count(begin)
    ne = text.count(end)
    if nb == 0 and ne == 0:
        return None, "absent"
    if nb != 1 or ne != 1:
        raise SystemExit(f"[FAIL] malformed {label} markers")
    b = text.find(begin)
    e = text.find(end, b)
    if e == -1:
        raise SystemExit(f"[FAIL] malformed {label} marker order")
    end_eol = text.find("\n", e)
    end_eol = len(text) if end_eol == -1 else end_eol + 1
    line_start = text.rfind("\n", 0, b) + 1
    out = text[:line_start] + block + text[end_eol:]
    return (None if out == text else out), "upgrade"


def _clear_marked_region(text: str, begin: str, end: str,
                         restore: str, label: str) -> tuple[str | None, str]:
    nb = text.count(begin)
    ne = text.count(end)
    if nb == 0 and ne == 0:
        return None, "absent"
    if nb != 1 or ne != 1:
        raise SystemExit(f"[FAIL] malformed {label} markers")
    b = text.find(begin)
    e = text.find(end, b)
    if e == -1:
        raise SystemExit(f"[FAIL] malformed {label} marker order")
    end_eol = text.find("\n", e)
    end_eol = len(text) if end_eol == -1 else end_eol + 1
    line_start = text.rfind("\n", 0, b) + 1
    return text[:line_start] + restore + text[end_eol:], "reverted"


def apply_cold_w2_block(text: str, block: str) -> tuple[str | None, str]:
    if BEGIN_COLD_W2 in text or END_COLD_W2 in text:
        return _replace_marked_region(
            text, BEGIN_COLD_W2, END_COLD_W2, block, "OPT_TP4_HYBRID_COLD_W2"
        )
    n = text.count(COLD_W2_ANCHOR)
    if n != 1:
        raise SystemExit(
            f"[FAIL] cold W2 anchor matched {n}x (expected 1)"
        )
    return text.replace(COLD_W2_ANCHOR, block, 1), "apply"


def revert_cold_w2_block(text: str) -> tuple[str | None, str]:
    return _clear_marked_region(
        text, BEGIN_COLD_W2, END_COLD_W2, COLD_W2_ANCHOR,
        "OPT_TP4_HYBRID_COLD_W2",
    )


def _parse_dec2_tier(raw) -> int | None:
    s = str(raw).strip()
    if s.startswith("M"):
        s = s[1:]
    if not s.isdigit():
        return None
    return int(s)


def sanitize_dec2_table(blob: dict | None) -> tuple[dict, list[str]]:
    warnings: list[str] = []
    clean: dict[str, dict[int, int]] = {"w13": {}, "w2": {}}
    if blob is None:
        return clean, warnings
    if not isinstance(blob, dict):
        return clean, ["dec2 table JSON is not an object"]
    if blob.get("version") != 1:
        warnings.append("version != 1")
        return clean, warnings
    if blob.get("kind") not in (None, "dec2_270w"):
        warnings.append("kind != dec2_270w")
        return clean, warnings
    for sec, allowed in (("w13", DEC2_W13_CFGS), ("w2", DEC2_W2_CFGS)):
        rows = blob.get(sec)
        if not isinstance(rows, dict):
            continue
        for tier_raw, row in rows.items():
            tier = _parse_dec2_tier(tier_raw)
            if tier is None or tier <= 0 or tier > 192:
                warnings.append(f"{sec}.{tier_raw}: unsupported tier")
                continue
            if not isinstance(row, dict):
                warnings.append(f"{sec}.{tier_raw}: row not dict")
                continue
            cfg = row.get("cfg")
            if not isinstance(cfg, int) or cfg not in allowed:
                warnings.append(f"{sec}.{tier_raw}: invalid cfg {cfg!r}")
                continue
            if sec == "w13":
                ks = DEC2_W13_CFG_KS[int(cfg)]
                if "part_ks" in row:
                    try:
                        got_ks = int(row["part_ks"])
                    except Exception:
                        got_ks = -1
                    if got_ks != ks:
                        warnings.append(
                            f"{sec}.{tier_raw}: part_ks {row['part_ks']} != {ks}"
                        )
                        continue
            try:
                cos = float(row.get("cos", 0.0))
            except Exception:
                cos = 0.0
            if not math.isfinite(cos) or cos + 1e-12 < MIN_DEC2_COS:
                warnings.append(
                    f"{sec}.{tier_raw}: cos below {MIN_DEC2_COS}"
                )
                continue
            try:
                sp = float(row.get("speedup", 0.0))
            except Exception:
                sp = 0.0
            if not math.isfinite(sp) or sp + 1e-9 < MIN_DEC2_SPEEDUP:
                warnings.append(
                    f"{sec}.{tier_raw}: speedup below {MIN_DEC2_SPEEDUP}"
                )
                continue
            bad_num = False
            for fld in ("base_us", "best_us"):
                if fld in row:
                    try:
                        v = float(row[fld])
                    except Exception:
                        v = float("nan")
                    if not math.isfinite(v) or v <= 0.0:
                        warnings.append(f"{sec}.{tier_raw}: bad {fld}")
                        bad_num = True
            if bad_num:
                continue
            clean[sec][int(tier)] = int(cfg)
    return clean, warnings


def render_dec2_270w_w2_block(table: dict | None = None) -> str:
    rows = sorted((int(t), int(c)) for t, c in (table or {}).items())
    if not rows:
        return "\n".join([
            BEGIN_DEC2_W2,
            "    # 270W dec2 W2 table empty (stock dispatch; "
            "VLLM_OPT_TP4_DEC2_270W_TABLE gates overrides).",
            END_DEC2_W2,
        ]) + "\n"
    entries = ", ".join(f"({t}, {c})" for t, c in rows)
    return "\n".join([
        BEGIN_DEC2_W2,
        '    if os.environ.get("VLLM_OPT_TP4_DEC2_270W_TABLE", "1") == "1":',
        f"        for _t, _c in ({entries},):",
        "            if M <= _t:",
        "                return int(_c)",
        END_DEC2_W2,
    ]) + "\n"


def render_dec2_270w_w13_block(table: dict | None = None) -> str:
    rows = sorted((int(t), int(c)) for t, c in (table or {}).items())
    if not rows:
        return "\n".join([
            BEGIN_DEC2_W13,
            "    # 270W dec2 W13 table empty (stock dispatch; "
            "VLLM_OPT_TP4_DEC2_270W_TABLE gates overrides).",
            END_DEC2_W13,
        ]) + "\n"
    entries = ", ".join(
        f"({t}, {c}, {DEC2_W13_CFG_KS[c]})" for t, c in rows
    )
    return "\n".join([
        BEGIN_DEC2_W13,
        '    if fused_act and os.environ.get("VLLM_OPT_TP4_DEC2_270W_TABLE", "1") == "1":',
        f"        for _t, _c, _ks in ({entries},):",
        "            if M <= _t:",
        "                return int(_c), int(_ks)",
        END_DEC2_W13,
    ]) + "\n"


def _apply_after_anchor(text: str, begin: str, end: str, anchor: str,
                        block: str, label: str) -> tuple[str | None, str]:
    if begin in text or end in text:
        return _replace_marked_region(text, begin, end, block, label)
    n = text.count(anchor)
    if n != 1:
        raise SystemExit(f"[FAIL] {label} anchor matched {n}x (expected 1)")
    return text.replace(anchor, anchor + block, 1), "apply"


def _revert_after_anchor(text: str, begin: str, end: str, label: str
                         ) -> tuple[str | None, str]:
    if begin not in text and end not in text:
        return None, "absent"
    if text.count(begin) != 1 or text.count(end) != 1:
        raise SystemExit(f"[FAIL] malformed {label} markers")
    b = text.find(begin)
    e = text.find(end, b)
    if e == -1:
        raise SystemExit(f"[FAIL] malformed {label} marker order")
    end_eol = text.find("\n", e)
    end_eol = len(text) if end_eol == -1 else end_eol + 1
    line_start = text.rfind("\n", 0, b) + 1
    return text[:line_start] + text[end_eol:], "reverted"


def apply_dec2_270w_w2_block(text: str, block: str) -> tuple[str | None, str]:
    return _apply_after_anchor(
        text, BEGIN_DEC2_W2, END_DEC2_W2, DEC2_W2_ANCHOR, block,
        "OPT_TP4_DEC2_270W_W2",
    )


def revert_dec2_270w_w2_block(text: str) -> tuple[str | None, str]:
    return _revert_after_anchor(
        text, BEGIN_DEC2_W2, END_DEC2_W2, "OPT_TP4_DEC2_270W_W2"
    )


def apply_dec2_270w_w13_block(text: str, block: str) -> tuple[str | None, str]:
    return _apply_after_anchor(
        text, BEGIN_DEC2_W13, END_DEC2_W13, DEC2_W13_ANCHOR, block,
        "OPT_TP4_DEC2_270W_W13",
    )


def revert_dec2_270w_w13_block(text: str) -> tuple[str | None, str]:
    return _revert_after_anchor(
        text, BEGIN_DEC2_W13, END_DEC2_W13, "OPT_TP4_DEC2_270W_W13"
    )


def _write_atomic(path: str, text: str, mode_src: str | None = None) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".tp4hyb_", dir=parent) as td:
        tmp = os.path.join(td, "dsv4_mxfp4_decode.py")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        py_compile.compile(tmp, cfile=os.path.join(td, "x.pyc"), doraise=True)
        if os.path.exists(path):
            shutil.copymode(path, tmp)
        elif mode_src is not None and os.path.exists(mode_src):
            shutil.copymode(mode_src, tmp)
        os.replace(tmp, path)


# ---------------------------------------------------------------------------
# CPU selftest
# ---------------------------------------------------------------------------
def _parse_c_args(cu: str, name: str) -> list[str]:
    m = re.search(r'extern\s+"C"\s*\{', cu)
    if m is None:
        raise AssertionError("extern C block not found")
    start = m.end()
    depth, i = 1, start
    while i < len(cu) and depth:
        if cu[i] == "{":
            depth += 1
        elif cu[i] == "}":
            depth -= 1
        i += 1
    body = cu[start : i - 1]
    m2 = re.search(r"\bint\s+" + re.escape(name) + r"\s*\(", body)
    if m2 is None:
        raise AssertionError(f"C function {name} not found")
    j = m2.end()
    depth = 1
    start_args = j
    while j < len(body) and depth:
        if body[j] == "(":
            depth += 1
        elif body[j] == ")":
            depth -= 1
        j += 1
    args = body[start_args : j - 1].strip()
    if not args or args == "void":
        return []
    out = []
    for raw in args.split(","):
        a = raw.strip()
        a = re.sub(r"\s+[A-Za-z_][A-Za-z0-9_]*$", "", a).strip()
        if "*" in a:
            out.append("c_void_p")
        elif a in ("int", "int32_t"):
            out.append("c_int")
        elif a == "int64_t":
            out.append("c_int64")
        elif a == "float":
            out.append("c_float")
        else:
            raise AssertionError(f"unrecognized C arg type: {raw!r}")
    return out


def _parse_block_argtypes(block: str, sym: str) -> list[str]:
    m = re.search(
        re.escape(sym) + r"\.argtypes\s*=\s*\[(.*?)\]", block, re.S
    )
    if m is None:
        raise AssertionError(f"argtypes for {sym} not found in block")
    return re.findall(r"_hct\.(c_int64|c_void_p|c_int|c_float)", m.group(1))


def run_cpu_selftest(src: str = DEFAULT_SRC, cu_path: str = CU_PATH) -> None:
    errors: list[str] = []
    n_checks = 0

    def check(cond: bool, msg: str) -> None:
        nonlocal n_checks
        n_checks += 1
        if not cond:
            errors.append(msg)

    with open(src, "r", encoding="utf-8") as f:
        orig_raw = f.read()
    rev_d13, _ = revert_dec2_270w_w13_block(orig_raw)
    base_d13 = rev_d13 if rev_d13 is not None else orig_raw
    rev_d2, _ = revert_dec2_270w_w2_block(base_d13)
    base_d2 = rev_d2 if rev_d2 is not None else base_d13
    rev_init, _ = revert_block(base_d2)
    base_raw = rev_init if rev_init is not None else orig_raw
    rev_c13, _ = revert_c13_block(base_raw)
    base_c13 = rev_c13 if rev_c13 is not None else base_raw
    rev_wu, _ = revert_will_use_block(base_c13)
    base_wu = rev_wu if rev_wu is not None else base_c13
    rev_defer, _ = revert_defer_block(base_wu)
    base_defer = rev_defer if rev_defer is not None else base_wu
    rev_scales, _ = revert_scales_ok_block(base_defer)
    orig = rev_scales if rev_scales is not None else base_defer
    block = render_block()
    c13_block = render_c13_block()
    wu_block = render_will_use_block()
    defer_block = render_defer_block()
    scales_block = render_scales_ok_block()
    patched_full = None

    # 1. Apply / idempotent rerun / check semantics on a temp copy.
    with tempfile.TemporaryDirectory(prefix="tp4hyb_test_") as td:
        path = os.path.join(td, "dsv4_mxfp4_decode.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(orig)
        new_text, status = apply_block(orig, block)
        check(status == "apply" and new_text is not None, "initial apply failed")
        check(ANCHOR in new_text, "anchor lost after apply")
        check(BEGIN_MARK in new_text and END_MARK in new_text, "markers missing")
        _write_atomic(path, new_text)
        with open(path, "r", encoding="utf-8") as f:
            patched = f.read()
        new_text2, status2 = apply_block(patched, block)
        check(new_text2 is None and status2 == "upgrade",
              "second apply must be idempotent (no-op)")
        check(patched == new_text, "patched file drifted")
        py_compile.compile(path, cfile=os.path.join(td, "y.pyc"), doraise=True)
        check(block in patched, "--check block mismatch")
        check(patched.find(BEGIN_MARK) < patched.find(END_MARK), "marker order")
        rev, rstatus = revert_block(patched)
        check(rstatus == "reverted" and rev == orig, "revert not byte-identical")
        before = open(path, "r", encoding="utf-8").read()
        check(apply_block(before, block)[0] is None, "dry-run status mismatch")
        # Second marker region: c13 crossover env patch apply/idempotent/revert.
        c13_new, c13_status = apply_c13_block(patched, c13_block)
        check(c13_status == "apply" and c13_new is not None,
              "c13 block initial apply failed")
        check(BEGIN_C13 in c13_new and END_C13 in c13_new,
              "c13 markers missing")
        check("VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M" in c13_new,
              "c13 env knob missing")
        c13_new2, c13_status2 = apply_c13_block(c13_new, c13_block)
        check(c13_new2 is None and c13_status2 == "upgrade",
              "c13 second apply must be idempotent")
        _write_atomic(path, c13_new)
        py_compile.compile(path, cfile=os.path.join(td, "z.pyc"), doraise=True)
        c13_rev, c13_rstatus = revert_c13_block(c13_new)
        check(c13_rstatus == "reverted" and c13_rev == patched,
              "c13 revert not byte-identical")
        # Third marker region: will_use_hybrid pure-TP4 skip-align pre-check.
        wu_new, wu_status = apply_will_use_block(c13_new, wu_block)
        check(wu_status == "apply" and wu_new is not None,
              "will_use block initial apply failed")
        check(BEGIN_WILL_USE in wu_new and END_WILL_USE in wu_new,
              "will_use markers missing")
        idx_wu = wu_new.find(BEGIN_WILL_USE)
        idx_em = wu_new.find("    if expert_map is None:\n        return False\n")
        check(0 <= idx_wu < idx_em,
              "will_use block must be placed before expert_map check")
        wu_new2, wu_status2 = apply_will_use_block(wu_new, wu_block)
        check(wu_new2 is None and wu_status2 == "upgrade",
              "will_use second apply must be idempotent")
        _write_atomic(path, wu_new)
        py_compile.compile(path, cfile=os.path.join(td, "wu.pyc"), doraise=True)
        wu_rev, wu_rstatus = revert_will_use_block(wu_new)
        check(wu_rstatus == "reverted" and wu_rev == c13_new,
              "will_use revert not byte-identical")
        # Fourth marker region: defer_coeff anti-overlap fix at try_run top.
        df_new, df_status = apply_defer_block(wu_new, defer_block)
        check(df_status == "apply" and df_new is not None,
              "defer_coeff block initial apply failed")
        check(BEGIN_DEFER in df_new and END_DEFER in df_new,
              "defer_coeff markers missing")
        idx_df = df_new.find(BEGIN_DEFER)
        idx_tr = df_new.find("def try_run(")
        idx_v2 = df_new.find("def _try_run_v2(")
        idx_sc = df_new.find(
            "    from vllm.scalar_type import scalar_types", idx_df
        )
        check(0 <= idx_tr < idx_df < idx_v2,
              "defer_coeff block must be inside try_run before _try_run_v2")
        check(idx_sc != -1 and idx_df < idx_sc < idx_v2,
              "defer_coeff block must precede try_run early returns")
        df_new2, df_status2 = apply_defer_block(df_new, defer_block)
        check(df_new2 is None and df_status2 == "upgrade",
              "defer_coeff second apply must be idempotent")
        _write_atomic(path, df_new)
        py_compile.compile(path, cfile=os.path.join(td, "df.pyc"), doraise=True)
        df_rev, df_rstatus = revert_defer_block(df_new)
        check(df_rstatus == "reverted" and df_rev == wu_new,
              "defer_coeff revert not byte-identical")
        # Fifth marker region: _scales_ok dual cache population + warning.
        sc_new, sc_status = apply_scales_ok_block(df_new, scales_block)
        check(sc_status == "apply" and sc_new is not None,
              "scales_ok block initial apply failed")
        check(BEGIN_SCALES_OK in sc_new and END_SCALES_OK in sc_new,
              "scales_ok markers missing")
        check(SCALES_OK_ANCHOR not in sc_new,
              "old _scales_ok anchor must be replaced")
        check("VLLM_OPT_TP4_HYBRID_MOE: _scales_ok(..., 128) missed cache" in sc_new,
              "scales_ok capture warning missing")
        check("keeps the Marlin path" not in sc_new,
              "misleading Marlin fallback warning still present")
        check("using fallback path" in sc_new,
              "scales_ok fallback warning missing")
        sc_new2, sc_status2 = apply_scales_ok_block(sc_new, scales_block)
        check(sc_new2 is None and sc_status2 == "upgrade",
              "scales_ok second apply must be idempotent")
        _write_atomic(path, sc_new)
        py_compile.compile(path, cfile=os.path.join(td, "sc.pyc"), doraise=True)
        sc_rev, sc_rstatus = revert_scales_ok_block(sc_new)
        check(sc_rstatus == "reverted" and sc_rev == df_new,
              "scales_ok revert not byte-identical")
        # Sixth marker region: cold W2 cfg override nested in hybrid block.
        check(BEGIN_COLD_W2 in sc_new and END_COLD_W2 in sc_new,
              "cold W2 markers missing in hybrid block")
        cw_new2, cw_status2 = apply_cold_w2_block(sc_new, render_cold_w2_block())
        check(cw_new2 is None and cw_status2 == "upgrade",
              "cold W2 second apply must be idempotent")
        cw_rev, cw_rstatus = revert_cold_w2_block(sc_new)
        check(cw_rstatus == "reverted" and cw_rev is not None and
              BEGIN_COLD_W2 not in cw_rev and COLD_W2_ANCHOR in cw_rev,
              "cold W2 revert failed")
        cw_re, cw_rst = apply_cold_w2_block(cw_rev, render_cold_w2_block())
        check(cw_rst == "apply" and cw_re == sc_new,
              "cold W2 legacy apply not byte-identical")
        # Seventh marker region: dec2 270W W13 override (empty default).
        d13_new, d13_status = apply_dec2_270w_w13_block(
            sc_new, render_dec2_270w_w13_block({})
        )
        check(d13_status == "apply" and d13_new is not None,
              "dec2 W13 empty block initial apply failed")
        check(BEGIN_DEC2_W13 in d13_new and END_DEC2_W13 in d13_new,
              "dec2 W13 markers missing")
        check("VLLM_OPT_TP4_DEC2_270W_TABLE" in d13_new,
              "dec2 W13 env gate token missing")
        d13_new2, d13_status2 = apply_dec2_270w_w13_block(
            d13_new, render_dec2_270w_w13_block({})
        )
        check(d13_new2 is None and d13_status2 == "upgrade",
              "dec2 W13 second apply must be idempotent")
        _write_atomic(path, d13_new)
        py_compile.compile(path, cfile=os.path.join(td, "d13.pyc"), doraise=True)
        d13_rev, d13_rstatus = revert_dec2_270w_w13_block(d13_new)
        check(d13_rstatus == "reverted" and d13_rev == sc_new,
              "dec2 W13 revert not byte-identical")
        # Eighth marker region: dec2 270W W2 override (empty default).
        d2_new, d2_status = apply_dec2_270w_w2_block(
            d13_new, render_dec2_270w_w2_block({})
        )
        check(d2_status == "apply" and d2_new is not None,
              "dec2 W2 empty block initial apply failed")
        check(BEGIN_DEC2_W2 in d2_new and END_DEC2_W2 in d2_new,
              "dec2 W2 markers missing")
        check("VLLM_OPT_TP4_DEC2_270W_TABLE" in d2_new,
              "dec2 W2 env gate token missing")
        d2_new2, d2_status2 = apply_dec2_270w_w2_block(
            d2_new, render_dec2_270w_w2_block({})
        )
        check(d2_new2 is None and d2_status2 == "upgrade",
              "dec2 W2 second apply must be idempotent")
        _write_atomic(path, d2_new)
        py_compile.compile(path, cfile=os.path.join(td, "d2.pyc"), doraise=True)
        d2_rev, d2_rstatus = revert_dec2_270w_w2_block(d2_new)
        check(d2_rstatus == "reverted" and d2_rev == d13_new,
              "dec2 W2 revert not byte-identical")
        patched_full = d2_new

    # 2. Guard / env checks inside injected block.
    for tok in (
        'os.environ.get("VLLM_OPT_TP4_HYBRID_MOE", "0") == "1"',
        "def _h_env_int(_name, _default):",
        "_h_min_m = _h_env_int(\"VLLM_OPT_TP4_HYBRID_MIN_M\", 128)",
        "_h_mid_raw = _h_env_int(\"VLLM_OPT_TP4_HYBRID_MID_MIN_M\", 128)",
        "_h_eff_min = min(_h_min_m, _h_mid_raw) if _h_mid_raw > 0 else _h_min_m",
        "_h_mid_raw > 0 and _h_mid_raw <= M < _h_min_m",
        '_h_env_int("VLLM_OPT_TP4_HYBRID_THRESH", 8)',
        '_h_env_int("VLLM_OPT_TP4_HYBRID_BM", 16)',
        '_h_env_int("VLLM_OPT_TP4_HYBRID_MID_THRESH", 8)',
        '_h_env_int("VLLM_OPT_TP4_HYBRID_MID_BM", 16)',
        'os.environ.get("VLLM_OPT_TP4_HYBRID_CONCURRENT", "1")',
        'os.environ.get("OPT_BF16TC_MOE_LIB")',
        'os.environ.get("VLLM_OPT_BF16TC_MOE_LIB")',
        "ni == 576",
        "expert_map is None",
        "limit is not None",
        "M >= _h_eff_min",
        "slots <= 4096",
        "1 <= int(w1.size(0)) <= 512",
        "dq in (0, 3)",
        "mul_topk_weights_in_gemm2",
        "_h_tw_w2",
        "_h_mul_tw = 1 if mul_topk_weights_in_gemm2 else 0",
        "_h_fallback_align",
        "M <= _max_tokens()",
        "_scales_ok(w1_scale, 128) is True",
        "_scales_ok(w2_scale, 128) is True",
        "topk_weights.dtype == torch.float32",
        "topk_weights.is_contiguous()",
        "_h_max_lg_e = min(_h_e, slots // max(_h_thresh + 1, 1))",
        "_h_max_lg = (slots + _h_max_lg_e * (_h_bm - 1)) // _h_bm + 2",
        '_h_env_int("VLLM_OPT_TP4_HYBRID_E128_THRESH", 0)',
        "if _h_e == 128 and _h_e128_th > 0:",
        '"VLLM_OPT_TP4_HYBRID_COLD_W13_CFG", ""',
        '"c1": (1, 2),',
        '"c11": (11, 5),',
        '"c13": (13, 1),',
        '"VLLM_OPT_TP4_HYBRID_COLD_W2_CFG", ""',
        '"c2": 2, "2": 2,',
        '"c12": 12, "12": 12,',
        '"c13": 13, "13": 13,',
        "_h_cold_w2_id = _h_cold_w2_map.get(_h_cold_w2)",
        "if _h_cold_w2_id is not None:",
        "_h_w2_cfg = _h_cold_w2_id",
        "with torch.cuda.device(dev):",
        "sm80_align_hybrid_tp4(",
        "opt_mxfp4_bf16tc_w13_swiglu(",
        "opt_mxfp4_bf16tc_w2(",
        "opt_mxfp4_bf16tc_init()",
        "torch.empty(1, dtype=torch.float32, device=dev)",
        "ev_start.record(",
        "ev_done.record(",
        "_h_main.wait_event(ev_done)",
        "_h_vops.moe_sum(_h_ms, _h_y)",
        "return _h_y, True",
        "return _h_out, False",
    ):
        check(tok in block, f"missing guard/ABI token in block: {tok}")
    check("if moe_sum is None:" not in block,
          "fsum path must not branch on 4-arg moe_sum callable")
    check("_h_res = moe_sum(_h_ms, _h_y)" not in block,
          "fsum path must never call moe_sum with 2 args")
    for bad in (".item()", ".cpu()", ".tolist()", "synchronize("):
        check(bad not in block, f"host-sync token {bad!r} in block")

    # 3. ABI match with mxfp4_bf16tc_sm80.cu.
    try:
        with open(cu_path, "r", encoding="utf-8") as f:
            cu = f.read()
        checks = (
            ("opt_mxfp4_bf16tc_init", ARG_INIT),
            ("opt_mxfp4_bf16tc_w13_swiglu", ARG_W13),
            ("opt_mxfp4_bf16tc_w2", ARG_W2),
            ("sm80_align_hybrid_tp4", ARG_ALIGN),
        )
        for sym, expected in checks:
            c_sig = _parse_c_args(cu, sym)
            blk_sig = _parse_block_argtypes(block, sym)
            check(c_sig == expected,
                  f"{sym}: C ABI {c_sig} != expected {expected}")
            check(blk_sig == expected,
                  f"{sym}: block argtypes {blk_sig} != expected {expected}")
    except Exception as exc:
        check(False, f"ABI parse failed: {exc}")

    # CLI smoke test on a temp copy: --dry-run / --check / apply / rerun / --revert.
    import subprocess
    with tempfile.TemporaryDirectory(prefix="tp4hyb_cli_") as td:
        src_copy = os.path.join(td, "dsv4_mxfp4_decode.py")
        with open(src_copy, "w", encoding="utf-8") as f:
            f.write(orig)
        me = os.path.abspath(__file__)

        def run_cli(*extra):
            return subprocess.run(
                [sys.executable, me, "--src", src_copy, *extra],
                capture_output=True, text=True,
            )

        r = run_cli("--dry-run")
        check(r.returncode == 0, f"cli --dry-run rc={r.returncode}: {r.stderr}")
        check("BEGIN" not in open(src_copy, encoding="utf-8").read() or
              BEGIN_MARK not in open(src_copy, encoding="utf-8").read(),
              "cli --dry-run modified file")
        r = run_cli("--check")
        check(r.returncode == 1, "cli --check should fail before apply")
        r = run_cli()
        check(r.returncode == 0, f"cli apply rc={r.returncode}: {r.stderr}")
        patched_cli = open(src_copy, encoding="utf-8").read()
        check(BEGIN_MARK in patched_cli and END_MARK in patched_cli,
              "cli apply did not insert markers")
        check(BEGIN_C13 in patched_cli and END_C13 in patched_cli,
              "cli apply did not insert c13 markers")
        check(BEGIN_WILL_USE in patched_cli and END_WILL_USE in patched_cli,
              "cli apply did not insert will_use markers")
        check(BEGIN_DEFER in patched_cli and END_DEFER in patched_cli,
              "cli apply did not insert defer_coeff markers")
        check(BEGIN_SCALES_OK in patched_cli and END_SCALES_OK in patched_cli,
              "cli apply did not insert scales_ok markers")
        check(BEGIN_COLD_W2 in patched_cli and END_COLD_W2 in patched_cli,
              "cli apply did not insert cold W2 markers")
        check("VLLM_OPT_TP4_HYBRID_COLD_W2_CFG" in patched_cli,
              "cli apply missing cold W2 env knob")
        check("VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M" in patched_cli,
              "cli apply missing c13 env knob")
        r = run_cli("--check")
        check(r.returncode == 0, "cli --check should pass after apply")
        r = run_cli()
        check(r.returncode == 0 and "skip" in r.stdout,
              "cli rerun should be idempotent")
        # --output on an already-current source must still materialize it.
        os.chmod(src_copy, 0o640)
        out_patched = os.path.join(td, "patched_out.py")
        r = run_cli("--output", out_patched)
        check(r.returncode == 0 and os.path.isfile(out_patched) and
              open(out_patched, encoding="utf-8").read() == patched_cli,
              "cli apply --output on already-current source must write output")
        check((os.stat(out_patched).st_mode & 0o777) == 0o640,
              "cli apply --output must preserve source mode bits")
        with open(out_patched, "w", encoding="utf-8") as f:
            f.write("stale")
        r = run_cli("--output", out_patched)
        check(r.returncode == 0 and
              open(out_patched, encoding="utf-8").read() == patched_cli,
              "cli apply --output must overwrite differing stale output")
        r = run_cli("--revert")
        check(r.returncode == 0, f"cli --revert rc={r.returncode}")
        check(open(src_copy, encoding="utf-8").read() == orig,
              "cli --revert not byte-identical")
        out_clean = os.path.join(td, "clean_out.py")
        r = run_cli("--revert", "--output", out_clean)
        check(r.returncode == 0 and os.path.isfile(out_clean) and
              open(out_clean, encoding="utf-8").read() == orig,
              "cli --revert --output on already-clean source must write output")
        check((os.stat(out_clean).st_mode & 0o777) == 0o640,
              "cli --revert --output must preserve source mode bits")
        # CLI --dec2-table-json roundtrip on a separate temp copy.
        sample_blob = {
            "version": 1,
            "kind": "dec2_270w",
            "w13": {
                "M6": {"cfg": 13, "part_ks": 1, "cos": 0.99999,
                       "speedup": 1.2, "base_us": 10.0, "best_us": 8.0},
                "M24": {"cfg": 10, "part_ks": 4, "cos": 0.99999,
                        "speedup": 1.1, "base_us": 12.0, "best_us": 10.9},
            },
            "w2": {
                "M6": {"cfg": 5, "cos": 0.99999, "speedup": 1.15,
                       "base_us": 6.0, "best_us": 5.2},
            },
        }
        dec2_path = os.path.join(td, "dec2.json")
        with open(dec2_path, "w", encoding="utf-8") as f:
            json.dump(sample_blob, f)
        src_dec2 = os.path.join(td, "dsv4_dec2.py")
        with open(src_dec2, "w", encoding="utf-8") as f:
            f.write(orig)
        os.chmod(src_dec2, 0o640)
        r = subprocess.run(
            [sys.executable, me, "--src", src_dec2,
             "--dec2-table-json", dec2_path],
            capture_output=True, text=True,
        )
        check(r.returncode == 0, f"cli dec2 apply rc={r.returncode}: {r.stderr}")
        patched_dec2_cli = open(src_dec2, encoding="utf-8").read()
        check(BEGIN_DEC2_W13 in patched_dec2_cli and
              END_DEC2_W13 in patched_dec2_cli and
              BEGIN_DEC2_W2 in patched_dec2_cli and
              END_DEC2_W2 in patched_dec2_cli,
              "cli dec2 apply missing dec2 markers")
        check("VLLM_OPT_TP4_DEC2_270W_TABLE" in patched_dec2_cli,
              "cli dec2 apply missing env gate")
        check("(6, 13, 1)" in patched_dec2_cli and "(6, 5)" in patched_dec2_cli,
              "cli dec2 apply missing table entries")
        check((os.stat(src_dec2).st_mode & 0o777) == 0o640,
              "cli dec2 apply must preserve mode bits")
        r = subprocess.run(
            [sys.executable, me, "--src", src_dec2, "--check",
             "--dec2-table-json", dec2_path],
            capture_output=True, text=True,
        )
        check(r.returncode == 0, "cli dec2 --check should pass after apply")
        r = subprocess.run(
            [sys.executable, me, "--src", src_dec2,
             "--dec2-table-json", dec2_path],
            capture_output=True, text=True,
        )
        check(r.returncode == 0 and "skip" in r.stdout,
              "cli dec2 rerun should be idempotent")
        r = subprocess.run(
            [sys.executable, me, "--src", src_dec2, "--revert"],
            capture_output=True, text=True,
        )
        check(r.returncode == 0 and
              open(src_dec2, encoding="utf-8").read() == orig,
              "cli dec2 revert not byte-identical")

    # 4. Mid-M bucket selection + MID_MIN_M<=0 disable semantics.
    _REGIME_KEYS = (
        "VLLM_OPT_TP4_HYBRID_MIN_M", "VLLM_OPT_TP4_HYBRID_THRESH",
        "VLLM_OPT_TP4_HYBRID_BM", "VLLM_OPT_TP4_HYBRID_MID_MIN_M",
        "VLLM_OPT_TP4_HYBRID_MID_THRESH", "VLLM_OPT_TP4_HYBRID_MID_BM",
    )

    def _env_int(name, default):
        try:
            raw = os.environ.get(name, "")
            return int(raw) if raw.strip() != "" else int(default)
        except Exception:
            return int(default)

    def _simulate_regime(M, env):
        saved = {k: os.environ.get(k) for k in _REGIME_KEYS}
        try:
            for k in _REGIME_KEYS:
                os.environ.pop(k, None)
            for k, v in env.items():
                os.environ[k] = str(v)
            min_m = _env_int("VLLM_OPT_TP4_HYBRID_MIN_M", 128)
            mid_raw = _env_int("VLLM_OPT_TP4_HYBRID_MID_MIN_M", 128)
            eff_min = min(min_m, mid_raw) if mid_raw > 0 else min_m
            if M < eff_min:
                return None
            if mid_raw > 0 and mid_raw <= M < min_m:
                th = _env_int("VLLM_OPT_TP4_HYBRID_MID_THRESH", 8)
                bm = _env_int("VLLM_OPT_TP4_HYBRID_MID_BM", 16)
            else:
                th = _env_int("VLLM_OPT_TP4_HYBRID_THRESH", 8)
                bm = _env_int("VLLM_OPT_TP4_HYBRID_BM", 16)
            if bm not in (16, 32):
                bm = 16
            return (th, bm)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    try:
        check(_simulate_regime(96, {}) is None,
              "mid-M must be disabled by default (MID_MIN_M=128)")
        check(_simulate_regime(128, {}) == (8, 16),
              "high-M default regime mismatch")
        check(_simulate_regime(48, {"VLLM_OPT_TP4_HYBRID_MID_MIN_M": 64}) is None,
              "M=48 must be below MID_MIN_M=64")
        for M in (64, 80, 96, 112, 127):
            check(_simulate_regime(M, {"VLLM_OPT_TP4_HYBRID_MID_MIN_M": 64}) == (8, 16),
                  f"mid-M default bucket mismatch at M={M}")
            check(_simulate_regime(M, {
                "VLLM_OPT_TP4_HYBRID_MID_MIN_M": 64,
                "VLLM_OPT_TP4_HYBRID_MID_THRESH": 12,
                "VLLM_OPT_TP4_HYBRID_MID_BM": 32,
                "VLLM_OPT_TP4_HYBRID_THRESH": 16,
                "VLLM_OPT_TP4_HYBRID_BM": 32,
            }) == (12, 32), f"mid-M custom bucket mismatch at M={M}")
        check(_simulate_regime(128, {
            "VLLM_OPT_TP4_HYBRID_MID_MIN_M": 64,
            "VLLM_OPT_TP4_HYBRID_THRESH": 16,
            "VLLM_OPT_TP4_HYBRID_BM": 32,
        }) == (16, 32), "high-M custom bucket mismatch")
        check(_simulate_regime(96, {
            "VLLM_OPT_TP4_HYBRID_MID_MIN_M": 80,
            "VLLM_OPT_TP4_HYBRID_MID_BM": 64,
        }) == (8, 16), "invalid mid-M BM must fall back to 16")
        check(_simulate_regime(80, {"VLLM_OPT_TP4_HYBRID_MID_MIN_M": 80}) == (8, 16),
              "mid-M boundary M=80 should be active")
        check(_simulate_regime(64, {"VLLM_OPT_TP4_HYBRID_MID_MIN_M": 80}) is None,
              "M=64 should be inactive when MID_MIN_M=80")
        # MID_MIN_M <= 0 disables the Mid-M bucket (rollback toggle).
        check(_simulate_regime(80, {"VLLM_OPT_TP4_HYBRID_MID_MIN_M": 0}) is None,
              "MID_MIN_M=0 must disable Mid-M at M=80")
        check(_simulate_regime(96, {"VLLM_OPT_TP4_HYBRID_MID_MIN_M": 0}) is None,
              "MID_MIN_M=0 must disable Mid-M at M=96")
        check(_simulate_regime(128, {"VLLM_OPT_TP4_HYBRID_MID_MIN_M": 0}) == (8, 16),
              "MID_MIN_M=0 must still allow M=128 high-M regime")
        check(_simulate_regime(96, {"VLLM_OPT_TP4_HYBRID_MID_MIN_M": ""}) is None,
              "empty MID_MIN_M must fall back to default 128")
        check(_simulate_regime(96, {"VLLM_OPT_TP4_HYBRID_MID_MIN_M": "   "}) is None,
              "whitespace MID_MIN_M must fall back to default 128")
        check(_simulate_regime(96, {"VLLM_OPT_TP4_HYBRID_MID_MIN_M": " 64 "}) == (8, 16),
              "padded MID_MIN_M must parse cleanly")
    except Exception as exc:
        check(False, f"mid-M regime simulation failed: {exc}")
    for tok in (
        "_h_eff_min = min(_h_min_m, _h_mid_raw) if _h_mid_raw > 0 else _h_min_m",
        "M >= _h_eff_min",
        "_h_mid_raw > 0 and _h_mid_raw <= M < _h_min_m",
    ):
        check(tok in render_block(), f"hybrid block missing mid-M token: {tok}")

    try:
        check(patched_full is not None, "missing patched hybrid source for c13 test")
        if patched_full is not None:
            mf = re.search(
                r"(?ms)^(def _tp4_w13_cfg\(.*?)(?=^def _tp4_w2_cfg\()",
                patched_full,
            )
            check(mf is not None, "could not extract _tp4_w13_cfg from patched source")
            if mf is not None:
                func_src = mf.group(1)
                check("if M <= 127:" not in func_src,
                      "c13 patch did not replace literal M <= 127")
                ns = {"os": os}
                exec(func_src, ns)
                w13_cfg = ns["_tp4_w13_cfg"]
                saved = {k: os.environ.get(k) for k in (
                    "VLLM_DSV4_MXFP4_TP4_W13_CFG",
                    "VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M",
                )}
                try:
                    os.environ.pop("VLLM_DSV4_MXFP4_TP4_W13_CFG", None)
                    os.environ.pop("VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M", None)
                    for M in (64, 80, 96, 112):
                        check(w13_cfg(M, 0, True) == (1, 2),
                              f"default c13 crossover should keep c1 at M={M}")
                    check(w13_cfg(128, 0, True) == (13, 1),
                          "default c13 crossover should select c13 at M=128")
                    os.environ["VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M"] = "64"
                    for M in (64, 80, 96, 112, 128):
                        check(w13_cfg(M, 0, True) == (13, 1),
                              f"C13_MIN_M=64 should select c13 at M={M}")
                    os.environ["VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M"] = "96"
                    for M in (64, 80):
                        check(w13_cfg(M, 0, True) == (1, 2),
                              f"C13_MIN_M=96 should keep c1 at M={M}")
                    for M in (96, 112, 128):
                        check(w13_cfg(M, 0, True) == (13, 1),
                              f"C13_MIN_M=96 should select c13 at M={M}")
                finally:
                    for k, v in saved.items():
                        if v is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = v
    except Exception as exc:
        check(False, f"c13 crossover exec test failed: {exc}")

    # 5. Functional will_use_hybrid / fsum / capture-poisoning tests.
    if patched_full is not None:
        import types
        import contextlib

        class _DType:
            def __init__(self, name):
                self.name = name

            def __repr__(self):
                return self.name

        T_INT32 = _DType("int32")
        T_BF16 = _DType("bfloat16")
        T_F32 = _DType("float32")
        T_U8 = _DType("uint8")

        class _FakeTensor:
            def __init__(self, shape, dtype, ptr=1000, contiguous=True):
                self.shape = tuple(shape)
                self.dtype = dtype
                self._ptr = ptr
                self._contiguous = contiguous

            def size(self, dim=None):
                return self.shape if dim is None else self.shape[dim]

            def is_contiguous(self):
                return self._contiguous

            def data_ptr(self):
                return self._ptr

            def reshape(self, *shape):
                sh = tuple(shape)
                if sh == (-1,):
                    n = 1
                    for d in self.shape:
                        n *= d
                    sh = (n,)
                return _FakeTensor(sh, self.dtype, self._ptr, self._contiguous)

            def view(self, *shape):
                if len(shape) == 1 and isinstance(shape[0], _DType):
                    return _FakeTensor(self.shape, shape[0], self._ptr, self._contiguous)
                return _FakeTensor(tuple(shape), self.dtype, self._ptr, self._contiguous)

            def __getitem__(self, item):
                return self

        class _NullCtx:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def _make_fake_torch(capturing, empty_calls=None):
            def _empty(*args, **kw):
                if len(args) == 1 and isinstance(args[0], int):
                    shape = (args[0],)
                else:
                    shape = tuple(a for a in args if isinstance(a, int))
                if empty_calls is not None:
                    empty_calls.append(shape)
                return _FakeTensor(shape, kw.get("dtype", T_BF16))
            fake_cuda = types.SimpleNamespace(
                is_current_stream_capturing=lambda: bool(capturing()),
                device=lambda dev: _NullCtx(),
                current_stream=lambda dev: types.SimpleNamespace(cuda_stream=777),
                stream=lambda aux: _NullCtx(),
                get_device_capability=lambda dev: (8, 0),
            )
            return types.SimpleNamespace(
                int32=T_INT32, bfloat16=T_BF16, float32=T_F32, uint8=T_U8,
                empty=_empty,
                empty_like=lambda t: _FakeTensor(t.shape, t.dtype),
                cuda=fake_cuda,
            )

        def _install_fake_vllm(custom_calls, align_calls=None):
            mod_vllm = types.ModuleType("vllm")
            mod_st = types.ModuleType("vllm.scalar_type")

            class _ScalarTypes:
                float4_e2m1f = object()

            mod_st.scalar_types = _ScalarTypes
            mod_ops = types.ModuleType("vllm._custom_ops")

            def _moe_sum(a, b):
                custom_calls.append((a, b))

            mod_ops.moe_sum = _moe_sum
            mod_me = types.ModuleType("vllm.model_executor")
            mod_ly = types.ModuleType("vllm.model_executor.layers")
            mod_fm = types.ModuleType("vllm.model_executor.layers.fused_moe")
            mod_ma = types.ModuleType(
                "vllm.model_executor.layers.fused_moe.moe_align_block_size"
            )

            def _fake_align(topk_ids, bs, global_e, expert_map, ignore_invalid_experts=True):
                if align_calls is not None:
                    align_calls.append((bs, global_e, ignore_invalid_experts))
                return ("s_fb", "e_fb", "n_fb")

            mod_ma.moe_align_block_size = _fake_align
            mod_vllm.scalar_type = mod_st
            mod_vllm._custom_ops = mod_ops
            mod_names = (
                "vllm",
                "vllm.scalar_type",
                "vllm._custom_ops",
                "vllm.model_executor",
                "vllm.model_executor.layers",
                "vllm.model_executor.layers.fused_moe",
                "vllm.model_executor.layers.fused_moe.moe_align_block_size",
            )
            saved = {k: sys.modules.get(k) for k in mod_names}
            sys.modules["vllm"] = mod_vllm
            sys.modules["vllm.scalar_type"] = mod_st
            sys.modules["vllm._custom_ops"] = mod_ops
            sys.modules["vllm.model_executor"] = mod_me
            sys.modules["vllm.model_executor.layers"] = mod_ly
            sys.modules["vllm.model_executor.layers.fused_moe"] = mod_fm
            sys.modules[
                "vllm.model_executor.layers.fused_moe.moe_align_block_size"
            ] = mod_ma
            return _ScalarTypes, saved

        def _restore_modules(saved):
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

        _FUNC_ENV_KEYS = (
            "VLLM_OPT_TP4_HYBRID_MOE", "VLLM_OPT_TP4_HYBRID_MIN_M",
            "VLLM_OPT_TP4_HYBRID_MID_MIN_M", "VLLM_OPT_TP4_HYBRID_LIB",
            "OPT_BF16TC_MOE_LIB", "VLLM_OPT_BF16TC_MOE_LIB",
            "VLLM_OPT_TP4_HYBRID_CONCURRENT",
            "VLLM_OPT_TP4_HYBRID_THRESH", "VLLM_OPT_TP4_HYBRID_BM",
            "VLLM_OPT_TP4_HYBRID_MID_THRESH", "VLLM_OPT_TP4_HYBRID_MID_BM",
            "VLLM_OPT_TP4_HYBRID_COLD_W13_CFG",
            "VLLM_OPT_TP4_HYBRID_COLD_W2_CFG",
            "VLLM_DSV4_MXFP4_TP4_W13_CFG",
            "VLLM_DSV4_MXFP4_TP4_W2_CFG",
            "VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M",
            "VLLM_OPT_TP4_DEC2_270W_TABLE",
        )

        @contextlib.contextmanager
        def _temp_env(env):
            saved = {k: os.environ.get(k) for k in _FUNC_ENV_KEYS}
            try:
                for k in _FUNC_ENV_KEYS:
                    os.environ.pop(k, None)
                for k, v in env.items():
                    os.environ[k] = str(v)
                yield
            finally:
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

        # 5a. will_use_hybrid pure-TP4 behavior with mocked tensors.
        try:
            m_wu = re.search(
                r"(?ms)^(def will_use_hybrid\(.*?)(?=^def try_run\()",
                patched_full,
            )
            check(m_wu is not None, "could not extract will_use_hybrid")
            if m_wu is not None:
                _, saved_mods = _install_fake_vllm([])
                try:
                    wu_ns = {
                        "os": os,
                        "torch": _make_fake_torch(lambda: False),
                        "enabled": lambda: True,
                        "hybrid_marlin_enabled": lambda: False,
                        "_K": 5120,
                        "_max_tokens": lambda: 192,
                        "_ops2": lambda: object(),
                        "_try_run_v2": types.SimpleNamespace(_opt_tp4_hybrid_lib=None),
                    }
                    exec(m_wu.group(1), wu_ns)
                    wu = wu_ns["will_use_hybrid"]
                    qt = sys.modules["vllm.scalar_type"].scalar_types.float4_e2m1f
                    E, topk = 384, 6

                    def _mk_wu(M, quant_type=qt):
                        x = _FakeTensor((M, 5120), T_BF16)
                        x.is_cuda = True
                        x.device = 0
                        w1 = _FakeTensor((E, 5120 // 16, 4 * 576), T_INT32)
                        w2 = _FakeTensor((E, 576 // 16, 2 * 5120), T_INT32)
                        tids = _FakeTensor((M, topk), T_INT32)
                        return wu(x, w1, w2, tids, quant_type, None, None)

                    with _temp_env({
                        "VLLM_OPT_TP4_HYBRID_MOE": "1",
                        "VLLM_OPT_TP4_HYBRID_LIB": os.path.abspath(__file__),
                        "VLLM_OPT_TP4_HYBRID_MID_MIN_M": "80",
                    }):
                        for M in (80, 96, 128, 192):
                            check(_mk_wu(M) is True,
                                  f"will_use_hybrid expected True for Pure TP=4 M={M}")
                        check(_mk_wu(64) is False,
                              "will_use_hybrid expected False for Pure TP=4 M=64")
                        check(_mk_wu(193) is False,
                              "will_use_hybrid expected False for M>max_tokens")
                    with _temp_env({
                        "VLLM_OPT_TP4_HYBRID_MOE": "1",
                        "VLLM_OPT_TP4_HYBRID_LIB": os.path.abspath(__file__),
                        "VLLM_OPT_TP4_HYBRID_MID_MIN_M": "0",
                    }):
                        check(_mk_wu(96) is False,
                              "MID_MIN_M=0 must make will_use_hybrid False at M=96")
                        check(_mk_wu(128) is True,
                              "MID_MIN_M=0 must keep will_use_hybrid True at M=128")
                finally:
                    _restore_modules(saved_mods)
        except Exception as exc:
            check(False, f"will_use_hybrid functional test failed: {exc}")

        # Extract the injected _try_run_v2 block for direct behavior tests.
        m_blk = re.search(
            re.escape(BEGIN_MARK) + r".*?" + re.escape(END_MARK),
            patched_full, re.S,
        )
        check(m_blk is not None, "could not extract hybrid block source")
        if m_blk is not None:
            sim_src = (
                "def _sim(sorted_token_ids=None, expert_ids=None, num_tokens_post_padded=None):\n"
                + m_blk.group(0) + "\n"
            )

            def _sim_globals(torch_obj, try_run_obj, custom_calls,
                             lib=None, extra=None):
                gemm_calls = []
                g = {
                    "os": os,
                    "torch": torch_obj,
                    "logger": types.SimpleNamespace(info=lambda *a, **k: None),
                    "M": 128,
                    "topk": 6,
                    "slots": 768,
                    "ni": 576,
                    "dev": types.SimpleNamespace(index=0),
                    "dq": 0,
                    "limit": 10.0,
                    "expert_map": None,
                    "global_e": 384,
                    "mul_topk_weights_in_gemm2": True,
                    "fsum": True,
                    "moe_sum": None,
                    "output": _FakeTensor((128, 5120), T_BF16),
                    "hidden_states": _FakeTensor((128, 5120), T_BF16),
                    "w1": _FakeTensor((384, 320, 2304), T_INT32),
                    "w2": _FakeTensor((384, 36, 10240), T_INT32),
                    "w1_scale": _FakeTensor((384, 160, 1152), T_U8),
                    "w2_scale": _FakeTensor((384, 18, 5120), T_U8),
                    "topk_ids": _FakeTensor((128, 6), T_INT32),
                    "topk_weights": _FakeTensor((128, 6), T_F32),
                    "intermediate_cache2": _FakeTensor((768 * 576,), T_BF16),
                    "intermediate_cache13": _FakeTensor((768 * 5120,), T_BF16),
                    "ctr": object(),
                    "sync": object(),
                    "_max_tokens": lambda: 192,
                    "_K": 5120,
                    "_scales_ok": lambda t, m: True,
                    "_tp4_w13_cfg": lambda M, dq, fused: (13, 1),
                    "_tp4_w2_cfg": lambda M: 12,
                    "_hybrid_stream": lambda dev: None,
                    "_try_run_v2": try_run_obj,
                    "ops2": types.SimpleNamespace(
                        gemm=lambda *a, **kw: gemm_calls.append(a)
                    ),
                }
                if lib is not None:
                    try_run_obj._opt_tp4_hybrid_lib = lib
                    try_run_obj._opt_tp4_hybrid_devs = {0}
                    try_run_obj._opt_tp4_hybrid_logged = True
                if extra:
                    g.update(extra)
                return g, gemm_calls

            class _FakeLib:
                def __init__(self):
                    self.calls = []

                def sm80_align_hybrid_tp4(self, *a):
                    self.calls.append(("align", a))
                    return 0

                def opt_mxfp4_bf16tc_w13_swiglu(self, *a):
                    self.calls.append(("w13", a))
                    return 0

                def opt_mxfp4_bf16tc_w2(self, *a):
                    self.calls.append(("w2", a))
                    return 0

            # 5b. fsum=True must ignore a 4-arg moe_sum callable and use custom_ops.
            try:
                custom_calls = []
                _, saved_mods = _install_fake_vllm(custom_calls)
                try:
                    lib = _FakeLib()
                    tr = types.SimpleNamespace()
                    empty_calls = []
                    moe_sum_2arg_calls = []

                    def _moe_sum_4arg(*args, **kw):
                        if len(args) == 2:
                            moe_sum_2arg_calls.append(args)
                        else:
                            moe_sum_2arg_calls.append(args)
                        return None

                    torch_obj = _make_fake_torch(lambda: False, empty_calls)
                    g, gemm_calls = _sim_globals(
                        torch_obj, tr, custom_calls, lib=lib,
                        extra={"moe_sum": _moe_sum_4arg},
                    )
                    exec(sim_src, g)
                    with _temp_env({
                        "VLLM_OPT_TP4_HYBRID_MOE": "1",
                        "VLLM_OPT_TP4_HYBRID_CONCURRENT": "0",
                        "VLLM_OPT_TP4_HYBRID_MID_MIN_M": "80",
                    }):
                        res = g["_sim"](object(), object(), object())
                    check(isinstance(res, tuple) and len(res) == 2 and res[1] is True,
                          "fsum functional sim did not return (y, True)")
                    check(len(custom_calls) == 1,
                          "fsum path must call _custom_ops.moe_sum once")
                    check(len(moe_sum_2arg_calls) == 0,
                          "fsum path must never invoke the 4-arg moe_sum callable")
                    check(len(gemm_calls) == 2,
                          "hybrid sim expected 2 cold ops2.gemm calls")
                    check(len(lib.calls) == 3 and
                          [c[0] for c in lib.calls] == ["align", "w13", "w2"],
                          "hybrid sim expected align+w13+w2 calls")
                    check((1,) in empty_calls,
                          "_h_part at cfg13/KS=1 must allocate torch.empty(1, ...)")
                finally:
                    _restore_modules(saved_mods)
            except Exception as exc:
                check(False, f"fsum functional test failed: {exc}")

            # 5c. Capture-time _h_lib is None must not poison _try_run_v2.
            try:
                custom_calls = []
                _, saved_mods = _install_fake_vllm(custom_calls)
                try:
                    capturing = [True]
                    tr = types.SimpleNamespace()
                    torch_obj = _make_fake_torch(lambda: capturing[0])
                    g, _ = _sim_globals(torch_obj, tr, custom_calls, lib=None)
                    # Ensure the attribute starts None (not False, not set).
                    check(getattr(tr, "_opt_tp4_hybrid_lib", None) is None,
                          "capture test precondition: _opt_tp4_hybrid_lib should be None")
                    exec(sim_src, g)
                    with _temp_env({
                        "VLLM_OPT_TP4_HYBRID_MOE": "1",
                        "VLLM_OPT_TP4_HYBRID_CONCURRENT": "0",
                        "VLLM_OPT_TP4_HYBRID_LIB": os.path.abspath(__file__),
                        "VLLM_OPT_TP4_HYBRID_MID_MIN_M": "80",
                    }):
                        res = g["_sim"](object(), object(), object())
                    check(res is None, "capture-time sim should fall through")
                    check(getattr(tr, "_opt_tp4_hybrid_lib", None) is None,
                          "capture-time _h_lib=None must not poison _opt_tp4_hybrid_lib")
                finally:
                    _restore_modules(saved_mods)
            except Exception as exc:
                check(False, f"capture poisoning functional test failed: {exc}")

            # 5d. Deferred finalize (mul_topk_weights_in_gemm2=False, all 40 backbone layers).
            try:
                custom_calls = []
                align_calls = []
                _, saved_mods = _install_fake_vllm(custom_calls, align_calls)
                try:
                    lib = _FakeLib()
                    tr = types.SimpleNamespace()
                    torch_obj = _make_fake_torch(lambda: False)
                    g, gemm_calls = _sim_globals(
                        torch_obj, tr, custom_calls, lib=lib,
                        extra={
                            "mul_topk_weights_in_gemm2": False,
                            "fsum": False,
                            "sorted_token_ids": None,
                            "expert_ids": None,
                            "num_tokens_post_padded": None,
                        },
                    )
                    exec(sim_src, g)
                    with _temp_env({
                        "VLLM_OPT_TP4_HYBRID_MOE": "1",
                        "VLLM_OPT_TP4_HYBRID_CONCURRENT": "0",
                        "VLLM_OPT_TP4_HYBRID_MID_MIN_M": "80",
                    }):
                        res = g["_sim"](None, None, None)
                    check(isinstance(res, tuple) and len(res) == 2 and res[1] is False,
                          "deferred mul_tw=False must return (out, False)")
                    check(len(align_calls) == 0,
                          "deferred hybrid hit must not call fallback align")
                    check(len(gemm_calls) == 2 and gemm_calls[1][6].shape == (0,),
                          "cold ops2.gemm W2 must pass empty(0) tw when mul_tw=False")
                    w2_call = [c[1] for c in lib.calls if c[0] == "w2"]
                    check(len(w2_call) == 1 and w2_call[0][7] == 0 and w2_call[0][12] == 0,
                          "hot opt_mxfp4_bf16tc_w2 must pass tw_ptr=0, mul_tw=0 when mul_tw=False")
                finally:
                    _restore_modules(saved_mods)
            except Exception as exc:
                check(False, f"deferred mul_tw=False functional test failed: {exc}")

            # 5e. Fail-closed fallback: when sorted_token_ids is None and hybrid declines,
            # rebuild block-8 alignment so native dec2 runs instead of Marlin.
            try:
                custom_calls = []
                align_calls = []
                _, saved_mods = _install_fake_vllm(custom_calls, align_calls)
                try:
                    lib = _FakeLib()
                    tr = types.SimpleNamespace()
                    torch_obj = _make_fake_torch(lambda: False)
                    g, _ = _sim_globals(
                        torch_obj, tr, custom_calls, lib=lib,
                        extra={
                            "_scales_ok": lambda t, m: False,
                            "sorted_token_ids": None,
                            "expert_ids": None,
                            "num_tokens_post_padded": None,
                        },
                    )
                    sim_fb_src = (
                        "def _sim_fb(sorted_token_ids=None, expert_ids=None, num_tokens_post_padded=None):\n"
                        + m_blk.group(0)
                        + "\n    return (sorted_token_ids, expert_ids, num_tokens_post_padded)\n"
                    )
                    exec(sim_fb_src, g)
                    with _temp_env({
                        "VLLM_OPT_TP4_HYBRID_MOE": "1",
                        "VLLM_OPT_TP4_HYBRID_CONCURRENT": "0",
                        "VLLM_OPT_TP4_HYBRID_MID_MIN_M": "80",
                    }):
                        fb_res = g["_sim_fb"]()
                    check(len(align_calls) == 1 and align_calls[0] == (8, 384, True),
                          f"fallback align expected (8, 384, True), got {align_calls}")
                    check(fb_res == ("s_fb", "e_fb", "n_fb"),
                          f"fallback align outputs not propagated: {fb_res}")
                finally:
                    _restore_modules(saved_mods)
            except Exception as exc:
                check(False, f"fallback align functional test failed: {exc}")

        # 5e2. Cold W2 cfg env override (Region 6) behavior.
        try:
            custom_calls = []
            _, saved_mods = _install_fake_vllm(custom_calls)
            try:
                lib = _FakeLib()
                tr = types.SimpleNamespace()
                torch_obj = _make_fake_torch(lambda: False)
                g, gemm_calls = _sim_globals(
                    torch_obj, tr, custom_calls, lib=lib,
                )
                exec(sim_src, g)
                for raw, expected in (
                    ("c2", 2), ("2", 2),
                    ("c4", 4), ("4", 4),
                    ("c5", 5), ("5", 5),
                    ("c11", 11), ("11", 11),
                    ("c12", 12), ("12", 12),
                    ("c13", 13), ("13", 13),
                    ("  c13  ", 13), ("C11", 11),
                    ("", 12), ("invalid", 12), ("c99", 12),
                ):
                    gemm_calls.clear()
                    with _temp_env({
                        "VLLM_OPT_TP4_HYBRID_MOE": "1",
                        "VLLM_OPT_TP4_HYBRID_CONCURRENT": "0",
                        "VLLM_OPT_TP4_HYBRID_MID_MIN_M": "80",
                        "VLLM_OPT_TP4_HYBRID_COLD_W2_CFG": raw,
                    }):
                        res = g["_sim"](object(), object(), object())
                    check(isinstance(res, tuple) and len(res) == 2 and res[1] is True,
                          f"cold W2 sim failed for raw={raw!r}")
                    got = gemm_calls[1][12] if len(gemm_calls) == 2 else None
                    check(got == expected,
                          f"cold W2 raw={raw!r}: got {got!r}, want {expected}")
            finally:
                _restore_modules(saved_mods)
        except Exception as exc:
            check(False, f"cold W2 functional test failed: {exc}")

        # 5f. _scales_ok dual cache population + capture warning path.
        try:
            m_scales = re.search(
                re.escape(BEGIN_SCALES_OK) + r".*?" + re.escape(END_SCALES_OK),
                patched_full, re.S,
            )
            check(m_scales is not None, "could not extract _scales_ok block")
            if m_scales is not None:
                class _ScaleTensor:
                    def __init__(self, ptr, max_val):
                        self._ptr = ptr
                        self._max_val = max_val
                        self.item_calls = 0

                    def data_ptr(self):
                        return self._ptr

                    def view(self, dtype):
                        return self

                    def max(self):
                        return self

                    def item(self):
                        self.item_calls += 1
                        return self._max_val

                capturing = [False]
                warn_once_calls = []
                warn_calls = []
                fake_torch = types.SimpleNamespace(
                    uint8="uint8",
                    cuda=types.SimpleNamespace(
                        is_current_stream_capturing=lambda: capturing[0]
                    ),
                )
                fake_logger = types.SimpleNamespace(
                    warning=lambda *a, **k: warn_calls.append(a),
                    warning_once=lambda *a, **k: warn_once_calls.append(a),
                )
                sc_ns = {
                    "torch": fake_torch,
                    "logger": fake_logger,
                    "os": os,
                    "_SCALE_OK": {},
                }
                exec(m_scales.group(0), sc_ns)
                scales_ok = sc_ns["_scales_ok"]
                with _temp_env({"VLLM_OPT_TP4_HYBRID_MOE": "1"}):
                    # max_val=127: one eager (ptr,254) call fills BOTH keys.
                    s127 = _ScaleTensor(0x1000, 127)
                    check(scales_ok(s127, 254) is True,
                          "_scales_ok(max=127,254) eager must return True")
                    check(s127.item_calls == 1,
                          "_scales_ok(max=127,254) must perform one max sync")
                    check(sc_ns["_SCALE_OK"].get((0x1000, 254)) is True and
                          sc_ns["_SCALE_OK"].get(0x1000) is True,
                          "_scales_ok(127,254) must populate (ptr,254) and ptr")
                    capturing[0] = True
                    check(scales_ok(s127, 128) is True and s127.item_calls == 1,
                          "cached _scales_ok(127,128) under capture must return True")
                    check(len(warn_once_calls) == 0,
                          "cached _scales_ok under capture must not warn")

                    # max_val=200: (ptr,254)=True, ptr(<=128)=False.
                    capturing[0] = False
                    s200 = _ScaleTensor(0x2000, 200)
                    check(scales_ok(s200, 254) is True,
                          "_scales_ok(max=200,254) eager must return True")
                    check(s200.item_calls == 1,
                          "_scales_ok(max=200,254) must perform one max sync")
                    check(sc_ns["_SCALE_OK"].get((0x2000, 254)) is True and
                          sc_ns["_SCALE_OK"].get(0x2000) is False,
                          "_scales_ok(200,254) must populate (ptr,254)=True ptr=False")
                    capturing[0] = True
                    check(scales_ok(s200, 128) is False and s200.item_calls == 1,
                          "cached _scales_ok(200,128) under capture must return False")

                    # Uncached 128 under capture with hybrid enabled -> None + once.
                    warn_once_calls.clear()
                    s_miss = _ScaleTensor(0x3000, 10)
                    check(scales_ok(s_miss, 128) is None,
                          "uncached _scales_ok(128) under capture must return None")
                    check(len(warn_once_calls) == 1,
                          "uncached capture miss with hybrid=1 must warning_once")
                    check("missed cache" in str(warn_once_calls[0]),
                          "capture miss warning must mention missed cache")

                    # Uncached 254 eager over limit still reports fallback path.
                    capturing[0] = False
                    warn_calls.clear()
                    s_bad = _ScaleTensor(0x4000, 300)
                    check(scales_ok(s_bad, 254) is False,
                          "_scales_ok(max=300,254) must return False")
                    check(len(warn_calls) == 1 and
                          "using fallback path" in str(warn_calls[0]),
                          "scales over limit must warn with fallback path wording")
                    check(sc_ns["_SCALE_OK"].get(0x4000) is False,
                          "_scales_ok(300,254) must cache ptr<=128 False")
        except Exception as exc:
            check(False, f"_scales_ok cache/capture test failed: {exc}")

    # 6. dec2 270W table hooks (Regions 7 & 8): populated vs empty vs env=0.
    try:
        sample_dec2 = {"w13": {6: 13, 24: 10, 72: 4},
                        "w2": {6: 5, 24: 13, 72: 2}}
        d13_pop, st13 = apply_dec2_270w_w13_block(
            patched_full, render_dec2_270w_w13_block(sample_dec2["w13"])
        )
        d2_pop, st2 = apply_dec2_270w_w2_block(
            d13_pop, render_dec2_270w_w2_block(sample_dec2["w2"])
        )
        check(st13 == "upgrade" and d13_pop is not None,
              "populated dec2 W13 apply failed")
        check(st2 == "upgrade" and d2_pop is not None,
              "populated dec2 W2 apply failed")
        check("(6, 13, 1)" in d2_pop and "(24, 10, 4)" in d2_pop,
              "populated dec2 W13 entries missing")
        check("(6, 5)" in d2_pop and "(24, 13)" in d2_pop,
              "populated dec2 W2 entries missing")
        id13, idst13 = apply_dec2_270w_w13_block(
            d2_pop, render_dec2_270w_w13_block(sample_dec2["w13"])
        )
        check(id13 is None and idst13 == "upgrade",
              "populated dec2 W13 must be idempotent")
        id2, idst2 = apply_dec2_270w_w2_block(
            d2_pop, render_dec2_270w_w2_block(sample_dec2["w2"])
        )
        check(id2 is None and idst2 == "upgrade",
              "populated dec2 W2 must be idempotent")

        def _extract_dec2_funcs(src_text):
            m13 = re.search(
                r"(?ms)^(def _tp4_w13_cfg\(.*?)(?=^def _tp4_w2_cfg\()",
                src_text,
            )
            m2 = re.search(
                r"(?ms)^(def _tp4_w2_cfg\(.*?)(?=^def _ep_ni2304_w13_cfg\()",
                src_text,
            )
            check(m13 is not None and m2 is not None,
                  "could not extract dec2 cfg functions")
            ns = {"os": os}
            if m13 is not None:
                exec(m13.group(1), ns)
            if m2 is not None:
                exec(m2.group(1), ns)
            return ns.get("_tp4_w13_cfg"), ns.get("_tp4_w2_cfg")

        w13_pop, w2_pop = _extract_dec2_funcs(d2_pop)
        w13_empty, w2_empty = _extract_dec2_funcs(patched_full)
        check(w13_pop is not None and w2_pop is not None,
              "populated dec2 funcs missing")
        check(w13_empty is not None and w2_empty is not None,
              "empty dec2 funcs missing")
        saved_keys = (
            "VLLM_DSV4_MXFP4_TP4_W13_CFG",
            "VLLM_DSV4_MXFP4_TP4_W2_CFG",
            "VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M",
            "VLLM_OPT_TP4_DEC2_270W_TABLE",
        )
        saved_env = {k: os.environ.get(k) for k in saved_keys}
        try:
            for k in saved_keys:
                os.environ.pop(k, None)
            if w13_pop is not None and w2_pop is not None:
                check(w13_pop(6, 0, True) == (13, 1),
                      "w13 table M=6 cfg13->ks1 failed")
                check(w13_pop(24, 0, True) == (10, 4),
                      "w13 table M=24 cfg10->ks4 failed")
                check(w13_pop(72, 0, True) == (4, 4),
                      "w13 table M=72 cfg4->ks4 failed")
                check(w13_pop(6, 0, False) == (0, 4),
                      "w13 table must not apply when fused_act=False")
                check(w2_pop(6) == 5, "w2 table M=6 failed")
                check(w2_pop(24) == 13, "w2 table M=24 failed")
                check(w2_pop(72) == 2, "w2 table M=72 failed")
                # Explicit per-call env override must beat the table.
                os.environ["VLLM_DSV4_MXFP4_TP4_W13_CFG"] = "2"
                check(w13_pop(6, 0, True) == (2, 4),
                      "W13_CFG env override must beat table")
                os.environ["VLLM_DSV4_MXFP4_TP4_W2_CFG"] = "5"
                check(w2_pop(24) == 5,
                      "W2_CFG env override must beat table")
                os.environ.pop("VLLM_DSV4_MXFP4_TP4_W13_CFG", None)
                os.environ.pop("VLLM_DSV4_MXFP4_TP4_W2_CFG", None)
                # Env gate off -> exact stock dispatch.
                os.environ["VLLM_OPT_TP4_DEC2_270W_TABLE"] = "0"
                check(w13_pop(6, 0, True) == (11, 5),
                      "TABLE=0 must restore stock w13 M=6")
                check(w13_pop(72, 0, True) == (1, 2),
                      "TABLE=0 must restore stock w13 M=72")
                check(w2_pop(6) == 11,
                      "TABLE=0 must restore stock w2 M=6")
                check(w2_pop(72) == 12,
                      "TABLE=0 must restore stock w2 M=72")
                os.environ.pop("VLLM_OPT_TP4_DEC2_270W_TABLE", None)
            if w13_empty is not None and w2_empty is not None:
                check(w13_empty(6, 0, True) == (11, 5),
                      "empty w13 table must be stock at M=6")
                check(w13_empty(72, 0, True) == (1, 2),
                      "empty w13 table must be stock at M=72")
                check(w2_empty(6) == 11,
                      "empty w2 table must be stock at M=6")
                check(w2_empty(72) == 12,
                      "empty w2 table must be stock at M=72")
        finally:
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        # sanitize_dec2_table fail-closed checks.
        clean_ok, warns_ok = sanitize_dec2_table({
            "version": 1, "kind": "dec2_270w",
            "w13": {"M6": {"cfg": 11, "part_ks": 5, "cos": 0.9999,
                           "speedup": 1.05, "base_us": 10.0, "best_us": 9.5}},
            "w2": {"M6": {"cfg": 13, "cos": 0.9999, "speedup": 1.05,
                          "base_us": 6.0, "best_us": 5.7}},
        })
        check(clean_ok == {"w13": {6: 11}, "w2": {6: 13}} and not warns_ok,
              f"valid dec2 table rejected: {warns_ok}")
        bad_cases = (
            {"version": 2, "w13": {"M6": {"cfg": 11, "cos": 0.9999,
                                       "speedup": 1.1}}},
            {"version": 1, "kind": "dec2_270w",
             "w13": {"M6": {"cfg": 99, "cos": 0.9999, "speedup": 1.1}}},
            {"version": 1, "kind": "dec2_270w",
             "w13": {"M6": {"cfg": 11, "part_ks": 9, "cos": 0.9999,
                            "speedup": 1.1}}},
            {"version": 1, "kind": "dec2_270w",
             "w13": {"M6": {"cfg": 11, "cos": 0.5, "speedup": 1.1}}},
            {"version": 1, "kind": "dec2_270w",
             "w2": {"M6": {"cfg": 13, "cos": 0.9999, "speedup": 0.9}}},
        )
        for bad_blob in bad_cases:
            clean_bad, warns_bad = sanitize_dec2_table(bad_blob)
            check(clean_bad == {"w13": {}, "w2": {}} and len(warns_bad) > 0,
                  f"invalid dec2 table not rejected: {bad_blob}")
    except Exception as exc:
        check(False, f"dec2 270W table test failed: {exc}")

    if errors:
        print("[cpu-selftest] FAIL")
        for e in errors:
            print("  - " + e)
        raise SystemExit(1)
    print(f"[cpu-selftest] PASS ({n_checks} checks)")

def _copy_output_if_needed(args, text: str) -> bool:
    """When patching is a no-op, still materialize a distinct --output path."""
    if not args.output:
        return False
    if os.path.abspath(args.output) == os.path.abspath(args.src):
        return False
    same = False
    if os.path.exists(args.output):
        try:
            with open(args.output, "r", encoding="utf-8") as f:
                same = f.read() == text
        except OSError:
            same = False
    if same:
        return False
    if args.dry_run:
        print(f"   copy     {args.output} (dry-run)")
        return True
    _write_atomic(args.output, text, args.src)
    print(f"   copy     {args.output}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--output", default=None)
    ap.add_argument("--dec2-table-json", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--cpu-selftest", "--selftest", dest="cpu_selftest",
                    action="store_true")
    args = ap.parse_args()

    if args.cpu_selftest:
        run_cpu_selftest(args.src)
        return 0

    with open(args.src, "r", encoding="utf-8") as f:
        text = f.read()
    if args.revert:
        cur = text
        statuses = []
        new_d13, s_d13 = revert_dec2_270w_w13_block(cur)
        if new_d13 is not None:
            cur = new_d13
            statuses.append(s_d13)
        new_d2, s_d2 = revert_dec2_270w_w2_block(cur)
        if new_d2 is not None:
            cur = new_d2
            statuses.append(s_d2)
        new_sc, s_sc = revert_scales_ok_block(cur)
        if new_sc is not None:
            cur = new_sc
            statuses.append(s_sc)
        new_d, s_d = revert_defer_block(cur)
        if new_d is not None:
            cur = new_d
            statuses.append(s_d)
        new_w, s_w = revert_will_use_block(cur)
        if new_w is not None:
            cur = new_w
            statuses.append(s_w)
        new_c, s_c = revert_c13_block(cur)
        if new_c is not None:
            cur = new_c
            statuses.append(s_c)
        new_cw, s_cw = revert_cold_w2_block(cur)
        if new_cw is not None:
            cur = new_cw
            statuses.append(s_cw)
        new_h, s_h = revert_block(cur)
        if new_h is not None:
            cur = new_h
            statuses.append(s_h)
        new_text = cur if statuses else None
        status = "+".join(statuses) if statuses else "absent"
        if args.check:
            print(f"state={status}")
            return 0 if status == "absent" else 1
        if new_text is None:
            if _copy_output_if_needed(args, text):
                return 0
            print("   skip   (no block present)")
            return 0
        if args.dry_run:
            print(f"   {status:<8} {args.src} (dry-run)")
            return 0
        out_path = args.output or args.src
        _write_atomic(out_path, new_text, args.src)
        print(f"   {status:<8} {out_path}")
        return 0

    cur = text
    statuses = []
    new_h, s_h = apply_block(cur, render_block())
    if new_h is not None:
        cur = new_h
        statuses.append(s_h)
    new_c, s_c = apply_c13_block(cur, render_c13_block())
    if new_c is not None:
        cur = new_c
        statuses.append(s_c)
    new_w, s_w = apply_will_use_block(cur, render_will_use_block())
    if new_w is not None:
        cur = new_w
        statuses.append(s_w)
    new_d, s_d = apply_defer_block(cur, render_defer_block())
    if new_d is not None:
        cur = new_d
        statuses.append(s_d)
    new_sc, s_sc = apply_scales_ok_block(cur, render_scales_ok_block())
    if new_sc is not None:
        cur = new_sc
        statuses.append(s_sc)
    if args.dec2_table_json is not None:
        with open(args.dec2_table_json, "r", encoding="utf-8") as f:
            dec2_blob = json.load(f)
        dec2_clean, dec2_warns = sanitize_dec2_table(dec2_blob)
        for w in dec2_warns:
            print("   warn  ", w)
        new_d2, s_d2 = apply_dec2_270w_w2_block(
            cur, render_dec2_270w_w2_block(dec2_clean["w2"])
        )
        if new_d2 is not None:
            cur = new_d2
            statuses.append(s_d2)
        new_d13, s_d13 = apply_dec2_270w_w13_block(
            cur, render_dec2_270w_w13_block(dec2_clean["w13"])
        )
        if new_d13 is not None:
            cur = new_d13
            statuses.append(s_d13)
    new_text = cur if statuses else None
    status = "+".join(statuses) if statuses else s_d
    if args.check:
        ok = new_text is None
        print("OK" if ok else f"NEEDS-UPDATE ({status})")
        return 0 if ok else 1
    if new_text is None:
        if _copy_output_if_needed(args, text):
            return 0
        print("   skip   opt-tp4-hybrid-moe (already current)")
        return 0
    if args.dry_run:
        print(f"   {status:<8} {args.output or args.src} (dry-run)")
        return 0
    out_path = args.output or args.src
    _write_atomic(out_path, new_text, args.src)
    print(f"   {status:<8} opt-tp4-hybrid-moe -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
