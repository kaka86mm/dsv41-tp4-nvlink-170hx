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
  VLLM_OPT_TP4_HYBRID_LIB=/opt/opt20pct/libmxfp4_bf16tc.so
"""

from __future__ import annotations

import argparse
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
CU_PATH = (
    os.path.join(HERE, "mxfp4_bf16tc_sm80.cu")
    if os.path.isfile(os.path.join(HERE, "mxfp4_bf16tc_sm80.cu"))
    else os.path.join(os.path.dirname(HERE), "kernels", "mxfp4_bf16tc_sm80.cu")
)

BEGIN_MARK = "# <<< OPT_TP4_HYBRID_MOE_BEGIN"
END_MARK = "# >>> OPT_TP4_HYBRID_MOE_END"

BEGIN_C13 = "# <<< OPT_TP4_W13_C13_MIN_M_BEGIN"
END_C13 = "# >>> OPT_TP4_W13_C13_MIN_M_END"
C13_ANCHOR = "    if M <= 127:\n"
C13_REPLACEMENT = '    if M < int(os.environ.get("VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M", "128")):\n'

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
    if (
        os.environ.get("VLLM_OPT_TP4_HYBRID_MOE", "0") == "1"
        and ni == 576
        and expert_map is None
        and limit is not None
        and mul_topk_weights_in_gemm2
        and dq in (0, 3)
        and M >= min(
            int(os.environ.get("VLLM_OPT_TP4_HYBRID_MID_MIN_M", "128")),
            int(os.environ.get("VLLM_OPT_TP4_HYBRID_MIN_M", "128")),
        )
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
            _h_mid_min = int(os.environ.get("VLLM_OPT_TP4_HYBRID_MID_MIN_M", "128"))
            _h_min_m = int(os.environ.get("VLLM_OPT_TP4_HYBRID_MIN_M", "128"))
            if _h_mid_min <= M < _h_min_m:
                _h_thresh = int(os.environ.get("VLLM_OPT_TP4_HYBRID_MID_THRESH", "8"))
                _h_bm = int(os.environ.get("VLLM_OPT_TP4_HYBRID_MID_BM", "16"))
            else:
                _h_thresh = int(os.environ.get("VLLM_OPT_TP4_HYBRID_THRESH", "8"))
                _h_bm = int(os.environ.get("VLLM_OPT_TP4_HYBRID_BM", "16"))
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
                _h_w1s = w1_scale.view(torch.uint8)
                _h_w2s = w2_scale.view(torch.uint8)
                _h_w13_cfg, _h_w13_ks = _tp4_w13_cfg(M, dq, True)
                _h_w2_cfg = _tp4_w2_cfg(M)
                _h_part = torch.empty(
                    max(int(_h_w13_ks), 1) * slots * 2 * ni,
                    dtype=torch.float32, device=dev,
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
                    _h_tw,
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
                                _h_tw.data_ptr(),
                                int(M),
                                int(_K),
                                int(ni),
                                int(topk),
                                1,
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
                            _h_tw.data_ptr(),
                            int(M),
                            int(_K),
                            int(ni),
                            int(topk),
                            1,
                            int(_h_bm),
                            int(_h_max_lg),
                            int(_h_e),
                            1,
                            _h_main.cuda_stream,
                        ))
                if _h_rc == 0:
                    if not getattr(_try_run_v2, "_opt_tp4_hybrid_logged", False):
                        _try_run_v2._opt_tp4_hybrid_logged = True
                        logger.info(
                            "VLLM_OPT_TP4_HYBRID_MOE ACTIVE: M=%d slots=%d E=%d "
                            "thresh=%d bm=%d concurrent=%s",
                            M, slots, _h_e, _h_thresh, _h_bm, _h_use_conc,
                        )
                    # 4. Finalize (fsum) or defer to caller's moe_sum path.
                    if fsum:
                        _h_y = (
                            output if output is not None
                            else torch.empty_like(hidden_states)
                        )
                        _h_ms = _h_out.view(M, topk, _K)
                        if moe_sum is None:
                            from vllm import _custom_ops as _h_vops
                            _h_vops.moe_sum(_h_ms, _h_y)
                        else:
                            _h_res = moe_sum(_h_ms, _h_y)
                            if _h_res is not None:
                                _h_y = _h_res
                        return _h_y, True
                    return _h_out, False
    # >>> OPT_TP4_HYBRID_MOE_END
'''
    return (
        block.replace("__INIT_AT__", init_at)
        .replace("__W13_AT__", w13_at)
        .replace("__W2_AT__", w2_at)
        .replace("__AL_AT__", al_at)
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

def _write_atomic(path: str, text: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    with tempfile.TemporaryDirectory(prefix=".tp4hyb_", dir=parent) as td:
        tmp = os.path.join(td, "dsv4_mxfp4_decode.py")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        py_compile.compile(tmp, cfile=os.path.join(td, "x.pyc"), doraise=True)
        if os.path.exists(path):
            shutil.copymode(path, tmp)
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
    rev_init, _ = revert_block(orig_raw)
    base_raw = rev_init if rev_init is not None else orig_raw
    rev_c13, _ = revert_c13_block(base_raw)
    orig = rev_c13 if rev_c13 is not None else base_raw
    block = render_block()
    c13_block = render_c13_block()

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
        # Applying to the already patched text is byte-identical.
        check(patched == new_text, "patched file drifted")
        # py_compile of patched copy (also done by _write_atomic).
        py_compile.compile(path, cfile=os.path.join(td, "y.pyc"), doraise=True)
        # Simulate --check: current block matches rendered block.
        check(block in patched, "--check block mismatch")
        check(patched.find(BEGIN_MARK) < patched.find(END_MARK), "marker order")
        # Revert restores original bytes.
        rev, rstatus = revert_block(patched)
        check(rstatus == "reverted" and rev == orig, "revert not byte-identical")
        # Dry-run path must not write.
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

    # 2. Guard / env checks inside injected block.
    for tok in (
        'os.environ.get("VLLM_OPT_TP4_HYBRID_MOE", "0") == "1"',
        'os.environ.get("VLLM_OPT_TP4_HYBRID_MIN_M", "128")',
        'os.environ.get("VLLM_OPT_TP4_HYBRID_THRESH", "8")',
        'os.environ.get("VLLM_OPT_TP4_HYBRID_BM", "16")',
        'os.environ.get("VLLM_OPT_TP4_HYBRID_MID_MIN_M", "128")',
        'os.environ.get("VLLM_OPT_TP4_HYBRID_MID_THRESH", "8")',
        'os.environ.get("VLLM_OPT_TP4_HYBRID_MID_BM", "16")',
        "_h_mid_min <= M < _h_min_m",
        'os.environ.get("VLLM_OPT_TP4_HYBRID_CONCURRENT", "1")',
        "ni == 576",
        "expert_map is None",
        "limit is not None",
        "slots <= 4096",
        "1 <= int(w1.size(0)) <= 512",
        "dq in (0, 3)",
        "mul_topk_weights_in_gemm2",
        "M <= _max_tokens()",
        "_scales_ok(w1_scale, 128) is True",
        "_scales_ok(w2_scale, 128) is True",
        "topk_weights.dtype == torch.float32",
        "topk_weights.is_contiguous()",
        "_h_max_lg_e = min(_h_e, slots // max(_h_thresh + 1, 1))",
        "_h_max_lg = (slots + _h_max_lg_e * (_h_bm - 1)) // _h_bm + 2",
        "sm80_align_hybrid_tp4(",
        "opt_mxfp4_bf16tc_w13_swiglu(",
        "opt_mxfp4_bf16tc_w2(",
        "opt_mxfp4_bf16tc_init()",
        "ev_start.record(",
        "ev_done.record(",
        "_h_main.wait_event(ev_done)",
        "return _h_y, True",
        "return _h_out, False",
    ):
        check(tok in block, f"missing guard/ABI token in block: {tok}")
    # Zero host sync inside injected block (no GPU->CPU scalar reads).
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
        check("VLLM_DSV4_MXFP4_TP4_W13_C13_MIN_M" in patched_cli,
              "cli apply missing c13 env knob")
        r = run_cli("--check")
        check(r.returncode == 0, "cli --check should pass after apply")
        r = run_cli()
        check(r.returncode == 0 and "skip" in r.stdout,
              "cli rerun should be idempotent")
        r = run_cli("--revert")
        check(r.returncode == 0, f"cli --revert rc={r.returncode}")
        check(open(src_copy, encoding="utf-8").read() == orig,
              "cli --revert not byte-identical")

    if errors:
        print("[cpu-selftest] FAIL")
        for e in errors:
            print("  - " + e)
        raise SystemExit(1)
    print(f"[cpu-selftest] PASS ({n_checks} checks)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--output", default=None)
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
        new_h, s_h = revert_block(text)
        base = text if new_h is None else new_h
        new_c, s_c = revert_c13_block(base)
        if new_c is not None:
            new_text, status = new_c, f"{s_h}+{s_c}"
        elif new_h is not None:
            new_text, status = new_h, s_h
        else:
            new_text, status = None, "absent"
        if args.check:
            print(f"state={status}")
            return 0 if status == "absent" else 1
        if new_text is None:
            print("   skip   (no block present)")
            return 0
        if args.dry_run:
            print(f"   {status:<8} {args.src} (dry-run)")
            return 0
        out_path = args.output or args.src
        _write_atomic(out_path, new_text)
        print(f"   {status:<8} {out_path}")
        return 0

    block = render_block()
    new_h, s_h = apply_block(text, block)
    base = text if new_h is None else new_h
    new_c, s_c = apply_c13_block(base, render_c13_block())
    if new_h is None and new_c is None:
        new_text, status = None, s_c
    elif new_h is not None and new_c is None:
        new_text, status = new_h, s_h
    elif new_h is None and new_c is not None:
        new_text, status = new_c, s_c
    else:
        new_text, status = new_c, f"{s_h}+{s_c}"
    if args.check:
        ok = new_text is None
        print("OK" if ok else f"NEEDS-UPDATE ({status})")
        return 0 if ok else 1
    if new_text is None:
        print("   skip   opt-tp4-hybrid-moe (already current)")
        return 0
    if args.dry_run:
        print(f"   {status:<8} {args.output or args.src} (dry-run)")
        return 0
    out_path = args.output or args.src
    _write_atomic(out_path, new_text)
    print(f"   {status:<8} opt-tp4-hybrid-moe -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
