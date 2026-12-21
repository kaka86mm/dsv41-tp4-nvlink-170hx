#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track B-v2 patcher: wire our zero-spill single-accumulator prescaled SM80
BF16-TC grouped MoE (`libmxfp4_bf16tc.so`) into `marlin_moe.py` behind
`VLLM_OPT_BF16TC_MOE=1` (default 0).

Selects BM=32 for M <= 1536 and BM=64 for M > 1536 (proven -61.9 ms/40L faster
than baseline on 1344+2752 split prefill, because baseline's MIN_M=2048 fell
back to Marlin on 1344 and used dual-accumulator BM=64 on 2752).

The injected block is delimited by `# <<< OPT_BF16TC_MOE_BEGIN` /
`# >>> OPT_BF16TC_MOE_END`, so re-running this script upgrades a previously
injected block in place (legacy, marker-less blocks included) and otherwise
patches a fresh `marlin_moe.py` once.

Dispatch is gated on the exact Marlin MXFP4 group-32 layout, `expert_map is
None`, `global_num_experts in (-1, E)`, contiguous int32 weights, FP32 topk
weights, SILU with alpha=1/beta=0 and no LoRA/g_idx/sort-indices/input_dtype
side channels. `scale.max() <= 128` is checked once per (tensor version) outside
graph capture to safely select prescaled (1-multiply) vs general (2-multiply)
dequant.
"""

from __future__ import annotations

import argparse
import os
import py_compile
import shutil
import tempfile

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OVERLAYS = os.path.join(_REPO_ROOT, "overlays-1214")
if not os.path.isdir(DEFAULT_OVERLAYS):
    DEFAULT_OVERLAYS = os.path.join(_REPO_ROOT, "overlays")

BEGIN_MARK = "# <<< OPT_BF16TC_MOE_BEGIN"
END_MARK = "# >>> OPT_BF16TC_MOE_END"

ANCHOR = """    # HDLAB_MXFP4_PREFILL: fused SM80 w13+SwiGLU + w2 Adaptive-16 prefill MoE (0 extra VRAM, 0B spill)
    _orig_M = hidden_states.size(0)"""

# Head comment of the block injected by older revisions of this script (no
# BEGIN/END markers), used to upgrade an already-patched overlay in place.
LEGACY_HEAD = "    # OPT_BF16TC_MOE (Track B-v2)"

OPT_BF16TC_BLOCK = r'''    # OPT_BF16TC_MOE (Track B-v2): zero-spill single-acc prescaled SM80 BF16-TC grouped MoE
    _orig_M = hidden_states.size(0)
    _ob_en = os.environ.get("VLLM_OPT_BF16TC_MOE", "0") == "1"
    _ob_pre = (
        _ob_en
        and _orig_M >= int(os.environ.get("VLLM_OPT_BF16TC_MIN_M", "256"))
        and not torch.cuda.is_current_stream_capturing()
        and quant_type == scalar_types.float4_e2m1f
        and activation == MoEActivation.SILU
        and (
            activation_func is None
            or getattr(activation_func, "__qualname__", "")
            in ("FusedMoEExpertsModular.activation", "MarlinExperts.activation")
        )
        and bias1 is None
        and bias2 is None
        and w1_zeros is None
        and w2_zeros is None
        and global_scale1 is None
        and global_scale2 is None
        and not apply_router_weight_on_input
        and mul_topk_weights_in_gemm2
        and hidden_states.dtype == torch.bfloat16
        and expert_map is None
        and global_num_experts in (-1, w1.shape[0])
        and w1_scale is not None
        and w2_scale is not None
        and w1_scale.dtype == torch.float8_e8m0fnu
        and w2_scale.dtype == torch.float8_e8m0fnu
        and w1.is_contiguous()
        and w2.is_contiguous()
        and w1_scale.is_contiguous()
        and w2_scale.is_contiguous()
        and w1.dtype == torch.int32
        and w2.dtype == torch.int32
        and (
            activation_config is None
            or (
                getattr(activation_config, "alpha", 1.0) == 1.0
                and getattr(activation_config, "beta", 0.0) == 0.0
            )
        )
    )
    _ob_scope = locals() if _ob_pre else {}
    _ob_inplace = bool(_ob_scope.get("inplace", False))
    if (
        _ob_pre
        and _ob_scope.get("g_idx1", None) is None
        and _ob_scope.get("g_idx2", None) is None
        and _ob_scope.get("sort_indices1", None) is None
        and _ob_scope.get("sort_indices2", None) is None
        and _ob_scope.get("input_dtype", None) is None
        and bool(_ob_scope.get("is_k_full", True))
    ):
        _N_inter = (w2.shape[1] * 16) if (w1.ndim == 3 and w2.ndim == 3) else 0
        _E_local = int(w1.shape[0])
        if (
            _N_inter > 0
            and K % 128 == 0
            and _N_inter % 64 == 0
            and (2 * _N_inter) % 128 == 0
            and tuple(w1.shape) == (_E_local, K // 16, 4 * _N_inter)
            and tuple(w2.shape) == (_E_local, _N_inter // 16, 2 * K)
            and tuple(w1_scale.shape) == (_E_local, K // 32, 2 * _N_inter)
            and tuple(w2_scale.shape) == (_E_local, _N_inter // 32, K)
        ):
            _blib = getattr(fused_marlin_moe, "_opt_bf16tc_lib", None)
            if _blib is None:
                import ctypes as _ct
                from vllm.logger import init_logger as _ob_init_logger
                _ob_log = _ob_init_logger(__name__)
                fused_marlin_moe._opt_bf16tc_log = _ob_log
                _bso = os.environ.get("OPT_BF16TC_MOE_LIB", "/opt/opt20pct/libmxfp4_bf16tc.so")
                _blib = False
                if not os.path.isfile(_bso):
                    _ob_log.warning(
                        "VLLM_OPT_BF16TC_MOE=1 but %s does not exist; falling back to Marlin MoE", _bso
                    )
                else:
                    try:
                        _blib = _ct.CDLL(_bso)
                    except OSError as _e:
                        _blib = False
                        _ob_log.warning(
                            "VLLM_OPT_BF16TC_MOE=1 but CDLL(%s) failed (%s); falling back to Marlin MoE",
                            _bso, _e,
                        )
                    if _blib:
                        if not (
                            hasattr(_blib, "opt_mxfp4_bf16tc_w13_swiglu")
                            and hasattr(_blib, "opt_mxfp4_bf16tc_w2")
                            and hasattr(_blib, "opt_mxfp4_bf16tc_init")
                        ):
                            _blib = False
                            _ob_log.warning(
                                "VLLM_OPT_BF16TC_MOE=1 but %s is missing the expected symbols;"
                                " falling back to Marlin MoE", _bso,
                            )
                        else:
                            _blib.opt_mxfp4_bf16tc_init.argtypes = []
                            _blib.opt_mxfp4_bf16tc_init.restype = _ct.c_int
                            _blib.opt_mxfp4_bf16tc_w13_swiglu.argtypes = [
                                _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                                _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                                _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
                                _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
                                _ct.c_float, _ct.c_void_p,
                            ]
                            _blib.opt_mxfp4_bf16tc_w13_swiglu.restype = _ct.c_int
                            _blib.opt_mxfp4_bf16tc_w2.argtypes = [
                                _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                                _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                                _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
                                _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
                                _ct.c_void_p,
                            ]
                            _blib.opt_mxfp4_bf16tc_w2.restype = _ct.c_int
                            if hasattr(_blib, "opt_mxfp4_bf16tc_w2_reduce"):
                                _blib.opt_mxfp4_bf16tc_w2_reduce.argtypes = [
                                    _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                                    _ct.c_void_p, _ct.c_void_p,
                                    _ct.c_void_p, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
                                    _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
                                    _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
                                    _ct.c_int, _ct.c_int,
                                    _ct.c_void_p,
                                ]
                                _blib.opt_mxfp4_bf16tc_w2_reduce.restype = _ct.c_int
                fused_marlin_moe._opt_bf16tc_lib = _blib
            if _blib:
                _ob_log = getattr(fused_marlin_moe, "_opt_bf16tc_log", None)
                _hs = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
                def _ob_overlaps(_a, _b):
                    return (
                        _a is not None
                        and _b is not None
                        and _a.device == _b.device
                        and _a.data_ptr() < _b.data_ptr() + _b.numel() * _b.element_size()
                        and _b.data_ptr() < _a.data_ptr() + _a.numel() * _a.element_size()
                    )
                _dir_inited = getattr(fused_marlin_moe, "_opt_bf16tc_inited_devs", None)
                if _dir_inited is None:
                    _dir_inited = set()
                    fused_marlin_moe._opt_bf16tc_inited_devs = _dir_inited
                _dir_failed = getattr(fused_marlin_moe, "_opt_bf16tc_failed_devs", None)
                if _dir_failed is None:
                    _dir_failed = set()
                    fused_marlin_moe._opt_bf16tc_failed_devs = _dir_failed
                _ob_dev = _hs.device.index
                if _ob_dev is None:
                    _ob_dev = torch.cuda.current_device()
                if _ob_dev not in _dir_inited and _ob_dev not in _dir_failed:
                    _ob_cap_ok = False
                    try:
                        _ob_cap_ok = tuple(torch.cuda.get_device_capability(_hs.device)) >= (8, 0)
                    except Exception:
                        _ob_cap_ok = False
                    if not _ob_cap_ok:
                        _dir_failed.add(_ob_dev)
                        if _ob_log is not None and not getattr(fused_marlin_moe, "_opt_bf16tc_warned_init", False):
                            fused_marlin_moe._opt_bf16tc_warned_init = True
                            _ob_log.warning(
                                "VLLM_OPT_BF16TC_MOE: device %d is not SM80+; disabling fast path",
                                _ob_dev,
                            )
                    else:
                        try:
                            with torch.cuda.device(_hs.device):
                                _ob_rc_init = _blib.opt_mxfp4_bf16tc_init()
                        except Exception:
                            _ob_rc_init = -1
                        if _ob_rc_init == 0:
                            _dir_inited.add(_ob_dev)
                        else:
                            _dir_failed.add(_ob_dev)
                            if _ob_log is not None and not getattr(fused_marlin_moe, "_opt_bf16tc_warned_init", False):
                                fused_marlin_moe._opt_bf16tc_warned_init = True
                                _ob_log.warning(
                                    "VLLM_OPT_BF16TC_MOE: opt_mxfp4_bf16tc_init() rc=%d on device %d",
                                    _ob_rc_init, _ob_dev,
                                )
            if _blib and _ob_dev in _dir_inited:
                _bm_env = os.environ.get("VLLM_OPT_BF16TC_BM", "").strip()
                if _bm_env in ("16", "32", "64"):
                    _bm_b = int(_bm_env)
                else:
                    _bm_b = 32 if _orig_M <= 1536 else 64
                import weakref as _wk
                _pre_cache = getattr(fused_marlin_moe, "_opt_bf16tc_prescale_cache", None)
                if _pre_cache is None:
                    _pre_cache = {}
                    fused_marlin_moe._opt_bf16tc_prescale_cache = _pre_cache
                _p1 = 0
                if w1_scale.is_contiguous() and w1_scale.numel() > 0:
                    _k1 = (w1_scale.device.index, w1_scale.data_ptr(),
                           tuple(w1_scale.shape), w1_scale._version)
                    _p1 = _pre_cache.get(_k1, None)
                    if _p1 is None:
                        _p1 = 1 if int(w1_scale.view(torch.uint8).max().item()) <= 128 else 0
                        _pre_cache[_k1] = _p1
                        _wk.finalize(w1_scale, _pre_cache.pop, _k1, None)
                _p2 = 0
                if w2_scale.is_contiguous() and w2_scale.numel() > 0:
                    _k2 = (w2_scale.device.index, w2_scale.data_ptr(),
                           tuple(w2_scale.shape), w2_scale._version)
                    _p2 = _pre_cache.get(_k2, None)
                    if _p2 is None:
                        _p2 = 1 if int(w2_scale.view(torch.uint8).max().item()) <= 128 else 0
                        _pre_cache[_k2] = _p2
                        _wk.finalize(w2_scale, _pre_cache.pop, _k2, None)
                _tids = topk_ids if topk_ids.dtype == torch.int32 and topk_ids.is_contiguous() else topk_ids.to(torch.int32).contiguous()
                _tw = topk_weights if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()) else topk_weights.to(torch.float32).contiguous()
                _s_ids, _e_ids, _npad = moe_align_block_size(
                    _tids, _bm_b, _E_local, None, ignore_invalid_experts=True
                )
                _rows = _orig_M * topk
                if intermediate_cache2 is not None and intermediate_cache2.numel() >= _rows * _N_inter:
                    _ic2 = _resize_cache(intermediate_cache2, (_rows, _N_inter))
                else:
                    _ic2 = torch.empty((_rows, _N_inter), device=_hs.device, dtype=_hs.dtype)
                _w2_fenv = os.environ.get("VLLM_OPT_BF16TC_W2_FUSED_SUM", "0").strip().lower()
                _w2_rmode = 0
                if _w2_fenv in ("bf16", "1"):
                    _w2_rmode = 1
                elif _w2_fenv in ("fp32", "2"):
                    _w2_rmode = 2
                _ob_w2_fused = False
                if (
                    _w2_rmode in (1, 2)
                    and hasattr(_blib, "opt_mxfp4_bf16tc_w2_reduce")
                    and _bm_b in (32, 64)
                    and (
                        moe_sum is None
                        or moe_sum is ops.moe_sum
                        or getattr(getattr(moe_sum, "__func__", None), "__qualname__", "") == "MarlinExperts.moe_sum"
                    )
                    and (
                        output is None
                        or (
                            output.is_contiguous()
                            and output.dtype == torch.bfloat16
                            and tuple(output.shape) == (_orig_M, K)
                            and (output.data_ptr() & 15) == 0
                        )
                    )
                    and not _ob_overlaps(output, _hs)
                    and (_w2_rmode != 1 or not _ob_overlaps(output, _ic2))
                    and (output is not None or not _ob_inplace)
                ):
                    _ob_w2_fused = True
                if not _ob_w2_fused:
                    if intermediate_cache13 is not None and intermediate_cache13.numel() >= _rows * K:
                        _ic3 = _resize_cache(intermediate_cache13, (_rows, K))
                    else:
                        _ic3 = torch.empty((_rows, K), device=_hs.device, dtype=_hs.dtype)
                _clamp = float(activation_config.clamp_limit) if (activation_config is not None and getattr(activation_config, "clamp_limit", None) is not None) else 0.0
                _st = torch.cuda.current_stream(_hs.device).cuda_stream
                _max_blks = min(int(_e_ids.shape[0]), (_rows + _E_local * (_bm_b - 1)) // _bm_b)
                _ob_output_orig = output
                with torch.cuda.device(_hs.device):
                    _rc1 = _blib.opt_mxfp4_bf16tc_w13_swiglu(
                        _hs.data_ptr(), w1.data_ptr(), w1_scale.data_ptr(), _ic2.data_ptr(),
                        _s_ids.data_ptr(), _e_ids.data_ptr(), _npad.data_ptr(),
                        int(_orig_M), int(2 * _N_inter), int(K), int(topk),
                        _bm_b, _max_blks, _E_local, _p1, _clamp, _st,
                    )
                if _rc1 == 0 and _ob_w2_fused:
                    if output is None:
                        output = torch.empty((_orig_M, K), device=_hs.device, dtype=_hs.dtype)
                    _ob_scratch_ptr = 0
                    if _w2_rmode == 2:
                        _ob_fbytes = _orig_M * K * 4
                        _c13 = intermediate_cache13
                        if (
                            _c13 is not None
                            and _c13.is_contiguous()
                            and (_c13.data_ptr() & 15) == 0
                            and _c13.numel() * _c13.element_size() >= _ob_fbytes
                            and not _ob_overlaps(_c13, output)
                            and not _ob_overlaps(_c13, _ic2)
                        ):
                            _ob_scratch = _c13.view(torch.uint8).reshape(-1)[:_ob_fbytes].view(torch.float32)
                        else:
                            _ob_f32_cache = getattr(fused_marlin_moe, "_opt_bf16tc_f32_scratch", None)
                            if _ob_f32_cache is None:
                                _ob_f32_cache = {}
                                fused_marlin_moe._opt_bf16tc_f32_scratch = _ob_f32_cache
                            _ob_f32_buf = _ob_f32_cache.get(_ob_dev)
                            if _ob_f32_buf is None or _ob_f32_buf.numel() < _orig_M * K:
                                _ob_f32_buf = torch.empty((_orig_M * K,), dtype=torch.float32, device=_hs.device)
                                _ob_f32_cache[_ob_dev] = _ob_f32_buf
                            _ob_scratch = _ob_f32_buf[:_orig_M * K]
                        _ob_scratch_ptr = _ob_scratch.data_ptr()
                    with torch.cuda.device(_hs.device):
                        _rc2 = _blib.opt_mxfp4_bf16tc_w2_reduce(
                            _ic2.data_ptr(), w2.data_ptr(), w2_scale.data_ptr(),
                            output.data_ptr(), _ob_scratch_ptr,
                            _s_ids.data_ptr(), _e_ids.data_ptr(), _npad.data_ptr(), _tw.data_ptr(),
                            int(_orig_M), int(K), int(_N_inter), int(topk),
                            1, _bm_b, _max_blks, _E_local, _p2, _w2_rmode, _st,
                        )
                elif _rc1 == 0:
                    with torch.cuda.device(_hs.device):
                        _rc2 = _blib.opt_mxfp4_bf16tc_w2(
                            _ic2.data_ptr(), w2.data_ptr(), w2_scale.data_ptr(), _ic3.data_ptr(),
                            _s_ids.data_ptr(), _e_ids.data_ptr(), _npad.data_ptr(), _tw.data_ptr(),
                            int(_orig_M), int(K), int(_N_inter), int(topk),
                            1, _bm_b, _max_blks, _E_local, _p2, _st,
                        )
                else:
                    _rc2 = _rc1
                if _rc1 != 0 or _rc2 != 0:
                    if _ob_w2_fused and _ob_output_orig is None:
                        output = None
                    if _ob_log is not None and not getattr(fused_marlin_moe, "_opt_bf16tc_warned_rc", False):
                        fused_marlin_moe._opt_bf16tc_warned_rc = True
                        _ob_log.warning(
                            "VLLM_OPT_BF16TC_MOE kernel failed (rc1=%d rc2=%d M=%d E=%d K=%d NI=%d BM=%d);"
                            " falling back to Marlin MoE",
                            _rc1, _rc2, _orig_M, _E_local, K, _N_inter, _bm_b,
                        )
                if _rc1 == 0 and _rc2 == 0:
                    if not getattr(fused_marlin_moe, "_opt_bf16tc_logged", False):
                        fused_marlin_moe._opt_bf16tc_logged = True
                        from vllm.logger import init_logger as _ob_init_logger
                        _ob_init_logger(__name__).info(
                            "VLLM_OPT_BF16TC_MOE ACTIVE: M=%d E=%d NI=%d K=%d BM=%d prescaled=(%d,%d)",
                            _orig_M, _E_local, _N_inter, K, _bm_b, _p1, _p2,
                        )
                    if _ob_w2_fused:
                        return output
                    _moe_out = _ic3.view(_orig_M, topk, K)
                    if output is None:
                        output = hidden_states if _ob_inplace else torch.empty_like(hidden_states)
                    if moe_sum is None or moe_sum is ops.moe_sum:
                        ops.moe_sum(_moe_out, output)
                        return output
                    _res = moe_sum(_moe_out, output, topk_ids, expert_map)
                    return output if _res is None else _res
'''


def render_block() -> str:
    """Injected source, delimited by idempotent BEGIN/END upgrade markers."""
    return f"    {BEGIN_MARK}\n{OPT_BF16TC_BLOCK}    {END_MARK}\n"


def apply_block(text: str, block: str) -> tuple[str | None, str]:
    """Return (new_text_or_None_if_unchanged, status)."""
    begin = text.find(BEGIN_MARK)
    if begin != -1:
        end = text.find(END_MARK, begin)
        if end == -1:
            raise SystemExit(f"[FAIL] {BEGIN_MARK!r} without matching end marker")
        end_eol = text.find("\n", end)
        end_eol = len(text) if end_eol == -1 else end_eol + 1
        line_start = text.rfind("\n", 0, begin) + 1
        out = text[:line_start] + block + text[end_eol:]
        return (None if out == text else out), "upgrade"
    legacy = text.find(LEGACY_HEAD)
    if legacy != -1:
        # Marker-less block from an older revision: it was inserted directly
        # before the HDLAB anchor, so it spans up to the next anchor occurrence.
        nxt = text.find(ANCHOR, legacy)
        if nxt == -1:
            raise SystemExit("[FAIL] legacy OPT_BF16TC_MOE block without trailing anchor")
        out = text[:legacy] + block + text[nxt:]
        return (None if out == text else out), "upgrade-legacy"
    n = text.count(ANCHOR)
    if n != 1:
        raise SystemExit(f"[FAIL] marlin_moe.py anchor matched {n}x")
    return text.replace(ANCHOR, block + ANCHOR, 1), "apply"


def revert_block(text: str) -> tuple[str | None, str]:
    """Remove the injected block (marker-delimited or legacy) if present."""
    begin = text.find(BEGIN_MARK)
    if begin != -1:
        end = text.find(END_MARK, begin)
        if end == -1:
            raise SystemExit(f"[FAIL] {BEGIN_MARK!r} without matching end marker")
        end_eol = text.find("\n", end)
        end_eol = len(text) if end_eol == -1 else end_eol + 1
        line_start = text.rfind("\n", 0, begin) + 1
        return text[:line_start] + text[end_eol:], "reverted"
    legacy = text.find(LEGACY_HEAD)
    if legacy != -1:
        nxt = text.find(ANCHOR, legacy)
        if nxt == -1:
            raise SystemExit("[FAIL] legacy OPT_BF16TC_MOE block without trailing anchor")
        return text[:legacy] + text[nxt:], "reverted-legacy"
    return None, "absent"


def _write_atomic(path: str, text: str) -> None:
    """Write `text` to `path` only after it py_compiles, keeping the file mode."""
    # Same directory as the target: os.replace() is only atomic on one filesystem.
    parent = os.path.dirname(os.path.abspath(path))
    with tempfile.TemporaryDirectory(prefix=".tb2_", dir=parent) as td:
        tmp = os.path.join(td, "marlin_moe.py")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        py_compile.compile(tmp, cfile=os.path.join(td, "marlin_moe.pyc"), doraise=True)
        if os.path.exists(path):
            shutil.copymode(path, tmp)
        os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overlays-dir", default=DEFAULT_OVERLAYS)
    ap.add_argument("--src", default=None, help="explicit marlin_moe.py path")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()
    path = args.src or os.path.join(args.overlays_dir, "marlin_moe.py")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    if args.revert:
        new_text, status = revert_block(text)
        if args.check:
            print(f"state={status}")
            return 0 if status == "absent" else 1
        if new_text is None:
            print("   skip   (no block present)")
            return 0
        if args.dry_run:
            print(f"   {status:<8} {path} (dry-run)")
            return 0
        _write_atomic(path, new_text)
        print(f"   {status:<8} {path}")
        return 0
    new_text, status = apply_block(text, render_block())
    if args.check:
        ok = new_text is None
        print("OK" if ok else f"NEEDS-UPDATE ({status})")
        return 0 if ok else 1
    if new_text is None:
        print("   skip   opt-bf16tc-moe (already current)")
    elif args.dry_run:
        print(f"   {status:<6} {path} (dry-run)")
        return 0
    else:
        _write_atomic(path, new_text)
        print(f"   {status:<6} opt-bf16tc-moe")
    with tempfile.TemporaryDirectory(prefix=".tb2chk_", dir=os.path.dirname(os.path.abspath(path))) as td:
        py_compile.compile(path, cfile=os.path.join(td, "marlin_moe.pyc"), doraise=True)
    print("   py_compile   marlin_moe.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
