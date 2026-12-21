#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track W6: prefill shared_experts overlap + zero-copy FFN AR patcher.

Targets `overlays-1214/model.py` on top of v0.8.1 (preserving all existing
`OPT_V080_PREFILL_M0` and `OPT_V081_SPLIT_MOE_ADAPTIVE` markers).

Adds two zero-VRAM, exact-BF16 prefill optimizations in
`DeepseekV4Model._run_layers_prefill_ar_overlap`:

  * Part A (`VLLM_DSV41_PREFILL_OVERLAP_SHARED_EXPERTS`, default "1"):
    In the unsplit-MoE (`SPLIT_MOE=auto` at M=4096) branch, compute the
    local `shared_experts(x_ffn0)` half on the default stream immediately
    before `def_stream.wait_event(ev_ar1)` while all SMs would otherwise
    idle behind `AR_attn(m1)` on `comm_stream`.  After `ev_ar1` and the
    `x_ffn1` post-mix, compute `shared_experts(x_ffn1)` with L2-hot weights
    and combine both halves.  The precomputed tensor is injected into
    `se._output[se._output_idx]` right before `layer.ffn(...)` and is always
    cleared in a `finally` (both on exception and if `moe_runner` did not
    consume it), so no stale output can leak into a later call.  Ten
    fail-closed guards (`_can_precompute_prefill_shared_experts`) ensure the
    environment, token threshold, capture state, mega-MoE path, input
    transform, container output slot, and TP-allreduce-free shared-expert
    layer all match the assumptions verified inside the vLLM container.

  * Part B (`VLLM_DSV41_PREFILL_ZERO_COPY_AR`, default "1"):
    Skip the `41.9 MB` `h_comm.copy_(h_raw)` HBM copy before the FFN
    AllReduce by aliasing `h_ar = h_raw` and calling
    `h_ar.record_stream(comm_stream)` when `h_raw` is a contiguous,
    2-D, full-token CUDA tensor with 16-byte-aligned base and `m0:` slice.
    Any mismatch (env=0, non-contiguous, unaligned, wrong shape/dtype path)
    fails closed to the original `comm_buf[:full_num_tokens].copy_(h_raw)`.

All edits are delimited by `OPT_V090_PREFILL_OVERLAP_<REGION>_BEGIN/END`
markers, so reruns upgrade stale blocks in place.  Writes are atomic
(`py_compile` in a sibling temp dir + `shutil.copymode` + `os.replace`) and
malformed markers fail closed.  `--cpu-selftest` only touches temp copies.

Usage:
  python3 opt20pct/patch_v090_prefill_overlap.py [--src model.py] [--dst model.py]
      [--dry-run] [--check] [--revert] [--cpu-selftest]
  python3 opt20pct/patch_v090_prefill_overlap.py --overlays-dir overlays-1214
"""

from __future__ import annotations

import argparse
import os
import py_compile
import re
import shutil
import stat
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SRC = str(
    (
        Path(__file__).resolve().parent.parent / "overlays-1214" / "model.py"
        if (
            Path(__file__).resolve().parent.parent / "overlays-1214" / "model.py"
        ).is_file()
        else Path(__file__).resolve().parent.parent / "overlays" / "model.py"
    )
)


def _markers(name: str) -> tuple[str, str]:
    return (
        f"# <<< OPT_V090_PREFILL_OVERLAP_{name}_BEGIN",
        f"# >>> OPT_V090_PREFILL_OVERLAP_{name}_END",
    )


# ---------------------------------------------------------------------------
# Region 1: module-level fail-closed helper (inserted after `logger = ...`).
# ---------------------------------------------------------------------------
HELPER_ANCHOR = "logger = init_logger(__name__)\n"
HELPER_BEGIN, HELPER_END = _markers("HELPER")
HELPER_BLOCK = '''# <<< OPT_V090_PREFILL_OVERLAP_HELPER_BEGIN
def _can_precompute_prefill_shared_experts(
    layer: typing.Any,
    full_num_tokens: int,
    can_defer_ffn_ar: bool,
    mega_gate_metadata: typing.Any,
) -> bool:
    """Fail-closed gate for precomputing shared_experts(x_ffn0) before ev_ar1."""
    if (
        os.environ.get(
            "VLLM_DSV41_PREFILL_OVERLAP_SHARED_EXPERTS", "1"
        ).strip()
        == "0"
    ):
        return False
    if not can_defer_ffn_ar or mega_gate_metadata is not None:
        return False
    threshold = getattr(
        envs, "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD", 256
    )
    try:
        threshold = int(threshold)
    except Exception:
        threshold = 256
    if full_num_tokens <= threshold:
        return False
    try:
        if torch.cuda.is_current_stream_capturing():
            return False
    except Exception:
        return False
    ffn = getattr(layer, "ffn", None)
    if ffn is None or getattr(ffn, "use_native_mega_moe", False):
        return False
    experts = getattr(ffn, "experts", None)
    if experts is None or getattr(
        experts, "routed_input_transform", None
    ) is not None:
        return False
    se = getattr(experts, "_shared_experts", None)
    if se is None or getattr(se, "_layer", None) is None:
        return False
    out = getattr(se, "_output", None)
    if not isinstance(out, list):
        return False
    try:
        if out[se._output_idx] is not None:
            return False
    except Exception:
        return False
    se_layer = se._layer
    down_proj = getattr(se_layer, "down_proj", None)
    if getattr(down_proj, "reduce_results", False):
        return False
    w2 = getattr(se_layer, "w2", None)
    if getattr(w2, "reduce_results", False):
        return False
    if getattr(se_layer, "reduce_results", False):
        return False
    if getattr(se, "_lora_fully_sharded", False):
        return False
    if getattr(se_layer, "shard_sequence_parallel", False):
        return False
    return True
# >>> OPT_V090_PREFILL_OVERLAP_HELPER_END
'''

# ---------------------------------------------------------------------------
# Region 2: per-layer precompute state (inserted before did_split_ffn = False).
# ---------------------------------------------------------------------------
STATE_ANCHOR = "                did_split_ffn = False\n"
STATE_BEGIN, STATE_END = _markers("STATE")
STATE_BLOCK = '''                # <<< OPT_V090_PREFILL_OVERLAP_STATE_BEGIN
                _v090_se_precomp = None
                _v090_se_idx = -1
                _v090_se_ref = None
                _v090_se0 = None
                # >>> OPT_V090_PREFILL_OVERLAP_STATE_END
'''

# ---------------------------------------------------------------------------
# Region 3: precompute shared_experts(x_ffn0) before wait_event(ev_ar1).
# ---------------------------------------------------------------------------
SHARED_PRE_ANCHOR = (
    "                    else:\n"
    "                        def_stream.wait_event(ev_ar1)\n"
)
SHARED_PRE_BEGIN, SHARED_PRE_END = _markers("SHARED_PRE")
SHARED_PRE_BLOCK = '''                    # <<< OPT_V090_PREFILL_OVERLAP_SHARED_PRE_BEGIN
                    else:
                        if _can_precompute_prefill_shared_experts(
                            layer,
                            full_num_tokens,
                            can_defer_ffn_ar,
                            mega_gate_metadata,
                        ):
                            _v090_se_ref = layer.ffn.experts._shared_experts
                            _v090_se_idx = _v090_se_ref._output_idx
                            _v090_se0 = _v090_se_ref._layer(x_ffn0)
                        def_stream.wait_event(ev_ar1)
                    # >>> OPT_V090_PREFILL_OVERLAP_SHARED_PRE_END
'''

# ---------------------------------------------------------------------------
# Region 4: L2-hot shared_experts(x_ffn1) + combine after mhc post-mix.
# ---------------------------------------------------------------------------
SHARED_POST_ANCHOR = (
    "                        x_ffn_in = torch.cat([x_ffn0, x_ffn1], dim=0)\n"
)
SHARED_POST_BEGIN, SHARED_POST_END = _markers("SHARED_POST")
SHARED_POST_BLOCK = '''                        # <<< OPT_V090_PREFILL_OVERLAP_SHARED_POST_BEGIN
                        if _v090_se0 is not None:
                            _v090_se1 = _v090_se_ref._layer(x_ffn1)
                            _v090_se_precomp = torch.cat(
                                [_v090_se0, _v090_se1], dim=0
                            )
                            del _v090_se0, _v090_se1
                        # >>> OPT_V090_PREFILL_OVERLAP_SHARED_POST_END
'''

# ---------------------------------------------------------------------------
# Region 5: inject precomputed shared experts + zero-copy FFN AR block.
# ---------------------------------------------------------------------------
FFN_AR_ANCHOR = '''                    if can_defer_ffn_ar:
                        h_comm = comm_buf[:full_num_tokens]
                        orig_skip = moe_cfg.skip_final_all_reduce
                        try:
                            moe_cfg.skip_final_all_reduce = True
                            h_raw = layer.ffn(
                                x_ffn_in, input_ids, mega_gate_metadata
                            )
                            del x_ffn_in
                            h_comm.copy_(h_raw)
                            del h_raw
                            ev_fsync0.record(def_stream)
                            comm_stream.wait_event(ev_fsync0)
                            _ar_inplace(h_comm[:m0], comm_stream)
                            ef0.record(comm_stream)
                            _ar_inplace(h_comm[m0:], comm_stream)
                            ef1.record(comm_stream)
                        finally:
                            moe_cfg.skip_final_all_reduce = orig_skip
                        hidden_states = h_comm
                        del h_comm
                        pending_ffn_ar = (ef0, ef1)
'''
FFN_AR_BEGIN, FFN_AR_END = _markers("FFN_AR")
FFN_AR_BLOCK = '''                    # <<< OPT_V090_PREFILL_OVERLAP_FFN_AR_BEGIN
                    if can_defer_ffn_ar:
                        orig_skip = moe_cfg.skip_final_all_reduce
                        _v090_se_out = None
                        _v090_se_idx = -1
                        _v090_se_ready = False
                        try:
                            moe_cfg.skip_final_all_reduce = True
                            if (
                                _v090_se_precomp is not None
                                and _v090_se_ref is not None
                            ):
                                _v090_se_out = getattr(
                                    _v090_se_ref, "_output", None
                                )
                                _v090_se_idx = getattr(
                                    _v090_se_ref, "_output_idx", -1
                                )
                                if (
                                    isinstance(_v090_se_out, list)
                                    and 0 <= _v090_se_idx < len(_v090_se_out)
                                    and _v090_se_out[_v090_se_idx] is None
                                ):
                                    _v090_se_ready = True
                            if _v090_se_ready:
                                _v090_se_out[_v090_se_idx] = (
                                    _v090_se_precomp
                                )
                                try:
                                    h_raw = layer.ffn(
                                        x_ffn_in,
                                        input_ids,
                                        mega_gate_metadata,
                                    )
                                finally:
                                    if (
                                        _v090_se_out[_v090_se_idx]
                                        is _v090_se_precomp
                                    ):
                                        _v090_se_out[_v090_se_idx] = None
                                    _v090_se_precomp = None
                            else:
                                h_raw = layer.ffn(
                                    x_ffn_in,
                                    input_ids,
                                    mega_gate_metadata,
                                )
                            del x_ffn_in
                            use_zero_copy = (
                                os.environ.get(
                                    "VLLM_DSV41_PREFILL_ZERO_COPY_AR", "1"
                                )
                                .strip()
                                != "0"
                                and isinstance(h_raw, torch.Tensor)
                                and h_raw.is_cuda
                                and h_raw.is_contiguous()
                                and h_raw.ndim == 2
                                and h_raw.shape[0] == full_num_tokens
                                and (h_raw.data_ptr() % 16) == 0
                                and (h_raw[m0:].data_ptr() % 16) == 0
                            )
                            if use_zero_copy:
                                h_ar = h_raw
                                h_ar.record_stream(comm_stream)
                            else:
                                h_ar = comm_buf[:full_num_tokens]
                                h_ar.copy_(h_raw)
                            del h_raw
                            ev_fsync0.record(def_stream)
                            comm_stream.wait_event(ev_fsync0)
                            _ar_inplace(h_ar[:m0], comm_stream)
                            ef0.record(comm_stream)
                            _ar_inplace(h_ar[m0:], comm_stream)
                            ef1.record(comm_stream)
                        finally:
                            moe_cfg.skip_final_all_reduce = orig_skip
                        hidden_states = h_ar
                        del h_ar
                        pending_ffn_ar = (ef0, ef1)
                    # >>> OPT_V090_PREFILL_OVERLAP_FFN_AR_END
'''


@dataclass(frozen=True)
class Region:
    name: str
    label: str
    anchor: str
    block: str
    begin: str
    end: str
    placement: str  # "before" | "after" | "replace"


def _region(
    name: str,
    label: str,
    anchor: str,
    block: str,
    begin: str,
    end: str,
    placement: str,
) -> Region:
    return Region(name, label, anchor, block, begin, end, placement)


REGIONS = (
    _region(
        "helper",
        "OPT_V090_PREFILL_OVERLAP_HELPER",
        HELPER_ANCHOR,
        HELPER_BLOCK,
        HELPER_BEGIN,
        HELPER_END,
        "after",
    ),
    _region(
        "state",
        "OPT_V090_PREFILL_OVERLAP_STATE",
        STATE_ANCHOR,
        STATE_BLOCK,
        STATE_BEGIN,
        STATE_END,
        "before",
    ),
    _region(
        "shared_pre",
        "OPT_V090_PREFILL_OVERLAP_SHARED_PRE",
        SHARED_PRE_ANCHOR,
        SHARED_PRE_BLOCK,
        SHARED_PRE_BEGIN,
        SHARED_PRE_END,
        "replace",
    ),
    _region(
        "shared_post",
        "OPT_V090_PREFILL_OVERLAP_SHARED_POST",
        SHARED_POST_ANCHOR,
        SHARED_POST_BLOCK,
        SHARED_POST_BEGIN,
        SHARED_POST_END,
        "before",
    ),
    _region(
        "ffn_ar",
        "OPT_V090_PREFILL_OVERLAP_FFN_AR",
        FFN_AR_ANCHOR,
        FFN_AR_BLOCK,
        FFN_AR_BEGIN,
        FFN_AR_END,
        "replace",
    ),
)


def _find_marker_span(
    text: str, begin: str, end: str, label: str
) -> tuple[int, int] | None:
    nb = text.count(begin)
    ne = text.count(end)
    if nb == 0 and ne == 0:
        return None
    if nb != 1 or ne != 1:
        raise SystemExit(f"[FAIL] malformed {label} markers (begin={nb}, end={ne})")
    b = text.find(begin)
    e = text.find(end)
    if e < b:
        raise SystemExit(f"[FAIL] malformed {label} marker order")
    line_start = text.rfind("\n", 0, b) + 1
    line_end = text.find("\n", e)
    line_end = len(text) if line_end == -1 else line_end + 1
    return line_start, line_end


def _apply_region(text: str, region: Region) -> tuple[str | None, str]:
    span = _find_marker_span(text, region.begin, region.end, region.label)
    if span is None:
        n = text.count(region.anchor)
        if n != 1:
            raise SystemExit(
                f"[FAIL] {region.label} anchor matched {n}x (expected 1)"
            )
        if region.placement == "before":
            out = text.replace(
                region.anchor, region.block + region.anchor, 1
            )
        elif region.placement == "after":
            out = text.replace(
                region.anchor, region.anchor + region.block, 1
            )
        elif region.placement == "replace":
            out = text.replace(region.anchor, region.block, 1)
        else:  # pragma: no cover - internal guard
            raise SystemExit(f"[FAIL] unknown placement {region.placement}")
        return out, "apply"
    out = text[: span[0]] + region.block + text[span[1] :]
    return (None if out == text else out), "upgrade"


def _revert_region(text: str, region: Region) -> tuple[str | None, str]:
    span = _find_marker_span(text, region.begin, region.end, region.label)
    if span is None:
        return None, "absent"
    if region.placement == "replace":
        out = text[: span[0]] + region.anchor + text[span[1] :]
    else:
        out = text[: span[0]] + text[span[1] :]
    return out, "reverted"


def apply_block(text: str, block: str | None = None) -> tuple[str | None, str]:
    """Apply all W6 regions. `block` is accepted for CLI symmetry but ignored."""
    del block
    current: str | None = text
    statuses: list[str] = []
    for region in REGIONS:
        new_text, status = _apply_region(current, region)
        statuses.append(status)
        if new_text is not None:
            current = new_text
    if all(s == "apply" for s in statuses):
        return current if current != text else None, "apply"
    if any(s == "apply" for s in statuses):
        return current if current != text else None, "apply"
    if any(s == "upgrade" for s in statuses):
        return current if current != text else None, "upgrade"
    return None, "skip"


def revert_block(text: str) -> tuple[str | None, str]:
    current: str | None = text
    statuses: list[str] = []
    for region in reversed(REGIONS):
        new_text, status = _revert_region(current, region)
        statuses.append(status)
        if new_text is not None:
            current = new_text
    if all(s == "absent" for s in statuses):
        return None, "absent"
    return (current if current != text else None), "reverted"


def _write_atomic(path: str, text: str, mode_src: str | None = None) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".v090ovl_", dir=parent) as td:
        tmp = os.path.join(td, "model.py")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        py_compile.compile(tmp, cfile=os.path.join(td, "x.pyc"), doraise=True)
        src_for_mode = path if os.path.exists(path) else mode_src
        if src_for_mode and os.path.exists(src_for_mode):
            shutil.copymode(src_for_mode, tmp)
        os.replace(tmp, path)


def _run_self_subprocess(src: str, *extra: str) -> int:
    import subprocess

    r = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--src", src, *extra],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return r.returncode


def run_cpu_selftest(src: str = DEFAULT_SRC) -> None:
    """Lightweight patcher lifecycle check; full verification lives in
    `verify_v090_prefill_overlap.py --cpu-selftest`."""
    with open(src, "r", encoding="utf-8") as f:
        orig_raw = f.read()
    rev_init, _ = revert_block(orig_raw)
    orig = rev_init if rev_init is not None else orig_raw
    rev_back, _ = revert_block(orig)
    if rev_back is not None:
        raise SystemExit("[FAIL] revert of clean source must be a no-op")
    with tempfile.TemporaryDirectory(prefix="v090ovl_test_") as td:
        path = os.path.join(td, "model.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(orig)
        os.chmod(path, 0o751)
        if _run_self_subprocess(path, "--check") != 1:
            raise SystemExit("[FAIL] --check should fail before apply")
        if _run_self_subprocess(path, "--dry-run") != 0:
            raise SystemExit("[FAIL] --dry-run failed")
        if open(path, encoding="utf-8").read() != orig:
            raise SystemExit("[FAIL] --dry-run modified source")
        if _run_self_subprocess(path) != 0:
            raise SystemExit("[FAIL] apply failed")
        patched = open(path, encoding="utf-8").read()
        if not all(r.begin in patched and r.end in patched for r in REGIONS):
            raise SystemExit("[FAIL] apply missing markers")
        if stat.S_IMODE(os.stat(path).st_mode) != 0o751:
            raise SystemExit("[FAIL] mode bits not preserved")
        py_compile.compile(path, cfile=os.path.join(td, "p.pyc"), doraise=True)
        if _run_self_subprocess(path) != 0:
            raise SystemExit("[FAIL] second apply failed")
        if open(path, encoding="utf-8").read() != patched:
            raise SystemExit("[FAIL] second apply changed bytes")
        if _run_self_subprocess(path, "--check") != 0:
            raise SystemExit("[FAIL] --check should pass after apply")
        if _run_self_subprocess(path, "--revert") != 0:
            raise SystemExit("[FAIL] revert failed")
        if open(path, encoding="utf-8").read() != orig:
            raise SystemExit("[FAIL] revert not byte-identical")
    print("[cpu-selftest] PASS (patcher lifecycle)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=None)
    ap.add_argument("--overlays-dir", default=None)
    ap.add_argument("--dst", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--cpu-selftest", action="store_true")
    args = ap.parse_args()

    src = args.src
    if src is None:
        if args.overlays_dir is not None:
            src = os.path.join(args.overlays_dir, "model.py")
        else:
            src = DEFAULT_SRC
    if args.cpu_selftest:
        run_cpu_selftest(src)
        return 0

    with open(src, "r", encoding="utf-8") as f:
        text = f.read()
    out_path = args.dst or src

    def _copy_dst_if_needed(current_text: str) -> int | None:
        if os.path.abspath(out_path) == os.path.abspath(src):
            return None
        same = False
        if os.path.exists(out_path):
            with open(out_path, "r", encoding="utf-8") as _f:
                same = _f.read() == current_text
        if same:
            return None
        if args.dry_run:
            print(f"   copy     {out_path} (dry-run)")
            return 0
        _write_atomic(out_path, current_text, mode_src=src)
        print(f"   copy     v090-prefill-overlap -> {out_path}")
        return 0

    if args.revert:
        new_text, status = revert_block(text)
        if args.check:
            print(f"state={status}")
            return 0 if status == "absent" else 1
        if new_text is None:
            rc = _copy_dst_if_needed(text)
            if rc is not None:
                return rc
            print("   skip   v090-prefill-overlap (no markers present)")
            return 0
        if args.dry_run:
            print(f"   reverted {out_path} (dry-run)")
            return 0
        _write_atomic(out_path, new_text, mode_src=src)
        print(f"   reverted v090-prefill-overlap -> {out_path}")
        return 0

    new_text, status = apply_block(text)
    if args.check:
        ok = new_text is None
        print("OK" if ok else f"NEEDS-UPDATE ({status})")
        return 0 if ok else 1
    if new_text is None:
        rc = _copy_dst_if_needed(text)
        if rc is not None:
            return rc
        print("   skip   v090-prefill-overlap (already current)")
        return 0
    if args.dry_run:
        print(f"   {status:<8} {out_path} (dry-run)")
        return 0
    _write_atomic(out_path, new_text, mode_src=src)
    print(f"   {status:<8} v090-prefill-overlap -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
