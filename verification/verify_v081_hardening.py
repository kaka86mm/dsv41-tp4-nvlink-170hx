#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone CPU hardening verifier for the v0.8.1 Track A2 changes.

Covers:
  1. `patch_v081_out_safety.py` lifecycle on temporary overlay copies
     (apply, --check, idempotency, stale upgrade, malformed fail-closed,
     --only, --revert byte-identical, mode preservation, py_compile).
  2. Behavioral CPU tests of the real patched `hdlab_bf16_mm_lt_nt`,
     `apply_mxfp8_marlin_linear` fallback, and `_wo_b_proj` out= guards.
  3. Behavioral CPU matrix for `patch_v080_prefill_m0.py`
     `OPT_V081_SPLIT_MOE_ADAPTIVE`.
  4. Behavioral CPU tests for `patch_lmcache_shortcircuit.py` straddling-tail
     `VLLM_LMCACHE_SKIP_LOCAL_MAX_GAP_TOKENS` logic.

Only temporary copies of overlays are ever patched; `overlays-1214/` is
verified byte-identical before exit.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import ctypes
import hashlib
import importlib.util
import os
import py_compile
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import types
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_OVERLAYS = (
    REPO / "overlays-1214"
    if (REPO / "overlays-1214").is_dir()
    else REPO / "overlays"
)

PATCH_OUT = HERE / "patch_v081_out_safety.py"
PATCH_M0 = HERE / "patch_v080_prefill_m0.py"
PATCH_LMC = HERE / "patch_lmcache_shortcircuit.py"

MARLIN_FILE = "marlin_utils_fp8.py"
ATTENTION_FILE = "attention.py"
MODEL_FILE = "model.py"
LMCACHE_FILE = "lmcache_mp_connector.py"


class Checks:
    def __init__(self) -> None:
        self.passed = 0
        self.failed: list[str] = []

    def ok(self, cond: bool, msg: str) -> bool:
        if cond:
            self.passed += 1
        else:
            self.failed.append(msg)
        return bool(cond)

    def eq(self, got, want, msg: str) -> bool:
        return self.ok(got == want, f"{msg}: got {got!r}, want {want!r}")

    def finish(self, label: str) -> None:
        if self.failed:
            print(f"[{label}] FAIL")
            for msg in self.failed:
                print("  - " + msg)
            raise SystemExit(1)
        print(f"[{label}] PASS ({self.passed} checks)")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_cli(script: Path, *args: str, timeout: int = 60):
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _tmp_compile(path: Path, tag: str) -> None:
    with tempfile.TemporaryDirectory(prefix="v081_pyc_") as td:
        py_compile.compile(
            str(path), cfile=os.path.join(td, tag + ".pyc"), doraise=True
        )


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@contextlib.contextmanager
def _env_guard(keys):
    saved = {k: os.environ.get(k) for k in keys}
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextlib.contextmanager
def _fake_cuda(torch):
    attrs = {
        "is_current_stream_capturing": lambda: False,
        "current_stream": lambda *a, **k: types.SimpleNamespace(cuda_stream=0),
        "current_blas_handle": lambda: 0,
    }
    saved = {}
    for name, value in attrs.items():
        if hasattr(torch.cuda, name):
            saved[name] = getattr(torch.cuda, name)
        else:
            saved[name] = None
        setattr(torch.cuda, name, value)
    try:
        yield
    finally:
        for name, old in saved.items():
            if old is None:
                try:
                    delattr(torch.cuda, name)
                except AttributeError:
                    pass
            else:
                setattr(torch.cuda, name, old)


@contextlib.contextmanager
def _install_fake_modules(mod_specs: dict):
    names = set()
    for full in mod_specs:
        parts = full.split(".")
        for i in range(1, len(parts) + 1):
            names.add(".".join(parts[:i]))
    old_modules = {n: sys.modules.get(n) for n in names}
    old_attrs = {}
    mods = {}
    for n in sorted(names, key=lambda x: x.count(".")):
        mod = mod_specs.get(n)
        if mod is None:
            mod = old_modules.get(n)
        if mod is None:
            mod = types.ModuleType(n)
        if not hasattr(mod, "__path__"):
            try:
                mod.__path__ = []  # type: ignore[attr-defined]
            except Exception:
                pass
        mods[n] = mod
    for n in sorted(names, key=lambda x: x.count(".")):
        parent, _, child = n.rpartition(".")
        if parent in mods:
            old_attrs[(parent, child)] = getattr(mods[parent], child, None)
            setattr(mods[parent], child, mods[n])
        sys.modules[n] = mods[n]
    try:
        yield mods
    finally:
        for (parent, child), old in old_attrs.items():
            if old is None:
                try:
                    delattr(mods[parent], child)
                except AttributeError:
                    pass
            else:
                setattr(mods[parent], child, old)
        for n, old in old_modules.items():
            if old is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = old


# ---------------------------------------------------------------------------
# 1. Patch lifecycle for patch_v081_out_safety.py
# ---------------------------------------------------------------------------
def test_out_safety_lifecycle(
    c: Checks, overlays: Path
) -> tuple[str, str]:
    print("\n== 1. patch_v081_out_safety lifecycle (temp copies only)")
    marlin_src = overlays / MARLIN_FILE
    attn_src = overlays / ATTENTION_FILE
    if not c.ok(marlin_src.is_file(), f"missing {marlin_src}") or not c.ok(
        attn_src.is_file(), f"missing {attn_src}"
    ):
        return "", ""
    outmod = _load_module("patch_v081_out_safety_v081verify", PATCH_OUT)
    marlin_raw = marlin_src.read_text(encoding="utf-8")
    attn_raw = attn_src.read_text(encoding="utf-8")
    marlin_orig = outmod.revert_text("marlin", marlin_raw)
    attn_orig = outmod.revert_text("attention", attn_raw)
    if marlin_raw != marlin_orig:
        c.eq(
            outmod.patch_text("marlin", marlin_raw),
            outmod.patch_text("marlin", marlin_orig),
            "already-patched marlin upgrade parity",
        )
    if attn_raw != attn_orig:
        c.eq(
            outmod.patch_text("attention", attn_raw),
            outmod.patch_text("attention", attn_orig),
            "already-patched attention upgrade parity",
        )

    with tempfile.TemporaryDirectory(prefix="v081_out_life_") as tds:
        td = Path(tds)
        marlin_p = td / MARLIN_FILE
        attn_p = td / ATTENTION_FILE
        marlin_p.write_text(marlin_orig, encoding="utf-8")
        attn_p.write_text(attn_orig, encoding="utf-8")
        os.chmod(marlin_p, 0o751)
        os.chmod(attn_p, 0o640)

        r = _run_cli(PATCH_OUT, "--overlays-dir", str(td), "--dry-run")
        c.eq(r.returncode, 0, f"out-safety --dry-run rc ({r.stderr.strip()})")
        c.eq(marlin_p.read_text(encoding="utf-8"), marlin_orig,
             "dry-run changed marlin")
        c.eq(attn_p.read_text(encoding="utf-8"), attn_orig,
             "dry-run changed attention")
        c.eq(sorted(p.name for p in td.iterdir()),
             sorted([ATTENTION_FILE, MARLIN_FILE]),
             "dry-run left extra files")

        r = _run_cli(PATCH_OUT, "--overlays-dir", str(td), "--check")
        c.ok(r.returncode != 0, "--check should fail before apply")

        r = _run_cli(PATCH_OUT, "--overlays-dir", str(td), "--only", "marlin")
        c.eq(r.returncode, 0, f"--only marlin rc ({r.stderr.strip()})")
        marlin_patched = marlin_p.read_text(encoding="utf-8")
        c.ok(marlin_patched != marlin_orig, "--only marlin did not change file")
        c.eq(attn_p.read_text(encoding="utf-8"), attn_orig,
             "--only marlin changed attention")
        for tok in (
            "V081_OUT_SAFETY_PATCH:hdlab_lt_out_copy BEGIN",
            "V081_OUT_SAFETY_PATCH:marlin_fallback_out_copy BEGIN",
            "not use_out",
            "output.data_ptr() != out.data_ptr()",
        ):
            c.ok(tok in marlin_patched,
                 f"patched marlin missing token {tok!r}")

        r = _run_cli(PATCH_OUT, "--overlays-dir", str(td), "--only", "attention")
        c.eq(r.returncode, 0, f"--only attention rc ({r.stderr.strip()})")
        attn_patched = attn_p.read_text(encoding="utf-8")
        c.ok(attn_patched != attn_orig,
             "--only attention did not change file")
        for tok in (
            "V081_OUT_SAFETY_PATCH:wob_proj_out_copy BEGIN",
            "res.data_ptr() != out.data_ptr()",
            "out.copy_(res)",
        ):
            c.ok(tok in attn_patched,
                 f"patched attention missing token {tok!r}")

        c.eq(stat.S_IMODE(os.stat(marlin_p).st_mode), 0o751,
             "marlin mode bits changed")
        c.eq(stat.S_IMODE(os.stat(attn_p).st_mode), 0o640,
             "attention mode bits changed")
        _tmp_compile(marlin_p, "marlin_apply")
        _tmp_compile(attn_p, "attn_apply")
        c.ok(True, "patched overlays py_compile OK")

        r = _run_cli(PATCH_OUT, "--overlays-dir", str(td), "--check")
        c.eq(r.returncode, 0, f"--check after apply rc ({r.stderr.strip()})")
        r = _run_cli(PATCH_OUT, "--overlays-dir", str(td))
        c.eq(r.returncode, 0, f"second apply rc ({r.stderr.strip()})")
        c.eq(marlin_p.read_text(encoding="utf-8"), marlin_patched,
             "second apply not byte-idempotent (marlin)")
        c.eq(attn_p.read_text(encoding="utf-8"), attn_patched,
             "second apply not byte-idempotent (attention)")

        # Stale-marker upgrade refreshes drifted bodies in place.
        stale_marlin = marlin_patched.replace(
            "not use_out", "STALE use_out", 1
        )
        c.ok(stale_marlin != marlin_patched, "failed to build stale marlin")
        marlin_p.write_text(stale_marlin, encoding="utf-8")
        os.chmod(marlin_p, 0o751)
        r = _run_cli(PATCH_OUT, "--overlays-dir", str(td), "--check")
        c.ok(r.returncode != 0, "stale marlin passed --check")
        r = _run_cli(PATCH_OUT, "--overlays-dir", str(td), "--only", "marlin")
        c.eq(r.returncode, 0, f"stale marlin upgrade rc ({r.stderr.strip()})")
        c.eq(marlin_p.read_text(encoding="utf-8"), marlin_patched,
             "stale marlin upgrade did not restore bytes")
        c.eq(stat.S_IMODE(os.stat(marlin_p).st_mode), 0o751,
             "mode bits changed after stale marlin upgrade")

        stale_attn = attn_patched.replace(
            "if res.data_ptr() != out.data_ptr():", "if True:", 1
        )
        c.ok(stale_attn != attn_patched, "failed to build stale attention")
        attn_p.write_text(stale_attn, encoding="utf-8")
        r = _run_cli(PATCH_OUT, "--overlays-dir", str(td), "--only", "attention")
        c.eq(r.returncode, 0, f"stale attention upgrade rc ({r.stderr.strip()})")
        c.eq(attn_p.read_text(encoding="utf-8"), attn_patched,
             "stale attention upgrade did not restore bytes")

        # Malformed markers fail closed and leave files untouched.
        malformed_cases = {
            "missing_end": marlin_patched.replace(
                "                    # <<< V081_OUT_SAFETY_PATCH:"
                "hdlab_lt_out_copy END\n",
                "",
                1,
            ),
            "duplicate_begin": marlin_patched.replace(
                "                    # >>> V081_OUT_SAFETY_PATCH:"
                "hdlab_lt_out_copy BEGIN\n",
                "                    # >>> V081_OUT_SAFETY_PATCH:"
                "hdlab_lt_out_copy BEGIN\n"
                "                    # >>> V081_OUT_SAFETY_PATCH:"
                "hdlab_lt_out_copy BEGIN\n",
                1,
            ),
            "unknown_region": marlin_patched.replace(
                "V081_OUT_SAFETY_PATCH:hdlab_lt_out_copy BEGIN",
                "V081_OUT_SAFETY_PATCH:unknown_region BEGIN",
                1,
            ),
            "reversed": marlin_patched.replace(
                "                    # >>> V081_OUT_SAFETY_PATCH:"
                "hdlab_lt_out_copy BEGIN\n",
                "                    # >>> V081_OUT_SAFETY_PATCH:"
                "hdlab_lt_out_copy END\n",
                1,
            ),
        }
        for name, bad_text in malformed_cases.items():
            bad_dir = td / f"bad_{name}"
            bad_dir.mkdir()
            bad_p = bad_dir / MARLIN_FILE
            bad_p.write_text(bad_text, encoding="utf-8")
            (bad_dir / ATTENTION_FILE).write_text(attn_orig, encoding="utf-8")
            r = _run_cli(
                PATCH_OUT,
                "--overlays-dir",
                str(bad_dir),
                "--only",
                "marlin",
            )
            c.ok(r.returncode != 0,
                 f"malformed {name} must be rejected (rc={r.returncode})")
            c.eq(bad_p.read_text(encoding="utf-8"), bad_text,
                 f"malformed {name} modified source")

        # Revert restores byte-identical originals and mode bits.
        r = _run_cli(PATCH_OUT, "--overlays-dir", str(td), "--revert")
        c.eq(r.returncode, 0, f"--revert rc ({r.stderr.strip()})")
        c.eq(marlin_p.read_text(encoding="utf-8"), marlin_orig,
             "--revert marlin not byte-identical")
        c.eq(attn_p.read_text(encoding="utf-8"), attn_orig,
             "--revert attention not byte-identical")
        c.eq(stat.S_IMODE(os.stat(marlin_p).st_mode), 0o751,
             "mode bits not preserved after revert (marlin)")
        c.eq(stat.S_IMODE(os.stat(attn_p).st_mode), 0o640,
             "mode bits not preserved after revert (attention)")
        _tmp_compile(marlin_p, "marlin_revert")
        _tmp_compile(attn_p, "attn_revert")
        r = _run_cli(PATCH_OUT, "--overlays-dir", str(td), "--revert", "--check")
        c.eq(r.returncode, 0, "--revert --check should pass after revert")
        return marlin_patched, attn_patched


# ---------------------------------------------------------------------------
# 2. Behavioral CPU tests for the out= safety patches
# ---------------------------------------------------------------------------
def _extract_function(text: str, name: str):
    tree = ast.parse(text)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(text, node)
    return None


def _extract_method(text: str, class_name: str, method_name: str):
    tree = ast.parse(text)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and sub.name == method_name:
                    return ast.get_source_segment(text, sub)
    return None


def test_out_safety_behavior(c: Checks, marlin_patched: str,
                             attn_patched: str) -> None:
    print("\n== 2. out= safety behavioral CPU tests")
    import torch

    # --- hdlab_bf16_mm_lt_nt: non-16B-aligned out, use_out=False, _m_pad==m ---
    func_src = _extract_function(marlin_patched, "hdlab_bf16_mm_lt_nt")
    if c.ok(func_src is not None, "could not extract hdlab_bf16_mm_lt_nt"):
        m, k, n = 768, 8, 8
        expected = (
            (torch.arange(m * n, dtype=torch.float32) % 31)
            .to(torch.bfloat16)
            .view(m, n)
        )
        calls: list[tuple] = []

        class FakeExt:
            def __call__(self, xp, wp, op, mm, nn, kk, blas, ws, ws_sz, st):
                calls.append((mm, nn, kk))
                vals = expected[:mm, :nn].contiguous()
                ctypes.memmove(op, vals.data_ptr(), vals.numel() * 2)
                return 0

        fake_lib = types.SimpleNamespace(
            sm80_bf16_gemm_lt_nt_ext=FakeExt()
        )
        ns = {
            "torch": torch,
            "os": os,
            "_HDLAB_LT_LIB": fake_lib,
            "_HDLAB_LT_WS": {},
            "_HDLAB_LT_LOGGED": True,
        }
        exec(func_src, ns)
        fn = ns["hdlab_bf16_mm_lt_nt"]
        with _fake_cuda(torch), _env_guard(
            ("VLLM_HDLAB_CUBLASLT_PREFILL", "VLLM_HDLAB_CUBLASLT_PAD")
        ):
            os.environ["VLLM_HDLAB_CUBLASLT_PREFILL"] = "1"
            os.environ["VLLM_HDLAB_CUBLASLT_PAD"] = "1"
            x = torch.randn(m, k, dtype=torch.bfloat16)
            w = torch.randn(n, k, dtype=torch.bfloat16)
            backing = torch.full((m * n + 8,), -5.0, dtype=torch.bfloat16)
            out = backing[1 : 1 + m * n].view(m, n)
            c.ok(out.data_ptr() % 16 != 0,
                 "test setup failed: out unexpectedly 16B aligned")
            res = fn(x, w, out=out)
        c.eq(len(calls), 1, "hdlab fake ext call count")
        c.ok(res.data_ptr() == out.data_ptr(),
             "hdlab out= contract: returned tensor does not alias out")
        c.ok(torch.equal(res, expected),
             "hdlab out= contract: returned values mismatch")
        c.ok(torch.equal(out, expected),
             "hdlab out= contract: caller out buffer not written")

    # --- apply_mxfp8_marlin_linear fallback when _ops_r2() is None ---
    func_src = _extract_function(marlin_patched, "apply_mxfp8_marlin_linear")
    if c.ok(func_src is not None, "could not extract apply_mxfp8_marlin_linear"):
        m, size_k, size_n = 768, 16, 8
        padded_n, padded_k = 16, 16
        expected = (
            (torch.arange(m * size_n, dtype=torch.float32) % 13)
            .to(torch.bfloat16)
            .view(m, size_n)
        )
        gemm_calls: list[dict] = []

        def fake_gemm(**kw):
            gemm_calls.append(kw)
            padded = torch.zeros((m, padded_n), dtype=torch.bfloat16)
            padded[:, :size_n].copy_(expected)
            return padded

        fake_torch = types.SimpleNamespace(
            bfloat16=torch.bfloat16,
            cuda=types.SimpleNamespace(is_current_stream_capturing=lambda: False),
            ops=types.SimpleNamespace(
                vllm=types.SimpleNamespace(marlin_gemm=fake_gemm)
            ),
        )
        fake_dsv4 = types.ModuleType(
            "vllm.model_executor.layers.fused_moe.dsv4_mxfp4_decode"
        )
        fake_dsv4._ops_r2 = lambda: None  # type: ignore[attr-defined]
        ns = {
            "os": os,
            "torch": fake_torch,
            "USE_FP32_REDUCE_DEFAULT": False,
            "scalar_types": types.SimpleNamespace(
                float8_e4m3fn=types.SimpleNamespace(id=0)
            ),
            "marlin_repacked_nk": lambda weight, num_bits: (
                padded_n,
                padded_k,
            ),
            "marlin_pad_dim": lambda x, size_k, padded_k: x,
            "should_use_atomic_add_reduce": lambda **kw: False,
            "marlin_unpad_output": lambda out, size_n, padded_n: out[
                :, :size_n
            ].contiguous(),
        }
        exec(func_src, ns)
        fn = ns["apply_mxfp8_marlin_linear"]
        inp = torch.randn(m, size_k, dtype=torch.bfloat16)
        weight = torch.empty((1,), dtype=torch.uint8)
        scale = torch.empty((1,), dtype=torch.uint8)
        out = torch.full((m, size_n), -9.0, dtype=torch.bfloat16)
        with _env_guard(("VLLM_DSV41_PREFILL_MXFP8_CUBLAS",)), \
                _install_fake_modules(
                    {
                        "vllm.model_executor.layers.fused_moe."
                        "dsv4_mxfp4_decode": fake_dsv4
                    }
                ):
            os.environ["VLLM_DSV41_PREFILL_MXFP8_CUBLAS"] = "1"
            res = fn(
                inp,
                weight,
                scale,
                None,
                size_n,
                size_k,
                out=out,
            )
        c.eq(len(gemm_calls), 1, "marlin fallback fake_gemm call count")
        c.ok(res.data_ptr() == out.data_ptr(),
             "marlin fallback out= did not return caller out")
        c.ok(res.shape == (m, size_n),
             "marlin fallback out= returned wrong shape")
        c.ok(torch.equal(out, expected),
             "marlin fallback out= did not write caller out buffer")

    # --- _wo_b_proj guard copies non-aliasing result into out ---
    method_src = _extract_method(
        attn_patched, "DeepseekV4Attention", "_wo_b_proj"
    )
    if c.ok(method_src is not None,
            "could not extract DeepseekV4Attention._wo_b_proj"):
        expected = (
            (torch.arange(768 * 8, dtype=torch.float32) % 17)
            .to(torch.bfloat16)
            .view(768, 8)
        )
        calls: list[dict] = []

        def fake_apply(**kw):
            calls.append(kw)
            return expected.clone()

        fake_mod = types.ModuleType(
            "vllm.model_executor.layers.quantization.utils.marlin_utils_fp8"
        )
        fake_mod.apply_mxfp8_marlin_linear = fake_apply  # type: ignore[attr-defined]
        ns = {"os": os, "torch": torch}
        exec(textwrap.dedent(method_src), ns)
        fn = ns["_wo_b_proj"]
        fake_self = types.SimpleNamespace(
            gemm_rs=None,
            wo_b=types.SimpleNamespace(
                weight=object(),
                weight_scale=object(),
                workspace=None,
                reduce_results=False,
                bias=None,
                output_size_per_partition=8,
                input_size_per_partition=16,
            ),
        )
        z = torch.randn(768, 16, dtype=torch.bfloat16)
        out = torch.full((768, 8), -3.0, dtype=torch.bfloat16)
        with _env_guard(("VLLM_DSV41_PREFILL_MXFP8_CUBLAS",)), \
                _fake_cuda(torch), _install_fake_modules(
                    {
                        "vllm.model_executor.layers.quantization.utils."
                        "marlin_utils_fp8": fake_mod
                    }
                ):
            os.environ["VLLM_DSV41_PREFILL_MXFP8_CUBLAS"] = "1"
            res = fn(fake_self, z, out=out)
        c.eq(len(calls), 1, "_wo_b_proj fake apply call count")
        c.ok(calls and calls[0].get("out") is out,
             "_wo_b_proj did not forward out= to apply_mxfp8_marlin_linear")
        c.ok(res.data_ptr() == out.data_ptr(),
             "_wo_b_proj guard did not return caller out")
        c.ok(torch.equal(out, expected),
             "_wo_b_proj guard did not copy non-aliasing result into out")


# ---------------------------------------------------------------------------
# 3. Behavioral CPU tests for prefill SPLIT_MOE adaptive block
# ---------------------------------------------------------------------------
def test_prefill_split_moe_behavior(c: Checks, overlays: Path) -> None:
    print("\n== 3. OPT_V081_SPLIT_MOE_ADAPTIVE behavioral matrix")
    model_path = overlays / MODEL_FILE
    if not c.ok(model_path.is_file(), f"missing {model_path}"):
        return
    m0mod = _load_module("patch_v080_prefill_m0_v081verify", PATCH_M0)
    orig = model_path.read_text(encoding="utf-8")
    clean, _ = m0mod.revert_block(orig)
    if clean is None:
        clean = orig
    patched, status = m0mod.apply_block(clean, m0mod.render_block())
    if not c.ok(patched is not None, f"model patch failed status={status}"):
        return
    c.ok(m0mod.SPLIT_MOE_BEGIN_MARK in patched,
         "patched model missing SPLIT_MOE begin marker")
    c.ok(m0mod.SPLIT_MOE_END_MARK in patched,
         "patched model missing SPLIT_MOE end marker")
    import re

    m = re.search(
        r"(?ms)^[ \t]*"
        + re.escape(m0mod.SPLIT_MOE_BEGIN_MARK)
        + r".*?^[ \t]*"
        + re.escape(m0mod.SPLIT_MOE_END_MARK)
        + r"[^\n]*\n",
        patched,
    )
    if not c.ok(m is not None, "could not extract SPLIT_MOE block"):
        return
    block_exec = textwrap.dedent(m.group(0))

    pairs = [
        (4096, 2560),
        (4096, 1344),
        (2048, 640),
        (1024, 320),
        (512, 128),
        (2816, 2560),
    ]
    with _env_guard(("VLLM_DSV41_PREFILL_AR_SPLIT_MOE",)):
        for raw in ("0", "1", "auto", "invalid"):
            os.environ["VLLM_DSV41_PREFILL_AR_SPLIT_MOE"] = raw
            for full, m0_val in pairs:
                ns = {
                    "os": os,
                    "full_num_tokens": full,
                    "m0": m0_val,
                    "split_moe_in_ar": None,
                }
                exec(block_exec, ns)
                stock_m0 = ((full // 3) // 64) * 64
                if raw == "auto":
                    expected = (m0_val == stock_m0) and (full >= 1024)
                elif raw == "1":
                    expected = True
                else:
                    expected = False
                c.eq(
                    ns["split_moe_in_ar"],
                    expected,
                    f"SPLIT_MOE raw={raw!r} full={full} m0={m0_val}",
                )
        # Default (unset) preserves the historical default "1" behavior.
        os.environ.pop("VLLM_DSV41_PREFILL_AR_SPLIT_MOE", None)
        ns = {
            "os": os,
            "full_num_tokens": 4096,
            "m0": 2560,
            "split_moe_in_ar": None,
        }
        exec(block_exec, ns)
        c.eq(ns["split_moe_in_ar"], True,
             "SPLIT_MOE default unset must behave like '1'")


# ---------------------------------------------------------------------------
# 4. Behavioral CPU tests for LMCache straddling-tail short-circuit
# ---------------------------------------------------------------------------
class _State:
    PREFETCHING = "PREFETCHING"
    READY = "READY"
    WAITING_FOR_LOAD = "WAITING_FOR_LOAD"
    BYPASS_LMCACHE = "BYPASS_LMCACHE"


class _RequestStatus:
    PREEMPTED = "PREEMPTED"


class _Logger:
    def __getattr__(self, _name):
        return lambda *a, **k: None


class _Request:
    def __init__(self, request_id="r1", prompt_len=0):
        self.request_id = request_id
        self.all_token_ids = list(range(prompt_len))
        self.status = "WAITING"


class _Tracker:
    def __init__(self, req):
        self.req = req
        self.state = _State.PREFETCHING
        self.num_stored_tokens = 0
        self.num_vllm_hit_tokens = 0
        self.num_lmcache_hit_tokens = 0
        self.blocks = []
        self.stored_calls = []

    def get_token_ids(self):
        return self.req.all_token_ids

    cache_salt = None
    request_configs = None

    def increase_num_stored_tokens(self, n):
        self.stored_calls.append(n)
        self.num_stored_tokens += n

    def num_allocated_blocks(self):
        return {i: len(b) for i, b in enumerate(self.blocks)}

    def append_block_ids(self, new_block_ids, _window=0):
        if not self.blocks:
            self.blocks = [list(b) for b in new_block_ids]
        else:
            for i, b in enumerate(new_block_ids):
                while i >= len(self.blocks):
                    self.blocks.append([])
                self.blocks[i].extend(list(b))

    def needs_retrieve(self):
        return True


class _Scheduler:
    def __init__(self, chunk=1024):
        self.lmcache_tokens_per_chunk = chunk
        self.lookup_calls = []
        self.cleanup_calls = []
        self.free_calls = []
        self.end_session_calls = []

    def maybe_submit_lookup_request(self, request_id, **kw):
        self.lookup_calls.append(request_id)

    def check_lookup_result(self, request_id):
        return 0

    def cleanup_lookup_result(self, request_id):
        self.cleanup_calls.append(request_id)

    def free_lookup_locks(self, **kw):
        self.free_calls.append(kw)

    def end_session(self, request_id):
        self.end_session_calls.append(request_id)


class _Blocks:
    def __init__(self, ids):
        self._ids = ids

    def get_block_ids(self):
        return self._ids


def _make_lmc_conn(patched_lmc: str, prompt_len: int, *,
                   chunk: int = 1024, eager: bool = False, align: int = 64):
    tree = ast.parse(patched_lmc)
    cls = next(
        n for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "LMCacheMPConnector"
    )
    wanted = (
        "get_num_new_matched_tokens",
        "update_state_after_alloc",
        "request_finished",
    )
    fns = [
        n for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name in wanted
    ]
    mod = ast.Module(body=fns, type_ignores=[])
    ns = {
        "os": os,
        "LMCacheMPRequestState": _State,
        "RequestStatus": _RequestStatus,
        "logger": _Logger(),
    }
    exec(compile(mod, "<lmc>", "exec"), ns)
    conn = type("Conn", (), {})()
    conn._eager_prefetch = eager
    conn._hit_alignment_tokens = align
    conn._mamba_relocation_window = 0
    conn.lazy_offload = False
    conn.scheduler_adapter = _Scheduler(chunk)
    req = _Request("r1", prompt_len)
    tracker = _Tracker(req)
    conn.request_trackers = {req.request_id: tracker}
    conn._get_or_create_request_tracker = (
        lambda r: conn.request_trackers[r.request_id]
    )
    conn._get_request_tracker = lambda rid: conn.request_trackers[rid]
    conn._cleanup_request_tracker = (
        lambda rid: conn.request_trackers.pop(rid, None)
    )
    conn.get_num_new_matched_tokens = ns[
        "get_num_new_matched_tokens"
    ].__get__(conn)
    conn.update_state_after_alloc = ns[
        "update_state_after_alloc"
    ].__get__(conn)
    conn.request_finished = ns["request_finished"].__get__(conn)
    conn.request = req
    conn.tracker = tracker
    return conn


def test_lmcache_behavior(c: Checks, overlays: Path) -> None:
    print("\n== 4. LMCache straddling-tail short-circuit behavioral tests")
    lmc_src = overlays / LMCACHE_FILE
    if not c.ok(lmc_src.is_file(), f"missing {lmc_src}"):
        return
    orig = lmc_src.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="v081_lmc_") as tds:
        td = Path(tds)
        src = td / LMCACHE_FILE
        out = td / "lmcache_patched.py"
        src.write_text(orig, encoding="utf-8")
        os.chmod(src, 0o751)
        r = _run_cli(
            PATCH_LMC,
            "--src",
            str(src),
            "--output",
            str(out),
        )
        if not c.eq(r.returncode, 0,
                    f"lmcache patch rc ({r.stderr.strip()})"):
            return
        c.eq(src.read_text(encoding="utf-8"), orig,
             "lmcache --output modified source")
        c.eq(stat.S_IMODE(os.stat(out).st_mode), 0o751,
             "lmcache patch did not preserve mode")
        patched_lmc = out.read_text(encoding="utf-8")
        c.ok("VLLM_LMCACHE_SKIP_LOCAL_MAX_GAP_TOKENS" in patched_lmc,
             "patched lmcache missing MAX_GAP knob")
        _tmp_compile(out, "lmc_patched")
        r = _run_cli(PATCH_LMC, "--src", str(out), "--check")
        c.eq(r.returncode, 0,
             f"lmcache --check after upgrade rc ({r.stderr.strip()})")
        r = _run_cli(
            PATCH_LMC, "--src", str(out), "--output", str(out),
        )
        c.eq(r.returncode, 0, "lmcache second upgrade rc")
        c.eq(out.read_text(encoding="utf-8"), patched_lmc,
             "lmcache second upgrade not byte-idempotent")

    env_keys = (
        "VLLM_LMCACHE_SKIP_LOCAL_COVERED_LOOKUP",
        "VLLM_LMCACHE_SKIP_LOCAL_MAX_GAP_TOKENS",
    )

    def run_case(prompt_len, computed, max_gap):
        with _env_guard(env_keys):
            os.environ.pop("VLLM_LMCACHE_SKIP_LOCAL_COVERED_LOOKUP", None)
            if max_gap is None:
                os.environ.pop(
                    "VLLM_LMCACHE_SKIP_LOCAL_MAX_GAP_TOKENS", None
                )
            else:
                os.environ[
                    "VLLM_LMCACHE_SKIP_LOCAL_MAX_GAP_TOKENS"
                ] = max_gap
            conn = _make_lmc_conn(patched_lmc, prompt_len)
            ret = conn.get_num_new_matched_tokens(conn.request, computed)
            return conn, ret

    # Default MAX_GAP=0 (unset): gap=64 must NOT short-circuit.
    conn, ret = run_case(119850, 119744, None)
    c.eq(ret, (0, False), "default gap=64 return")
    c.eq(conn.scheduler_adapter.lookup_calls, ["r1"],
         "default gap=64 must still call LMCache lookup")
    c.eq(conn.tracker.num_stored_tokens, 0,
         "default gap=64 must not pre-store")
    c.ok("r1" not in getattr(conn, "_local_short_circuit_reqs", set()),
         "default gap=64 unexpectedly marked short-circuit")

    # MAX_GAP=1023: gap=64 short-circuits, storing only complete chunks.
    conn, ret = run_case(119850, 119744, "1023")
    c.eq(ret, (0, False), "gap=64 max_gap=1023 return")
    c.eq(conn.scheduler_adapter.lookup_calls, [],
         "gap=64 max_gap=1023 should skip lookup")
    c.eq(conn.tracker.stored_calls, [118784],
         "gap=64 max_gap=1023 stored tokens")
    c.eq(conn.tracker.num_stored_tokens, 118784,
         "gap=64 max_gap=1023 num_stored_tokens")
    c.eq(conn.tracker.num_vllm_hit_tokens, 119744,
         "gap=64 max_gap=1023 vllm hit tokens")
    c.eq(conn.tracker.num_lmcache_hit_tokens, 0,
         "gap=64 max_gap=1023 lmcache hit tokens")
    c.eq(conn.tracker.state, _State.READY,
         "gap=64 max_gap=1023 tracker state")
    c.ok("r1" in getattr(conn, "_local_short_circuit_reqs", set()),
         "gap=64 max_gap=1023 request not tracked for skip end_session")
    conn.request_finished(conn.request, [])
    c.eq(conn.scheduler_adapter.end_session_calls, [],
         "straddling-tail short-circuit should skip end_session")

    # MAX_GAP=960 and clamp from 2048 both allow gap=960.
    for max_gap in ("960", "2048"):
        conn, ret = run_case(119850, 118848, max_gap)
        c.eq(ret, (0, False), f"gap=960 max_gap={max_gap} return")
        c.eq(conn.scheduler_adapter.lookup_calls, [],
             f"gap=960 max_gap={max_gap} should skip lookup")
        c.eq(conn.tracker.stored_calls, [118784],
             f"gap=960 max_gap={max_gap} stored tokens")
        c.ok("r1" in getattr(conn, "_local_short_circuit_reqs", set()),
             f"gap=960 max_gap={max_gap} request not tracked")

    # A full missing chunk (gap=1024) must NEVER be skipped even when the
    # configured MAX_GAP is > chunk_sz (clamped to chunk_sz - 1 = 1023).
    conn, ret = run_case(119850, 118784, "2048")
    c.eq(ret, (0, False), "gap=1024 max_gap=2048 return")
    c.eq(conn.scheduler_adapter.lookup_calls, ["r1"],
         "gap=1024 must not be skipped by clamped MAX_GAP")
    c.eq(conn.tracker.num_stored_tokens, 0,
         "gap=1024 must not pre-store")
    c.ok("r1" not in getattr(conn, "_local_short_circuit_reqs", set()),
         "gap=1024 unexpectedly marked short-circuit")

    # num_computed_tokens < chunk_sz disables the tail short-circuit.
    conn, ret = run_case(2048, 512, "1023")
    c.eq(ret, (0, False), "computed<chunk return")
    c.eq(conn.scheduler_adapter.lookup_calls, ["r1"],
         "computed=512 < chunk_sz must not short-circuit")
    c.eq(conn.tracker.num_stored_tokens, 0,
         "computed=512 < chunk_sz must not pre-store")

    # Exact chunk boundary (gap <= 0) still stores max_possible_ret.
    conn, ret = run_case(117690, 116736, None)
    c.eq(ret, (0, False), "exact gap=0 return")
    c.eq(conn.scheduler_adapter.lookup_calls, [],
         "exact gap=0 should skip lookup")
    c.eq(conn.tracker.stored_calls, [116736],
         "exact gap=0 stored tokens")
    c.eq(conn.tracker.num_stored_tokens, 116736,
         "exact gap=0 num_stored_tokens == max_possible_ret")
    c.ok("r1" in getattr(conn, "_local_short_circuit_reqs", set()),
         "exact gap=0 request not tracked")

    # gap < 0 also stores max_possible_ret.
    conn, ret = run_case(117690, 117000, "0")
    c.eq(ret, (0, False), "negative gap return")
    c.eq(conn.tracker.stored_calls, [116736],
         "negative gap stored max_possible_ret")
    c.eq(conn.tracker.num_stored_tokens, 116736,
         "negative gap num_stored_tokens == max_possible_ret")
    c.eq(conn.scheduler_adapter.lookup_calls, [],
         "negative gap should skip lookup")

    # Invalid / negative MAX_GAP values fail closed to 0.
    for raw in ("-1", "abc", "", "   "):
        conn, ret = run_case(119850, 119744, raw)
        c.eq(ret, (0, False), f"invalid max_gap={raw!r} return")
        c.eq(conn.scheduler_adapter.lookup_calls, ["r1"],
             f"invalid max_gap={raw!r} must fail closed to 0")
        c.eq(conn.tracker.num_stored_tokens, 0,
             f"invalid max_gap={raw!r} must not pre-store")
        c.ok("r1" not in getattr(conn, "_local_short_circuit_reqs", set()),
             f"invalid max_gap={raw!r} unexpectedly short-circuited")


def run_cpu_selftest(overlays_dir: str | None) -> None:
    import torch  # noqa: F401

    base = Path(overlays_dir) if overlays_dir else DEFAULT_OVERLAYS
    if not base.is_dir():
        raise SystemExit(f"overlays directory not found: {base}")
    tracked = [MARLIN_FILE, ATTENTION_FILE, MODEL_FILE, LMCACHE_FILE]
    originals = {}
    for name in tracked:
        path = base / name
        if not path.is_file():
            raise SystemExit(f"missing overlay file: {path}")
        originals[name] = path.read_text(encoding="utf-8")
    hashes = {name: _sha256_text(text) for name, text in originals.items()}

    c = Checks()
    marlin_patched, attn_patched = test_out_safety_lifecycle(c, base)
    if marlin_patched and attn_patched:
        test_out_safety_behavior(c, marlin_patched, attn_patched)
    test_prefill_split_moe_behavior(c, base)
    test_lmcache_behavior(c, base)

    for name in tracked:
        c.eq(
            _sha256_text((base / name).read_text(encoding="utf-8")),
            hashes[name],
            f"overlays-1214/{name} must remain untouched",
        )
    c.finish("cpu-selftest")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify v0.8.1 Track A2 hardening"
    )
    parser.add_argument("--cpu-selftest", action="store_true")
    parser.add_argument("--overlays-dir", default=None)
    args = parser.parse_args(argv)
    if not args.cpu_selftest and args.overlays_dir is None:
        args.cpu_selftest = True
    if args.cpu_selftest:
        run_cpu_selftest(args.overlays_dir)
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
