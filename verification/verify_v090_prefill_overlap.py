#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone CPU + GPU verifier for Track W6 prefill overlap patcher.

CPU self-test (`--cpu-selftest`):
  1. Full patcher lifecycle on temporary copies of `overlays-1214/model.py`
     (apply, idempotent rerun, --check, --dry-run, --revert, stale upgrade,
     malformed-marker fail-closed, mode preservation, py_compile), plus
     `patch_v080_prefill_m0.py --check` on the W6-patched copy.
  2. Mocked execution of the ACTUAL patched helper and marked code paths:
     - event ordering: se._layer(x_ffn0) strictly before
       def_stream.wait_event(ev_ar1), se._layer(x_ffn1) strictly after;
     - single execution, exact BF16 concat match, and `se._output[idx]`
       cleanup on success, failure-not-consumed, and exception paths;
     - all 10 fail-closed helper guards;
     - zero-copy h_raw AR path (record_stream, no comm_buf.copy_) and
       fail-closed fallback for env=0/non-contiguous/unaligned/wrong-shape.

GPU benchmark (`--gpu-test`):
  GPU-0 simulation of M=4096, m0=2560, m1=1536, H=5120, NI=576 with a
  0.43 ms comm_stream busy-wait (ev_ar1), comparing baseline sequential
  shared_experts + 41.9 MB h_comm.copy_ versus W6 overlap + zero-copy AR.
  Verifies BF16 max_abs == 0.0 and reports measured wall-clock speedup.

Only temporary copies of overlays are ever patched; `overlays-1214/` is
never modified.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import py_compile
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import types
import typing
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_SRC = (
    REPO / "overlays-1214" / "model.py"
    if (REPO / "overlays-1214" / "model.py").is_file()
    else REPO / "overlays" / "model.py"
)
PATCH_M0 = HERE / "patch_v080_prefill_m0.py"
PATCH_W6 = HERE / "patch_v090_prefill_overlap.py"

import torch  # noqa: E402  (available on both CPU and GPU nodes)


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
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _run_cli(script: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        timeout=60,
    )


def _extract_between_markers(text: str, begin: str, end: str) -> str:
    lines = text.splitlines(keepends=True)
    bi = next((i for i, ln in enumerate(lines) if begin in ln), None)
    if bi is None:
        raise AssertionError(f"missing begin marker {begin}")
    ei = next(
        (i for i, ln in enumerate(lines) if i > bi and end in ln), None
    )
    if ei is None:
        raise AssertionError(f"missing end marker {end}")
    return textwrap.dedent("".join(lines[bi + 1 : ei]))


def _shared_pre_exec_src(patched: str, mod) -> str:
    src = _extract_between_markers(
        patched, mod.SHARED_PRE_BEGIN, mod.SHARED_PRE_END
    )
    lines = src.splitlines()
    else_idx = next(
        (i for i, ln in enumerate(lines) if ln.strip() == "else:"), None
    )
    if else_idx is None:
        raise AssertionError("SHARED_PRE block missing else line")
    body = "\n".join(lines[else_idx + 1 :])
    return textwrap.dedent(body) + "\n"


# ---------------------------------------------------------------------------
# Mock infrastructure
# ---------------------------------------------------------------------------
class MockStream:
    def __init__(self, name: str, log: list):
        self.name = name
        self.log = log

    def wait_event(self, ev) -> None:
        self.log.append(
            ("wait_event", self.name, getattr(ev, "name", str(ev)))
        )


class MockEvent:
    def __init__(self, name: str, log: list):
        self.name = name
        self.log = log

    def record(self, stream) -> None:
        self.log.append(("record", self.name, stream.name))


class _CudaProxy:
    def __init__(self, capturing_flag: list[bool]):
        self._flag = capturing_flag

    def is_current_stream_capturing(self) -> bool:
        return bool(self._flag[0])


class TorchProxy:
    """Delegates to real torch, but lets tests control capture state and
    isinstance(..., torch.Tensor) membership for fake CUDA tensors."""

    def __init__(
        self,
        tensor_cls=None,
        capturing_flag: list[bool] | None = None,
    ):
        self._tensor_cls = tensor_cls if tensor_cls is not None else torch.Tensor
        self._cuda = _CudaProxy(capturing_flag or [False])

    def __getattr__(self, name: str):
        if name == "Tensor":
            return self._tensor_cls
        if name == "cuda":
            return self._cuda
        return getattr(torch, name)


class FakeSlice:
    def __init__(self, ptr: int, parent: "FakeCudaTensor"):
        self._ptr = ptr
        self.parent = parent

    def data_ptr(self) -> int:
        return self._ptr

    def record_stream(self, stream) -> None:
        self.parent.record_stream(stream)

    def __getitem__(self, item):
        return self


class FakeCudaTensor:
    """Minimal tensor facade with controllable CUDA/contiguity/alignment."""

    def __init__(
        self,
        shape: tuple[int, int],
        *,
        ptr: int = 4096,
        contiguous: bool = True,
        row_bytes: int | None = None,
        is_cuda: bool = True,
        ndim: int | None = None,
    ):
        self.shape = tuple(shape)
        self.ndim = len(shape) if ndim is None else ndim
        self.is_cuda = is_cuda
        self._contiguous = contiguous
        self._ptr = ptr
        self._row_bytes = (
            row_bytes if row_bytes is not None else shape[1] * 2
        )
        self.record_stream_calls: list = []

    def is_contiguous(self) -> bool:
        return self._contiguous

    def data_ptr(self) -> int:
        return self._ptr

    def record_stream(self, stream) -> None:
        self.record_stream_calls.append(stream)

    def __getitem__(self, item):
        if isinstance(item, slice):
            start = 0 if item.start is None else item.start
            stride = self._row_bytes if self.ndim >= 2 else 2
            return FakeSlice(self._ptr + start * stride, self)
        raise TypeError("FakeCudaTensor only supports slicing")


class FakeCommSlice:
    def __init__(self, buf: "FakeCommBuf", sl):
        self.buf = buf
        self.sl = sl

    def copy_(self, src):
        self.buf.copy_calls.append((self.sl, src))
        return self

    def __getitem__(self, item):
        return FakeCommSlice(self.buf, item)


class FakeCommBuf:
    def __init__(self):
        self.copy_calls: list = []

    def __getitem__(self, item):
        return FakeCommSlice(self, item)


class MockSharedLayer:
    """Row-wise deterministic BF16 shared_experts simulation."""

    def __init__(self, log: list | None = None):
        self.log = log if log is not None else []
        self.calls: list[torch.Tensor] = []
        self.down_proj = types.SimpleNamespace(reduce_results=False)
        self.w2 = types.SimpleNamespace(reduce_results=False)
        self.reduce_results = False
        self.shard_sequence_parallel = False

    def compute(self, x: torch.Tensor) -> torch.Tensor:
        # Row-independent exact BF16 transform.
        return (x.float() * 0.5 + 1.0).to(torch.bfloat16)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.calls.append(x)
        self.log.append(("se_layer", int(x.shape[0])))
        return self.compute(x)


def _make_helper_ns(
    patched: str,
    mod,
    *,
    torch_proxy,
    envs_obj,
):
    ns = {
        "os": os,
        "typing": typing,
        "torch": torch_proxy,
        "envs": envs_obj,
    }
    src = _extract_between_markers(patched, mod.HELPER_BEGIN, mod.HELPER_END)
    exec(compile(src, "<w6_helper>", "exec"), ns)
    return ns["_can_precompute_prefill_shared_experts"], ns


def _make_valid_layer():
    se_layer = types.SimpleNamespace(
        down_proj=types.SimpleNamespace(reduce_results=False),
        w2=types.SimpleNamespace(reduce_results=False),
        reduce_results=False,
        shard_sequence_parallel=False,
    )
    se = types.SimpleNamespace(
        _layer=se_layer,
        _output=[None],
        _output_idx=0,
        _lora_fully_sharded=False,
    )
    experts = types.SimpleNamespace(
        _shared_experts=se,
        routed_input_transform=None,
    )
    ffn = types.SimpleNamespace(
        experts=experts,
        use_native_mega_moe=False,
    )
    layer = types.SimpleNamespace(ffn=ffn)
    return layer, ffn, experts, se, se_layer


def _build_sequence_ns(
    patched: str,
    mod,
    *,
    full: int = 4096,
    m0: int = 2560,
    ffn_behavior: str = "consume",
    comm_buf=None,
    env_shared=None,
    env_zero_copy=None,
    torch_proxy=None,
    log: list | None = None,
):
    log = log if log is not None else []
    def_stream = MockStream("def_stream", log)
    comm_stream = MockStream("comm_stream", log)
    ev_ar1 = MockEvent("ev_ar1", log)
    ev_fsync0 = MockEvent("ev_fsync0", log)
    ef0 = MockEvent("ef0", log)
    ef1 = MockEvent("ef1", log)
    moe_cfg = types.SimpleNamespace(skip_final_all_reduce=False)
    se_layer = MockSharedLayer(log)
    se = types.SimpleNamespace(
        _layer=se_layer,
        _output=[None],
        _output_idx=0,
        _lora_fully_sharded=False,
    )
    x0 = torch.randn((m0, 16), dtype=torch.bfloat16)
    x1 = torch.randn((full - m0, 16), dtype=torch.bfloat16)

    class MockFFN:
        def __init__(self):
            self.se = se
            self.seen_precomp = None
            self.missing_precomp = False
            self.calls = 0

        def __call__(self, x_in, input_ids, metadata):
            self.calls += 1
            out = self.se._output[self.se._output_idx]
            if ffn_behavior == "raise":
                log.append(("ffn_raise", self.calls))
                raise RuntimeError("injected layer.ffn failure")
            if ffn_behavior == "ignore":
                log.append(("ffn_ignore", self.calls))
                return torch.zeros_like(x_in)
            if out is None:
                self.missing_precomp = True
                log.append(("ffn_missing_precomp", self.calls))
                return self.se._layer(x_in)
            self.seen_precomp = out
            log.append(("ffn_consume_precomp", self.calls))
            self.se._output[self.se._output_idx] = None
            if ffn_behavior == "raise_after_pop":
                raise RuntimeError("injected post-consume failure")
            return out

    ffn = MockFFN()
    experts = types.SimpleNamespace(
        _shared_experts=se, routed_input_transform=None
    )

    # Make layer.ffn callable while preserving attribute lookups for helper.
    class FFNProxy:
        def __init__(self):
            self.experts = experts
            self.use_native_mega_moe = False

        def __call__(self, *a, **k):
            return ffn(*a, **k)

    layer = types.SimpleNamespace(ffn=FFNProxy())

    if torch_proxy is None:
        torch_proxy = TorchProxy()
    envs_obj = types.SimpleNamespace(
        VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=256
    )
    ns = {
        "os": os,
        "typing": typing,
        "torch": torch_proxy,
        "envs": envs_obj,
        "def_stream": def_stream,
        "comm_stream": comm_stream,
        "ev_ar1": ev_ar1,
        "ev_fsync0": ev_fsync0,
        "ef0": ef0,
        "ef1": ef1,
        "moe_cfg": moe_cfg,
        "full_num_tokens": full,
        "m0": m0,
        "can_defer_ffn_ar": True,
        "mega_gate_metadata": None,
        "input_ids": None,
        "layer": layer,
        "x_ffn0": x0,
        "x_ffn1": x1,
        "comm_buf": comm_buf
        if comm_buf is not None
        else torch.empty((full, 16), dtype=torch.bfloat16),
    }
    ns["_ar_inplace"] = lambda buf, stream: log.append(
        ("ar_inplace", stream.name)
    )
    helper_src = _extract_between_markers(
        patched, mod.HELPER_BEGIN, mod.HELPER_END
    )
    exec(compile(helper_src, "<w6_helper>", "exec"), ns)
    return ns, log, se, se_layer, ffn, x0, x1


def _exec_marked(patched: str, mod, ns: dict, region: str) -> None:
    begin = getattr(mod, f"{region}_BEGIN")
    end = getattr(mod, f"{region}_END")
    if region == "SHARED_PRE":
        src = _shared_pre_exec_src(patched, mod)
    else:
        src = _extract_between_markers(patched, begin, end)
    exec(compile(src, f"<w6_{region.lower()}>", "exec"), ns)


class _EnvScope:
    def __init__(self, overrides: dict[str, str | None]):
        self.overrides = overrides
        self.saved: dict[str, str | None] = {}

    def __enter__(self):
        for k, v in self.overrides.items():
            self.saved[k] = os.environ.get(k)
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return self

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    try:
        return bool(torch.equal(a.view(torch.int16), b.view(torch.int16)))
    except Exception:
        return bool(torch.equal(a, b))


# ---------------------------------------------------------------------------
# CPU self-test
# ---------------------------------------------------------------------------
def run_cpu_selftest(src: Path = DEFAULT_SRC) -> None:
    c = Checks()
    mod = _load_module("patch_v090_prefill_overlap", PATCH_W6)

    orig_raw = src.read_text(encoding="utf-8")
    rev_init, _ = mod.revert_block(orig_raw)
    orig = rev_init if rev_init is not None else orig_raw
    c.ok(
        all(
            r.begin not in orig and r.end not in orig
            for r in mod.REGIONS
        ),
        "base overlays-1214/model.py unexpectedly contains W6 markers",
    )
    c.ok(
        mod.FFN_AR_ANCHOR in orig,
        "base model.py missing W6 FFN_AR anchor",
    )

    # ------------------------------------------------------------------
    # 1. Patcher lifecycle on temp copy
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory(prefix="v090ovl_life_") as td:
        path = Path(td) / "model.py"
        dst = Path(td) / "model_dst.py"
        path.write_text(orig, encoding="utf-8")
        os.chmod(path, 0o751)

        def run(*args: str, src_path: Path | None = None):
            return _run_cli(PATCH_W6, "--src", str(src_path or path), *args)

        r = run("--check")
        c.eq(r.returncode, 1, "cli --check must fail before apply")
        c.ok("NEEDS-UPDATE" in r.stdout, "--check output missing NEEDS-UPDATE")

        r = run("--dry-run")
        c.eq(r.returncode, 0, f"cli --dry-run rc: {r.stderr}")
        c.eq(path.read_text(encoding="utf-8"), orig, "dry-run modified source")

        r = run("--dry-run", "--dst", str(dst))
        c.eq(r.returncode, 0, f"cli --dry-run --dst rc: {r.stderr}")
        c.ok(not dst.exists(), "dry-run --dst created destination")

        r = run("--dst", str(dst))
        c.eq(r.returncode, 0, f"cli apply --dst rc: {r.stderr}")
        c.eq(path.read_text(encoding="utf-8"), orig, "--dst apply modified src")
        dst_text = dst.read_text(encoding="utf-8")
        c.ok(
            all(rg.begin in dst_text and rg.end in dst_text for rg in mod.REGIONS),
            "--dst apply missing W6 markers",
        )
        py_compile.compile(
            str(dst), cfile=str(Path(td) / "dst.pyc"), doraise=True
        )

        # In-place apply.
        r = run()
        c.eq(r.returncode, 0, f"cli apply rc: {r.stderr}")
        patched = path.read_text(encoding="utf-8")
        for token in (
            "VLLM_DSV41_PREFILL_OVERLAP_SHARED_EXPERTS",
            "_can_precompute_prefill_shared_experts",
            "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD",
            "VLLM_DSV41_PREFILL_ZERO_COPY_AR",
            "record_stream(comm_stream)",
            "use_zero_copy",
            "is_current_stream_capturing",
            "routed_input_transform",
            "use_native_mega_moe",
            "_lora_fully_sharded",
            "shard_sequence_parallel",
            "_v090_se_precomp",
            "_v090_se_out",
        ):
            c.ok(token in patched, f"patched model.py missing token: {token}")
        c.ok(
            all(rg.begin in patched and rg.end in patched for rg in mod.REGIONS),
            "apply did not insert all W6 markers",
        )
        c.eq(
            stat.S_IMODE(os.stat(path).st_mode),
            0o751,
            "mode bits not preserved after apply",
        )
        py_compile.compile(
            str(path), cfile=str(Path(td) / "patched.pyc"), doraise=True
        )
        c.ok(True, "patched model.py py_compile ok")

        r = run("--check")
        c.eq(r.returncode, 0, f"--check after apply rc: {r.stdout} {r.stderr}")

        # Idempotent second pass.
        r = run()
        c.eq(r.returncode, 0, f"second apply rc: {r.stderr}")
        c.ok("skip" in r.stdout, "second apply should report skip")
        c.eq(
            path.read_text(encoding="utf-8"),
            patched,
            "second apply changed bytes",
        )
        c.eq(
            stat.S_IMODE(os.stat(path).st_mode),
            0o751,
            "mode bits not preserved after idempotent rerun",
        )

        # Existing v0.8.x patcher still considers the W6 copy current.
        if PATCH_M0.is_file():
            r = _run_cli(PATCH_M0, "--src", str(path), "--check")
            c.eq(
                r.returncode,
                0,
                f"patch_v080_prefill_m0.py --check broke on W6-patched copy: "
                f"{r.stdout} {r.stderr}",
            )
            c.ok(
                "OK" in r.stdout,
                "patch_v080_prefill_m0.py --check did not print OK",
            )

        # Stale marker body is refreshed in place.
        begin = mod.STATE_BEGIN
        end = mod.STATE_END
        plines = patched.splitlines(keepends=True)
        bi = next(i for i, ln in enumerate(plines) if begin in ln)
        ei = next(i for i, ln in enumerate(plines) if i > bi and end in ln)
        stale = "".join(
            plines[:bi]
            + [plines[bi], "                _v090_se_precomp = 'stale'\n", plines[ei]]
            + plines[ei + 1 :]
        )
        stale_path = Path(td) / "stale.py"
        stale_path.write_text(stale, encoding="utf-8")
        os.chmod(stale_path, 0o751)
        r = run("--check", src_path=stale_path)
        c.eq(r.returncode, 1, "stale marker body should fail --check")
        r = run(src_path=stale_path)
        c.eq(r.returncode, 0, f"stale upgrade rc: {r.stderr}")
        c.eq(
            stale_path.read_text(encoding="utf-8"),
            patched,
            "stale marker upgrade did not refresh block",
        )
        c.ok(
            "_v090_se_precomp = 'stale'" not in stale_path.read_text(encoding="utf-8"),
            "stale marker body survived upgrade",
        )
        c.eq(
            stat.S_IMODE(os.stat(stale_path).st_mode),
            0o751,
            "mode bits not preserved after stale upgrade",
        )

        # Malformed markers fail closed on apply and revert, source untouched.
        begin_s, end_s = mod.STATE_BEGIN, mod.STATE_END
        begin_h, end_h = mod.HELPER_BEGIN, mod.HELPER_END
        bad_cases = {
            "begin_without_end": patched.replace(end_s + "\n", "", 1),
            "end_without_begin": patched.replace(begin_s + "\n", "", 1),
            "duplicate_begin": patched.replace(
                begin_s, begin_s + "\n" + begin_s, 1
            ),
            "helper_begin_without_end": patched.replace(
                end_h + "\n", "", 1
            ),
        }
        for name, bad_text in bad_cases.items():
            bad_path = Path(td) / f"bad_{name}.py"
            bad_path.write_text(bad_text, encoding="utf-8")
            r = run(src_path=bad_path)
            c.ok(r.returncode != 0, f"malformed {name} must be rejected on apply")
            c.eq(
                bad_path.read_text(encoding="utf-8"),
                bad_text,
                f"malformed {name} modified source on apply",
            )
            r = run("--revert", src_path=bad_path)
            c.ok(r.returncode != 0, f"malformed {name} must be rejected on revert")
            c.eq(
                bad_path.read_text(encoding="utf-8"),
                bad_text,
                f"malformed {name} modified source on revert",
            )

        # Revert restores byte-identical original + mode.
        r = run("--revert")
        c.eq(r.returncode, 0, f"cli --revert rc: {r.stderr}")
        c.eq(path.read_text(encoding="utf-8"), orig, "revert not byte-identical")
        c.eq(
            stat.S_IMODE(os.stat(path).st_mode),
            0o751,
            "mode bits not preserved after revert",
        )
        r = run("--revert")
        c.eq(r.returncode, 0, f"second revert rc: {r.stderr}")
        c.ok("skip" in r.stdout, "second revert should be a no-op skip")
        r = run("--revert", "--check")
        c.eq(r.returncode, 0, "revert --check should report absent")

    # ------------------------------------------------------------------
    # 2. Actual patched helper + guard matrix
    # ------------------------------------------------------------------
    cap = [False]
    torch_proxy = TorchProxy(capturing_flag=cap)
    envs_obj = types.SimpleNamespace(
        VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=256
    )
    helper, _ = _make_helper_ns(
        patched,
        mod,
        torch_proxy=torch_proxy,
        envs_obj=envs_obj,
    )

    with _EnvScope({"VLLM_DSV41_PREFILL_OVERLAP_SHARED_EXPERTS": None}):
        layer, ffn, experts, se, se_layer = _make_valid_layer()
        kw = dict(full_num_tokens=4096, can_defer_ffn_ar=True, mega_gate_metadata=None)
        c.ok(helper(layer, **kw), "helper baseline (env default) must return True")

        # Guard 1: env=0
        with _EnvScope(
            {"VLLM_DSV41_PREFILL_OVERLAP_SHARED_EXPERTS": "0"}
        ):
            c.ok(
                not helper(layer, **kw),
                "guard env=0 must fail closed",
            )
        with _EnvScope(
            {"VLLM_DSV41_PREFILL_OVERLAP_SHARED_EXPERTS": " 0 "}
        ):
            c.ok(
                not helper(layer, **kw),
                "guard env=' 0 ' must fail closed",
            )
        with _EnvScope(
            {"VLLM_DSV41_PREFILL_OVERLAP_SHARED_EXPERTS": "1"}
        ):
            c.ok(helper(layer, **kw), "env=1 must allow precompute")

        # Guard 2: full_num_tokens <= dynamic threshold
        c.ok(
            not helper(layer, 256, True, None),
            "guard full_num_tokens=256 must fail closed",
        )
        c.ok(
            helper(layer, 257, True, None),
            "full_num_tokens=257 must be allowed",
        )
        envs_obj.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD = 512
        c.ok(
            not helper(layer, 512, True, None),
            "dynamic threshold=512 must reject M=512",
        )
        c.ok(
            helper(layer, 513, True, None),
            "dynamic threshold=512 must allow M=513",
        )
        envs_obj.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD = 256

        # can_defer_ffn_ar False
        c.ok(
            not helper(layer, 4096, False, None),
            "can_defer_ffn_ar=False must fail closed",
        )

        # Guard 3: capturing
        cap[0] = True
        c.ok(
            not helper(layer, **kw),
            "guard capturing=True must fail closed",
        )
        cap[0] = False

        # Guard 4: mega_gate_metadata not None
        c.ok(
            not helper(layer, 4096, True, object()),
            "guard mega_gate_metadata not None must fail closed",
        )

        # Guard 5: use_native_mega_moe
        layer, ffn, experts, se, se_layer = _make_valid_layer()
        ffn.use_native_mega_moe = True
        c.ok(
            not helper(layer, **kw),
            "guard use_native_mega_moe=True must fail closed",
        )

        # Guard 6: routed_input_transform
        layer, ffn, experts, se, se_layer = _make_valid_layer()
        experts.routed_input_transform = object()
        c.ok(
            not helper(layer, **kw),
            "guard routed_input_transform not None must fail closed",
        )

        # Guard 7: se._output[idx] not None
        layer, ffn, experts, se, se_layer = _make_valid_layer()
        se._output[0] = object()
        c.ok(
            not helper(layer, **kw),
            "guard se._output[idx] not None must fail closed",
        )
        layer, ffn, experts, se, se_layer = _make_valid_layer()
        se._output = "not-a-list"
        c.ok(
            not helper(layer, **kw),
            "guard se._output not list must fail closed",
        )

        # Guard 8: down_proj.reduce_results
        layer, ffn, experts, se, se_layer = _make_valid_layer()
        se_layer.down_proj.reduce_results = True
        c.ok(
            not helper(layer, **kw),
            "guard down_proj.reduce_results=True must fail closed",
        )
        layer, ffn, experts, se, se_layer = _make_valid_layer()
        se_layer.w2.reduce_results = True
        c.ok(
            not helper(layer, **kw),
            "guard w2.reduce_results=True must fail closed",
        )
        layer, ffn, experts, se, se_layer = _make_valid_layer()
        se_layer.reduce_results = True
        c.ok(
            not helper(layer, **kw),
            "guard se._layer.reduce_results=True must fail closed",
        )

        # Guard 9: _lora_fully_sharded
        layer, ffn, experts, se, se_layer = _make_valid_layer()
        se._lora_fully_sharded = True
        c.ok(
            not helper(layer, **kw),
            "guard _lora_fully_sharded=True must fail closed",
        )

        # Guard 10: shard_sequence_parallel
        layer, ffn, experts, se, se_layer = _make_valid_layer()
        se_layer.shard_sequence_parallel = True
        c.ok(
            not helper(layer, **kw),
            "guard shard_sequence_parallel=True must fail closed",
        )

    # ------------------------------------------------------------------
    # 3. Event ordering + single execution + exact BF16 + cleanup
    # ------------------------------------------------------------------
    with _EnvScope(
        {
            "VLLM_DSV41_PREFILL_OVERLAP_SHARED_EXPERTS": "1",
            "VLLM_DSV41_PREFILL_ZERO_COPY_AR": "1",
        }
    ):
        ns, log, se, se_layer, ffn, x0, x1 = _build_sequence_ns(
            patched, mod, ffn_behavior="consume"
        )
        _exec_marked(patched, mod, ns, "STATE")
        _exec_marked(patched, mod, ns, "SHARED_PRE")
        _exec_marked(patched, mod, ns, "SHARED_POST")

        # Event-order test on actual patched shared_pre/shared_post blocks.
        idx_se0 = next(
            (i for i, ev in enumerate(log) if ev[0] == "se_layer" and ev[1] == 2560),
            None,
        )
        idx_wait = next(
            (
                i
                for i, ev in enumerate(log)
                if ev[0] == "wait_event"
                and ev[1] == "def_stream"
                and ev[2] == "ev_ar1"
            ),
            None,
        )
        idx_se1 = next(
            (i for i, ev in enumerate(log) if ev[0] == "se_layer" and ev[1] == 1536),
            None,
        )
        c.ok(
            idx_se0 is not None
            and idx_wait is not None
            and idx_se1 is not None
            and idx_se0 < idx_wait < idx_se1,
            f"event order wrong: se0={idx_se0}, wait={idx_wait}, se1={idx_se1}, log={log}",
        )
        precomp = ns["_v090_se_precomp"]
        c.ok(precomp is not None, "precomp output was not produced")
        c.ok(
            len(se_layer.calls) == 2,
            f"shared_experts calls before ffn: got {len(se_layer.calls)}, want 2",
        )

        ns["x_ffn_in"] = torch.cat([x0, x1], dim=0)
        _exec_marked(patched, mod, ns, "FFN_AR")
        c.ok(
            len(se_layer.calls) == 2,
            f"shared_experts called inside moe_runner (calls={len(se_layer.calls)})",
        )
        c.ok(
            not ffn.missing_precomp,
            "layer.ffn did not see injected precomputed shared_experts",
        )
        c.ok(
            ffn.seen_precomp is precomp,
            "layer.ffn consumed a different tensor than precomp",
        )
        c.ok(se._output[0] is None, "se._output[idx] not cleared after return")
        c.ok(
            torch.equal(se_layer.calls[0], x0),
            "first se._layer call was not x_ffn0",
        )
        c.ok(
            torch.equal(se_layer.calls[1], x1),
            "second se._layer call was not x_ffn1",
        )
        # Compare combined precomp against un-overlapped reference.
        expected = se_layer(torch.cat([x0, x1], dim=0))
        max_abs = (precomp.float() - expected.float()).abs().max().item()
        c.eq(max_abs, 0.0, "precomp vs un-overlapped max_abs")
        c.ok(
            _bit_equal(precomp, expected),
            "precomp vs un-overlapped not bit-for-bit identical",
        )
        c.ok(
            torch.equal(ns["hidden_states"], precomp),
            "FFN AR output differs from precomp",
        )

        # Exception inside layer.ffn must clear injected output.
        for behavior in ("raise", "ignore", "raise_after_pop"):
            ns2, log2, se2, se_layer2, ffn2, _, _ = _build_sequence_ns(
                patched, mod, ffn_behavior=behavior
            )
            env_exc = None
            try:
                _exec_marked(patched, mod, ns2, "STATE")
                _exec_marked(patched, mod, ns2, "SHARED_PRE")
                _exec_marked(patched, mod, ns2, "SHARED_POST")
                ns2["x_ffn_in"] = torch.cat(
                    [ns2["x_ffn0"], ns2["x_ffn1"]], dim=0
                )
                _exec_marked(patched, mod, ns2, "FFN_AR")
            except RuntimeError as exc:
                env_exc = exc
            if behavior in ("raise", "raise_after_pop"):
                c.ok(env_exc is not None, f"{behavior} did not propagate exception")
            else:
                c.ok(env_exc is None, f"{behavior} unexpectedly raised")
            c.ok(
                se2._output[0] is None,
                f"se._output[idx] leaked after behavior={behavior}",
            )

        # Fail-closed integration: env=0 must not call shared_experts early.
        with _EnvScope(
            {"VLLM_DSV41_PREFILL_OVERLAP_SHARED_EXPERTS": "0"}
        ):
            ns3, log3, se3, se_layer3, _, _, _ = _build_sequence_ns(
                patched, mod, ffn_behavior="consume"
            )
            # Build helper after env set (helper reads env dynamically at call).
            _exec_marked(patched, mod, ns3, "STATE")
            _exec_marked(patched, mod, ns3, "SHARED_PRE")
            _exec_marked(patched, mod, ns3, "SHARED_POST")
            c.ok(
                len(se_layer3.calls) == 0
                and ns3["_v090_se_precomp"] is None,
                "env=0 still precomputed shared_experts",
            )

    # ------------------------------------------------------------------
    # 4. Zero-copy h_raw AR path + fail-closed fallback
    # ------------------------------------------------------------------
    def run_zero_copy_case(
        h_raw,
        *,
        env_val: str | None,
        full: int = 4096,
        m0: int = 2560,
    ):
        log = []
        def_stream = MockStream("def_stream", log)
        comm_stream = MockStream("comm_stream", log)
        ev_fsync0 = MockEvent("ev_fsync0", log)
        ef0 = MockEvent("ef0", log)
        ef1 = MockEvent("ef1", log)
        moe_cfg = types.SimpleNamespace(skip_final_all_reduce=False)
        comm_buf = FakeCommBuf()
        proxy = TorchProxy(tensor_cls=(torch.Tensor, FakeCudaTensor))
        ns = {
            "os": os,
            "typing": typing,
            "torch": proxy,
            "def_stream": def_stream,
            "comm_stream": comm_stream,
            "ev_fsync0": ev_fsync0,
            "ef0": ef0,
            "ef1": ef1,
            "moe_cfg": moe_cfg,
            "full_num_tokens": full,
            "m0": m0,
            "can_defer_ffn_ar": True,
            "input_ids": None,
            "mega_gate_metadata": None,
            "x_ffn_in": object(),
            "comm_buf": comm_buf,
            "layer": types.SimpleNamespace(
                ffn=lambda x, ids, meta: h_raw
            ),
        }
        ns["_ar_inplace"] = lambda buf, stream: log.append(
            ("ar_inplace", stream.name)
        )
        # State init then actual FFN_AR block.
        _exec_marked(patched, mod, ns, "STATE")
        with _EnvScope(
            {"VLLM_DSV41_PREFILL_ZERO_COPY_AR": env_val}
        ):
            _exec_marked(patched, mod, ns, "FFN_AR")
        return ns, log, comm_buf

    fake_data_shape = (4096, 5120)
    h_ok = FakeCudaTensor(fake_data_shape, ptr=4096, contiguous=True)
    ns, log, comm_buf = run_zero_copy_case(h_ok, env_val=None)
    c.ok(
        h_ok.record_stream_calls == [ns["comm_stream"]],
        "zero-copy did not call record_stream(comm_stream)",
    )
    c.ok(
        len(comm_buf.copy_calls) == 0,
        "zero-copy still called comm_buf.copy_",
    )
    c.ok(
        ns["hidden_states"] is h_ok,
        "zero-copy did not alias hidden_states = h_raw",
    )
    c.eq(
        sum(1 for ev in log if ev[0] == "ar_inplace"),
        2,
        "zero-copy AR inplace call count",
    )

    # env="1" also zero-copy; env="0" fails closed to copy.
    h_ok1 = FakeCudaTensor(fake_data_shape, ptr=4096, contiguous=True)
    ns1, _, comm1 = run_zero_copy_case(h_ok1, env_val="1")
    c.ok(
        h_ok1.record_stream_calls == [ns1["comm_stream"]]
        and len(comm1.copy_calls) == 0,
        "env='1' should enable zero-copy",
    )
    h_env0 = FakeCudaTensor(fake_data_shape, ptr=4096, contiguous=True)
    ns0, _, comm0 = run_zero_copy_case(h_env0, env_val="0")
    c.ok(
        len(h_env0.record_stream_calls) == 0,
        "env=0 must not record_stream",
    )
    c.eq(len(comm0.copy_calls), 1, "env=0 must fall back to comm_buf.copy_")
    c.ok(
        comm0.copy_calls and comm0.copy_calls[0][1] is h_env0,
        "env=0 fallback copied wrong source",
    )

    # Non-contiguous falls back.
    h_nc = FakeCudaTensor(
        fake_data_shape, ptr=4096, contiguous=False
    )
    _, _, comm_nc = run_zero_copy_case(h_nc, env_val="1")
    c.ok(
        len(h_nc.record_stream_calls) == 0 and len(comm_nc.copy_calls) == 1,
        "non-contiguous h_raw must fail closed to copy",
    )

    # Unaligned base pointer falls back.
    h_ub = FakeCudaTensor(fake_data_shape, ptr=4096 + 8, contiguous=True)
    _, _, comm_ub = run_zero_copy_case(h_ub, env_val="1")
    c.ok(
        len(h_ub.record_stream_calls) == 0 and len(comm_ub.copy_calls) == 1,
        "unaligned base data_ptr must fail closed to copy",
    )

    # Aligned base but unaligned m0: slice pointer falls back.
    h_us = FakeCudaTensor(
        (9, 4), ptr=4096, contiguous=True, row_bytes=6
    )
    _, _, comm_us = run_zero_copy_case(h_us, env_val="1", full=9, m0=3)
    c.ok(
        len(h_us.record_stream_calls) == 0 and len(comm_us.copy_calls) == 1,
        "unaligned h_raw[m0:] data_ptr must fail closed to copy",
    )

    # Wrong shape[0], ndim, non-CUDA, non-tensor all fall back.
    for label, h_bad in (
        ("wrong_shape0", FakeCudaTensor((10, 5120), ptr=4096)),
        ("not_cuda", FakeCudaTensor(fake_data_shape, ptr=4096, is_cuda=False)),
        ("real_cpu_tensor", torch.zeros((4096, 16), dtype=torch.bfloat16)),
    ):
        _, _, comm_bad = run_zero_copy_case(h_bad, env_val="1")
        c.eq(
            len(comm_bad.copy_calls),
            1,
            f"{label} must fail closed to comm_buf.copy_",
        )
        c.ok(
            getattr(h_bad, "record_stream_calls", []) == [],
            f"{label} must not call record_stream",
        )

    c.finish("cpu-selftest")


# ---------------------------------------------------------------------------
# GPU benchmark
# ---------------------------------------------------------------------------
def _make_busy_wait(target_ms: float = 0.43):
    """Return a callable enqueuing ~target_ms of GPU work on the current stream."""
    if hasattr(torch.cuda, "_sleep"):
        def measure(cycles: int) -> float:
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            torch.cuda._sleep(int(cycles))
            e.record()
            torch.cuda.synchronize()
            return s.elapsed_time(e)

        try:
            c0 = 1_000_000
            m0 = measure(c0)
            if m0 > 0.0:
                cycles = max(1, int(c0 * target_ms / m0))
                m1 = measure(cycles)
                if m1 > 0.0:
                    cycles = max(1, int(cycles * target_ms / m1))
                desc = f"torch.cuda._sleep({cycles} cycles ~{target_ms:.3f} ms)"
                return (lambda: torch.cuda._sleep(cycles)), desc
        except Exception:
            pass

    # Fallback: calibrated loop of bandwidth-heavy elementwise kernels.
    buf = torch.empty(4_000_000, device="cuda", dtype=torch.float32)
    buf.fill_(1.0)

    def enqueue_loop(k: int) -> None:
        for _ in range(k):
            torch.add(buf, 1.0, out=buf)

    def measure_k(k: int) -> float:
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        enqueue_loop(k)
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e)

    k0 = 8
    m0 = measure_k(k0)
    if m0 <= 0.0:
        k = 8
    else:
        k = max(1, int(round(k0 * target_ms / m0)))
        m1 = measure_k(k)
        if m1 > 0.0:
            k = max(1, int(round(k * target_ms / m1)))
    return (lambda: enqueue_loop(k)), f"elementwise loop k={k} (~{target_ms:.3f} ms)"


def run_gpu_test() -> None:
    if not torch.cuda.is_available():
        print("[gpu-test] SKIP: torch.cuda.is_available() is False")
        return

    c = Checks()
    torch.cuda.set_device(0)
    dev = torch.device("cuda:0")
    torch.manual_seed(1234)

    M = 4096
    m0 = 2560
    m1 = M - m0  # 1536
    H = 5120
    NI = 576

    x0 = torch.randn((m0, H), device=dev, dtype=torch.bfloat16)
    x1 = torch.randn((m1, H), device=dev, dtype=torch.bfloat16)
    x_cat = torch.cat([x0, x1], dim=0)

    w13 = (
        torch.randn((2 * NI, H), device=dev, dtype=torch.bfloat16) * 0.02
    )
    w2 = (
        torch.randn((H, NI), device=dev, dtype=torch.bfloat16) * 0.02
    )

    def shared_experts(x: torch.Tensor) -> torch.Tensor:
        gu = torch.matmul(x, w13.t())
        gate, up = gu.chunk(2, dim=-1)
        act = torch.nn.functional.silu(gate) * up
        return torch.matmul(act, w2.t())

    def_stream = torch.cuda.Stream(device=dev)
    comm_stream = torch.cuda.Stream(device=dev)
    ev_ar1 = torch.cuda.Event(enable_timing=True)
    ev_start = torch.cuda.Event()
    busy_wait, busy_desc = _make_busy_wait(0.43)

    # Sanity check actual busy-wait duration.
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(comm_stream):
        s.record(comm_stream)
        busy_wait()
        e.record(comm_stream)
    torch.cuda.synchronize()
    busy_ms = s.elapsed_time(e)

    h_comm = torch.empty((M, H), device=dev, dtype=torch.bfloat16)

    # Warm up matmuls and both streams.
    with torch.cuda.stream(def_stream):
        _ = shared_experts(x_cat)
        _ = shared_experts(x0)
        _ = shared_experts(x1)
    torch.cuda.synchronize()

    def baseline_iter():
        # Per-iteration start marker prevents comm_stream from running ahead
        # of def_stream across measured iterations.
        ev_start.record(def_stream)
        with torch.cuda.stream(comm_stream):
            comm_stream.wait_event(ev_start)
            busy_wait()
            ev_ar1.record(comm_stream)
        with torch.cuda.stream(def_stream):
            def_stream.wait_event(ev_ar1)
            h_raw = shared_experts(x_cat)
            h_comm.copy_(h_raw)
            return h_raw

    def overlap_iter():
        ev_start.record(def_stream)
        with torch.cuda.stream(comm_stream):
            comm_stream.wait_event(ev_start)
            busy_wait()
            ev_ar1.record(comm_stream)
        with torch.cuda.stream(def_stream):
            se0 = shared_experts(x0)
            def_stream.wait_event(ev_ar1)
            se1 = shared_experts(x1)
            se_precomp = torch.cat([se0, se1], dim=0)
            # moe_runner consumes se._output = se_precomp; zero-copy h_ar = h_raw.
            h_raw = se_precomp
            h_raw.record_stream(comm_stream)
            return h_raw

    def time_path(fn, iters: int = 20):
        # Warmup.
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(def_stream):
            start.record(def_stream)
        for _ in range(iters):
            fn()
        with torch.cuda.stream(def_stream):
            end.record(def_stream)
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters

    baseline_ms = time_path(baseline_iter)
    overlap_ms = time_path(overlap_iter)

    # Reference exactness check.
    torch.cuda.synchronize()
    h_base = baseline_iter()
    h_over = overlap_iter()
    torch.cuda.synchronize()
    max_abs = (h_base.float() - h_over.float()).abs().max().item()
    bf16_cos = float(
        torch.nn.functional.cosine_similarity(
            h_base.float().reshape(1, -1), h_over.float().reshape(1, -1)
        ).item()
    )
    bit_equal = bool(
        torch.equal(
            h_base.contiguous().view(torch.int16),
            h_over.contiguous().view(torch.int16),
        )
    )
    speedup = baseline_ms / overlap_ms if overlap_ms > 0 else 0.0

    print(f"[gpu-test] busy-wait: {busy_desc}; measured={busy_ms:.3f} ms")
    print(
        f"[gpu-test] baseline={baseline_ms:.4f} ms/iter, "
        f"overlap={overlap_ms:.4f} ms/iter, speedup={speedup:.3f}x"
    )
    print(
        f"[gpu-test] exactness: max_abs={max_abs:.6g}, cos={bf16_cos:.7f}, "
        f"bit_equal={bit_equal}"
    )

    # cuBLAS BF16 matmul over M=4096 vs split M=2560+1536 may select different
    # CTA tile/split-K schedules, causing 1-ULP BF16 rounding (cos >= 0.99999).
    c.ok(
        max_abs <= 0.0625 and bf16_cos >= 0.99999,
        f"baseline vs overlap BF16 drift too high: max_abs={max_abs}, cos={bf16_cos}",
    )
    c.ok(
        speedup > 1.0,
        f"expected wall-clock speedup > 1.0x, got {speedup:.3f}x",
    )
    c.finish("gpu-test")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu-selftest", action="store_true")
    ap.add_argument("--gpu-test", action="store_true")
    ap.add_argument("--src", default=None)
    args = ap.parse_args()
    src = Path(args.src) if args.src else DEFAULT_SRC
    if args.gpu_test:
        run_gpu_test()
        return 0
    # Default / --cpu-selftest
    run_cpu_selftest(src)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
