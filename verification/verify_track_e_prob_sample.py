#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track E verification & benchmark: Wave-2 `T > 0` TP-local probabilistic
sampling (`VLLM_OPT_TP_LOCAL_PROB_SAMPLE=1`) + chunked HierNv12 BF16 AllGather
(`VLLM_HIER_AG_CHUNKED=1`).

Two modes:

`--cpu-selftest` (CPU-only, no CUDA, no vLLM).  Runs on a laptop:

  1. **Patcher** -- `patch_track_e_prob_sample.py` against synthetic copies of
     `model_runner.py` / `cuda_communicator.py`: 1st pass applies both blocks,
     2nd pass is 0 edits, a stale block is upgraded in place, a missing anchor
     raises loudly, both files `py_compile`, the file mode is preserved, and the
     `_argtypes` table *inside* the injected loader is re-parsed out of the
     patched source and compared with `patch_track_e_prob_sample.ARG_TYPES`.
  2. **Guard logic** -- the injected `_try_tp_local_prob_sample` is executed
     against a mock `GPUModelRunner` + mock `hdlab` CDLL: every fail-closed
     branch (`VLLM_OPT_TP_LOCAL_PROB_SAMPLE=0`, `top_p != 1`, `top_k != V`,
     `min_p > 0`, `may_mask_logits`, logprobs, grammar, `draft_logits`,
     `use_block_verification`, `use_fp64_gumbel`, `T = -0.1`, `T = NaN`, ...)
     must return `None` **without calling a single kernel or collective**, and
     `T = 0.7 / 1.0 / [0.0, 1.0]` with `needs_logits_processing=True` must take
     the fast path in both non-spec and spec mode, hitting every kernel with the
     exact argument count and ctypes signature of `ARG_TYPES`.
  3. **Chunked AG math** -- the injected `all_gather` block against a mock
     `hostshm_comm` that emulates a 4-rank gather: `M = 65/128/129/192` with
     `chunk_rows = 64` must be bit-exact vs `torch.cat`, non-contiguous input
     must be handled, and `VLLM_HIER_AG_CHUNKED=0` / `dim=0` /
     `row_bytes % 16 != 0` / `nbytes > VLLM_HIER_AG_CHUNKED_MAX_BYTES` must all
     fall back to the pre-existing path.

4-GPU mode (`torchrun --nproc_per_node=4 opt20pct/verify_track_e_prob_sample.py`):

  * **Suite 1** non-spec Gumbel argmax: `T=0` exact vs full-vocab `argmax`,
    `T=0.7/1.0/mixed` cross-rank bit-exact + valid range (padded tail poisoned
    with `1e6` must never win), bf16/fp32/fp16 coverage, an 32768-draw
    statistical check (`V=128`) against `softmax(z/T)`, and a production-shaped
    `torch.int64` `idx_mapping` + permuted-slot-indirection pass (`max_slots=64`,
    `NaN`-poisoned temperature in every *unused* slot, slot 0 included, so an
    `int32` misread of the `int64` `idx_mapping` reads the poison).
  * **Suite 2** spec-decode Leviathan prob verify + resample: greedy reference
    match, cross-rank bit-exactness, accepted-prefix/rejected-slot contracts, a
    mixed batch (greedy + `0.7` + `1.0` + prefill + empty + `d_tok=-1` +
    all-`-inf`-but-one target), `torch.int64` idx / `torch.int64`
    `draft_sampled` / permuted-slot coverage (all slots `> 0`, `NaN` temperature
    poison, uniform `T=0/0.7/1.0` *and* per-request mixed temps), an exact
    8192-draw Leviathan distribution + acceptance-rate check (`V=64`, one-hot
    draft `q`), and a **genuinely** degenerate-residual resample: `M = 2` rows
    with `tau = 0 < num_draft = 1` (`is_bonus == False`, the only shape where
    the residual is evaluated at all), both rank 0 (`d = 4096`) and rank 3
    (`d = 100000`) shards, bf16 and fp32, asserting `best_v_res == -inf` on all
    four ranks *and* a two-finite-token positive control that must exclude `d`.
  * **Suite 3** chunked HierNv12 AllGather: `torch.equal` (`max_abs == 0.0`) vs
    `dist.all_gather` at `M = 6..192`, non-contiguous input, the unaligned-16B
    guard, CUDA-graph capture + 20 rolling replays, and a latency A/B (NCCL ring
    AG vs chunked host AG vs TP-local prob verify+resample).  The patched
    overlay is used or the run fails closed: there is no silent `_inline`
    fallback unless `--allow-inline-fallback` is passed explicitly.

Deadlock safety (4-GPU): every suite runs its `all_gather`s *before* any local
check can return, each case rendezvouses on a CPU (Gloo) barrier, per-suite
exceptions are recorded instead of aborting one rank, and the final failure
count is all-reduced over the Gloo group.

`sampled`/`sampled_out` are allocated **poisoned** before every kernel call with
a *rank-varying* invalid sentinel (`-10 - rank` for token ids, `999999 + rank`
for `num_sampled`/`rejected`, `NaN` for `t_lse`/`d_lse`), so an `int32` write
into the documented `int64` output, or any element the kernel never wrote,
shows up both locally and in the cross-rank comparison instead of silently
passing.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import ctypes
import io
import os
import shutil
import stat
import sys
import tempfile
import textwrap

import numpy as np
import torch

try:  # the CPU selftest never needs a backend, only the 4-GPU suites do
    import torch.distributed as dist
except Exception:  # pragma: no cover - torch built without distributed
    dist = None  # type: ignore[assignment]

_TORCH = torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import patch_track_e_prob_sample as P  # noqa: E402

V_FULL = 129280
D_SHARD = 32320
WIDTH = 6


# ===========================================================================
# 0. shared helpers
# ===========================================================================
_RESULTS: list[tuple[str, str, bool, str]] = []


def record(suite: str, case: str, ok: bool, detail: str = "") -> bool:
    _RESULTS.append((suite, case, bool(ok), detail))
    flag = "PASS" if ok else "FAIL"
    if _RANK == 0 or not ok:
        print(f"  [{flag}] {suite} :: {case}" + (f" -- {detail}" if detail else ""))
        sys.stdout.flush()
    return ok


def require(suite: str, case: str, fn, detail: str = "") -> bool:
    """Run `fn`, recording pass/fail from its return value or exception.

    In 4-GPU mode this also rendezvouses on a *CPU* (Gloo) barrier after every
    case, so a rank that bailed out of a case (local error or exception) can
    never drift into the next case's NCCL collectives while its peers are still
    finishing this one.
    """
    try:
        out = fn()
        if out is None:
            ok = record(suite, case, True, detail)
        elif isinstance(out, tuple):
            ok, msg = out
            ok = record(suite, case, ok, msg if msg else detail)
        else:
            ok = record(suite, case, bool(out), detail)
    except Exception as exc:  # noqa: BLE001 - a failing check is data, not a crash
        import traceback

        ok = record(
            suite,
            case,
            False,
            f"{type(exc).__name__}: {exc} | {traceback.format_exc(limit=3)}",
        )
    if _GLOO_GROUP is not None:
        dist.barrier(group=_GLOO_GROUP)
    return ok


@contextlib.contextmanager
def env(**kv):
    old = {k: os.environ.get(k) for k in kv}
    try:
        for k, v in kv.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class _OnceLogger:
    """`vllm.logger` stand-in: records `info_once`/`warning_once` deduped."""

    def __init__(self) -> None:
        self.lines: list[tuple[str, str]] = []
        self._seen: set[str] = set()

    def info(self, msg, *args):
        self.lines.append(("info", msg % args if args else msg))

    def warning(self, msg, *args):
        self.lines.append(("warn", msg % args if args else msg))

    def info_once(self, msg, *args):
        if msg in self._seen:
            return
        self._seen.add(msg)
        self.info(msg, *args)

    def warning_once(self, msg, *args):
        if msg in self._seen:
            return
        self._seen.add(msg)
        self.warning(msg, *args)

    def count(self, needle: str) -> int:
        return sum(1 for _lvl, line in self.lines if needle in line)


# ===========================================================================
# 1. CPU-only mock torch (`--cpu-selftest` instrumentation)
# ===========================================================================
_CT_DEVICE = torch.device("cuda", 0)


def _unwrap(x):
    return x._t if isinstance(x, _CT) else x


class _CT:
    """CPU-backed tensor façade that reports `is_cuda = True`.

    The injected fast path bails out on `not local_logits.is_cuda`, so a plain
    CPU tensor can never reach the kernel calls.  This façade keeps every
    arithmetic / copy / view on a real torch CPU tensor while pretending to be a
    CUDA tensor, which is what lets the whole method body run on a laptop.
    """

    __slots__ = ("_t", "is_cuda", "contig_calls", "ptr", "dev")

    def __init__(
        self,
        t,
        is_cuda: bool = True,
        ptr: int | None = None,
        device=None,
    ) -> None:
        self._t = t
        self.is_cuda = is_cuda
        self.contig_calls = 0
        self.ptr = ptr
        # Defaults to the device the fabricated kernels "run" on; a test can
        # hand in another device to exercise the foreign-buffer guards.
        self.dev = device if device is not None else _CT_DEVICE

    # -- shape / dtype ----------------------------------------------------
    @property
    def dtype(self):
        return self._t.dtype

    @property
    def device(self):
        return self.dev

    @property
    def shape(self):
        return self._t.shape

    def dim(self) -> int:
        return self._t.dim()

    def ndim(self) -> int:
        return self._t.dim()

    def numel(self) -> int:
        return self._t.numel()

    def size(self, *a):
        return self._t.size(*a) if a else self._t.shape

    def element_size(self) -> int:
        return self._t.element_size()

    def data_ptr(self) -> int:
        # Opaque, unique, and stable: kernels are mocked, so this only has to be
        # a distinct nonzero id per live tensor (mirrors a device address).
        # `ptr=` overrides it, which is what the AG alignment guard test uses.
        if self.ptr is not None:
            return self.ptr
        return id(self)

    def stride(self, i: int = 0) -> int:
        return self._t.stride(i)

    def is_contiguous(self) -> bool:
        return self._t.is_contiguous()

    # -- transforms -------------------------------------------------------
    def contiguous(self, *a, **k):
        self.contig_calls += 1
        t = self._t.contiguous()
        # A no-op `.contiguous()` keeps the same storage, hence the same pointer.
        ptr = self.ptr if t.data_ptr() == self._t.data_ptr() else None
        return _CT(t, self.is_cuda, ptr, device=self.dev)

    def view(self, *a):
        return _CT(self._t.view(*a), self.is_cuda, device=self.dev)

    def reshape(self, *a):
        return _CT(self._t.reshape(*a), self.is_cuda, device=self.dev)

    def movedim(self, a, b):
        return _CT(self._t.movedim(a, b), self.is_cuda, device=self.dev)

    def to(self, dtype=None, **k):
        return _CT(self._t.to(dtype), self.is_cuda, device=self.dev)

    def new_ones(self, n):
        return _CT(self._t.new_ones(n), self.is_cuda, device=self.dev)

    def copy_(self, other):
        self._t.copy_(_unwrap(other))
        return self

    def __getitem__(self, k):
        return _CT(self._t[_unwrap(k)], self.is_cuda, device=self.dev)


    def __len__(self) -> int:
        return len(self._t)

    def __repr__(self) -> str:
        return f"_CT(shape={tuple(self._t.shape)}, dtype={self._t.dtype})"


class _FakeCuda:
    class _Stream:
        cuda_stream = 0x7F0000

    def device(self, dev=None):
        return contextlib.nullcontext()

    def current_stream(self, dev=None):
        return self._Stream()

    def is_current_stream_capturing(self) -> bool:
        return False

    def set_device(self, *a, **k):
        pass

    def synchronize(self, *a, **k):
        pass


class _FakeTorch:
    """`torch` stand-in for `--cpu-selftest`: real dtypes, CPU tensors, fake CUDA."""

    def __init__(self) -> None:
        self.cuda = _FakeCuda()

    def __getattr__(self, name):
        return getattr(_TORCH, name)

    def empty(self, *shape, dtype=None, device=None, **kw):
        return _CT(_TORCH.empty(*shape, dtype=dtype or _TORCH.float32))

    def zeros(self, *shape, dtype=None, device=None, **kw):
        return _CT(_TORCH.zeros(*shape, dtype=dtype or _TORCH.float32))

    def full(self, shape, fill_value, dtype=None, device=None, **kw):
        return _CT(
            _TORCH.full(shape, fill_value, dtype=dtype or _TORCH.float32)
        )


@contextlib.contextmanager
def fake_torch_modules(stubs: dict[str, object] | None = None):
    """Temporarily publish `_FakeTorch` (and vLLM stub modules) as `sys.modules`.

    Restores every touched entry afterwards, so the real `torch` is intact for
    the rest of the run.
    """
    pub: dict[str, object] = {"torch": _FakeTorch()}
    for dotted, mod in (stubs or {}).items():
        parts = dotted.split(".")
        for i in range(1, len(parts) + 1):
            pub.setdefault(".".join(parts[:i]), mod if i == len(parts) else _Blank())
            if i == len(parts):
                pub[dotted] = mod
    old = {k: sys.modules.get(k) for k in pub}
    try:
        sys.modules.update(pub)
        yield sys.modules["torch"]
    finally:
        for k, v in old.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


class _Blank:
    """Empty placeholder for synthetic parent packages (`vllm`, `vllm.models`)."""


# ===========================================================================
# 2. synthetic fixtures (embedded: the real overlays live on the 4-GPU box)
# ===========================================================================
FIXTURE_MODEL_RUNNER = '''#!/usr/bin/env python3
"""Synthetic minimal `vllm/v1/worker/gpu/model_runner.py` (Track E selftest)."""

import os

import numpy as np
import torch

LOG_LINES = []


class _OnceLogger:
    def __init__(self):
        self._seen = set()

    def _emit(self, level, msg, *args):
        LOG_LINES.append((level, msg % args if args else msg))

    def info(self, msg, *args):
        self._emit("info", msg, *args)

    def warning(self, msg, *args):
        self._emit("warn", msg, *args)

    def info_once(self, msg, *args):
        if msg in self._seen:
            return
        self._seen.add(msg)
        self._emit("info", msg, *args)

    def warning_once(self, msg, *args):
        if msg in self._seen:
            return
        self._seen.add(msg)
        self._emit("warn", msg, *args)


logger = _OnceLogger()


class SamplerOutput:
    def __init__(self, sampled_token_ids=None, logprobs_tensors=None, num_nans=None,
                 num_sampled=None, num_rejected=None, sampling_mask_tensors=None):
        self.sampled_token_ids = sampled_token_ids
        self.logprobs_tensors = logprobs_tensors
        self.num_nans = num_nans
        self.num_sampled = num_sampled
        self.num_rejected = num_rejected
        self.sampling_mask_tensors = sampling_mask_tensors


class GPUModelRunner:
    def _try_tp_local_greedy_sample(self, hidden_states, input_batch, grammar_output):
        return None

    def sample(self, hidden_states, input_batch, grammar_output):
        fast_greedy = self._try_tp_local_greedy_sample(
            hidden_states, input_batch, grammar_output
        )
        if fast_greedy is not None:
            return fast_greedy
        return None
'''

FIXTURE_COMMUNICATOR = '''#!/usr/bin/env python3
"""Synthetic minimal fork `cuda_communicator.py` (Track E selftest)."""

import os

import torch

LOG_LINES = []


class _OnceLogger:
    def __init__(self):
        self._seen = set()

    def _emit(self, level, msg, *args):
        LOG_LINES.append((level, msg % args if args else msg))

    def info(self, msg, *args):
        self._emit("info", msg, *args)

    def warning(self, msg, *args):
        self._emit("warn", msg, *args)

    def info_once(self, msg, *args):
        if msg in self._seen:
            return
        self._seen.add(msg)
        self._emit("info", msg, *args)

    def warning_once(self, msg, *args):
        if msg in self._seen:
            return
        self._seen.add(msg)
        self._emit("warn", msg, *args)


logger = _OnceLogger()


class _SynthCommBase:
    """Upstream `CudaCommunicator` stand-in; records fallback dispatches."""

    fallback_calls = 0

    def all_gather(self, input_, dim: int = -1):
        _SynthCommBase.fallback_calls += 1
        return input_


class Sm80CudaCommunicator(_SynthCommBase):
    def __init__(self, hostshm_comm=None, world_size: int = 4):
        self.hostshm_comm = hostshm_comm
        self.world_size = world_size

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        hostshm_comm = self.hostshm_comm
        if hostshm_comm is not None and hostshm_comm.should_host_ag(input_):
            if dim < 0:
                dim += input_.dim()
            input_size = input_.size()
            out = hostshm_comm.host_all_gather(input_)
            if dim != 0:
                out = out.movedim(0, dim)
            return out.reshape(
                input_size[:dim]
                + (self.world_size * input_size[dim],)
                + input_size[dim + 1 :]
            )
        return super().all_gather(input_, dim)
'''


# ===========================================================================
# 3. `--cpu-selftest`: patcher behaviour
# ===========================================================================
_CT_NAMES = {
    "c_void_p": ctypes.c_void_p,
    "c_int": ctypes.c_int,
    "c_int64": ctypes.c_int64,
}


def _parse_injected_argtypes(src: str) -> dict[str, tuple]:
    """Re-parse `_argtypes = {...}` out of the injected loader (ctypes attr names)."""
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(getattr(t, "id", None) == "_argtypes" for t in node.targets):
            continue
        assert isinstance(node.value, ast.Dict), "injected _argtypes is not a literal"
        out: dict[str, tuple] = {}
        for k, v in zip(node.value.keys, node.value.values):
            assert isinstance(k, ast.Constant) and isinstance(k.value, str)
            names = []
            for elt in v.elts:
                assert isinstance(elt, ast.Attribute), ast.dump(elt)
                names.append(elt.attr)
            out[k.value] = tuple(names)
        return out
    raise AssertionError("no `_argtypes = {...}` found in the injected loader")


def _selftest_patcher(td: str) -> None:
    suite = "patch"
    ovl = os.path.join(td, "overlays")
    os.makedirs(ovl, exist_ok=True)
    mr = os.path.join(ovl, "model_runner.py")
    cc = os.path.join(ovl, "cuda_communicator.py")
    with open(mr, "w", encoding="utf-8") as f:
        f.write(FIXTURE_MODEL_RUNNER)
    with open(cc, "w", encoding="utf-8") as f:
        f.write(FIXTURE_COMMUNICATOR)
    os.chmod(mr, 0o640)
    os.chmod(cc, 0o604)
    mode_mr = stat.S_IMODE(os.stat(mr).st_mode)
    mode_cc = stat.S_IMODE(os.stat(cc).st_mode)

    # -- pass 1: both blocks applied ---------------------------------------
    def _first_pass():
        a = P.patch_model_runner(mr)
        b = P.patch_cuda_communicator(cc)
        src_mr = open(mr, encoding="utf-8").read()
        src_cc = open(cc, encoding="utf-8").read()
        assert a == 1 and b == 1, f"patched flags model_runner={a} cc={b}"
        for mark in (P.BEGIN_METHODS, P.END_METHODS, P.BEGIN_CALL, P.END_CALL):
            assert mark in src_mr, f"missing {mark}"
        assert src_cc.count(P.BEGIN_AG) == 1 and src_cc.count(P.END_AG) == 1
        # The call site must sit *after* the greedy early return.
        i_greedy = src_mr.index("return fast_greedy")
        i_prob = src_mr.index(P.BEGIN_CALL)
        i_method = src_mr.index(P.BEGIN_METHODS)
        i_greedy_def = src_mr.index("def _try_tp_local_greedy_sample")
        assert i_greedy < i_prob, "prob call block must follow the greedy call"
        assert i_method < i_greedy_def, "methods must precede the greedy method"

    require(suite, "pass1 applies both overlay blocks", _first_pass)

    # -- pass 2: 0 edits ---------------------------------------------------
    def _second_pass():
        a = P.patch_model_runner(mr)
        b = P.patch_cuda_communicator(cc)
        assert a == 0 and b == 0, f"rerun not idempotent ({a}, {b})"
        src = open(mr, encoding="utf-8").read()
        assert src.count(P.BEGIN_METHODS) == 1, "duplicated methods block"
        assert src.count(P.BEGIN_CALL) == 1, "duplicated call block"

    require(suite, "pass2 is a 0-edit no-op", _second_pass)

    # -- upgrade: a stale block is replaced in place -----------------------
    def _upgrade():
        src = open(cc, encoding="utf-8").read()
        stale = src.replace(
            'os.environ.get("VLLM_HIER_AG_CHUNKED", "0") == "1"',
            'os.environ.get("VLLM_HIER_AG_CHUNKED", "0") == "1"  # stale rev',
            1,
        )
        assert stale != src
        with open(cc, "w", encoding="utf-8") as f:
            f.write(stale)
        n = P.patch_cuda_communicator(cc)
        out = open(cc, encoding="utf-8").read()
        assert n == 1, f"upgrade reported {n} edits"
        assert "stale rev" not in out, "upgrade left the stale block behind"
        assert out.count(P.BEGIN_AG) == 1 and out.count(P.END_AG) == 1
        assert P.patch_cuda_communicator(cc) == 0, "post-upgrade rerun not a no-op"

    require(suite, "stale marker block upgraded in place", _upgrade)

    # -- upgrade: the methods block must not accumulate blank lines --------
    def _upgrade_methods():
        src = open(mr, encoding="utf-8").read()
        stale = src.replace(
            '"VLLM_OPT_TP_LOCAL_PROB_SAMPLE", "0"',
            '"VLLM_OPT_TP_LOCAL_PROB_SAMPLE", "0"  # stale rev',
            1,
        )
        assert stale != src
        with open(mr, "w", encoding="utf-8") as f:
            f.write(stale)
        n = P.patch_model_runner(mr)
        out = open(mr, encoding="utf-8").read()
        assert n == 1, f"methods upgrade reported {n} edits"
        assert "stale rev" not in out, "methods upgrade left the stale block behind"
        tail = out.split(P.END_METHODS, 1)[1]
        assert tail.startswith("\n\n    def _try_tp_local_greedy_sample("), (
            f"blank-line drift after the methods block: {tail[:40]!r}"
        )
        assert P.patch_model_runner(mr) == 0, "methods rerun after upgrade not a no-op"

    require(suite, "methods block upgraded, no blank-line drift", _upgrade_methods)

    # -- py_compile + mode preserved --------------------------------------
    def _compile_and_mode():
        import py_compile

        for path in (mr, cc):
            py_compile.compile(path, cfile=path + ".chk.pyc", doraise=True)
            os.unlink(path + ".chk.pyc")
        assert stat.S_IMODE(os.stat(mr).st_mode) == mode_mr, "model_runner mode lost"
        assert stat.S_IMODE(os.stat(cc).st_mode) == mode_cc, "communicator mode lost"

    require(suite, "py_compile clean, file mode preserved", _compile_and_mode)

    # -- injected _argtypes == exported ARG_TYPES -------------------------
    def _argtypes_agree():
        parsed = _parse_injected_argtypes(open(mr, encoding="utf-8").read())
        assert set(parsed) == set(P.ARG_TYPES), (
            f"symbol set mismatch: {sorted(set(parsed) ^ set(P.ARG_TYPES))}"
        )
        for name, spec in ARG_TYPES_EXPECTED.items():
            assert len(parsed[name]) == len(spec), (
                f"{name}: injected declares {len(parsed[name])} args, spec says {len(spec)}"
            )
            want = tuple(_CT_NAMES[n] for n in parsed[name])
            got = tuple(P.ARG_TYPES[name])
            assert want == got, f"{name}: injected {parsed[name]} != exported {got}"
            for a, b in zip(parsed[name], spec):
                assert a == b, f"{name}: injected ctypes {a} != spec {b}"
        return True

    require(suite, "injected argtypes match ARG_TYPES + spec", _argtypes_agree)

    # -- missing anchor raises loudly -------------------------------------
    def _anchor_fail():
        bad = os.path.join(td, "bad_model_runner.py")
        with open(bad, "w", encoding="utf-8") as f:
            f.write("class GPUModelRunner:\n    def sample(self):\n        return 1\n")
        before = open(bad, encoding="utf-8").read()
        try:
            P.patch_model_runner(bad)
        except RuntimeError as exc:
            assert "anchor" in str(exc), str(exc)
        else:
            raise AssertionError("patcher did not raise on a missing anchor")
        assert open(bad, encoding="utf-8").read() == before, "file mutated on failure"

    require(suite, "missing anchor raises RuntimeError, file untouched", _anchor_fail)

    # -- half-present marker pair raises ----------------------------------
    def _half_marker():
        half = os.path.join(td, "half_cc.py")
        with open(half, "w", encoding="utf-8") as f:
            f.write(FIXTURE_COMMUNICATOR + "\n" + P.BEGIN_AG + "\n")
        try:
            P.patch_cuda_communicator(half)
        except RuntimeError as exc:
            assert "half-present" in str(exc), str(exc)
        else:
            raise AssertionError("patcher accepted a half-present marker pair")

    require(suite, "half-present marker pair raises", _half_marker)

    # -- duplicate marker pair raises -------------------------------------
    def _duplicate_marker():
        dup = os.path.join(td, "dup_cc.py")
        src = open(cc, encoding="utf-8").read()
        block = src[src.index(P.BEGIN_AG) : src.index(P.END_AG) + len(P.END_AG)]
        with open(dup, "w", encoding="utf-8") as f:
            f.write(src + "\n" + block + "\n")
        before = open(dup, encoding="utf-8").read()
        try:
            P.patch_cuda_communicator(dup)
        except RuntimeError as exc:
            assert "duplicate" in str(exc), str(exc)
        else:
            raise AssertionError("patcher accepted duplicated marker blocks")
        assert open(dup, encoding="utf-8").read() == before, "file mutated on failure"
        return True, "2x markers -> RuntimeError, file untouched"

    require(suite, "duplicate marker blocks raise", _duplicate_marker)

    # -- missing target file -> non-zero exit code ------------------------
    def _missing_cli():
        empty = os.path.join(td, "empty_overlays")
        os.makedirs(empty, exist_ok=True)
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = P.main(["--overlays-dir", empty])
        if rc != 1:
            return False, f"main() returned {rc} for a missing target"
        if "[ERROR]" not in buf.getvalue():
            return False, "main() did not print [ERROR]"
        part = os.path.join(td, "part_overlays")
        os.makedirs(part, exist_ok=True)
        shutil.copyfile(cc, os.path.join(part, "cuda_communicator.py"))
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = P.main(["--overlays-dir", part])
        if rc != 1:
            return False, f"partially missing target returned {rc}"
        return True, "missing/partial targets -> exit code 1 + [ERROR]"

    require(suite, "missing target file returns exit code 1", _missing_cli)

    # -- P2-4: `--only all` is all-or-nothing ------------------------------
    def _only_all_atomic():
        # `model_runner.py` present, `cuda_communicator.py` missing: the CLI must
        # exit 1 *before* touching `model_runner.py`, not leave it half-patched.
        d = os.path.join(td, "atomic_overlays")
        os.makedirs(d, exist_ok=True)
        mrp = os.path.join(d, "model_runner.py")
        with open(mrp, "w", encoding="utf-8") as f:
            f.write(FIXTURE_MODEL_RUNNER)
        before = open(mrp, encoding="utf-8").read()
        mtime_before = os.stat(mrp).st_mtime_ns
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = P.main(["--overlays-dir", d])
        if rc != 1:
            return False, f"main() returned {rc} (expected 1)"
        if "cuda_communicator.py" not in buf.getvalue():
            return False, "[ERROR] did not name the missing cuda_communicator.py"
        after = open(mrp, encoding="utf-8").read()
        if after != before:
            return False, "model_runner.py was patched despite a missing target"
        if os.stat(mrp).st_mtime_ns != mtime_before:
            return False, "model_runner.py was rewritten despite a missing target"
        if P.BEGIN_METHODS in after:
            return False, "model_runner.py received the methods block anyway"
        return True, "missing cuda_communicator.py -> exit 1, model_runner.py untouched"

    require(suite, "--only all is atomic on a missing target", _only_all_atomic)

    # -- dry-run compiles the *candidate* text ----------------------------
    def _dry_run_syntax():
        dst = os.path.join(td, "dry_cc.py")
        with open(dst, "w", encoding="utf-8") as f:
            f.write(FIXTURE_COMMUNICATOR)
        before = open(dst, encoding="utf-8").read()
        real = P.AG_CHUNKED_BLOCK
        broken = P.AG_CHUNKED_BLOCK.replace(
            "                    inp = input_.contiguous()\n",
            "                    inp = input_.contiguous(\n",
            1,
        )
        assert broken != real, "failed to corrupt the AG block"
        P.AG_CHUNKED_BLOCK = broken
        try:
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    P.patch_cuda_communicator(dst, write=False)
            except SyntaxError:
                pass
            else:
                raise AssertionError("dry-run blessed a non-compiling block")
        finally:
            P.AG_CHUNKED_BLOCK = real
        if open(dst, encoding="utf-8").read() != before:
            return False, "dry-run mutated the file"
        with contextlib.redirect_stdout(io.StringIO()):
            n = P.patch_cuda_communicator(dst, write=False)
        if n != 1 or open(dst, encoding="utf-8").read() != before:
            return False, f"intact dry-run reported {n} edits / mutated the file"
        return True, "broken block -> SyntaxError, intact block dry-runs clean"

    require(suite, "dry-run syntax-checks the candidate text", _dry_run_syntax)

    # -- dry-run writes nothing -------------------------------------------
    def _dry_run():
        src = open(cc, encoding="utf-8").read()
        assert P.patch_cuda_communicator(cc, write=False) == 0
        assert open(cc, encoding="utf-8").read() == src

    require(suite, "dry-run leaves the file untouched", _dry_run)

    # -- real repo overlay, when present (fork comm anchor) ---------------
    def _real_overlay():
        src = os.path.join(REPO, "overlays", "sm80_communicator.py")
        if not os.path.isfile(src):
            return True
        dst = os.path.join(td, "real_cuda_communicator.py")
        shutil.copyfile(src, dst)
        assert P.patch_cuda_communicator(dst) == 1, "anchor missed the real fork file"
        out = open(dst, encoding="utf-8").read()
        assert P.BEGIN_AG in out and P.END_AG in out
        import py_compile

        py_compile.compile(dst, cfile=dst + ".chk.pyc", doraise=True)
        os.unlink(dst + ".chk.pyc")
        assert P.patch_cuda_communicator(dst) == 0, "real overlay rerun not a no-op"

    require(suite, "anchors hit the real fork cuda_communicator overlay", _real_overlay)

    # -- real repo model_runner: either applies or fails loudly -----------
    def _real_model_runner():
        src = os.path.join(REPO, "overlays", "gpu_v2_model_runner.py")
        if not os.path.isfile(src):
            return True
        dst = os.path.join(td, "real_model_runner.py")
        shutil.copyfile(src, dst)
        before = open(dst, encoding="utf-8").read()
        try:
            n = P.patch_model_runner(dst, write=False)
        except RuntimeError:
            assert open(dst, encoding="utf-8").read() == before
            return True
        # The Wave-1 greedy track is already in this overlay: must patch cleanly.
        assert n == 1, "model_runner patched but reported no edit"

    require(suite, "real model_runner applies or fails loudly", _real_model_runner)


# `argmax_sm80.cu` signatures (independent of the injected table) -- the
# selftest asserts the injected ctypes list, the exported ARG_TYPES and this
# spec all agree, so a typo in any one of them cannot slip through.
ARG_TYPES_EXPECTED = {
    "sm80_tp_local_gumbel_argmax_pack": (
        "c_void_p", "c_void_p", "c_void_p", "c_int64", "c_int64", "c_int",
        "c_void_p", "c_int", "c_void_p", "c_void_p", "c_void_p", "c_int",
        "c_int", "c_int64", "c_int", "c_int", "c_int", "c_int", "c_void_p",
    ),
    "sm80_tp_ag_reduce_argmax": (
        "c_void_p", "c_void_p", "c_int", "c_int", "c_void_p",
    ),
    "sm80_tp_prob_verify_pack": (
        "c_void_p", "c_int64", "c_int", "c_void_p", "c_int64", "c_int64",
        "c_int", "c_void_p", "c_int", "c_void_p", "c_void_p", "c_int",
        "c_void_p", "c_void_p", "c_void_p", "c_int", "c_int", "c_int",
        "c_int", "c_void_p",
    ),
    "sm80_tp_prob_verify_decide": (
        "c_void_p", "c_void_p", "c_int", "c_void_p", "c_void_p", "c_int",
        "c_void_p", "c_void_p", "c_void_p", "c_void_p", "c_void_p",
        "c_void_p", "c_void_p", "c_void_p", "c_void_p", "c_int", "c_int",
        "c_int", "c_void_p",
    ),
    "sm80_tp_prob_resample_pack": (
        "c_void_p", "c_int64", "c_int", "c_void_p", "c_int64", "c_int64",
        "c_int", "c_void_p", "c_int", "c_void_p", "c_void_p", "c_int",
        "c_void_p", "c_void_p", "c_void_p", "c_void_p", "c_void_p",
        "c_void_p", "c_void_p", "c_void_p", "c_int", "c_int", "c_int",
        "c_void_p",
    ),
    "sm80_tp_prob_resample_insert": (
        "c_void_p", "c_void_p", "c_void_p", "c_int", "c_int", "c_int",
        "c_void_p",
    ),
}


# ===========================================================================
# 4. `--cpu-selftest`: guard logic of `_try_tp_local_prob_sample`
# ===========================================================================
class _MockKernel:
    def __init__(self, name: str) -> None:
        self.name = name
        self.calls: list[tuple] = []

    def __call__(self, *args):
        self.calls.append(args)
        return 0


class _MockLib:
    def __init__(self) -> None:
        self.kernels = {
            name: _MockKernel(name) for name in ARG_TYPES_EXPECTED
        }

    def __getattr__(self, name):
        # Kernels are bound as real instance attributes by `_make_lib()`; a miss
        # is a symbol the `.so` does not export.
        raise AttributeError(name)

    @property
    def total_calls(self) -> int:
        return sum(len(k.calls) for k in self.kernels.values())

    def reset(self) -> None:
        for k in self.kernels.values():
            k.calls.clear()

    def calls(self, name: str) -> list[tuple]:
        return self.kernels[name].calls


def _make_lib():
    """A `_MockLib` exposing all six symbols (bound as attributes)."""
    lib = _MockLib()
    for name, kern in lib.kernels.items():
        object.__setattr__(lib, name, kern)
    return lib


class _StubAllGatherColumns:
    def __init__(self, tp: int = 4) -> None:
        self.tp = tp
        self.calls: list = []

    def __call__(self, pkt):
        self.calls.append(pkt)
        rows = pkt.shape[0]
        return _CT(_TORCH.zeros((rows, self.tp * pkt.shape[1]), dtype=_TORCH.float32))


class _StubNumSampled:
    def __init__(self) -> None:
        self.calls: list = []

    def __call__(self, num_sampled, seq_lens, cu_num_logits, idx_mapping, prefill_len):
        self.calls.append((num_sampled, seq_lens, cu_num_logits, idx_mapping, prefill_len))
        n = num_sampled.shape[0] if hasattr(num_sampled, "shape") else 1
        return (
            _CT(_TORCH.zeros((n,), dtype=_TORCH.int32)),
            _CT(_TORCH.zeros((n,), dtype=_TORCH.int32)),
        )


class _StubGatherDraft:
    def __init__(self, rows: int) -> None:
        self.rows = rows
        self.calls: list = []

    def __call__(self, input_ids, positions, logits_indices, expanded_idx, expanded_local_pos, prefill_len):
        self.calls.append((input_ids, positions, logits_indices, expanded_idx,
                           expanded_local_pos, prefill_len))
        return (
            _CT(_TORCH.zeros((self.rows,), dtype=_TORCH.int32)),
            _CT(_TORCH.arange(self.rows, dtype=_TORCH.int64)),
        )


class _Arr:
    """`sampling_states.<field>` stand-in: `.np` for guards, `.gpu` for kernels."""

    def __init__(
        self,
        np_arr,
        gpu_dtype=None,
        contiguous: bool = True,
        is_cuda: bool = True,
        device=None,
    ) -> None:
        self.np = np_arr
        dt = gpu_dtype or (
            _TORCH.int64 if np_arr.dtype.kind in "iu" and np_arr.dtype.itemsize > 4
            else _TORCH.float32 if np_arr.dtype.kind == "f" else _TORCH.int32
        )
        if contiguous:
            self.gpu = _CT(
                _TORCH.zeros((max(1, np_arr.shape[0]),), dtype=dt),
                is_cuda=is_cuda,
                device=device,
            )
        else:  # non-contiguous: a transposed 2-D view with stride != 1
            self.gpu = _CT(
                _TORCH.zeros((2, max(1, np_arr.shape[0])), dtype=dt).t(),
                is_cuda=is_cuda,
                device=device,
            )


class _SamplingStates:
    def __init__(self, n: int, temp, vocab_size: int, top_p, top_k, min_p) -> None:
        def scalar(v):
            return _Arr(np.full((n,), v, dtype=np.float32))

        temps = np.asarray(temp, dtype=np.float32)
        if temps.size < n:  # cycle the pattern up to `n` requests
            temps = np.resize(temps, n)
        self.temperature = _Arr(temps[:n])
        self.seeds = _Arr(np.arange(n, dtype=np.int64) + 1234)
        self.top_p = _Arr(np.full((n,), float(top_p), dtype=np.float32))
        # `top_k` is the *vocab size* when disabled; the guard compares against
        # `self.vocab_size`, so both fields must agree for the fast path.
        self.top_k = _Arr(np.full((n,), int(top_k), dtype=np.int32))
        self.min_p = _Arr(np.full((n,), float(min_p), dtype=np.float32))
        self.vocab_size = vocab_size


class _Case:
    """One `_try_tp_local_prob_sample` scenario on the mock runner."""

    def __init__(
        self,
        ns,
        *,
        spec: bool = False,
        rows: int = 3,
        num_reqs: int = 3,
        width: int = WIDTH,
        shard_cols: int = 64,
        tp: int = 4,
        org_vocab: int = 250,
        padded_start: int = 0,
        num_org_elements: int | None = None,
        temps=(0.7,),
        top_p=1.0,
        top_k=None,
        min_p=0.0,
        may_mask=False,
        logprobs_dims=None,
        enabled: bool = True,
        lib: object = "auto",
        temp_dtype=None,
        seed_dtype=None,
        contiguous: bool = True,
        dtype_code=None,
        idx_i64: bool = False,
        idx_slots=None,
        max_slots: int | None = None,
        logits_cols: int | None = None,
        temp_is_cuda: bool = True,
        num_added: int = 0,
        num_added_padded: int | None = None,
        org_start: int | None = None,
    ) -> None:
        self.ns = ns
        self.spec = spec
        self.rows = rows
        self.num_reqs = num_reqs
        self.width = width
        self.shard_cols = shard_cols
        self.tp = tp
        self.temps = list(temps)
        self.enabled = enabled
        self.env = {"VLLM_OPT_TP_LOCAL_PROB_SAMPLE": "1" if enabled else "0"}
        self.lib = _make_lib() if lib == "auto" else lib
        self.idx_i64 = bool(idx_i64)
        self.idx_slots = list(idx_slots) if idx_slots is not None else None
        if self.idx_slots is not None and len(self.idx_slots) != num_reqs:
            raise AssertionError("idx_slots needs exactly one slot per request")
        self.nslots = int(
            max_slots
            or (max(self.idx_slots) + 1 if self.idx_slots is not None else num_reqs)
        )
        self.logits_cols = logits_cols
        self.log = ns["logger"]
        if not hasattr(self.log, "lines"):
            # The fixture logger records into a module-global `LOG_LINES` list.
            self.log.lines = ns["LOG_LINES"]
        self.log.lines.clear()
        self.log._seen.clear()

        # -- model --------------------------------------------------------
        rng = np.random.default_rng(7)
        width_cols = shard_cols if logits_cols is None else int(logits_cols)
        self._logits_np = rng.standard_normal((rows, width_cols)).astype(np.float32)
        dt = _TORCH.bfloat16 if dtype_code is None else (
            _TORCH.float32 if dtype_code == 0 else _TORCH.float16
        )
        if contiguous:
            self.logits = _CT(_TORCH.from_numpy(self._logits_np).to(dt))
        else:
            # shape (rows, shard_cols) with stride(1) = rows != 1.
            self.logits = _CT(_TORCH.from_numpy(self._logits_np).to(dt).t().contiguous().t())
        self.logits_calls = 0

        class _ComputeLocal:
            """Callable `compute_logits_local` (plain object, not a bound method)."""

            def __call__(_self, sample_hidden_states):
                self.logits_calls += 1
                return self.logits

        compute_logits_local = _ComputeLocal()

        lm_head = type("LMHead", (), {})()
        lm_head.tp_size = tp
        lm_head.num_embeddings_per_partition = shard_cols
        lm_head.shard_indices = type(
            "Shard",
            (),
            {
                "padded_org_vocab_start_index": padded_start,
                # `org_vocab_start_index` normally equals the padded start; a test
                # may skew it to model a re-padded shard layout.
                "org_vocab_start_index": (
                    padded_start if org_start is None else int(org_start)
                ),
                "num_added_elements": num_added,
                "num_added_elements_padded": (
                    num_added
                    if num_added_padded is None
                    else int(num_added_padded)
                ),
                "num_org_elements": (
                    num_org_elements if num_org_elements is not None else shard_cols
                ),
            },
        )()
        lp = type("LogitsProc", (), {})()
        lp.use_all_gather = True
        lp.logits_as_input = False
        lp.soft_cap = None
        lp.scale = 1.0
        lp.org_vocab_size = org_vocab
        self.lm_head = lm_head
        self.lp = lp
        self.lm_model = type("LMModel", (), {})()
        self.lm_model.yoco_prefill_only = False
        self.lm_model.compute_logits_local = compute_logits_local
        self.lm_model.lm_head = lm_head
        self.lm_model.logits_processor = lp
        # P1-4: both `DeepseekV41ForCausalLM` (VLM wrapper, which also exposes
        # `language_model`) and `DeepseekV41LLMForCausalLM` carry
        # `compute_logits_local` on the *outer* model, so the fixture must too --
        # that is the object the patched code calls.
        self.model = type(
            "Model",
            (),
            {
                "language_model": self.lm_model,
                "compute_logits_local": compute_logits_local,
            },
        )()

        # -- sampler ------------------------------------------------------
        ss_n = max(num_reqs, len(self.temps), self.nslots)
        self.ss = _SamplingStates(
            ss_n,
            self.temps,
            vocab_size=int(org_vocab),
            top_p=top_p,
            top_k=float(org_vocab) if top_k is None else float(top_k),
            min_p=min_p,
        )
        if self.idx_slots is not None:
            # Production layout: `max_slots` rows of `temperature`/`seeds` with
            # only the request's slot live and -999.0 / -7 poison elsewhere, so
            # an index that is off by `slot` reads garbage instead of passing.
            n = self.ss.temperature.np.shape[0]
            temp_arr = np.full((n,), -999.0, dtype=np.float32)
            seed_arr = np.full((n,), -7, dtype=np.int64)
            for i, slot in enumerate(self.idx_slots):
                temp_arr[slot] = self.temps[i % len(self.temps)]
                seed_arr[slot] = 1234 + i
            self.ss.temperature = _Arr(temp_arr)
            self.ss.seeds = _Arr(seed_arr)
        if temp_dtype is not None or not temp_is_cuda:
            self.ss.temperature = _Arr(
                self.ss.temperature.np,
                gpu_dtype=temp_dtype,
                is_cuda=temp_is_cuda,
            )
        if seed_dtype is not None:
            self.ss.seeds = _Arr(self.ss.seeds.np, gpu_dtype=seed_dtype)
        self.sampler = type("Sampler", (), {})()
        self.sampler.compute_nans = False
        self.sampler.return_sampling_mask = False
        self.sampler.trace_replay_state = None
        self.sampler.use_fp64_gumbel = False
        self.sampler.needs_logits_processing = True  # T != 1.0 sets this!
        self.sampler.sampling_states = self.ss
        self.sampler.may_mask_logits = np.full(
            (self.ss.temperature.np.shape[0],), bool(may_mask), dtype=bool
        )
        self.sampler.get_logprobs_dims = lambda idx: logprobs_dims
        self.sampler.req_states = type(
            "ReqStates",
            (),
            {"prefill_len": type("P", (), {"gpu": _CT(_TORCH.zeros((4,), dtype=_TORCH.int32))})()},
        )()

        # -- runner -------------------------------------------------------
        self.runner = ns["GPUModelRunner"]()
        self.runner.batch_sharder = None
        self.runner.masked_token_ids = None
        self.runner.sampler = self.sampler
        self.runner.model = self.model
        self.runner.device = _CT_DEVICE
        self.runner.rejection_sampler = None
        self.runner.speculator = None
        self.runner.vllm_config = type("VllmConfig", (), {"watermark_config": None})()
        self.runner.lora_config = None
        self.runner.decode_query_len = 1
        self.runner.model_state = type(
            "ModelState", (), {"num_new_sampled_tokens_per_step": 1}
        )()
        if spec:
            rs = type("RejectionSampler", (), {})()
            rs.use_block_verification = False
            rs.watermark_key = None
            rs.synthetic_conditional_rates = None
            rs.fly_window_size = 0
            rs.num_speculative_steps = width - 1
            self.runner.rejection_sampler = rs
            self.runner.speculator = type("Spec", (), {"draft_logits": None})()

        # -- input batch --------------------------------------------------
        slots = (
            list(self.idx_slots)
            if self.idx_slots is not None
            else list(range(num_reqs))
        )
        idx_dtype = _TORCH.int64 if idx_i64 else _TORCH.int32
        idx_gpu = _CT(_TORCH.tensor(slots, dtype=idx_dtype))
        ib = type("InputBatch", (), {})()
        ib.num_reqs = num_reqs
        ib.num_draft_tokens = width - 1 if spec else 0
        ib.logits_indices = _CT(_TORCH.arange(rows, dtype=_TORCH.int64))
        ib.idx_mapping_np = np.asarray(slots, dtype=np.int64)
        ib.expanded_idx_mapping = idx_gpu
        ib.idx_mapping = idx_gpu
        ib.positions = _CT(_TORCH.arange(rows, dtype=_TORCH.int64))
        ib.seq_lens = _CT(_TORCH.full((num_reqs,), 8, dtype=_TORCH.int32))
        ib.cu_num_logits = _CT(
            _TORCH.arange(num_reqs + 1, dtype=_TORCH.int32)
            * max(1, width if spec else 1)
        )
        ib.cu_num_logits_np = np.arange(num_reqs + 1, dtype=np.int64) * (
            width if spec else 1
        )
        ib.input_ids = _CT(_TORCH.zeros((rows,), dtype=_TORCH.int32))
        ib.expanded_local_pos = _CT(_TORCH.zeros((rows,), dtype=_TORCH.int32))
        self.input_batch = ib
        self.hidden_states = _CT(
            _TORCH.zeros((rows, 8), dtype=_TORCH.bfloat16)
        )

        self.ag = _StubAllGatherColumns(tp)
        self.nsr = _StubNumSampled()
        self.gds = _StubGatherDraft(rows)

    # -- stubs ------------------------------------------------------------
    def stubs(self) -> dict:
        cols = type("ColumnsMod", (), {})()
        cols.all_gather_columns = self.ag
        ibm = type("InputBatchMod", (), {})()
        ibm.get_num_sampled_and_rejected = self.nsr
        rs = type("RejMod", (), {})()
        rs.gather_draft_sampled = self.gds
        return {
            "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.columns": cols,
            "vllm.v1.worker.gpu.input_batch": ibm,
            "vllm.v1.worker.gpu.spec_decode.rejection_sampler": rs,
        }

    def call(self):
        with env(**self.env), fake_torch_modules(self.stubs()):
            return self.runner._try_tp_local_prob_sample(
                self.hidden_states, self.input_batch, self._grammar
            )

    _grammar = None

    def grammar(self, value):
        self._grammar = value
        return self

    # -- assertions -------------------------------------------------------
    def expect_none(self, max_gemm: int = 0) -> tuple[bool, str]:
        out = self.call()
        if out is not None:
            return False, f"fast path taken (expected None), got {type(out)}"
        if self.lib is not None and hasattr(self.lib, "total_calls"):
            n = self.lib.total_calls
            if n:
                return False, f"{n} kernel call(s) before an early return"
        if self.ag.calls:
            return False, f"{len(self.ag.calls)} collective(s) before an early return"
        if self.logits_calls > max_gemm:
            return False, (
                f"compute_logits_local ran {self.logits_calls}x "
                f"(allowed {max_gemm})"
            )
        return True, (
            "fail-closed, 0 kernel / 0 collective / "
            f"{self.logits_calls} GEMM"
        )

    def expect_raise(self, exc_type=RuntimeError) -> tuple[bool, str]:
        try:
            out = self.call()
        except exc_type as exc:  # noqa: BLE001 - the raise *is* the contract
            return True, f"raised {type(exc).__name__}: {str(exc)[:90]}"
        return False, f"no {exc_type.__name__} raised (got {out!r})"

    def expect_fast(self) -> tuple[bool, str]:
        out = self.call()
        if out is None:
            why = self.log.lines[-1] if self.log.lines else "no log"
            return False, f"fell back (log={why})"
        snout, num_s, num_r = out
        if len(out) != 3:
            return False, f"expected a 3-tuple, got {len(out)}"
        if snout.sampled_token_ids is None or snout.logprobs_tensors is not None:
            return False, "SamplerOutput fields wrong"
        if snout.num_sampled is not num_s or snout.num_rejected is not num_r:
            return False, "SamplerOutput num_sampled/num_rejected not propagated"

        expect = ARG_TYPES_EXPECTED
        detail = []
        if not self.spec:
            self._check("sm80_tp_local_gumbel_argmax_pack", expect, 1)
            self._check("sm80_tp_ag_reduce_argmax", expect, 1)
            if len(self.ag.calls) != 1:
                return False, f"expected 1 AG for the prob packet, got {len(self.ag.calls)}"
            pkt = self.ag.calls[0]
            if pkt.shape != (self.rows, 4) or pkt.dtype != _TORCH.float32:
                return False, f"packet shape/dtype {pkt.shape} {pkt.dtype}"
            if len(self.nsr.calls) != 1:
                return False, "get_num_sampled_and_rejected not called once"
            first = self.nsr.calls[0][0]
            if not _TORCH.equal(first._t, _TORCH.ones(self.num_reqs, dtype=_TORCH.int32)):
                return False, "non-spec first arg must be seq_lens.new_ones(num_reqs)"
            detail.append("pack+ag_reduce+nsr")
        else:
            self._check("sm80_tp_prob_verify_pack", expect, 1)
            self._check("sm80_tp_prob_verify_decide", expect, 1)
            self._check("sm80_tp_prob_resample_pack", expect, 1)
            self._check("sm80_tp_prob_resample_insert", expect, 1)
            if len(self.ag.calls) != 2:
                return False, f"expected 2 AGs (verify+resample), got {len(self.ag.calls)}"
            shapes = [tuple(c.shape) for c in self.ag.calls]
            if shapes[0] != (self.rows, 4):
                return False, f"verify packet shape {shapes[0]}"
            if shapes[1] != (self.num_reqs, 4):
                return False, f"resample packet shape {shapes[1]}"
            detail.append("verify_pack+decide+resample_pack+insert")
        # exact per-kernel scalars
        vc = self.pack_scalars()
        if vc is not None:
            ok, msg = vc
            if not ok:
                return False, msg
            detail.append(msg)
        if snout.sampled_token_ids.shape[0] != (
            self.rows if not self.spec else self.num_reqs
        ):
            return False, f"sampled rows {snout.sampled_token_ids.shape[0]}"
        return True, ", ".join(detail)

    def _check(self, name: str, expect: dict, count: int) -> None:
        calls = self.lib.calls(name)
        assert len(calls) == count, f"{name}: {len(calls)} calls, expected {count}"
        want = expect[name]
        for args in calls:
            assert len(args) == len(want), (
                f"{name}: {len(args)} args, expected {len(want)}"
            )
            for i, (a, t) in enumerate(zip(args, want)):
                if t == "c_void_p":
                    # `data_ptr()` values are plain ints (a real ctypes function
                    # would coerce them); optional args are passed as `None`.
                    assert a is None or isinstance(a, ctypes.c_void_p) or (
                        isinstance(a, int) and not isinstance(a, bool) and a > 0
                    ), (
                        f"{name}[{i}]: {type(a).__name__}={a!r}, expected c_void_p"
                    )
                else:
                    assert isinstance(a, int) and not isinstance(a, bool), (
                        f"{name}[{i}]: {type(a).__name__}, expected {t}"
                    )

    def pack_scalars(self):
        lat = self.lm_head.shard_indices
        off = lat.padded_org_vocab_start_index
        valid = min(int(lat.num_org_elements), max(0, self.lp.org_vocab_size - off))
        dtype_code = {_TORCH.float32: 0, _TORCH.bfloat16: 1, _TORCH.float16: 2}[
            self.logits.dtype
        ]
        row_bytes = (
            self.shard_cols if self.logits.stride(1) != 1 else self.logits.stride(0)
        ) * self.logits.element_size()
        if not self.spec:
            a = self.lib.calls("sm80_tp_local_gumbel_argmax_pack")[0]
            exp = {
                11: self.rows, 12: valid, 13: row_bytes, 14: off,
                15: dtype_code, 16: 0, 17: 1,
            }
            label = "non-spec scalars"
            red = self.lib.calls("sm80_tp_ag_reduce_argmax")[0]
            assert red[2] == self.rows and red[3] == self.tp, f"ag_reduce scalars {red}"
        else:
            a = self.lib.calls("sm80_tp_prob_verify_pack")[0]
            exp = {
                1: row_bytes, 2: dtype_code, 8: 1, 15: self.rows,
                16: self.num_reqs, 17: valid, 18: off,
            }
            label = "spec scalars"
            dec = self.lib.calls("sm80_tp_prob_verify_decide")[0]
            assert dec[15] == self.num_reqs and dec[16] == self.tp
            assert dec[17] == self.width, f"decide width {dec[17]}"
            ins = self.lib.calls("sm80_tp_prob_resample_insert")[0]
            assert ins[3] == self.num_reqs and ins[4] == self.tp and ins[5] == self.width
            rpk = self.lib.calls("sm80_tp_prob_resample_pack")[0]
            assert rpk[20] == self.num_reqs and rpk[21] == valid and rpk[22] == off
        for idx, want in exp.items():
            if a[idx] != want:
                return False, f"{label}: arg[{idx}]={a[idx]}, expected {want}"
        return True, f"{label} exact (valid={valid}, row_bytes={row_bytes})"


def _log_count(log, needle: str) -> int:
    return sum(1 for _lvl, line in log.lines if needle in line)


def _selftest_guards(td: str) -> None:
    suite = "guard"
    mr = os.path.join(td, "overlays", "model_runner.py")
    src = open(mr, encoding="utf-8").read()
    with fake_torch_modules():
        ns = {"__name__": "synth_model_runner", "__file__": mr}
        exec(compile(src, mr, "exec"), ns)  # noqa: S102 - fixture under test

    def case(**kw) -> _Case:
        c = _Case(ns, **kw)
        # `_load_hdlab_prob_sample_lib` is a *classmethod*: the cache key has to
        # live on the class, not on the instance.
        ns["GPUModelRunner"]._hdlab_prob_lib_state = (
            os.environ.get("VLLM_HDLAB_SM80_KERNELS_SO", "/opt/hdlab/libsm80_kernels.so"),
            c.lib,
        )
        return c

    # ---- fail-closed ----------------------------------------------------
    fails: list[tuple[str, dict]] = [
        ("sample env=0 (gate off)", dict(enabled=False)),
        ("top_p=0.95", dict(top_p=0.95)),
        ("top_k != vocab_size", dict(top_k=32000.0)),
        ("min_p=0.05", dict(min_p=0.05)),
        ("may_mask_logits=True", dict(may_mask=True)),
        ("get_logprobs_dims() != None", dict(logprobs_dims=(1, 2))),
        ("T=-0.1", dict(temps=(-0.1,))),
        ("T=NaN", dict(temps=(float("nan"),))),
        ("batch_sharder set", dict()),
        ("num_reqs=0", dict(num_reqs=0, rows=0)),
        ("no local lm_head (tp_size=1)", dict(tp=1)),
        ("lib unloadable (cached None)", dict(lib=None)),
        ("temp dtype float64", dict(temp_dtype=_TORCH.float64)),
        ("seeds dtype int32", dict(seed_dtype=_TORCH.int32)),
    ]
    for label, kw in fails:
        def _run(kw=kw, label=label):
            if label == "batch_sharder set":
                c = case()
                c.runner.batch_sharder = object()
                return c.expect_none()
            c = case(**kw)
            return c.expect_none()

        require(suite, f"fail-closed: {label}", _run)

    def _fp16():
        return case(dtype_code=2).expect_fast()

    require(suite, "fast path: fp16 logits (dtype_code=2)", _fp16)

    def _short_valid():
        # `num_org_elements > part_size` -> `valid_cols > part_size`, which is
        # rank-uniform and now rejected *before* the local GEMM.
        return case(num_org_elements=128).expect_none(max_gemm=0)

    require(suite, "fail-closed: valid_cols > part_size (pre-GEMM)", _short_valid)

    def _bad_logits_width():
        # Post-GEMM `shape[1] != part_size` is rank-uniform: fail closed, do not
        # burn a collective.
        return case(shard_cols=64, logits_cols=32).expect_none(max_gemm=1)

    require(suite, "fail-closed: local logits width != part_size", _bad_logits_width)

    def _yoco():
        c = case()
        c.lm_model.yoco_prefill_only = True
        return c.expect_none()

    require(suite, "fail-closed: yoco_prefill_only=True", _yoco)

    def _watermark_sampler():
        # `GPUWatermarkSampler` on a plain non-spec (num_draft_tokens == 0) step.
        c = case()
        c.runner.sampler.__class__ = type(
            "GPUWatermarkSampler", (type(c.runner.sampler),), {}
        )
        return c.expect_none()

    require(
        suite, "fail-closed: GPUWatermarkSampler on a non-spec step", _watermark_sampler
    )

    def _watermark_config():
        c = case()
        c.runner.vllm_config = type("Cfg", (), {"watermark_config": object()})()
        return c.expect_none()

    require(suite, "fail-closed: vllm_config.watermark_config set", _watermark_config)

    def _custom_rejection():
        c = case(spec=True, rows=18, num_reqs=3)
        c.runner.rejection_sampler.__class__ = type(
            "CustomRejectionSampler", (type(c.runner.rejection_sampler),), {}
        )
        return c.expect_none()

    require(
        suite, "fail-closed: custom_rejection_sampler subclass", _custom_rejection
    )

    def _spec_no_speculator():
        c = case(spec=True, rows=18, num_reqs=3)
        c.runner.speculator = None
        return c.expect_none()

    require(suite, "fail-closed: spec with speculator=None", _spec_no_speculator)

    def _added_vocab():
        return case(num_added=2).expect_none()

    require(suite, "fail-closed: num_added_elements > 0", _added_vocab)

    def _tp_tail_empty():
        # org_vocab == (tp-1) * part_size: the last rank would own 0 real cols.
        return case(tp=4, shard_cols=64, org_vocab=192).expect_none()

    require(
        suite, "fail-closed: org_vocab_size <= (tp-1)*part_size", _tp_tail_empty
    )

    def _no_part_size():
        c = case()
        c.lm_head.num_embeddings_per_partition = None
        return c.expect_none()

    require(suite, "fail-closed: num_embeddings_per_partition=None", _no_part_size)

    def _multi_token_step():
        c = case(spec=True, rows=18, num_reqs=3)
        c.runner.model_state = type(
            "ModelState", (), {"num_new_sampled_tokens_per_step": 2}
        )()
        return c.expect_none()

    require(
        suite, "fail-closed: num_new_sampled_tokens_per_step > 1", _multi_token_step
    )

    def _cu_span_overflow():
        c = case(spec=True, rows=18, num_reqs=3)
        c.input_batch.cu_num_logits_np = np.arange(4, dtype=np.int64) * 8  # > width 6
        return c.expect_none()

    require(suite, "fail-closed: cu_num_logits_np span > width", _cu_span_overflow)

    def _subnormal_temp():
        return case(temps=(1e-7,)).expect_none()

    require(suite, "fail-closed: 0 < T < 1e-5 (subnormal)", _subnormal_temp)

    def _temp_not_cuda():
        return case(temp_is_cuda=False).expect_none()

    require(suite, "fail-closed: temperature tensor not on CUDA", _temp_not_cuda)

    def _temp_noncontig():
        c = case()
        c.ss.temperature = _Arr(c.ss.temperature.np, contiguous=False)
        return c.expect_none()

    require(suite, "fail-closed: non-contiguous temperature tensor", _temp_noncontig)

    def _seed_noncontig():
        c = case()
        c.ss.seeds = _Arr(c.ss.seeds.np, contiguous=False)
        return c.expect_none()

    require(suite, "fail-closed: non-contiguous seeds tensor", _seed_noncontig)

    def _no_columns_module():
        # `all_gather_columns` must be importable *before* the GEMM.
        c = case()
        stubs = c.stubs()
        mod = stubs["vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.columns"]
        del mod.all_gather_columns
        with env(**c.env), fake_torch_modules(stubs):
            out = c.runner._try_tp_local_prob_sample(
                c.hidden_states, c.input_batch, c._grammar
            )
        if out is not None:
            return False, "fast path taken without all_gather_columns"
        return (
            c.logits_calls == 0,
            f"ImportError -> None before the GEMM ({c.logits_calls} GEMM)",
        )

    require(suite, "fail-closed: all_gather_columns missing", _no_columns_module)

    def _grammar():
        return case().grammar(object()).expect_none()

    require(suite, "fail-closed: grammar_output != None", _grammar)

    def _masked_ids():
        c = case()
        c.runner.masked_token_ids = object()
        return c.expect_none()

    require(suite, "fail-closed: masked_token_ids set", _masked_ids)

    def _no_sampler():
        c = case()
        c.runner.sampler = None
        return c.expect_none()

    require(suite, "fail-closed: sampler is None", _no_sampler)

    for label, attr, value in (
        ("compute_nans=True", "compute_nans", True),
        ("return_sampling_mask=True", "return_sampling_mask", True),
        ("trace_replay_state set", "trace_replay_state", object()),
        ("use_fp64_gumbel=True", "use_fp64_gumbel", True),
    ):
        def _run(attr=attr, value=value):
            c = case()
            setattr(c.runner.sampler, attr, value)
            return c.expect_none()

        require(suite, f"fail-closed: {label}", _run)

    for label, attr, value in (
        ("use_all_gather=False", "use_all_gather", False),
        ("logits_as_input=True", "logits_as_input", True),
        ("soft_cap=50.0", "soft_cap", 50.0),
        ("scale=0.0", "scale", 0.0),
    ):
        def _run(attr=attr, value=value):
            c = case()
            setattr(c.lp, attr, value)
            return c.expect_none()

        require(suite, f"fail-closed: logits_processor {label}", _run)

    def _no_lm_head():
        c = case()
        c.lm_model.lm_head = None
        return c.expect_none()

    require(suite, "fail-closed: lm_head is None", _no_lm_head)

    def _no_compute_local():
        c = case()
        del c.lm_model.compute_logits_local
        c.model = type("Model", (), {})()
        c.runner.model = c.model
        return c.expect_none()

    require(suite, "fail-closed: no compute_logits_local", _no_compute_local)

    def _outer_model_missing_compute_local():
        # P1-4: the VLM wrapper itself must expose `compute_logits_local`; a shim
        # that only forwards through `language_model` must fail closed rather
        # than run the inner GEMM on the outer model's behalf.
        c = case()
        c.model = type("Model", (), {"language_model": c.lm_model})()
        c.runner.model = c.model
        if hasattr(c.model, "compute_logits_local"):
            return False, "test setup: outer model still has compute_logits_local"
        if not hasattr(c.model.language_model, "compute_logits_local"):
            return False, "test setup: language_model lost compute_logits_local"
        return c.expect_none()

    require(
        suite,
        "fail-closed: VLM outer model lacks compute_logits_local",
        _outer_model_missing_compute_local,
    )

    # ---- P0-1: LoRA on the pre-GEMM path --------------------------------
    def _lora_logits_processor():
        # `LogitsProcessorWithLoRA` (a `LinearBase` subclass) keeps the adapter on
        # `base_layer`; it is applied *inside* the local GEMM.
        c = case()
        c.lp = type("LogitsProcessorWithLoRA", (), {"base_layer": object()})()
        c.lm_model.logits_processor = c.lp
        return c.expect_none()

    require(suite, "fail-closed: logits_processor is LogitsProcessorWithLoRA",
            _lora_logits_processor)

    def _lora_lm_head():
        c = case()
        c.lm_head.base_layer = object()
        return c.expect_none()

    require(suite, "fail-closed: lm_head carries LoRA (base_layer)", _lora_lm_head)

    def _lora_config():
        c = case()
        c.runner.lora_config = object()
        return c.expect_none()

    require(suite, "fail-closed: runner.lora_config is not None", _lora_config)

    # ---- prefill-only LM, exact DSv4.1 attribute path -------------------
    def _yoco_nested():
        # `DeepseekV41LLMForCausalLM` stores `yoco_prefill_only` on `.model`.
        c = case()
        c.lm_model.model = type("Inner", (), {"yoco_prefill_only": True})()
        if getattr(c.lm_model, "yoco_prefill_only", False):
            return False, "test setup: attribute leaked onto lm_model itself"
        return c.expect_none()

    require(suite, "fail-closed: lm_model.model.yoco_prefill_only=True", _yoco_nested)

    # ---- added vocab: padded-only and unconsumed shard offsets ----------
    def _added_vocab_padded_only():
        c = case(num_added=0, num_added_padded=8)
        if c.lm_head.shard_indices.num_added_elements != 0:
            return False, "test setup: num_added_elements != 0"
        if c.lm_head.shard_indices.num_added_elements_padded <= 0:
            return False, "test setup: padded count not > 0"
        return c.expect_none()

    require(
        suite,
        "fail-closed: num_added_elements==0 but padded>0",
        _added_vocab_padded_only,
    )

    def _org_start_skew():
        c = case(padded_start=0, org_start=16)
        si = c.lm_head.shard_indices
        if si.org_vocab_start_index == si.padded_org_vocab_start_index:
            return False, "test setup: shard offsets were not skewed"
        return c.expect_none()

    require(suite, "fail-closed: org_vocab_start_index != padded start",
            _org_start_skew)

    # ---- P1-1: strict `cu_num_logits_np` + `decode_query_len` -----------
    def _cu_np_none():
        c = case(spec=True, rows=18, num_reqs=3)
        c.input_batch.cu_num_logits_np = None
        return c.expect_none()

    require(suite, "fail-closed: cu_num_logits_np is None", _cu_np_none)

    def _cu_np_wrong_len():
        c = case(spec=True, rows=18, num_reqs=3)
        c.input_batch.cu_num_logits_np = np.asarray([0, 6, 12], dtype=np.int64)
        return c.expect_none()

    require(suite, "fail-closed: cu_num_logits_np len != C+1", _cu_np_wrong_len)

    def _cu_np_nonzero_start():
        c = case(spec=True, rows=18, num_reqs=3)
        c.input_batch.cu_num_logits_np = np.asarray([1, 7, 13, 19], dtype=np.int64)
        return c.expect_none()

    require(suite, "fail-closed: cu_num_logits_np[0] != 0", _cu_np_nonzero_start)

    def _cu_np_negative_diff():
        c = case(spec=True, rows=18, num_reqs=3)
        c.input_batch.cu_num_logits_np = np.asarray([0, 6, 4, 18], dtype=np.int64)
        return c.expect_none()

    require(suite, "fail-closed: cu_num_logits_np negative diff",
            _cu_np_negative_diff)

    def _decode_query_len_wide():
        c = case(spec=True, rows=18, num_reqs=3, width=WIDTH)
        c.runner.decode_query_len = WIDTH + 1
        return c.expect_none()

    require(suite, "fail-closed: decode_query_len > width", _decode_query_len_wide)

    # ---- P1-4: foreign-device temperature / seed buffers ---------------
    def _temp_other_device():
        c = case()
        c.ss.temperature.gpu = _CT(
            c.ss.temperature.gpu._t, device=_TORCH.device("cuda", 1)
        )
        if c.ss.temperature.gpu.device == c.runner.device:
            return False, "test setup: device did not change"
        return c.expect_none()

    require(suite, "fail-closed: temp_gpu.device != self.device", _temp_other_device)

    def _seeds_other_device():
        c = case()
        c.ss.seeds.gpu = _CT(
            c.ss.seeds.gpu._t, device=_TORCH.device("cuda", 2)
        )
        if c.ss.seeds.gpu.device == c.runner.device:
            return False, "test setup: device did not change"
        return c.expect_none()

    require(suite, "fail-closed: seeds_gpu.device != self.device",
            _seeds_other_device)

    # ---- P2-2: non-finite `scale`, non-finite temperatures -------------
    for label, value in (
        ("scale=NaN", float("nan")),
        ("scale=+inf", float("inf")),
        ("scale=-inf", float("-inf")),
        ("scale='bad'", "bad"),
    ):
        def _run(value=value):
            c = case()
            c.lp.scale = value
            return c.expect_none()

        require(suite, f"fail-closed: logits_processor {label}", _run)

    for label, value in (
        ("T=+inf", float("inf")),
        ("T=-inf", float("-inf")),
    ):
        def _run(value=value):
            return case(temps=(value,)).expect_none()

        require(suite, f"fail-closed: {label}", _run)

    for label, attr, value in (
        ("draft_logits set", "draft_logits", object()),
    ):
        def _run(attr=attr, value=value):
            c = case(spec=True, rows=18, num_reqs=3)
            setattr(c.runner.speculator, attr, value)
            return c.expect_none()

        require(suite, f"fail-closed: spec {label}", _run)

    for label, attr, value in (
        ("use_block_verification=True", "use_block_verification", True),
        ("watermark_key set", "watermark_key", object()),
        ("synthetic_conditional_rates set", "synthetic_conditional_rates", object()),
        ("fly_window_size=4", "fly_window_size", 4),
    ):
        def _run(attr=attr, value=value):
            c = case(spec=True, rows=18, num_reqs=3)
            setattr(c.runner.rejection_sampler, attr, value)
            return c.expect_none()

        require(suite, f"fail-closed: rejection_sampler {label}", _run)

    def _non_spec_rows_mismatch():
        c = case(rows=5, num_reqs=3)
        return c.expect_none()

    require(suite, "fail-closed: non-spec rows != num_reqs", _non_spec_rows_mismatch)

    # ---- fast path ------------------------------------------------------
    def _fast_non_spec(temps, label):
        def _run():
            return case(temps=temps, rows=len(temps), num_reqs=len(temps)).expect_fast()

        require(suite, f"fast path non-spec: {label}", _run)

    _fast_non_spec((0.7,), "T=0.7")
    _fast_non_spec((1.0,), "T=1.0")
    _fast_non_spec((0.0, 1.0), "T=[0.0, 1.0] mixed")
    _fast_non_spec((0.0, 0.7, 1.0), "T=[0.0, 0.7, 1.0] mixed")

    def _fast_padded_tail():
        return case(
            rows=4, num_reqs=4, padded_start=192, org_vocab=250, shard_cols=64
        ).expect_fast()

    require(suite, "fast path: padded tail clamps valid_cols", _fast_padded_tail)

    def _fast_contiguous():
        c = case(rows=3, num_reqs=3, contiguous=False, dtype_code=0)
        ok, msg = c.expect_fast()
        if not ok:
            return ok, msg
        if c.logits.contig_calls == 0:
            return False, "stride(1)!=1 logits were not made contiguous"
        return True, msg + " + logits.contiguous()"

    require(suite, "fast path: non-contiguous logits go through .contiguous()",
            _fast_contiguous)

    def _fast_spec():
        return case(
            spec=True, rows=18, num_reqs=3, temps=(0.0, 1.0, 0.7)
        ).expect_fast()

    require(suite, "fast path spec: 4 kernels + 2 AGs, mixed temps", _fast_spec)

    def _fast_spec_mixed_wide():
        return case(spec=True, rows=192, num_reqs=32, temps=(1.0,)).expect_fast()

    require(suite, "fast path spec: C=32 M=192 width=6", _fast_spec_mixed_wide)

    SLOTS = [17, 3, 41, 0]
    SPEC_SLOTS = [17, 3, 41]

    def _fast_idx64_slots():
        c = case(
            rows=4,
            num_reqs=4,
            temps=(0.0, 0.7, 1.0, 0.7),
            idx_i64=True,
            idx_slots=SLOTS,
            max_slots=64,
        )
        ok, msg = c.expect_fast()
        if not ok:
            return ok, msg
        # The unused slots stay poisoned: reaching the fast path proves the
        # guards read `temperature[idx]`, not `temperature[row]`.
        if c.ss.temperature.np[1] != -999.0 or c.ss.temperature.np[2] != -999.0:
            return False, "unused temperature slots are not poisoned"
        arg = c.lib.calls("sm80_tp_local_gumbel_argmax_pack")[0]
        if arg[7] != 1:
            return False, f"idx_is_i64={arg[7]}, expected 1"
        got = c.input_batch.expanded_idx_mapping._t.tolist()
        if got != SLOTS:
            return False, f"idx_mapping {got} != {SLOTS}"
        return True, msg + " + idx_is_i64=1, permuted slots"

    require(suite, "fast path: int64 idx_mapping + permuted slots", _fast_idx64_slots)

    def _fast_spec_idx64_slots():
        c = case(
            spec=True,
            rows=18,
            num_reqs=3,
            temps=(0.0, 1.0, 0.7),
            idx_i64=True,
            idx_slots=SPEC_SLOTS,
            max_slots=64,
        )
        ok, msg = c.expect_fast()
        if not ok:
            return ok, msg
        for name, pos in (
            ("sm80_tp_prob_verify_pack", 11),
            ("sm80_tp_prob_verify_decide", 5),
            ("sm80_tp_prob_resample_pack", 11),
        ):
            arg = c.lib.calls(name)[0]
            if arg[pos] != 1:
                return False, f"{name}: idx_is_i64={arg[pos]}, expected 1"
        return True, msg + " + idx_is_i64=1, permuted slots"

    require(
        suite, "fast path spec: int64 idx_mapping + permuted slots",
        _fast_spec_idx64_slots,
    )

    def _log_once():
        c = case(rows=1, num_reqs=1)
        c.expect_fast()
        c.call()
        n = _log_count(c.log, "TP-local prob/mixed verification active")
        if n != 1:
            return False, f"info_once fired {n}x"
        return True, "info_once deduped"

    require(suite, "success log fired exactly once", _log_once)

    # ---- loader fail-closed ---------------------------------------------
    def _missing_so():
        c = case()
        cls = ns["GPUModelRunner"]
        cls._hdlab_prob_lib_state = None  # drop the cache `case()` seeded
        real = ctypes.CDLL

        def _boom(_path, *a, **k):
            raise OSError("no such file")

        ctypes.CDLL = _boom
        try:
            lib = cls._load_hdlab_prob_sample_lib()
        finally:
            ctypes.CDLL = real
        ok = lib is None
        cached = cls._hdlab_prob_lib_state
        return (
            ok and cached[1] is None,
            f"cached={cached[0]}:None, warned={_log_count(c.log, 'disabled')}x",
        )

    require(suite, "loader: missing .so disables once + warns", _missing_so)

    def _missing_symbol():
        c = case()
        cls = ns["GPUModelRunner"]
        cls._hdlab_prob_lib_state = None
        real = ctypes.CDLL
        partial = type("Partial", (), {"sm80_tp_ag_reduce_argmax": _MockKernel("x")})()

        def _stub(_path, *a, **k):
            return partial

        ctypes.CDLL = _stub
        try:
            lib = cls._load_hdlab_prob_sample_lib()
        finally:
            ctypes.CDLL = real
        return lib is None and _log_count(c.log, "disabled") == 1, "missing symbol -> None"

    require(suite, "loader: missing symbol disables + warns", _missing_symbol)

    def _loader_caches():
        c = case()
        got = c.runner._load_hdlab_prob_sample_lib()
        return (
            got is c.lib
            and c.runner._hdlab_prob_lib_state
            == (
                os.environ.get(
                    "VLLM_HDLAB_SM80_KERNELS_SO", "/opt/hdlab/libsm80_kernels.so"
                ),
                c.lib,
            ),
            "cached (so_path, lib)",
        )

    require(suite, "loader: caches (so_path, lib)", _loader_caches)


# ===========================================================================
# 5. `--cpu-selftest`: chunked HierNv12 BF16 AllGather math
# ===========================================================================
class _MockHostShm:
    """4-rank `host_all_gather` emulation on CPU tensors, chunk-order checked."""

    def __init__(self, parts, ag_max: int) -> None:
        self.parts = parts
        self.hier_ag_max = ag_max
        self.disabled = False
        self._hier_mode = True
        self.cursor = 0
        self.calls = 0

    def should_host_ag(self, inp) -> bool:
        nbytes = inp.numel() * inp.element_size()
        return 0 < nbytes <= self.hier_ag_max and (nbytes % 16 == 0)

    def reset(self) -> None:
        self.cursor = 0

    def host_all_gather(self, inp):
        n = inp.shape[0]
        r0, r1 = self.cursor, self.cursor + n
        total = self.parts[0].shape[0]
        assert r1 <= total, f"chunk overruns: rows [{r0}:{r1}] of {total}"
        assert _TORCH.equal(inp._t, self.parts[0]._t[r0:r1]), (
            "chunk does not match the rank-local rows (order/offset bug)"
        )
        self.cursor = r1
        self.calls += 1
        return _CT(_TORCH.stack([p._t[r0:r1] for p in self.parts]))


def _selftest_chunked_ag(td: str) -> None:
    suite = "ag"
    cc = os.path.join(td, "overlays", "cuda_communicator.py")
    src = open(cc, encoding="utf-8").read()
    with fake_torch_modules():
        ns = {"__name__": "synth_comm", "__file__": cc}
        exec(compile(src, cc, "exec"), ns)  # noqa: S102 - fixture under test
    comm_cls = ns["Sm80CudaCommunicator"]

    cols = 2048
    row_bytes = cols * 2  # bf16
    chunk_rows = 64
    ag_max = chunk_rows * row_bytes

    def _make(rows, noncontig=False, seed=3):
        g = _TORCH.Generator().manual_seed(seed)
        parts = [
            _CT((_TORCH.randn((rows, cols), generator=g) * 4).to(_TORCH.bfloat16))
            for _ in range(4)
        ]
        if noncontig:
            wide = _TORCH.empty((rows * 2, cols), dtype=_TORCH.bfloat16)
            wide[::2] = parts[0]._t
            wide[1::2] = -777.0
            inp = _CT(wide[::2])  # non-contiguous
            parts[0] = _CT(inp._t.contiguous())
        else:
            inp = parts[0]
        return inp, parts

    def chunked(rows, dim=1, noncontig=False, extra_env=None):
        inp, parts = _make(rows, noncontig=noncontig)
        base_before = ns["_SynthCommBase"].fallback_calls
        mock = _MockHostShm(parts, ag_max)
        comm = comm_cls(hostshm_comm=mock, world_size=4)
        envs = {"VLLM_HIER_AG_CHUNKED": "1", "VLLM_HIER_AG_CHUNKED_MAX_BYTES": None}
        envs.update(extra_env or {})
        with fake_torch_modules(), env(**envs):
            out = comm.all_gather(inp, dim)
        ref = _TORCH.cat([p._t for p in parts], dim=1)
        return out, ref, mock, ns["_SynthCommBase"].fallback_calls - base_before

    for M in (65, 128, 129, 192):
        def _run(M=M):
            out, ref, mock, fell = chunked(M)
            assert _TORCH.equal(out._t, ref), "not bit-exact vs torch.cat"
            if fell:
                return False, "fallback used"
            want_chunks = (M + chunk_rows - 1) // chunk_rows
            assert mock.calls == want_chunks, f"{mock.calls} chunks, want {want_chunks}"
            se = _TORCH.equal(out._t, ref)
            return True, f"{want_chunks} chunk(s), bit-exact={se}"

        require(suite, f"M={M} rows chunk_rows={chunk_rows} bit-exact vs cat", _run)

    def _dim_neg1():
        out, ref, mock, fell = chunked(129, dim=-1)
        assert _TORCH.equal(out._t, ref) and not fell
        return True, f"dim=-1 -> {mock.calls} chunks"

    require(suite, "dim=-1 normalises to the same column gather", _dim_neg1)

    def _noncontig():
        out, ref, mock, fell = chunked(129, noncontig=True)
        assert _TORCH.equal(out._t, ref), "non-contiguous input not bit-exact"
        assert not fell
        return True, "input_.contiguous() handled"

    require(suite, "non-contiguous input is made contiguous", _noncontig)

    def _small_payload():
        # nbytes <= ag_max: the pre-existing host path must serve it (not Track E).
        inp, parts = _make(16)
        mock = _MockHostShm(parts, ag_max)
        comm = comm_cls(hostshm_comm=mock, world_size=4)
        base_before = ns["_SynthCommBase"].fallback_calls
        with fake_torch_modules(), env(
            VLLM_HIER_AG_CHUNKED="1", VLLM_HIER_AG_CHUNKED_MAX_BYTES=None
        ):
            out = comm.all_gather(inp, 1)
        ref = _TORCH.cat([p._t for p in parts], dim=1)
        assert _TORCH.equal(out._t, ref)
        assert ns["_SynthCommBase"].fallback_calls == base_before
        return True, f"single host_all_gather ({mock.calls} call)"

    require(suite, "payload <= ag_max keeps the existing host path", _small_payload)

    falls: list[tuple[str, int, int, dict]] = [
        ("VLLM_HIER_AG_CHUNKED=0", 192, 1, {"VLLM_HIER_AG_CHUNKED": "0"}),
        ("VLLM_HIER_AG_DISABLE=1", 192, 1, {"VLLM_HIER_AG_DISABLE": "1"}),
        ("dim=0 (norm_dim != 1)", 192, 0, {}),
        ("nbytes > VLLM_HIER_AG_CHUNKED_MAX_BYTES", 192, 1,
         {"VLLM_HIER_AG_CHUNKED_MAX_BYTES": "1024"}),
    ]
    for label, rows, dim, extra in falls:
        def _run(rows=rows, dim=dim, extra=extra):
            out, ref, mock, fell = chunked(rows, dim=dim, extra_env=extra)
            if not fell:
                return False, "chunked path taken, expected fallback"
            return True, "fell back to super().all_gather()"

        require(suite, f"fallback: {label}", _run)

    def _bad_row_bytes():
        # cols=3 bf16 -> row_bytes=6 (%16 != 0); ag_max=8 < nbytes -> fallback.
        g = _TORCH.Generator().manual_seed(11)
        parts = [
            _CT((_TORCH.randn((96, 3), generator=g) * 4).to(_TORCH.bfloat16))
            for _ in range(4)
        ]
        mock = _MockHostShm(parts, 8)
        comm = comm_cls(hostshm_comm=mock, world_size=4)
        base_before = ns["_SynthCommBase"].fallback_calls
        with fake_torch_modules(), env(
            VLLM_HIER_AG_CHUNKED="1", VLLM_HIER_AG_CHUNKED_MAX_BYTES=None
        ):
            comm.all_gather(parts[0], 1)
        assert ns["_SynthCommBase"].fallback_calls == base_before + 1
        return True, "row_bytes % 16 != 0 -> fallback"

    require(suite, "fallback: row_bytes % 16 != 0", _bad_row_bytes)

    def _ag_max_lt_row_bytes():
        inp, parts = _make(192)
        mock = _MockHostShm(parts, 8)  # ag_max < row_bytes
        comm = comm_cls(hostshm_comm=mock, world_size=4)
        base_before = ns["_SynthCommBase"].fallback_calls
        with fake_torch_modules(), env(
            VLLM_HIER_AG_CHUNKED="1", VLLM_HIER_AG_CHUNKED_MAX_BYTES=None
        ):
            comm.all_gather(inp, 1)
        assert ns["_SynthCommBase"].fallback_calls == base_before + 1
        return True, "ag_max < row_bytes -> fallback"

    require(suite, "fallback: ag_max shorter than one row", _ag_max_lt_row_bytes)

    def _graph_capable_shapes():
        # 1 row chunk (chunk_rows == rows) must still be exact.
        out, ref, mock, fell = chunked(64)
        assert _TORCH.equal(out._t, ref)
        return True, f"{mock.calls} chunk(s)"

    require(suite, "M == chunk_rows boundary stays exact", _graph_capable_shapes)

    for bad in ("", "bad"):
        def _bad_cap(bad=bad):
            inp, parts = _make(192)
            mock = _MockHostShm(parts, ag_max)
            comm = comm_cls(hostshm_comm=mock, world_size=4)
            base_before = ns["_SynthCommBase"].fallback_calls
            with fake_torch_modules(), env(
                VLLM_HIER_AG_CHUNKED="1", VLLM_HIER_AG_CHUNKED_MAX_BYTES=bad
            ):
                comm.all_gather(inp, 1)
            if ns["_SynthCommBase"].fallback_calls != base_before + 1:
                return False, "malformed cap did not fall back"
            if mock.calls:
                return False, f"{mock.calls} host_all_gather call(s) despite a bad cap"
            return True, f"{bad!r} -> fail closed to super().all_gather()"

        require(suite, f"fallback: VLLM_HIER_AG_CHUNKED_MAX_BYTES={bad!r}", _bad_cap)

    def _unaligned_pointers():
        # `inp.data_ptr() & 15 != 0`: the lazy `_scratch` allocation inside
        # `host_all_gather` would happen under CUDA graph capture, so refuse.
        inp, parts = _make(192)
        inp = _CT(inp._t, ptr=0x1008)  # 8-byte aligned, *not* 16
        mock = _MockHostShm(parts, ag_max)
        comm = comm_cls(hostshm_comm=mock, world_size=4)
        base_before = ns["_SynthCommBase"].fallback_calls
        with fake_torch_modules(), env(
            VLLM_HIER_AG_CHUNKED="1", VLLM_HIER_AG_CHUNKED_MAX_BYTES=None
        ):
            comm.all_gather(inp, 1)
        assert inp.data_ptr() & 15 == 8
        if ns["_SynthCommBase"].fallback_calls != base_before + 1:
            return False, "unaligned payload was chunked (lazy scratch in capture!)"
        if mock.calls:
            return False, f"{mock.calls} host_all_gather call(s) on an unaligned slice"
        return True, "data_ptr & 15 == 8 -> pre-existing path"

    require(suite, "fallback: unaligned (ptr & 15 != 0) payload", _unaligned_pointers)

    for label, attr, value in (
        ("hostshm_comm.world_size != self.world_size", "world_size", 8),
        ("hostshm_comm.device != input_.device", "device", _TORCH.device("cuda", 1)),
    ):
        def _shape_mismatch(attr=attr, value=value):
            inp, parts = _make(192)
            mock = _MockHostShm(parts, ag_max)
            setattr(mock, attr, value)
            comm = comm_cls(hostshm_comm=mock, world_size=4)
            base_before = ns["_SynthCommBase"].fallback_calls
            with fake_torch_modules(), env(
                VLLM_HIER_AG_CHUNKED="1", VLLM_HIER_AG_CHUNKED_MAX_BYTES=None
            ):
                comm.all_gather(inp, 1)
            if ns["_SynthCommBase"].fallback_calls != base_before + 1:
                return False, "chunked path taken despite a mismatched comm"
            return True, "fell back to the pre-existing path"

        require(suite, f"fallback: {label}", _shape_mismatch)


def cpu_selftest() -> int:
    print("=== Track E CPU selftest (no CUDA, no vLLM) ===")
    td = tempfile.mkdtemp(prefix="tracke-selftest-")
    try:
        _selftest_patcher(td)
        _selftest_guards(td)
        _selftest_chunked_ag(td)
    finally:
        shutil.rmtree(td, ignore_errors=True)
    return _report()


def _report(remote_fails: int = 0) -> int:
    total = len(_RESULTS)
    bad = [r for r in _RESULTS if not r[2]]
    print("\n=== summary ===")
    for suite, case, ok, detail in _RESULTS:
        line = f"  {'PASS' if ok else 'FAIL'}  {suite:<6} {case}"
        if detail:
            line += f"  [{detail if len(detail) <= 200 else detail[:197] + '...'}]"
        print(line)
    print(f"\n{total - len(bad)}/{total} checks passed")
    if remote_fails:
        print(
            f"[FAIL] {remote_fails} check(s) failed on this or another rank "
            "(all-reduced)"
        )
    if bad:
        print(f"[FAIL] {len(bad)} check(s) failed on rank 0:")
        for suite, case, _ok, detail in bad:
            print(f"  - {suite} :: {case}\n      {detail}")
    if bad or remote_fails:
        return 1
    print("[ALL PASS] Track E selftest green.")
    return 0


# ===========================================================================
# 6. 4-GPU mode (`torchrun --nproc_per_node=4`)
# ===========================================================================
_RANK = 0
_WORLD = 4
_NCCL_GROUP = None
# CPU (Gloo) group: every collective that has to survive a rank-local failure
# (the per-case rendezvous, the final failure count) runs here, never on NCCL.
_GLOO_GROUP = None


def print0(*a, **k):
    if _RANK == 0:
        print(*a, **k)
        sys.stdout.flush()


def _stream(dev):
    """Fresh `stream_ptr` before every launch (as the patched code does)."""
    return ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)


def _cos(a, b) -> float:
    return float(
        torch.nn.functional.cosine_similarity(
            a.detach().flatten().double(), b.detach().flatten().double(), dim=0
        ).item()
    )


def _settle():
    torch.cuda.synchronize()
    dist.barrier()


def _nccl_gather(t: torch.Tensor) -> torch.Tensor:
    parts = [torch.empty_like(t) for _ in range(_WORLD)]
    dist.all_gather(parts, t.contiguous(), group=_NCCL_GROUP)
    return torch.cat(parts, dim=1)


def _cross_rank_equal(t: torch.Tensor) -> tuple[bool, list[int]]:
    parts = [torch.empty_like(t) for _ in range(_WORLD)]
    dist.all_gather(parts, t.contiguous(), group=_NCCL_GROUP)
    bad = [i for i in range(1, _WORLD) if not torch.equal(parts[i], parts[0])]
    return (not bad), bad


def _agree(*tensors: torch.Tensor) -> list[tuple[bool, list[int]]]:
    """Run one `all_gather` per tensor, *unconditionally* and in order.

    Every suite runs this as the first thing after the kernels, so a local check
    can never return before the other ranks have reached the collective (that is
    the classic 4-GPU NCCL deadlock).
    """
    return [_cross_rank_equal(t) for t in tensors]


def _ag_columns(ar, t: torch.Tensor) -> torch.Tensor:
    """`all_gather_columns` equivalent: (rows, k) -> (rows, world * k).

    Uses the flat HierNv12 `host_all_gather` (16 B/row for the prob packets) so
    the packets are gathered through exactly the path production uses.
    """
    full = ar.host_all_gather(t)
    return (
        full.permute(1, 0, 2)
        .reshape(t.shape[0], _WORLD * t.shape[1])
        .contiguous()
    )


def _full_logits_cpu(m: int, v: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn((m, v), generator=g, dtype=torch.float32) * 2.0


def _gumbel_pack(ar, lib, dev, z_local, temp, seeds, pos, idx, M, valid, row_bytes,
                 vocab_start, dcode, idx_is_i64=0):
    pkt = torch.empty((M, 4), dtype=torch.float32, device=dev)
    rc = lib.sm80_tp_local_gumbel_argmax_pack(
        z_local.data_ptr(), pkt.data_ptr(), None, 0, 0, 0,
        idx.data_ptr(), idx_is_i64, temp.data_ptr(), seeds.data_ptr(),
        pos.data_ptr(),
        M, valid, row_bytes, vocab_start, dcode, 0, 1, _stream(dev),
    )
    assert rc == 0, f"sm80_tp_local_gumbel_argmax_pack rc={rc}"
    gp = _ag_columns(ar, pkt)
    assert gp.shape == (M, _WORLD * 4) and gp.dtype is torch.float32, gp.shape
    out = torch.full((M, 1), -1, dtype=torch.int64, device=dev)  # poison
    rc = lib.sm80_tp_ag_reduce_argmax(
        gp.data_ptr(), out.data_ptr(), M, _WORLD, _stream(dev)
    )
    assert rc == 0, f"sm80_tp_ag_reduce_argmax rc={rc}"
    return out, gp


# ---------------------------------------------------------------------------
# Suite 1 -- non-spec Gumbel argmax
# ---------------------------------------------------------------------------
# dtype matrix used by every TP-local packing suite (production is bf16 and
# fp32; the fork also emits fp16 logits on the reduced-precision path).
_LOGIT_DTYPES = (
    (torch.bfloat16, 1, 2),
    (torch.float32, 0, 4),
    (torch.float16, 2, 2),
)


def _suite1(ar, lib, dev) -> None:
    print0("\n=== 1. non-spec TP-local Gumbel argmax (V=129280, D=32320) ===")
    for dtype, dcode, esize in _LOGIT_DTYPES:
        for org_vocab in (V_FULL, 129200):
            for M in (1, 8, 32):
                off = _RANK * D_SHARD
                valid = min(D_SHARD, max(0, org_vocab - off))
                z_full = _full_logits_cpu(M, V_FULL, 1000 + M)
                shard = z_full[:, off : off + D_SHARD].clone()
                if valid < D_SHARD:
                    # The padded / replicated tail must never be sampled.
                    shard[:, valid:] = 1e6
                z_local = shard.to(dtype).to(dev).contiguous()
                ref_greedy = z_full[:, :org_vocab].to(dtype).float().argmax(dim=1)
                row_bytes = D_SHARD * esize

                for label, temps in (
                    ("T=0.0", [0.0] * M),
                    ("T=0.7", [0.7] * M),
                    ("T=1.0", [1.0] * M),
                    ("T=[0/0.7/1.0] mixed", [(0.0, 0.7, 1.0)[i % 3] for i in range(M)]),
                ):
                    def _one(label=label, temps=temps):
                        temp = torch.tensor(temps, dtype=torch.float32, device=dev)
                        seeds = torch.arange(M, dtype=torch.int64, device=dev) + 1234
                        pos = torch.arange(M, dtype=torch.int64, device=dev)
                        idx = torch.arange(M, dtype=torch.int32, device=dev)
                        sampled, _gp = _gumbel_pack(
                            ar, lib, dev, z_local, temp, seeds, pos, idx,
                            M, valid, row_bytes, off, dcode,
                        )
                        # Collective FIRST, before any local check: a rank that
                        # bailed out early here would strand its peers inside
                        # this `all_gather`.
                        same, bad = _cross_rank_equal(sampled)
                        ids = sampled[:, 0]
                        if not same:
                            return False, f"cross-rank mismatch on ranks {bad}"
                        if bool((ids < 0).any()):
                            return False, (
                                "negative ids "
                                f"{ids.tolist()[:8]} (int32-write into int64?)"
                            )
                        if bool((ids >= org_vocab).any()):
                            return False, f"out of [0,{org_vocab}): {ids.tolist()[:8]}"
                        zero_rows = [i for i, t in enumerate(temps) if t == 0.0]
                        for i in zero_rows:
                            if int(ids[i]) != int(ref_greedy[i]):
                                return False, (
                                    f"T=0 row {i}: {int(ids[i])} != full-vocab "
                                    f"argmax {int(ref_greedy[i])}"
                                )
                        # The padded tail must be unreachable even when poisoned.
                        if valid < D_SHARD:
                            lo, hi = off + valid, off + D_SHARD
                            if bool(((ids >= lo) & (ids < hi)).any()):
                                return False, "sampled an id from the padded tail"
                        return True, (
                            f"{M} rows, {len(zero_rows)} greedy row(s) exact, "
                            f"bit-exact on 4 ranks, valid={valid}"
                        )

                    require(
                        "s1",
                        f"{str(dtype).replace('torch.', '')} org={org_vocab} "
                        f"M={M} {label}",
                        _one,
                    )
                del z_local, z_full, shard
    _settle()


# ---------------------------------------------------------------------------
# Suite 1c -- production `torch.int64` idx_mapping + non-identity slot layout
# ---------------------------------------------------------------------------
# Every slot is `> 0` on purpose: `temperature` / `seeds` are poisoned with
# `NaN` / `-7` in all *unused* slots, so an `int32` misread of the `int64`
# `idx_mapping` lands on slot 0 (or on a neighbouring slot) and reads the poison
# instead of a plausible temperature, which fails loudly.
SUITE_SLOTS = [17, 3, 41, 12, 63, 8, 22, 55, 1, 30, 44, 47]
SUITE_MAX_SLOTS = 64


def _poisoned_slots(nslots: int, slots, values, *, kind: str, dev):
    """A `max_slots` row buffer with `values` at `slots` and poison elsewhere.

    `temperature` poison is `NaN` (an `int32` misread lands on a `NaN`
    temperature and scrambles the sample); `seeds` poison is `-7`.
    """
    nan = float("nan")
    if kind == "temp":
        out = torch.full((nslots,), nan, dtype=torch.float32, device=dev)
        out[torch.as_tensor(slots, dtype=torch.int64, device=dev)] = torch.as_tensor(
            values, dtype=torch.float32, device=dev
        )
        return out
    out = torch.full((nslots,), -7, dtype=torch.int64, device=dev)
    out[torch.as_tensor(slots, dtype=torch.int64, device=dev)] = torch.as_tensor(
        values, dtype=torch.int64, device=dev
    )
    return out


def _suite1_idx64_slots(ar, lib, dev) -> None:
    print0(
        "\n=== 1c. int64 idx_mapping + permuted slots (max_slots=64, poison NaN)"
    )
    M = len(SUITE_SLOTS)
    temps = [0.0, 0.7, 1.0, 0.7, 0.0, 1.0, 0.7, 0.7, 1.0, 0.0, 0.7, 1.0]
    slots_t = torch.tensor(SUITE_SLOTS, dtype=torch.int64, device=dev)
    for dtype, dcode, esize in _LOGIT_DTYPES:
        def _one(dtype=dtype, dcode=dcode, esize=esize):
            off = _RANK * D_SHARD
            valid = min(D_SHARD, max(0, V_FULL - off))
            z_full = _full_logits_cpu(M, V_FULL, 7777)
            shard = z_full[:, off : off + D_SHARD].clone()
            if valid < D_SHARD:
                shard[:, valid:] = 1e6
            z_local = shard.to(dtype).to(dev).contiguous()
            ref_greedy = z_full[:, :V_FULL].to(dtype).float().argmax(dim=1)
            # `temperature`/`seeds` live in `max_slots` rows: live values only at
            # the request slots, `NaN` / `-7` poison everywhere else (slot 0 is
            # *unused*, so an `int32` misread of the `int64` idx lands on `NaN`).
            temp = _poisoned_slots(SUITE_MAX_SLOTS, SUITE_SLOTS, temps, kind="temp", dev=dev)
            seeds = _poisoned_slots(
                SUITE_MAX_SLOTS,
                SUITE_SLOTS,
                torch.arange(M, dtype=torch.int64, device=dev) + 1234,
                kind="seeds",
                dev=dev,
            )
            pos = torch.arange(M, dtype=torch.int64, device=dev)
            sampled, _gp = _gumbel_pack(
                ar, lib, dev, z_local, temp, seeds, pos, slots_t,
                M, valid, D_SHARD * esize, off, dcode, idx_is_i64=1,
            )
            # Collective FIRST (see `_suite1`).
            same, bad = _cross_rank_equal(sampled)
            ids = sampled[:, 0]
            if not same:
                return False, f"cross-rank mismatch on ranks {bad}"
            if bool((ids < 0).any()):
                return False, f"negative ids {ids.tolist()[:8]}"
            if bool((ids >= V_FULL).any()):
                return False, f"out of [0,{V_FULL}): {ids.tolist()[:8]}"
            zero_rows = [i for i, t in enumerate(temps) if t == 0.0]
            for i in zero_rows:
                if int(ids[i]) != int(ref_greedy[i]):
                    return False, (
                        f"T=0 row {i} (slot {SUITE_SLOTS[i]}): {int(ids[i])} != "
                        f"full-vocab argmax {int(ref_greedy[i])} (slot-indexed "
                        "temperature/seeds or idx_is_i64 broken)"
                    )
            return True, (
                f"idx_is_i64=1, {M} slots of {SUITE_MAX_SLOTS}, "
                f"{len(zero_rows)} greedy row(s) exact, bit-exact on 4 ranks"
            )

        require(
            "s1c",
            f"int64 idx + permuted slots {str(dtype).replace('torch.', '')}",
            _one,
        )
    _settle()


def _suite1_stat(ar, lib, dev) -> None:
    print0("\n=== 1b. Gumbel argmax distribution (V=128, 32 cols/rank, N=32768) ===")
    V, D, N = 128, 32, 32768
    z_row = torch.randn(V, generator=torch.Generator().manual_seed(4242)) * 1.5
    off = _RANK * D
    z_local = z_row[off : off + D].to(torch.float32).repeat(N, 1).to(dev).contiguous()
    for T in (0.7, 1.0):
        def _one(T=T):
            temp = torch.full((N,), T, dtype=torch.float32, device=dev)
            seeds = torch.arange(N, dtype=torch.int64, device=dev) + 999
            pos = torch.arange(N, dtype=torch.int64, device=dev)
            idx = torch.arange(N, dtype=torch.int32, device=dev)
            sampled, _gp = _gumbel_pack(
                ar, lib, dev, z_local, temp, seeds, pos, idx,
                N, D, D * 4, off, 0,
            )
            ids = sampled[:, 0].cpu()
            if int(ids.min()) < 0 or int(ids.max()) >= V:
                return False, f"ids out of [0,{V})"
            hist = torch.bincount(ids, minlength=V).float() / N
            p = torch.softmax(z_row / T, dim=0)
            tv = 0.5 * float((hist - p).abs().sum())
            c = _cos(hist, p)
            ok = tv < 0.03 and c > 0.999
            return ok, f"L1_TV={tv:.5f} (<0.03), cos={c:.6f} (>0.999), N={N}"

        require("s1b", f"softmax(logits/T) match, T={T}", _one)
    _settle()


# ---------------------------------------------------------------------------
# Suite 2 -- spec-decode Leviathan probabilistic verify + resample
# ---------------------------------------------------------------------------
def _spec_forward(
    ar, lib, dev, *, z_full, row_counts, temps, d_tok, dtype, dcode, org_vocab,
    width=WIDTH, D=None, idx_slots=None, idx_i64=False, draft_i64=False,
    max_slots=None,
):
    """pack -> flat AG -> decide -> resample_pack -> flat AG -> insert.

    `z_full`: (M, org_vocab) float32 CPU reference logits (row-major over every
    request), `row_counts`: rows per request, `d_tok`: (C, width-1) int32 CPU
    draft tokens (`-1` = no draft token at that step).  With `idx_slots` the
    `idx_mapping` is a non-identity permutation of `max_slots` slots (and its
    dtype follows `idx_i64`), exactly like a real `InputBatch`; `draft_i64`
    makes `draft_sampled` an int64 tensor (`draft_is_i32 = 0`).
    """
    D = D_SHARD if D is None else D
    off = _RANK * D
    valid = min(D, max(0, org_vocab - off))
    C = len(row_counts)
    M = int(sum(row_counts))
    esize = {torch.bfloat16: 2, torch.float16: 2, torch.float32: 4}[dtype]
    cu = torch.tensor(
        [0] + list(np.cumsum(row_counts).tolist()), dtype=torch.int32, device=dev
    )
    slots = list(idx_slots) if idx_slots is not None else list(range(C))
    nslots = int(max_slots or (max(slots) + 1 if slots else C))
    slots_t = torch.tensor(slots, dtype=torch.int64, device=dev)
    idx = torch.tensor(slots, dtype=torch.int64 if idx_i64 else torch.int32, device=dev)
    idx_is_i64 = 1 if idx_i64 else 0
    shard = z_full[:, off : off + D].clone()
    if valid < D:
        shard[:, valid:] = 1e6
    z_local = shard.to(dtype).to(dev).contiguous()
    # Production slot layout: live values at the request slots, `NaN` poison for
    # `temperature` (and `-7` for `seeds`) everywhere else, so an `int32` misread
    # of an `int64` `idx_mapping` lands on slot 0 and reads the poison.
    temp = _poisoned_slots(nslots, slots, temps, kind="temp", dev=dev)
    seeds = _poisoned_slots(
        nslots,
        slots,
        torch.arange(C, dtype=torch.int64, device=dev) + 4321,
        kind="seeds",
        dev=dev,
    )
    pos = torch.cat(
        [
            torch.arange(1, rc + 1, dtype=torch.int64, device=dev) + 7
            for rc in row_counts
            if rc > 0
        ]
        or [torch.zeros(0, dtype=torch.int64, device=dev)]
    )
    dsm_cpu = np.full((M,), -1, dtype=np.int64 if draft_i64 else np.int32)
    start_m = 0
    for c, rc_req in enumerate(row_counts):
        for i in range(max(0, rc_req - 1)):
            dsm_cpu[start_m + 1 + i] = int(d_tok[c][i])
        start_m += rc_req
    dsm = torch.tensor(dsm_cpu, dtype=torch.int64 if draft_i64 else torch.int32,
                       device=dev)
    draft_is_i32 = 0 if draft_i64 else 1
    pkt = torch.empty((M, 4), dtype=torch.float32, device=dev)
    rc = lib.sm80_tp_prob_verify_pack(
        z_local.data_ptr(), D * esize, dcode,
        None, 0, 0, 0,
        dsm.data_ptr(), draft_is_i32,
        cu.data_ptr(), idx.data_ptr(), idx_is_i64,
        temp.data_ptr(), None, pkt.data_ptr(),
        M, C, valid, off, _stream(dev),
    )
    assert rc == 0, f"sm80_tp_prob_verify_pack rc={rc}"
    gp = _ag_columns(ar, pkt)
    assert gp.shape == (M, _WORLD * 4) and gp.dtype is torch.float32, gp.shape

    # P1-3: every output buffer is pre-filled with a *rank-varying* invalid
    # sentinel, so a kernel that fails to write an entry leaves a value that is
    # (a) obviously invalid and (b) different on every rank -- both a local
    # range check and the cross-rank `torch.equal` then catch it.
    sampled = torch.full((C, width), -10 - _RANK, dtype=torch.int64, device=dev)
    num_s = torch.full((C,), 999999 + _RANK, dtype=torch.int32, device=dev)
    rej = torch.full((C,), 999999 + _RANK, dtype=torch.int32, device=dev)
    t_lse = torch.full((C,), float("nan"), dtype=torch.float32, device=dev)
    d_lse = torch.full((C,), float("nan"), dtype=torch.float32, device=dev)
    rc = lib.sm80_tp_prob_verify_decide(
        gp.data_ptr(), dsm.data_ptr(), draft_is_i32,
        cu.data_ptr(), idx.data_ptr(), idx_is_i64,
        temp.data_ptr(), seeds.data_ptr(), pos.data_ptr(), None,
        sampled.data_ptr(), num_s.data_ptr(), rej.data_ptr(),
        t_lse.data_ptr(), d_lse.data_ptr(),
        C, _WORLD, width, _stream(dev),
    )
    assert rc == 0, f"sm80_tp_prob_verify_decide rc={rc}"
    rp = torch.empty((C, 4), dtype=torch.float32, device=dev)
    rc = lib.sm80_tp_prob_resample_pack(
        z_local.data_ptr(), D * esize, dcode,
        None, 0, 0, 0,
        dsm.data_ptr(), draft_is_i32,
        cu.data_ptr(), idx.data_ptr(), idx_is_i64,
        rej.data_ptr(), t_lse.data_ptr(), d_lse.data_ptr(),
        temp.data_ptr(), seeds.data_ptr(), pos.data_ptr(), None,
        rp.data_ptr(), C, valid, off, _stream(dev),
    )
    assert rc == 0, f"sm80_tp_prob_resample_pack rc={rc}"
    gp2 = _ag_columns(ar, rp)
    assert gp2.shape == (C, _WORLD * 4) and gp2.dtype is torch.float32, gp2.shape
    rc = lib.sm80_tp_prob_resample_insert(
        gp2.data_ptr(), rej.data_ptr(), sampled.data_ptr(),
        C, _WORLD, width, _stream(dev),
    )
    assert rc == 0, f"sm80_tp_prob_resample_insert rc={rc}"
    torch.cuda.synchronize()
    return {
        "sampled": sampled,
        "num_sampled": num_s,
        "rejected": rej,
        "z_local": z_local,
        "cu": cu,
        "M": M,
        "C": C,
        "valid": valid,
        "idx": idx,
        "draft_is_i32": draft_is_i32,
        "row_counts": list(row_counts),
        "width": width,
        "t_lse": t_lse,
        "d_lse": d_lse,
        "packet": gp2,
        "resample_packet": rp,
    }


# One rank contributes `_PKT_COLS` floats to a gathered packet; float index
# `_PKT_RES_VAL` of each group is the residual *value* (`[best_v_res, sum_res,
# best_res_id, ...]`, `argmax_sm80.cu`).  The empty-residual branch leaves it at
# `-INFINITY` on every rank, so the per-rank view is `packet[:, _PKT_RES_VAL::4]`.
_PKT_COLS = 4
_PKT_RES_VAL = 0


def _sampled_masked(res) -> torch.Tensor:
    """`sampled` with every column at/after `num_sampled[c]` masked to `-1`.

    The tail of the poison row is *supposed* to stay poison (rows are only
    written up to `num_sampled`), so masking it is what makes a cross-rank
    comparison meaningful; the un-masked prefix is range-checked separately.
    """
    sm = res["sampled"].clone()
    ns = res["num_sampled"].to(torch.long)
    width = int(sm.shape[1])
    for c in range(int(res["C"])):
        n = max(0, min(int(ns[c]), width))
        sm[c, n:] = -1
    return sm


def _check_outputs_written(res) -> tuple[bool, str]:
    """Every scalar and every valid `sampled` entry must have been written.

    Output buffers arrive poisoned with rank-varying sentinels (`num_sampled` /
    `rejected` = `999999 + rank`, `t_lse` / `d_lse` = `NaN`, `sampled` = `-10 -
    rank`), so a leftover sentinel proves the kernel never wrote that element --
    including for an empty request (`row_counts[c] == 0`), whose scalars still
    have to land on `0`.
    """
    ns = res["num_sampled"].cpu()
    rej = res["rejected"].cpu()
    tl = res["t_lse"].cpu()
    dl = res["d_lse"].cpu()
    sm = res["sampled"].cpu()
    rc_counts = res["row_counts"]
    width = int(sm.shape[1])
    empty = []
    for c in range(int(res["C"])):
        n = int(ns[c])
        if n < 0 or n >= 999999:
            return False, (
                f"req {c}: num_sampled poison left ({n}) -- scalar never written"
            )
        if int(rej[c]) >= 999999:
            return False, (
                f"req {c}: rejected poison left ({int(rej[c])}) -- scalar never "
                "written"
            )
        if bool(torch.isnan(tl[c])) or bool(torch.isnan(dl[c])):
            return False, f"req {c}: t_lse/d_lse NaN poison left (never written)"
        if n > width:
            return False, f"req {c}: num_sampled={n} > width {width}"
        if n > int(rc_counts[c]):
            return False, (
                f"req {c}: num_sampled={n} > rows {int(rc_counts[c])}"
            )
        if n == 0:
            empty.append(c)
            continue
        prefix = sm[c, :n]
        if bool((prefix < 0).any()):
            return False, (
                f"req {c}: negative poison inside the valid prefix "
                f"{prefix.tolist()} (entry never written)"
            )
    return True, (
        f"{int(res['C'])} req(s): num_sampled/rejected/t_lse/d_lse all written, "
        f"valid prefixes clean (empty reqs: {empty or 'none'})"
    )


def _resample_forward(
    ar, lib, dev, *, z_full, row_counts, temps, dtype, dcode, org_vocab,
    rejected, t_lse_c, d_lse_c, draft, width=WIDTH, D=None, idx_slots=None,
    idx_i64=False, draft_i64=False, max_slots=None,
):
    """resample_pack -> flat AG -> resample_insert with *forced* inputs.

    `rejected`/`t_lse_c`/`d_lse_c` are injected as-is, so this can drive the
    resampler into states `verify_decide` would not reach in one shot (e.g. an
    empty residual).  `draft` is a **per-row** list of length `M` (the kernel's
    `draft_sampled` layout: row 0 of a request is always `-1`, row `1 + i` holds
    `d_tok[i]`, so a step-`tau` resample reads `draft[tau + 1]`).
    """
    D = D_SHARD if D is None else D
    off = _RANK * D
    valid = min(D, max(0, org_vocab - off))
    C = len(row_counts)
    M = int(sum(row_counts))
    esize = {torch.bfloat16: 2, torch.float16: 2, torch.float32: 4}[dtype]
    cu = torch.tensor(
        [0] + list(np.cumsum(row_counts).tolist()), dtype=torch.int32, device=dev
    )
    slots = list(idx_slots) if idx_slots is not None else list(range(C))
    nslots = int(max_slots or (max(slots) + 1 if slots else C))
    slots_t = torch.tensor(slots, dtype=torch.int64, device=dev)
    idx = torch.tensor(slots, dtype=torch.int64 if idx_i64 else torch.int32, device=dev)
    idx_is_i64 = 1 if idx_i64 else 0
    shard = z_full[:, off : off + D].clone()
    if valid < D:
        shard[:, valid:] = 1e6
    z_local = shard.to(dtype).to(dev).contiguous()
    temp = _poisoned_slots(nslots, slots, temps, kind="temp", dev=dev)
    seeds = _poisoned_slots(
        nslots,
        slots,
        torch.arange(C, dtype=torch.int64, device=dev) + 4321,
        kind="seeds",
        dev=dev,
    )
    pos = torch.cat(
        [
            torch.arange(1, rc + 1, dtype=torch.int64, device=dev) + 7
            for rc in row_counts
            if rc > 0
        ]
        or [torch.zeros(0, dtype=torch.int64, device=dev)]
    )
    # `draft_sampled` is row-indexed: row 0 of every request is `-1` and row
    # `1 + i` holds `d_tok[i]`, exactly as `verify_decide` / `resample_pack` read
    # it.  A step-`tau` resample therefore falls back to `draft[tau + 1]`.
    if len(draft) != M:
        raise ValueError(f"draft must be per-row (len {M}), got {len(draft)}")
    dsm_cpu = np.asarray([int(x) for x in draft], dtype=np.int64 if draft_i64 else np.int32)
    dsm = torch.tensor(dsm_cpu, dtype=torch.int64 if draft_i64 else torch.int32,
                       device=dev)
    draft_is_i32 = 0 if draft_i64 else 1
    rej_t = torch.tensor(rejected, dtype=torch.int32, device=dev)
    t_lse = torch.tensor(t_lse_c, dtype=torch.float32, device=dev)
    d_lse = torch.tensor(d_lse_c, dtype=torch.float32, device=dev)
    rp = torch.empty((C, 4), dtype=torch.float32, device=dev)
    rc = lib.sm80_tp_prob_resample_pack(
        z_local.data_ptr(), D * esize, dcode,
        None, 0, 0, 0,
        dsm.data_ptr(), draft_is_i32,
        cu.data_ptr(), idx.data_ptr(), idx_is_i64,
        rej_t.data_ptr(), t_lse.data_ptr(), d_lse.data_ptr(),
        temp.data_ptr(), seeds.data_ptr(), pos.data_ptr(), None,
        rp.data_ptr(), C, valid, off, _stream(dev),
    )
    assert rc == 0, f"sm80_tp_prob_resample_pack rc={rc}"
    gp2 = _ag_columns(ar, rp)
    assert gp2.shape == (C, _WORLD * 4) and gp2.dtype is torch.float32, gp2.shape
    sampled = torch.full((C, width), -10 - _RANK, dtype=torch.int64, device=dev)
    rc = lib.sm80_tp_prob_resample_insert(
        gp2.data_ptr(), rej_t.data_ptr(), sampled.data_ptr(),
        C, _WORLD, width, _stream(dev),
    )
    assert rc == 0, f"sm80_tp_prob_resample_insert rc={rc}"
    torch.cuda.synchronize()
    return {
        "sampled": sampled,
        "rejected": rej_t,
        "C": C,
        "M": M,
        "width": width,
        "row_counts": list(row_counts),
        "packet": gp2,
        "resample_packet": rp,
    }


def _ref_greedy_verify(z_full, row_counts, d_tok, org_vocab, width=WIDTH):
    """Reference greedy speculative verification (full-vocab argmax)."""
    out = [[0] * width for _ in row_counts]
    nums = [0] * len(row_counts)
    start = 0
    for c, rows in enumerate(row_counts):
        if rows <= 0:
            nums[c] = 0
            continue
        argm = z_full[start : start + rows, :org_vocab].argmax(dim=1).tolist()
        nd = min(rows - 1, width - 1)
        n = 0
        rejected = False
        for i in range(nd):
            d = int(d_tok[c][i])
            if d >= 0 and argm[i] == d:
                out[c][i] = d
                n = i + 1
                continue
            out[c][i] = argm[i]
            n = i + 1
            rejected = True
            break
        if not rejected:
            out[c][rows - 1] = argm[rows - 1]
            n = min(rows, width)
        nums[c] = n
        start += rows
    return out, nums


def _d_tok_cpu(z_full, row_counts, org_vocab, width, seed, match_every=2):
    """Draft tokens: every `match_every`-th request drafts the true argmax."""
    gen = torch.Generator().manual_seed(seed)
    C = len(row_counts)
    d = torch.randint(0, org_vocab, (C, max(1, width - 1)), generator=gen,
                      dtype=torch.int32)
    start = 0
    for c, rows in enumerate(row_counts):
        if rows <= 0:
            continue
        am = z_full[start : start + rows, :org_vocab].argmax(dim=1)
        if c % match_every == 0:
            for i in range(min(rows - 1, width - 1)):
                d[c, i] = am[i]
        start += rows
    return d


def _check_prob_contracts(res, d_tok, org_vocab, *, skip_neq=()):
    """Accepted prefix == draft, rejected slot != draft, ids in range."""
    sampled = res["sampled"].cpu()
    nums = res["num_sampled"].cpu().tolist()
    for c, n in enumerate(nums):
        if n < 0 or n > sampled.shape[1]:
            return False, f"req {c}: num_sampled={n} out of [0, {sampled.shape[1]}]"
        for i in range(min(n, sampled.shape[1])):
            tok = int(sampled[c, i])
            if tok < 0 or tok >= org_vocab:
                return False, (
                    f"req {c} slot {i}: id {tok} out of [0,{org_vocab}) "
                    "(int32-write into int64?)"
                )
            if i < n - 1 and int(d_tok[c][i]) >= 0 and tok != int(d_tok[c][i]):
                return False, (
                    f"req {c} slot {i}: accepted prefix {tok} != draft "
                    f"{int(d_tok[c][i])}"
                )
        if n < sampled.shape[1] and c not in skip_neq:
            j = n - 1
            d = int(d_tok[c][j]) if j < len(d_tok[c]) else -1
            if d >= 0 and int(sampled[c, j]) == d:
                return False, f"req {c}: rejected slot {j} kept d_tok={d}"
    return True, f"{len(nums)} req(s) satisfy prefix/reject contracts"


def _suite2_dense(ar, lib, dev) -> None:
    print0("\n=== 2. spec Leviathan verify+resample (V=129280, D=32320, width=6) ===")
    for C, M in ((1, 6), (8, 48), (32, 192)):
        row_counts = [WIDTH] * C
        z_full = _full_logits_cpu(M, V_FULL, 5000 + M)
        for org_vocab in (V_FULL, 129200):
            for dtype, dcode in (
                (torch.bfloat16, 1),
                (torch.float32, 0),
                (torch.float16, 2),
            ):
                z_ref = z_full.to(dtype).float()
                d_tok = _d_tok_cpu(z_ref, row_counts, org_vocab, WIDTH, 77 + M)
                ref_out, ref_n = _ref_greedy_verify(z_ref, row_counts, d_tok, org_vocab)
                common = dict(
                    z_full=z_full, row_counts=row_counts, d_tok=d_tok,
                    dtype=dtype, dcode=dcode, org_vocab=org_vocab,
                )
                label = f"{str(dtype).replace('torch.', '')} org={org_vocab} C={C} M={M}"

                def _greedy(common=common, label=label, ref_out=ref_out, ref_n=ref_n):
                    res = _spec_forward(
                        ar, lib, dev, temps=[0.0] * len(common["row_counts"]),
                        **common,
                    )
                    # Every collective FIRST, then the local checks: a rank that
                    # returned early here would strand its peers in `all_gather`.
                    ag = _agree(
                        _sampled_masked(res), res["num_sampled"], res["rejected"]
                    )
                    sampled = res["sampled"].cpu().tolist()
                    nums = res["num_sampled"].cpu().tolist()
                    for key, (same, bad) in zip(
                        ("sampled", "num_sampled", "rejected"), ag
                    ):
                        if not same:
                            return False, f"{key} cross-rank mismatch {bad}"
                    ok, msg = _check_outputs_written(res)
                    if not ok:
                        return False, msg
                    if nums != ref_n:
                        return False, f"num_sampled {nums} != reference {ref_n}"
                    for c, n in enumerate(nums):
                        if sampled[c][:n] != ref_out[c][:n]:
                            return False, (
                                f"req {c}: {sampled[c][:n]} != reference "
                                f"{ref_out[c][:n]}"
                            )
                    acc = sum(1 for n in nums if n == WIDTH)
                    return True, (
                        f"100% greedy match (num_sampled={nums[:4]}..., "
                        f"{acc}/{len(nums)} fully accepted), {msg}"
                    )

                require("s2", f"greedy T=0.0 {label}", _greedy)

                for T in (1.0, 0.7):
                    def _prob(T=T, common=common, label=label):
                        res = _spec_forward(
                            ar, lib, dev,
                            temps=[T] * len(common["row_counts"]), **common,
                        )
                        ag = _agree(
                            _sampled_masked(res), res["num_sampled"],
                            res["rejected"],
                        )
                        for key, (same, bad) in zip(
                            ("sampled", "num_sampled", "rejected"), ag
                        ):
                            if not same:
                                return False, f"{key} cross-rank mismatch {bad}"
                        ok, msg = _check_outputs_written(res)
                        if not ok:
                            return False, msg
                        ok, msg2 = _check_prob_contracts(
                            res, common["d_tok"], common["org_vocab"]
                        )
                        if not ok:
                            return False, msg2
                        nums = res["num_sampled"].cpu().tolist()
                        return True, (
                            f"num_sampled={nums[:4]}... bit-exact on 4 ranks, "
                            f"{msg}; {msg2}"
                        )

                    require("s2", f"prob T={T} {label}", _prob)
        del z_full
    _settle()


def _suite2_mixed(ar, lib, dev) -> None:
    print0("\n=== 2b. mixed batch (greedy + prob + prefill + empty + d=-1 + degenerate) ===")
    W = WIDTH
    # rows per request: greedy, T=0.7, T=1.0, prefill(1 row), empty(0), d=-1, degenerate
    row_counts = [W, W, W, 1, 0, W, W]
    M = sum(row_counts)
    temps = [0.0, 0.7, 1.0, 1.0, 1.0, 1.0, 1.0]
    z_full = _full_logits_cpu(M, V_FULL, 6001)
    # Req 5 gets a `-1` placeholder draft at step 2; req 6 is degenerate below.
    d_tok = _d_tok_cpu(z_full, row_counts, V_FULL, W, 991)
    d_tok[5, 2] = -1
    # Degenerate req 6: every step row keeps only `d_tok` finite, so `p(d)=1.0`
    # and verify accepts the whole prefix; the *residual* fallback needs a forced
    # `rejected_step` and is exercised by Suite 2d instead.
    start = sum(row_counts[:6])
    for i in range(W - 1):
        d = int(d_tok[6, i])
        z_full[start + i, :] = float("-inf")
        if d >= 0:
            z_full[start + i, d] = 10.0
    # Req 3 is a plain prefill row (no drafts) -> its sampled[0] must come from p.
    d_tok[3, :] = -1
    for dtype, dcode in ((torch.bfloat16, 1), (torch.float32, 0)):
        ref_out, ref_n = _ref_greedy_verify(z_full.to(dtype).float(), row_counts, d_tok, V_FULL)
        def _run(dtype=dtype, dcode=dcode, ref_out=ref_out, ref_n=ref_n):
            res = _spec_forward(
                ar, lib, dev, z_full=z_full, row_counts=row_counts, temps=temps,
                d_tok=d_tok, dtype=dtype, dcode=dcode, org_vocab=V_FULL,
            )
            # All collectives first: the empty request (row_counts[4] == 0) and
            # the `d_tok[5, 2] = -1` placeholder both have rank-dependent local
            # verdicts, but never a rank-dependent collective schedule.
            ag = _agree(
                _sampled_masked(res), res["num_sampled"], res["rejected"]
            )
            nums = res["num_sampled"].cpu().tolist()
            sampled = res["sampled"].cpu()
            for key, (same, bad) in zip(
                ("sampled", "num_sampled", "rejected"), ag
            ):
                if not same:
                    return False, f"{key} cross-rank mismatch {bad}"
            ok, msg = _check_outputs_written(res)
            if not ok:
                return False, msg
            if nums[4] != 0:
                return False, f"empty req num_sampled={nums[4]} (expected 0)"
            if nums[3] != 1:
                return False, f"prefill req num_sampled={nums[3]} (expected 1)"
            if nums[5] < 1 or nums[5] > 3:
                return False, (
                    f"req 5 (d_tok[5,2] = -1) num_sampled={nums[5]}: must be "
                    f"1..3, cannot accept past step 2"
                )
            if nums[0] != ref_n[0] or sampled[0, : nums[0]].tolist() != ref_out[0][: nums[0]]:
                return False, (
                    f"greedy req {sampled[0, :nums[0]].tolist()} != "
                    f"reference {ref_out[0][:ref_n[0]]}"
                )
            if nums[6] != W:
                return False, (
                    f"degenerate req 6 num_sampled={nums[6]} (p(d)=1.0 must "
                    f"accept 100% -> {W})"
                )
            want6 = [int(x) for x in d_tok[6, : W - 1]]
            got6 = sampled[6, : W - 1].tolist()
            if got6 != want6:
                return False, (
                    f"degenerate req 6 accepted prefix {got6} != draft {want6}"
                )
            for c in (1, 2, 3, 5, 6):
                if nums[c] < 1 or nums[c] > W:
                    return False, f"req {c}: num_sampled={nums[c]}"
                for i in range(nums[c]):
                    tok = int(sampled[c, i])
                    if tok < 0 or tok >= V_FULL:
                        return False, f"req {c} slot {i}: id {tok} out of range"
            return True, (
                f"num_sampled={nums} (greedy exact, prefill=1, empty=0, "
                "d=-1 placeholder survived, degenerate req 100% accepted), "
                f"bit-exact, {msg}"
            )

        require(suite="s2b", case=f"mixed batch {str(dtype).replace('torch.', '')}", fn=_run)
    del z_full
    _settle()


def _suite2_idx64_draft64(ar, lib, dev) -> None:
    print0(
        "\n=== 2e. int64 idx + permuted slots + int64 draft_sampled "
        "(V=129280, max_slots=64, poison NaN)"
    )
    C, W = 8, WIDTH
    row_counts = [W] * C
    # Every slot is `> 0`: `temperature` is `NaN`-poisoned in all unused slots
    # (slot 0 included), so an `int32` misread of the `int64` `idx_mapping` reads
    # slot 0 and scrambles the sample instead of quietly succeeding.
    slots = [17, 3, 41, 12, 63, 8, 22, 55]
    assert 0 not in slots and all(s > 0 for s in slots), slots
    M = sum(row_counts)
    z_full = _full_logits_cpu(M, V_FULL, 8800)
    # uniform greedy / uniform T=1 / uniform 0.7 / per-request mixed, so a
    # mismatched-temperature read (``int32`` low half of the ``int64`` slot) can
    # never accidentally line up with the intended one.
    TEMP_SETS = (
        ("T=0.0", [0.0] * C),
        ("T=1.0", [1.0] * C),
        ("T=0.7", [0.7] * C),
        ("T=[0/0.7/1/0/0.7/0/1/0] mixed",
         [0.0, 0.7, 1.0, 0.0, 0.7, 0.0, 1.0, 0.0]),
    )
    for dtype, dcode in ((torch.bfloat16, 1), (torch.float32, 0), (torch.float16, 2)):
        z_ref = z_full.to(dtype).float()
        d_tok = _d_tok_cpu(z_ref, row_counts, V_FULL, W, 55 + M)
        ref_out, ref_n = _ref_greedy_verify(z_ref, row_counts, d_tok, V_FULL)
        label = str(dtype).replace("torch.", "")

        for tlabel, temps in TEMP_SETS:
            def _one(temps=temps, dtype=dtype, dcode=dcode, d_tok=d_tok,
                     ref_out=ref_out, ref_n=ref_n, label=label, tlabel=tlabel):
                res = _spec_forward(
                    ar, lib, dev, z_full=z_full, row_counts=row_counts,
                    temps=temps, d_tok=d_tok, dtype=dtype, dcode=dcode,
                    org_vocab=V_FULL, idx_slots=slots, idx_i64=True,
                    draft_i64=True, max_slots=SUITE_MAX_SLOTS,
                )
                # Collectives FIRST (see suite 2).
                ag = _agree(
                    _sampled_masked(res), res["num_sampled"], res["rejected"]
                )
                if res["idx"].dtype is not torch.int64:
                    return False, f"idx_mapping dtype {res['idx'].dtype}"
                if res["idx"].tolist() != slots:
                    return False, f"idx_mapping {res['idx'].tolist()} != {slots}"
                if res["draft_is_i32"] != 0:
                    return False, "draft_is_i32 must be 0 for an int64 draft"
                for key, (same, bad) in zip(
                    ("sampled", "num_sampled", "rejected"), ag
                ):
                    if not same:
                        return False, f"{key} cross-rank mismatch {bad}"
                ok, msg = _check_outputs_written(res)
                if not ok:
                    return False, msg
                sampled = res["sampled"].cpu().tolist()
                nums = res["num_sampled"].cpu().tolist()
                greedy = all(t == 0.0 for t in temps)
                if greedy and nums != ref_n:
                    return False, f"num_sampled {nums} != reference {ref_n}"
                if greedy:
                    for c, n in enumerate(nums):
                        if sampled[c][:n] != ref_out[c][:n]:
                            return False, (
                                f"req {c}: {sampled[c][:n]} != reference "
                                f"{ref_out[c][:n]}"
                            )
                ok, msg2 = _check_prob_contracts(res, d_tok, V_FULL)
                if not ok:
                    return False, msg2
                return True, (
                    f"idx_is_i64=1, {C} slots of {SUITE_MAX_SLOTS} (all > 0), "
                    f"draft_is_i32=0, {tlabel}, bit-exact on 4 ranks, {msg}"
                )

            require("s2e", f"int64 idx/slots/draft {label} {tlabel}", _one)
    _settle()


def _suite2_degenerate(ar, lib, dev) -> None:
    print0(
        "\n=== 2d. degenerate (empty) residual -> forced-slot resample fallback "
        "==="
    )
    # `argmax_sm80.cu` layout (this is what the previous, tautological version
    # missed): for request `c` with rows `[start_r, end_r)`,
    #   `num_draft = end_r - start_r - 1`,
    #   `is_bonus  = (tau >= num_draft)`,
    #   `draft_sampled[start_r + 0]     = -1`,
    #   `draft_sampled[start_r + 1 + i] = d_tok[i]`.
    # `row_counts=[1]` therefore gives `num_draft = 0`, so `tau = 0 >= num_draft`
    # makes the request a *bonus* row: `resample_pack` short-circuits and never
    # evaluates the residual, so `sampled[0,0] == draft` proved nothing.  `M = 2`
    # rows (`cu = [0, 2]`) with `tau = 0 < num_draft = 1` is the minimal
    # `is_bonus == False` shape that really walks the residual path.
    cases = (
        ("d on rank 0", 4096, 40000),  # d_alt lives in rank 1's shard
        ("d on rank 3", 100000, 7),  # d_alt lives in rank 0's shard
    )
    for clabel, d, d_alt in cases:
        for dtype, dcode in ((torch.bfloat16, 1), (torch.float32, 0)):
            def _one(d=d, d_alt=d_alt, dtype=dtype, dcode=dcode, clabel=clabel):
                # Both forwards (empty residual + positive control) run BEFORE
                # any check: each contains host-AG collectives, so a rank that
                # returned on the first verdict would strand its peers.

                # Target row 0: only `d` finite at 10.0 and `t_lse = 10.0`, so
                # p(d) = 1.0 exactly; the draft `q` is one-hot at `d` (`d_lse =
                # -INFINITY`, exactly what `verify_decide` writes for a one-hot
                # draft), so max(0, p - q) = 0 everywhere -> the empty-residual
                # `best_v_res == -INFINITY` branch.
                z_full = torch.full((2, V_FULL), float("-inf"))
                z_full[0, d] = 10.0
                z_full[1, 0] = 0.0  # bonus row: finite, never resampled
                res = _resample_forward(
                    ar, lib, dev, z_full=z_full, row_counts=[2], temps=[1.0],
                    dtype=dtype, dcode=dcode, org_vocab=V_FULL, rejected=[0],
                    t_lse_c=[10.0], d_lse_c=[float("-inf")], draft=[-1, d],
                )
                # Positive control: add ONE finite token to row 0 (on a
                # different rank than `d`), so the residual is non-empty and
                # `d` -- whose residual is exactly 0 -- must lose.
                z_pos = torch.full((2, V_FULL), float("-inf"))
                z_pos[0, d] = 10.0
                z_pos[0, d_alt] = 1.0
                z_pos[1, 0] = 0.0
                pos_res = _resample_forward(
                    ar, lib, dev, z_full=z_pos, row_counts=[2], temps=[1.0],
                    dtype=dtype, dcode=dcode, org_vocab=V_FULL, rejected=[0],
                    t_lse_c=[10.0], d_lse_c=[float("-inf")], draft=[-1, d],
                )
                # All four collectives, in order, before the first verdict.
                # Only slot `tau = 0` is written by `resample_insert`; tail
                # columns `1..width-1` keep their rank-varying poison sentinel
                # `-10 - _RANK`, so compare only the written column `[:, :1]`.
                ag = _agree(
                    res["sampled"][:, :1].contiguous(), res["packet"],
                    pos_res["sampled"][:, :1].contiguous(), pos_res["packet"],
                )
                got = int(res["sampled"][0, 0].cpu())
                got2 = int(pos_res["sampled"][0, 0].cpu())
                best_v = res["packet"][:, _PKT_RES_VAL::_PKT_COLS]
                best2 = pos_res["packet"][:, _PKT_RES_VAL::_PKT_COLS]
                for key, (same, bad) in zip(
                    ("sampled", "packet", "control/ sampled", "control/ packet"), ag
                ):
                    if not same:
                        return False, f"{key} cross-rank mismatch {bad}"
                if bool(torch.isfinite(best_v).any()):
                    return False, (
                        "best_v_res is finite on some rank "
                        f"({best_v.tolist()}); the empty-residual branch was "
                        "NOT taken (q(d) not subtracted, or is_bonus short-"
                        "circuited the request)"
                    )
                if got != d:
                    return False, (
                        f"sampled[0,0]={got}, expected the draft-token fallback "
                        f"{d} (draft_sampled[tau+1])"
                    )
                if bool((best2 <= 0).all()):
                    return False, (
                        "positive control best_v_res "
                        f"{best2.tolist()} is not positive: the residual is "
                        "empty even with a second finite token"
                    )
                if got2 == d:
                    return False, (
                        f"positive control kept d={d}: it must be excluded "
                        "whenever the residual is non-empty"
                    )
                if got2 != d_alt:
                    return False, (
                        f"positive control sampled[0,0]={got2}, expected {d_alt}"
                    )
                return True, (
                    f"{clabel}: empty residual -> best_v_res=-inf on all 4 "
                    f"ranks, sampled[0,0]={got} (== draft); positive control "
                    f"-> {got2} (== d_alt, != d)"
                )

            require(
                "s2d",
                f"degenerate residual {clabel} "
                f"{str(dtype).replace('torch.', '')}",
                _one,
            )
    _settle()


def _suite2_leviathan(ar, lib, dev) -> None:
    print0("\n=== 2c. Leviathan exactness (V=64, 16 cols/rank, N=8192, q one-hot) ===")
    V, D, N, W = 64, 16, 8192, 2
    z_row = torch.randn(V, generator=torch.Generator().manual_seed(31337)) * 1.5
    # q(d) = 1 at the modal token: that is the acceptance probability probe.
    p_probe = torch.softmax(z_row, dim=0)
    d_tok_val = int(p_probe.argmax())
    row_counts = [W] * N
    rows = [(z_row, z_row) for _ in range(N)]
    z_full = torch.stack([r for pair in rows for r in pair], dim=0).contiguous()
    d_tok = torch.full((N, W - 1), d_tok_val, dtype=torch.int32)
    for T in (1.0, 0.7):
        def _one(T=T):
            res = _spec_forward(
                ar, lib, dev, z_full=z_full, row_counts=row_counts,
                temps=[T] * N, d_tok=d_tok, dtype=torch.float32, dcode=0,
                org_vocab=V, width=W, D=D,
            )
            ids = res["sampled"][:, 0].cpu()
            nums = res["num_sampled"].cpu()
            if int(ids.min()) < 0 or int(ids.max()) >= V:
                return False, "sampled ids out of range"
            hist = torch.bincount(ids, minlength=V).float() / N
            p = torch.softmax(z_row / T, dim=0)
            tv = 0.5 * float((hist - p).abs().sum())
            c = _cos(hist, p)
            acc_rate = float((nums == W).float().mean())
            p_acc = float(torch.softmax(z_row / T, dim=0)[d_tok_val])
            acc_err = abs(acc_rate - p_acc)
            ok = tv < 0.03 and c > 0.999 and acc_err <= 0.02
            return ok, (
                f"L1_TV={tv:.5f} (<0.03), cos={c:.6f} (>0.999), "
                f"accept={acc_rate:.4f} vs p(d)={p_acc:.4f} "
                f"(d={acc_err:.4f} <= 0.02), N={N}"
            )

        require("s2c", f"exact Leviathan distribution, T={T}", _one)
    del z_full
    _settle()


# ---------------------------------------------------------------------------
# Suite 3 -- chunked HierNv12 BF16 AllGather (math + CUDA graph + latency)
# ---------------------------------------------------------------------------
class _Quiet:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def info(self, msg, *args):
        self.lines.append(msg % args if args else msg)

    warning = info

    def info_once(self, msg, *args):
        if (msg % args if args else msg) not in self.lines:
            self.info(msg, *args)

    warning_once = info_once


class _SuperProxy:
    """`super()` stand-in for the standalone-compiled overlay method.

    The extracted `all_gather` cannot resolve its `__class__` cell, so a
    `super().all_gather(...)` fallback is reported through this proxy: it counts
    the fallback and returns the input unchanged, which makes a silent drop to
    the pre-existing path detectable instead of an `AttributeError`.
    """

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self):
        return self

    def all_gather(self, input_, dim: int = -1):
        self.calls += 1
        return input_


def _extract_all_gather(overlays_dir: str):
    """Compile the *patched* `Sm80CudaCommunicator.all_gather` out of the overlay.

    Returns `(fn, class_name, proxy)` or `(None, None, None)` when the overlay is
    unreachable/not patched.  `proxy` records any `super().all_gather(...)`
    fallback, so a suite can assert that the patched block really served a case.
    """
    path = os.path.join(overlays_dir, "cuda_communicator.py")
    if not os.path.isfile(path):
        return None, None, None
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    for cls in [n for n in tree.body if isinstance(n, ast.ClassDef)]:
        for fn in cls.body:
            if not isinstance(fn, ast.FunctionDef) or fn.name != "all_gather":
                continue
            seg = ast.get_source_segment(src, fn)
            if not seg or P.BEGIN_AG not in seg:
                continue
            proxy = _SuperProxy()
            glb = {
                "os": os,
                "torch": torch,
                "logger": _Quiet(),
                "super": proxy,
            }
            exec(compile(textwrap.dedent(seg), "<all_gather>", "exec"), glb)  # noqa: S102
            return glb["all_gather"], cls.name, proxy
    return None, None, None


def _suite3(ar, lib, dev, args, skip_bench: bool) -> None:
    print0("\n=== 3. chunked HierNv12 BF16 AllGather (D=32320) ===")
    D = D_SHARD
    ag_max = int(getattr(ar, "hier_ag_max", 0))
    row_bytes = D * 2
    chunk_rows = ag_max // row_bytes if row_bytes else 0
    print0(
        f"  ag_max={ag_max} B, row_bytes={row_bytes} B -> chunk_rows={chunk_rows}, "
        f"max_chunked={os.environ.get('VLLM_HIER_AG_CHUNKED_MAX_BYTES', 'default 64 MiB')}"
    )

    class _Shim:
        pass

    shim = _Shim()
    shim.hostshm_comm = ar
    shim.world_size = _WORLD
    shim.pynccl_comm = None

    fn, cls_name, proxy = _extract_all_gather(args.overlays_dir)
    use_patched = fn is not None
    allow_inline = bool(getattr(args, "allow_inline_fallback", False))
    if use_patched:
        print0(
            f"  AG source: patched {cls_name}.all_gather from "
            f"{args.overlays_dir}/cuda_communicator.py"
        )
    elif allow_inline:
        print0(
            "  [notice] no patched cuda_communicator.py at "
            f"{args.overlays_dir}: --allow-inline-fallback is set, so the "
            "inline replica of the chunked block is used (coverage is partial)"
        )
    else:
        print0(
            "  [FAIL] no patched cuda_communicator.py at "
            f"{args.overlays_dir}: run the patcher on this box, or pass "
            "--allow-inline-fallback to accept an inline replica"
        )

    def _inline(inp):
        rows, cols = inp.shape
        cr = max(1, ag_max // (cols * inp.element_size()))
        out = torch.empty(
            (rows, _WORLD * cols), dtype=inp.dtype, device=inp.device
        )
        ov = out.view(rows, _WORLD, cols)
        for r0 in range(0, rows, cr):
            r1 = min(rows, r0 + cr)
            ov[r0:r1].copy_(ar.host_all_gather(inp[r0:r1]).movedim(0, 1))
        return out

    def chunked(inp):
        # Never swallow a failure here: a silent `_inline` fallback would report
        # bit-exactness for a code path production does not execute.
        if use_patched:
            return fn(shim, inp, 1)
        return _inline(inp)

    sizes = (6, 48, 64, 65, 96, 128, 129, 192)
    for M in sizes:
        def _one(M=M):
            torch.manual_seed(11 + M + _RANK)
            inp = (torch.randn((M, D), dtype=torch.bfloat16, device=dev) * 0.5)
            ref = _nccl_gather(inp)
            out = chunked(inp)
            if out.shape != ref.shape:
                return False, f"shape {tuple(out.shape)} != {tuple(ref.shape)}"
            max_abs = (out.float() - ref.float()).abs().max().item()
            if not torch.equal(out, ref) or max_abs != 0.0:
                return False, f"not bit-exact: max_abs={max_abs:.3e}"
            nbytes = M * row_bytes
            mode = "chunked" if nbytes > ag_max else "host(<ag_max)"
            return True, (
                f"{nbytes / 1e6:.2f} MB -> {mode}, max_abs=0.0 on all 4 ranks"
            )

        require("s3", f"bit-exact vs dist.all_gather M={M} D={D} bf16", _one)
    _settle()

    # -- the patched block, not the fallback, served every case above ---------
    def _no_silent_fallback():
        if not use_patched:
            if allow_inline:
                return True, (
                    "overlay absent, --allow-inline-fallback: inline replica "
                    "(partial coverage, explicitly requested)"
                )
            return False, (
                f"no patched cuda_communicator.py at {args.overlays_dir}: the "
                "patched block was never exercised, so a silent inline replica "
                "cannot be called a PASS (re-run the patcher, or pass "
                "--allow-inline-fallback)"
            )
        if proxy is None:
            return False, "no super() proxy despite a patched overlay"
        if proxy.calls:
            return False, (
                f"{proxy.calls} silent fallback(s) in the bit-exactness loop"
            )
        return True, "patched block served every payload (0 fallbacks)"

    require("s3", "patched block used, no silent fallback", _no_silent_fallback)

    def _noncontig():
        M = 129
        torch.manual_seed(313 + _RANK)
        wide = torch.randn((M, D * 2), dtype=torch.bfloat16, device=dev) * 0.5
        inp = wide[:, ::2]  # non-contiguous, same bytes, stride 2
        if inp.is_contiguous():
            return False, "test setup produced a contiguous tensor"
        ref = _nccl_gather(inp)
        before = proxy.calls if proxy is not None else 0
        out = chunked(inp)
        if out.shape != ref.shape or not torch.equal(out, ref):
            return False, (
                "non-contiguous input not bit-exact: max_abs="
                f"{(out.float() - ref.float()).abs().max().item():.3e}"
            )
        if use_patched and proxy is not None and proxy.calls != before:
            return False, "non-contiguous input fell back instead of chunking"
        return True, f"M={M} non-contiguous -> `.contiguous()` then chunked, exact"

    require("s3", "non-contiguous input is made contiguous and chunked", _noncontig)
    _settle()

    def _unaligned_slice():
        if not use_patched:
            if allow_inline:
                return True, (
                    "overlay absent, --allow-inline-fallback: unaligned guard "
                    "not reachable"
                )
            return False, (
                "no patched overlay: the unaligned-16B guard was never "
                "exercised (pass --allow-inline-fallback to accept that)"
            )
        M = 192
        nbytes = M * row_bytes
        u8 = torch.empty(nbytes + 16, dtype=torch.uint8, device=dev)
        # 8-byte storage offset: `.contiguous()` is a no-op, so this is a
        # contiguous tensor whose `data_ptr()` is *not* 16 B aligned.
        inp = u8[8 : 8 + nbytes].view(torch.bfloat16).view(M, D)
        if (inp.data_ptr() & 15) == 0:
            return False, "test setup failed to build an unaligned slice"
        before = proxy.calls
        out = chunked(inp)
        if proxy.calls != before + 1:
            return False, (
                "unaligned slice was chunked: `host_all_gather` would allocate "
                "its scratch lazily inside CUDA graph capture"
            )
        if out.data_ptr() != inp.data_ptr():
            return False, "fallback did not hand the input straight to super()"
        return True, (
            f"data_ptr & 15 == {inp.data_ptr() & 15} -> refused, "
            "fell through to the pre-existing path"
        )

    require("s3", "unaligned 16B slice guard", _unaligned_slice)
    _settle()

    # -- CUDA graph capture + 20 rolling replays ---------------------------
    def _graph():
        M = 192
        torch.manual_seed(4242 + _RANK)
        inp = torch.randn((M, D), dtype=torch.bfloat16, device=dev) * 0.5
        _ = chunked(inp)  # warm up (allocation, fatbin, log-once) before capture
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = chunked(inp)
        # No early exit inside the replay loop: a rank that returned on iteration
        # `i` would skip the remaining `_nccl_gather` collectives and deadlock
        # its peers.  Record the first mismatch and finish all 20 iterations.
        first_bad = None
        for i in range(20):
            torch.manual_seed(9000 + 17 * i + _RANK)
            inp.copy_(torch.randn((M, D), dtype=torch.bfloat16, device=dev) * 0.5)
            torch.cuda.synchronize()
            graph.replay()
            torch.cuda.synchronize()
            ref = _nccl_gather(inp)
            if first_bad is None and not torch.equal(out, ref):
                first_bad = (
                    i,
                    (out.float() - ref.float()).abs().max().item(),
                )
            dist.barrier()
        if first_bad is not None:
            return False, (
                f"replay {first_bad[0]}: max_abs={first_bad[1]:.3e}"
            )
        return True, "20/20 replays bit-exact (M=192, rotating input)"

    require("s3", "CUDA-graph capture + 20 replays bit-exact", _graph)
    _settle()

    if skip_bench:
        record("s3", "latency A/B", True, "skipped (--skip-bench)")
        return

    # -- latency A/B -------------------------------------------------------
    def bench(fn, warmup=20, iters=100):
        for _ in range(warmup):
            fn()
        _settle()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            fn()
        e1.record()
        _settle()
        return e0.elapsed_time(e1) * 1000.0 / iters

    def _bench():
        # Kernel rc failures are *recorded*, never asserted: an `assert` here
        # would abort one rank mid-bench (skipping `_ag_columns` collectives) and
        # hang the other three.  Every launch still happens, so the collective
        # schedule stays identical on all ranks either way.
        errs: set[str] = set()
        print0(
            "\n  us/iter (20 warmup + 100 timed CUDA-event iters):\n"
            f"  {'M':>4} {'C':>3} | {'NCCL ring AG':>13} | {'chunked host AG':>16} | "
            f"{'prob verify+resample':>21} | {'AG bytes saved':>14}"
        )
        print0("  " + "-" * 92)
        for M in (6, 48, 96, 192):
            C = M // WIDTH
            torch.manual_seed(31 + M + _RANK)
            inp = torch.randn((M, D), dtype=torch.bfloat16, device=dev) * 0.5
            buf = [torch.empty_like(inp) for _ in range(_WORLD)]

            def _nccl_ag():
                dist.all_gather(buf, inp, group=_NCCL_GROUP)
                return torch.cat(buf, dim=1)

            # prob verify+resample buffers (production shapes: C requests, width 6)
            z_local = (torch.randn((M, D), dtype=torch.float32, device=dev)).to(
                torch.bfloat16
            ).contiguous()
            cu = torch.arange(C + 1, dtype=torch.int32, device=dev) * WIDTH
            idx = torch.arange(C, dtype=torch.int32, device=dev)
            temp = torch.ones(C, dtype=torch.float32, device=dev)
            seeds = torch.arange(C, dtype=torch.int64, device=dev) + 5
            pos = torch.arange(1, M + 1, dtype=torch.int64, device=dev)
            dsm = torch.zeros((M,), dtype=torch.int32, device=dev)
            pkt = torch.empty((M, 4), dtype=torch.float32, device=dev)
            rp = torch.empty((C, 4), dtype=torch.float32, device=dev)
            sampled = torch.zeros((C, WIDTH), dtype=torch.int64, device=dev)
            num_s = torch.zeros((C,), dtype=torch.int32, device=dev)
            rej = torch.zeros((C,), dtype=torch.int32, device=dev)
            t_lse = torch.zeros((C,), dtype=torch.float32, device=dev)
            d_lse = torch.zeros((C,), dtype=torch.float32, device=dev)
            rb = D * 2
            v_off = _RANK * D

            def _prob():
                rc = lib.sm80_tp_prob_verify_pack(
                    z_local.data_ptr(), rb, 1, None, 0, 0, 0,
                    dsm.data_ptr(), 1, cu.data_ptr(), idx.data_ptr(), 0,
                    temp.data_ptr(), None, pkt.data_ptr(),
                    M, C, D, v_off, _stream(dev),
                )
                if rc != 0:
                    errs.add(f"M={M} verify_pack rc={rc}")
                gp = _ag_columns(ar, pkt)
                rc = lib.sm80_tp_prob_verify_decide(
                    gp.data_ptr(), dsm.data_ptr(), 1, cu.data_ptr(),
                    idx.data_ptr(), 0,
                    temp.data_ptr(), seeds.data_ptr(), pos.data_ptr(), None,
                    sampled.data_ptr(), num_s.data_ptr(), rej.data_ptr(),
                    t_lse.data_ptr(), d_lse.data_ptr(),
                    C, _WORLD, WIDTH, _stream(dev),
                )
                if rc != 0:
                    errs.add(f"M={M} verify_decide rc={rc}")
                rc = lib.sm80_tp_prob_resample_pack(
                    z_local.data_ptr(), rb, 1, None, 0, 0, 0,
                    dsm.data_ptr(), 1, cu.data_ptr(), idx.data_ptr(), 0,
                    rej.data_ptr(), t_lse.data_ptr(), d_lse.data_ptr(),
                    temp.data_ptr(), seeds.data_ptr(), pos.data_ptr(), None,
                    rp.data_ptr(), C, D, v_off, _stream(dev),
                )
                if rc != 0:
                    errs.add(f"M={M} resample_pack rc={rc}")
                gp2 = _ag_columns(ar, rp)
                rc = lib.sm80_tp_prob_resample_insert(
                    gp2.data_ptr(), rej.data_ptr(), sampled.data_ptr(),
                    C, _WORLD, WIDTH, _stream(dev),
                )
                if rc != 0:
                    errs.add(f"M={M} resample_insert rc={rc}")

            t_nccl = bench(_nccl_ag)
            t_chunk = bench(lambda: chunked(inp))
            t_prob = bench(_prob)
            saved = 4 * M * D * 2 - 4 * (M * 16 + C * 16)
            print0(
                f"  {M:>4} {C:>3} | {t_nccl:13.1f} | {t_chunk:16.1f} | "
                f"{t_prob:21.1f} | {saved / 1e3:13.0f} KB"
            )
            if _RANK == 0 and t_chunk > 0 and t_prob > 0:
                print0(
                    f"        speedup vs NCCL ring AG: chunked "
                    f"{t_nccl / t_chunk:.2f}x, prob verify+resample "
                    f"{t_nccl / t_prob:.2f}x "
                    f"({saved / 1e6:.2f} MB of AG traffic removed)"
                )
            del inp, buf, z_local, pkt, rp, sampled
            torch.cuda.empty_cache()
        _settle()
        if errs:
            return False, "; ".join(sorted(errs)[:6])
        return True, "table above, every kernel rc == 0"

    require("s3", "latency A/B (NCCL vs chunked vs prob)", _bench)


# ===========================================================================
def gpu_main(args) -> int:
    global _RANK, _WORLD, _NCCL_GROUP, _GLOO_GROUP
    if dist is None:
        raise SystemExit("this torch build has no torch.distributed")
    _RANK = int(os.environ.get("RANK", "0"))
    _WORLD = int(os.environ.get("WORLD_SIZE", "1"))
    if _WORLD != 4:
        raise SystemExit(
            f"this verifier needs world=4 (two NV12 islands), got {_WORLD}"
        )
    torch.cuda.set_device(_RANK)
    dev = torch.device("cuda", _RANK)

    # HierNv12 host AG window at the production 4 MiB, Track E chunking on.
    os.environ["VLLM_HOST_SHM_HIER"] = "1"
    os.environ["VLLM_HIER_AG_MAX_SIZE"] = "4194304"
    os.environ["VLLM_HIER_AG_CHUNKED"] = "1"
    os.environ["VLLM_HOST_ALLREDUCE"] = "1"
    os.environ["VLLM_HOST_ALLREDUCE_MAX_SIZE"] = str(41943040)
    os.environ.setdefault("VLLM_HIER_AR_FLAT_MAX", str(40960))
    os.environ.setdefault("VLLM_HIER_AR_SPLIT_PCT", "50")
    os.environ.setdefault("VLLM_HIER_AR_H1_MAX", str(2097152))
    os.environ.setdefault("VLLM_HIER_AR_H1_BLOCKS", "16")
    os.environ.setdefault("VLLM_HIER_AR_H1_INT8_MIN", str(61440))
    os.environ.setdefault("VLLM_HIER_AR_H1_INT8_FD_MIN", str(1572864))
    os.environ.setdefault("VLLM_HIER_AR_H1_INT8_BLOCKS", "32")
    os.environ.setdefault("VLLM_HIER_AR_H1_FD_BLOCKS", "24")
    os.environ.setdefault("VLLM_HIER_AR_H2_CHUNKS", "6")
    os.environ.setdefault("VLLM_HIER_AR_H2_BLOCKS", "32")
    os.environ.setdefault("VLLM_HIER_AR_H2_INT8", "1")

    dist.init_process_group("gloo", rank=_RANK, world_size=_WORLD)
    # CPU (Gloo) group for every collective that must survive a rank-local
    # failure: the per-case rendezvous in `require()` and the final failure
    # count.  Created right after `init_process_group` so every rank builds the
    # same group order before `host_shm_all_reduce` gets involved.
    _GLOO_GROUP = dist.new_group(backend="gloo")
    sys.path.insert(0, args.overlays_dir)
    from host_shm_all_reduce import HostShmAllreduce, _load_hier_module  # noqa: E402

    if _RANK == 0:
        _load_hier_module()
    dist.barrier()
    ar = HostShmAllreduce(dist.group.WORLD, device=dev, max_size=41943040)
    assert ar._hier_mode and not ar.disabled, (
        f"rank {_RANK}: HierNv12 init failed: err={ar._local_error!r} "
        f"failed_ranks={ar._failed_ranks!r}"
    )
    _NCCL_GROUP = dist.new_group(backend="nccl")

    lib = ctypes.CDLL(args.so_path)
    for name, at in P.ARG_TYPES.items():
        kfn = getattr(lib, name)
        kfn.argtypes = list(at)
        kfn.restype = ctypes.c_int

    props = torch.cuda.get_device_properties(_RANK)
    print0(
        f"\nTrack E verification: world={_WORLD} "
        f"({props.name}, {props.multi_processor_count} SM/GPU), "
        f"so={args.so_path}"
    )
    print0(
        f"  hier_ag_max={ar.hier_ag_max} B, "
        f"VLLM_HIER_AG_CHUNKED={os.environ.get('VLLM_HIER_AG_CHUNKED')}, "
        f"VLLM_OPT_TP_LOCAL_PROB_SAMPLE={os.environ.get('VLLM_OPT_TP_LOCAL_PROB_SAMPLE')}"
    )

    def _run_suite(tag: str, fn, *a):
        """Run one suite, turning any exception into a recorded failure.

        Without this an exception on one rank would abort that rank before the
        final reduction while its peers kept going -- the surviving ranks then
        hang forever in NCCL.
        """
        try:
            fn(*a)
        except Exception as exc:  # noqa: BLE001 - a failure is data here
            import traceback

            record(
                tag,
                f"suite aborted: {tag}",
                False,
                f"{type(exc).__name__}: {exc} | {traceback.format_exc(limit=3)}",
            )

    try:
        _run_suite("s1", _suite1, ar, lib, dev)
        _run_suite("s1c", _suite1_idx64_slots, ar, lib, dev)
        _run_suite("s1b", _suite1_stat, ar, lib, dev)
        _run_suite("s2", _suite2_dense, ar, lib, dev)
        _run_suite("s2b", _suite2_mixed, ar, lib, dev)
        _run_suite("s2e", _suite2_idx64_draft64, ar, lib, dev)
        _run_suite("s2d", _suite2_degenerate, ar, lib, dev)
        _run_suite("s2c", _suite2_leviathan, ar, lib, dev)
        _run_suite("s3", _suite3, ar, lib, dev, args, args.skip_bench)
    finally:
        if not any(ar.error_flags()):
            record("s3", "HierNv12 error flags", True, "[0,0,0,0]")
        else:
            record("s3", "HierNv12 error flags", False, str(ar.error_flags()))
        ar.close()

    # `_report()` only sees rank 0's list, so a failure on rank 1..3 would have
    # been masked; sum the local failure counts across the world first.  The
    # reduction runs on the *CPU* Gloo group, so a rank whose NCCL state is
    # broken still participates.
    fails_t = torch.zeros(1, dtype=torch.int64)  # CPU tensor, Gloo group
    fails_t[0] = sum(1 for r in _RESULTS if not r[2])
    dist.all_reduce(fails_t, op=dist.ReduceOp.SUM, group=_GLOO_GROUP)
    total_fails = int(fails_t.item())
    if _RANK == 0:
        rc = _report(total_fails)
    else:
        rc = 1 if total_fails else 0
    dist.barrier()
    dist.destroy_process_group()
    return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Track E: TP-local prob sampling + chunked HierNv12 AG"
    )
    ap.add_argument(
        "--cpu-selftest",
        action="store_true",
        help="run the patcher / guard / AG-math selftest on CPU (no CUDA)",
    )
    ap.add_argument(
        "--so-path",
        default=os.environ.get(
            "VLLM_HDLAB_SM80_KERNELS_SO", "/opt/hdlab/libsm80_kernels.so"
        ),
    )
    ap.add_argument(
        "--overlays-dir",
        default=os.environ.get(
            "OVERLAYS_DIR",
            os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "overlays",
            ),
        ),
    )
    ap.add_argument("--skip-bench", action="store_true")
    ap.add_argument(
        "--allow-inline-fallback",
        action="store_true",
        help=(
            "accept an inline replica of the chunked AllGather block when the "
            "overlays dir has no patched cuda_communicator.py (partial "
            "coverage; without this flag the run FAILS closed)"
        ),
    )
    args = ap.parse_args(argv)
    if args.cpu_selftest:
        return cpu_selftest()
    if not torch.cuda.is_available():
        print(
            "No CUDA device on this host: run "
            "`--cpu-selftest` (CPU) or `torchrun --nproc_per_node=4 <this file>` "
            "on the 4-GPU box."
        )
        return 1
    return gpu_main(args)


if __name__ == "__main__":
    raise SystemExit(main())


