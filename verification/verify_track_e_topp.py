#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verification for Track E exact TP-local top_p/top_k sampling.

Modes:
  --cpu-selftest   macOS CPU: patcher hygiene, ABI parity, fail-closed guards
                   (mocked kernels/collectives; no CUDA, no vLLM).
  --gpu-test       CUDA box: exactness vs FP64 reference, top-64 cut invariant,
                   dtypes/temps/top_p/top_k sweep, pathological fail-closed
                   cases, Monte Carlo statistical checks (non-spec + spec
                   verify/residual), determinism, latency microbench.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import ctypes
import io
import os
import re
import shutil
import stat
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import patch_track_e_topp as P  # noqa: E402

_RESULTS: list[tuple[str, bool, str]] = []


def record(suite: str, case: str, ok: bool, detail: str = "") -> bool:
    _RESULTS.append((f"{suite}::{case}", bool(ok), detail))
    flag = "PASS" if ok else "FAIL"
    print(f"  [{flag}] {suite} :: {case}" + (f" -- {detail}" if detail else ""))
    sys.stdout.flush()
    return ok


def require(suite: str, case: str, fn) -> bool:
    try:
        out = fn()
        if out is None:
            return record(suite, case, True)
        if isinstance(out, tuple):
            return record(suite, case, bool(out[0]), str(out[1]) if len(out) > 1 else "")
        return record(suite, case, bool(out))
    except Exception as exc:  # noqa: BLE001
        import traceback

        return record(
            suite,
            case,
            False,
            f"{type(exc).__name__}: {exc} | {traceback.format_exc(limit=2)}",
        )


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


# ===========================================================================
# CPU-only patcher + guard selftest
# ===========================================================================
SPEC_EXPECTED = {
    "sm80_tp_local_topk64_lse": (
        "c_void_p", "c_int64", "c_int", "c_void_p", "c_void_p", "c_int",
        "c_void_p", "c_void_p", "c_int", "c_int", "c_int", "c_int",
        "c_void_p",
    ),
    "sm80_tp_topk_topp_sample": (
        "c_void_p", "c_void_p", "c_int", "c_void_p", "c_void_p", "c_void_p",
        "c_void_p", "c_void_p", "c_void_p", "c_void_p", "c_int", "c_int",
        "c_int", "c_void_p",
    ),
    "sm80_tp_topk_topp_sample_async": (
        "c_void_p", "c_void_p", "c_int", "c_void_p", "c_void_p", "c_void_p",
        "c_void_p", "c_void_p", "c_void_p", "c_void_p", "c_int", "c_int",
        "c_int", "c_void_p",
    ),
    "sm80_tp_topk_topp_verify_spec": (
        "c_void_p", "c_void_p", "c_int", "c_void_p", "c_void_p", "c_int",
        "c_void_p", "c_void_p", "c_void_p", "c_void_p", "c_void_p",
        "c_void_p", "c_void_p", "c_void_p", "c_int", "c_int", "c_int",
        "c_int", "c_void_p",
    ),
    "sm80_tp_topk_topp_verify_spec_async": (
        "c_void_p", "c_void_p", "c_int", "c_void_p", "c_void_p", "c_int",
        "c_void_p", "c_void_p", "c_void_p", "c_void_p", "c_void_p",
        "c_void_p", "c_void_p", "c_void_p", "c_int", "c_int", "c_int",
        "c_int", "c_void_p",
    ),
}

_CT_NAMES = {
    "c_void_p": ctypes.c_void_p,
    "c_int": ctypes.c_int,
    "c_int64": ctypes.c_int64,
}

FIXTURE_MODEL_RUNNER = '''#!/usr/bin/env python3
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

    def _try_tp_local_prob_sample(self, hidden_states, input_batch, grammar_output):
        return None

    def sample(self, hidden_states, input_batch, grammar_output):
        fast_greedy = self._try_tp_local_greedy_sample(
            hidden_states, input_batch, grammar_output
        )
        if fast_greedy is not None:
            return fast_greedy
        # BEGIN OPT20PCT_TRACK_E_PROB_SAMPLE_CALL
        fast_prob = self._try_tp_local_prob_sample(
            hidden_states, input_batch, grammar_output
        )
        if fast_prob is not None:
            return fast_prob
        # END OPT20PCT_TRACK_E_PROB_SAMPLE_CALL
        return None
'''


def _parse_injected_argtypes(src: str) -> dict[str, tuple[str, ...]]:
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(getattr(t, "id", None) == "_argtypes" for t in node.targets):
            continue
        assert isinstance(node.value, ast.Dict)
        out = {}
        for k, v in zip(node.value.keys, node.value.values):
            assert isinstance(k, ast.Constant) and isinstance(k.value, str)
            names = []
            for elt in v.elts:
                assert isinstance(elt, ast.Attribute), ast.dump(elt)
                names.append(elt.attr)
            out[k.value] = tuple(names)
        return out
    raise AssertionError("no `_argtypes = {...}` in injected source")


def _parse_cu_extern_counts(cu_path: str) -> dict[str, int]:
    src = open(cu_path, encoding="utf-8").read()
    out = {}
    pat = re.compile(r'extern\s+"C"\s+int\s+(\w+)\s*\((.*?)\)\s*\{', re.S)
    for m in pat.finditer(src):
        name = m.group(1)
        params = m.group(2)
        depth = 0
        count = 0
        if params.strip():
            count = 1
            for ch in params:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                elif ch == "," and depth == 0:
                    count += 1
        out[name] = count
    return out


def _selftest_patcher(td: str) -> None:
    suite = "patch"
    ovl = os.path.join(td, "overlays")
    os.makedirs(ovl, exist_ok=True)
    mr = os.path.join(ovl, "model_runner.py")
    with open(mr, "w", encoding="utf-8") as f:
        f.write(FIXTURE_MODEL_RUNNER)
    os.chmod(mr, 0o640)
    mode_before = stat.S_IMODE(os.stat(mr).st_mode)

    def _first_pass():
        assert P.patch_model_runner(mr) == 1
        src = open(mr, encoding="utf-8").read()
        for mark in (P.BEGIN_METHODS, P.END_METHODS, P.BEGIN_CALL, P.END_CALL):
            assert src.count(mark) == 1, f"missing/dup {mark}"
        assert src.index(P.BEGIN_METHODS) < src.index(P.END_METHODS)
        assert src.index(P.BEGIN_METHODS) < src.index("def _try_tp_local_greedy_sample")
        lines = src.splitlines()
        end_prob = next(i for i, l in enumerate(lines) if l.strip() == "# END OPT20PCT_TRACK_E_PROB_SAMPLE_CALL")
        assert lines[end_prob + 1].strip() == P.BEGIN_CALL, (
            "call block not immediately after prob call: " + repr(lines[end_prob + 1:end_prob + 2])
        )
        return True, "blocks applied at exact anchors"

    require(suite, "pass1 applies both blocks", _first_pass)

    def _second_pass():
        assert P.patch_model_runner(mr) == 0, "rerun not idempotent"
        src = open(mr, encoding="utf-8").read()
        assert src.count(P.BEGIN_METHODS) == 1 and src.count(P.BEGIN_CALL) == 1
        return True, "0 edits"

    require(suite, "pass2 is a 0-edit no-op", _second_pass)

    def _stale_upgrade():
        src = open(mr, encoding="utf-8").read()
        stale = src.replace(
            '"VLLM_OPT_TP_LOCAL_TOP_P", "1"',
            '"VLLM_OPT_TP_LOCAL_TOP_P", "1"  # stale rev',
            1,
        )
        assert stale != src
        with open(mr, "w", encoding="utf-8") as f:
            f.write(stale)
        assert P.patch_model_runner(mr) == 1
        out = open(mr, encoding="utf-8").read()
        assert "stale rev" not in out
        assert out.count(P.BEGIN_METHODS) == 1
        tail = out.split(P.END_METHODS, 1)[1]
        assert tail.startswith("\n\n    def _try_tp_local_greedy_sample("), (
            f"blank-line drift: {tail[:50]!r}"
        )
        assert P.patch_model_runner(mr) == 0
        return True, "stale block replaced in place, no blank-line drift"

    require(suite, "stale marker block upgraded in place", _stale_upgrade)

    def _malformed_and_missing():
        # half-present marker
        half = os.path.join(td, "half.py")
        with open(half, "w", encoding="utf-8") as f:
            f.write(FIXTURE_MODEL_RUNNER + "\n" + P.BEGIN_METHODS + "\n")
        before = open(half, encoding="utf-8").read()
        try:
            P.patch_model_runner(half)
        except RuntimeError as exc:
            assert "half-present" in str(exc)
        else:
            raise AssertionError("half marker accepted")
        assert open(half, encoding="utf-8").read() == before

        # duplicate marker
        src = open(mr, encoding="utf-8").read()
        block = src[src.index(P.BEGIN_METHODS): src.index(P.END_METHODS) + len(P.END_METHODS)]
        dup = os.path.join(td, "dup.py")
        with open(dup, "w", encoding="utf-8") as f:
            f.write(src + "\n" + block + "\n")
        before = open(dup, encoding="utf-8").read()
        try:
            P.patch_model_runner(dup)
        except RuntimeError as exc:
            assert "duplicate" in str(exc)
        else:
            raise AssertionError("duplicate marker accepted")
        assert open(dup, encoding="utf-8").read() == before

        # missing anchor
        bad = os.path.join(td, "bad.py")
        with open(bad, "w", encoding="utf-8") as f:
            f.write("class GPUModelRunner:\n    def sample(self):\n        return 1\n")
        before = open(bad, encoding="utf-8").read()
        try:
            P.patch_model_runner(bad)
        except RuntimeError as exc:
            assert "anchor" in str(exc), str(exc)
        else:
            raise AssertionError("missing anchor accepted")
        assert open(bad, encoding="utf-8").read() == before
        return True, "half/dup/missing all fail loudly, untouched"

    require(suite, "malformed markers & missing anchors fail closed", _malformed_and_missing)

    def _dry_run_and_check():
        dst = os.path.join(td, "dry.py")
        with open(dst, "w", encoding="utf-8") as f:
            f.write(FIXTURE_MODEL_RUNNER)
        before = open(dst, encoding="utf-8").read()
        with contextlib.redirect_stdout(io.StringIO()):
            # --check before patch: 1, no write
            assert P.main(["--overlays-dir", td, "--check"]) == 1
            assert open(dst, encoding="utf-8").read() == before
            # --dry-run writes nothing
            assert P.main(["--overlays-dir", td, "--dry-run"]) == 0
            assert open(dst, encoding="utf-8").read() == before
            # broken candidate block fails dry-run compile
            real = P.TOPP_METHODS_BLOCK
            P.TOPP_METHODS_BLOCK = real.replace(
                '        if os.environ.get("VLLM_OPT_TP_LOCAL_TOP_P", "1") != "1":\n',
                '        if os.environ.get("VLLM_OPT_TP_LOCAL_TOP_P", "1") != "1"\n',
                1,
            )
            try:
                try:
                    P.patch_model_runner(dst, write=False)
                except SyntaxError:
                    pass
                else:
                    raise AssertionError("dry-run blessed non-compiling block")
            finally:
                P.TOPP_METHODS_BLOCK = real
            assert open(dst, encoding="utf-8").read() == before
        # apply then --check = 0
        with contextlib.redirect_stdout(io.StringIO()):
            assert P.main(["--overlays-dir", td]) == 0
            assert P.main(["--overlays-dir", td, "--check"]) == 0
        return True, "--check/--dry-run semantics + candidate compile"

    # put a fresh model_runner in td for CLI tests above
    with open(os.path.join(td, "model_runner.py"), "w", encoding="utf-8") as f:
        f.write(FIXTURE_MODEL_RUNNER)
    require(suite, "--dry-run / --check behaviour", _dry_run_and_check)
    # restore patched mr for ABI check (the CLI test patched td/model_runner.py too)
    with open(mr, "w", encoding="utf-8") as f:
        f.write(open(os.path.join(td, "model_runner.py"), encoding="utf-8").read())
    os.chmod(mr, mode_before)

    def _compile_mode():
        import py_compile

        py_compile.compile(mr, cfile=mr + ".chk.pyc", doraise=True)
        os.unlink(mr + ".chk.pyc")
        assert stat.S_IMODE(os.stat(mr).st_mode) == mode_before, "mode lost"
        return True, "py_compile clean, mode 0640 preserved"

    require(suite, "py_compile + file mode preserved", _compile_mode)

    def _abi_parity():
        src = open(mr, encoding="utf-8").read()
        injected = _parse_injected_argtypes(src)
        cu_local = os.path.join(HERE, "tp_local_topp_sm80.cu")
        cu_path = (
            cu_local
            if os.path.exists(cu_local)
            else os.path.join(os.path.dirname(HERE), "kernels", "tp_local_topp_sm80.cu")
        )
        cu_counts = _parse_cu_extern_counts(cu_path)
        assert set(cu_counts) == set(P.ARG_TYPES), (
            f"cu exports {sorted(cu_counts)} != ARG_TYPES {sorted(P.ARG_TYPES)}"
        )
        assert set(injected) == set(P.ARG_TYPES), (
            f"injected {sorted(injected)} != ARG_TYPES {sorted(P.ARG_TYPES)}"
        )
        assert set(SPEC_EXPECTED) == set(P.ARG_TYPES)
        for name, spec in SPEC_EXPECTED.items():
            assert cu_counts[name] == len(spec), (
                f"{name}: cu declares {cu_counts[name]} params, spec {len(spec)}"
            )
            assert len(P.ARG_TYPES[name]) == len(spec), (
                f"{name}: ARG_TYPES {len(P.ARG_TYPES[name])} != {len(spec)}"
            )
            assert len(injected[name]) == len(spec), (
                f"{name}: injected {len(injected[name])} != {len(spec)}"
            )
            assert tuple(injected[name]) == spec, (
                f"{name}: injected ctypes {injected[name]} != spec {spec}"
            )
            want = tuple(_CT_NAMES[n] for n in spec)
            assert tuple(P.ARG_TYPES[name]) == want, (
                f"{name}: ARG_TYPES {P.ARG_TYPES[name]} != spec {want}"
            )
        return True, (
            "5 symbols, 13/14/14/19/19 params: .cu == ARG_TYPES == injected _argtypes"
        )

    require(suite, "C ABI param parity (.cu / ARG_TYPES / injected)", _abi_parity)


# ---------------------------------------------------------------------------
# Fake torch facade + mock kernels for guard tests
# ---------------------------------------------------------------------------
_CT_DEVICE = torch.device("cuda", 0)


def _unwrap(x):
    return x._t if isinstance(x, _CT) else x


class _CT:
    __slots__ = ("_t", "is_cuda", "ptr", "dev", "item_value")

    def __init__(self, t, is_cuda=True, ptr=None, device=None, item_value=None):
        self._t = t
        self.is_cuda = is_cuda
        self.ptr = ptr
        self.dev = device if device is not None else _CT_DEVICE
        self.item_value = item_value

    @property
    def dtype(self):
        return self._t.dtype

    @property
    def device(self):
        return self.dev

    @property
    def shape(self):
        return self._t.shape

    def dim(self):
        return self._t.dim()

    def ndim(self):
        return self._t.dim()

    def numel(self):
        return self._t.numel()

    def size(self, *a):
        return self._t.size(*a) if a else self._t.shape

    def element_size(self):
        return self._t.element_size()

    def data_ptr(self):
        return self.ptr if self.ptr is not None else id(self)

    def stride(self, i=0):
        return self._t.stride(i)

    def is_contiguous(self):
        return self._t.is_contiguous()

    def contiguous(self, *a, **k):
        return _CT(self._t.contiguous(), self.is_cuda, device=self.dev)

    def view(self, *a):
        return _CT(self._t.view(*a), self.is_cuda, device=self.dev)

    def reshape(self, *a):
        return _CT(self._t.reshape(*a), self.is_cuda, device=self.dev)

    def to(self, dtype=None, **k):
        return _CT(self._t.to(dtype), self.is_cuda, device=self.dev)

    def new_ones(self, n):
        return _CT(self._t.new_ones(n), self.is_cuda, device=self.dev)

    def item(self):
        if self.item_value is not None:
            return self.item_value
        return self._t.item()

    def copy_(self, other):
        self._t.copy_(_unwrap(other))
        return self

    def __getitem__(self, k):
        return _CT(self._t[_unwrap(k)], self.is_cuda, device=self.dev)

    def __len__(self):
        return len(self._t)

    def __repr__(self):
        return f"_CT({tuple(self._t.shape)}, {self._t.dtype})"


class _FakeCuda:
    class _Stream:
        cuda_stream = 0x7F0000

    def device(self, dev=None):
        return contextlib.nullcontext()

    def current_stream(self, dev=None):
        return self._Stream()

    def is_current_stream_capturing(self):
        return False

    def set_device(self, *a, **k):
        pass

    def synchronize(self, *a, **k):
        pass


def _shape_of(args):
    if len(args) == 1 and isinstance(args[0], (tuple, list)):
        return tuple(args[0])
    return tuple(args)


class _FakeTorch:
    def __init__(self):
        self.cuda = _FakeCuda()
        self.ones_item = 1

    def __getattr__(self, name):
        return getattr(torch, name)

    def empty(self, *shape, dtype=None, device=None, **kw):
        return _CT(torch.empty(_shape_of(shape), dtype=dtype or torch.float32))

    def zeros(self, *shape, dtype=None, device=None, **kw):
        return _CT(torch.zeros(_shape_of(shape), dtype=dtype or torch.float32))

    def ones(self, *shape, dtype=None, device=None, **kw):
        return _CT(
            torch.ones(_shape_of(shape), dtype=dtype or torch.float32),
            item_value=self.ones_item,
        )

    def full(self, shape, fill_value, dtype=None, device=None, **kw):
        return _CT(
            torch.full(tuple(shape), fill_value, dtype=dtype or torch.float32)
        )


_FAKE_TORCH = _FakeTorch()


class _Blank:
    pass


@contextlib.contextmanager
def fake_modules(stubs: dict[str, object]):
    pub: dict[str, object] = {"torch": _FAKE_TORCH}
    for dotted, mod in stubs.items():
        parts = dotted.split(".")
        for i in range(1, len(parts) + 1):
            key = ".".join(parts[:i])
            pub.setdefault(key, mod if i == len(parts) else _Blank())
            if i == len(parts):
                pub[key] = mod
    old = {k: sys.modules.get(k) for k in pub}
    try:
        sys.modules.update(pub)
        yield
    finally:
        for k, v in old.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


class _MockKernel:
    def __init__(self, name):
        self.name = name
        self.calls = []
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        self.calls.append(args)
        return 0


class _MockLib:
    def __init__(self):
        self.kernels = {n: _MockKernel(n) for n in SPEC_EXPECTED}
        for n, k in self.kernels.items():
            setattr(self, n, k)

    def reset(self):
        for k in self.kernels.values():
            k.calls.clear()

    def total_calls(self):
        return sum(len(k.calls) for k in self.kernels.values())


class _StubAG:
    def __init__(self, tp):
        self.tp = tp
        self.calls = []

    def __call__(self, pkt):
        self.calls.append(pkt)
        rows = pkt.shape[0]
        return _CT(torch.zeros((rows, self.tp * 132), dtype=torch.float32))


class _StubNSR:
    def __init__(self):
        self.calls = []

    def __call__(self, num_sampled, seq_lens, cu, idx, prefill):
        self.calls.append((num_sampled, seq_lens, cu, idx, prefill))
        n = num_sampled.shape[0] if hasattr(num_sampled, "shape") else 1
        return (
            _CT(torch.zeros((n,), dtype=torch.int32)),
            _CT(torch.zeros((n,), dtype=torch.int32)),
        )


class _StubGDS:
    def __init__(self, rows):
        self.rows = rows
        self.calls = []

    def __call__(self, input_ids, positions, logits_indices, expanded_idx, local_pos, prefill):
        self.calls.append((input_ids, positions, logits_indices, expanded_idx, local_pos, prefill))
        return (
            _CT(torch.zeros((self.rows,), dtype=torch.int32)),
            _CT(torch.arange(self.rows, dtype=torch.int64)),
        )


class _Arr:
    def __init__(self, np_arr, gpu_dtype=None, is_cuda=True, contiguous=True):
        self.np = np_arr
        dt = gpu_dtype or (
            torch.int64 if np_arr.dtype.kind in "iu" and np_arr.dtype.itemsize > 4
            else torch.float32 if np_arr.dtype.kind == "f"
            else torch.int32
        )
        if contiguous:
            self.gpu = _CT(torch.zeros((max(1, np_arr.shape[0]),), dtype=dt), is_cuda=is_cuda)
        else:
            self.gpu = _CT(torch.zeros((2, max(1, np_arr.shape[0])), dtype=dt).t(), is_cuda=is_cuda)


class _SamplingStates:
    def __init__(self, n, temp, vocab_size, top_p, top_k, min_p):
        temps = np.asarray(temp, dtype=np.float32)
        if temps.size < n:
            temps = np.resize(temps, n)
        self.temperature = _Arr(temps[:n])
        self.seeds = _Arr(np.arange(n, dtype=np.int64) + 1234)
        self.top_p = _Arr(np.full((n,), float(top_p), dtype=np.float32))
        self.top_k = _Arr(np.full((n,), int(top_k), dtype=np.int32))
        self.min_p = _Arr(np.full((n,), float(min_p), dtype=np.float32))
        self.vocab_size = vocab_size


class _Case:
    def __init__(
        self,
        ns,
        *,
        spec=False,
        rows=3,
        num_reqs=3,
        width=6,
        shard_cols=64,
        tp=4,
        org_vocab=250,
        temps=(0.7,),
        top_p=0.95,
        top_k=None,
        min_p=0.0,
        may_mask=None,
        penalty=False,
        logit_bias=False,
        bad_words=False,
        thinking_budget=False,
        custom_proc=False,
        missing_lps=False,
        logprobs_dims=None,
        enabled=True,
        grammar=None,
        draft_logits=False,
        lora=False,
        temp_contig=True,
        top_p_contig=True,
        top_k_contig=True,
    ):
        self.ns = ns
        self.spec = spec
        self.rows = rows
        self.num_reqs = num_reqs
        self.width = width
        self.tp = tp
        self.enabled = enabled
        self.lib = _MockLib()
        so_path = "/mock/libtp_local_topp_sm80.so"
        self.env = {
            "VLLM_OPT_TP_LOCAL_TOP_P": "1" if enabled else "0",
            "OPT_TP_LOCAL_TOPP_LIB": so_path,
            "VLLM_OPT_TP_LOCAL_PROB_SAMPLE": "0",
        }
        self.log = ns["logger"]
        if not hasattr(self.log, "lines"):
            self.log.lines = ns["LOG_LINES"]
        self.log.lines.clear()
        self.log._seen.clear()

        rng = np.random.default_rng(7)
        self._logits_np = rng.standard_normal((rows, shard_cols)).astype(np.float32)
        self.logits = _CT(torch.from_numpy(self._logits_np).to(torch.bfloat16))
        self.logits_calls = 0

        class _ComputeLocal:
            def __call__(_self, hidden):
                self.logits_calls += 1
                return self.logits

        compute_local = _ComputeLocal()
        lm_head = type("LMHead", (), {})()
        lm_head.tp_size = tp
        lm_head.num_embeddings_per_partition = shard_cols
        lm_head.shard_indices = type(
            "Shard",
            (),
            {
                "padded_org_vocab_start_index": 0,
                "org_vocab_start_index": 0,
                "num_added_elements": 0,
                "num_added_elements_padded": 0,
                "num_org_elements": shard_cols,
            },
        )()
        if lora:
            lm_head.base_layer = object()
        lp = type("LogitsProc", (), {})()
        lp.use_all_gather = True
        lp.logits_as_input = False
        lp.soft_cap = None
        lp.scale = 1.0
        lp.org_vocab_size = org_vocab
        self.lm_head = lm_head
        self.lp = lp
        lm_model = type("LMModel", (), {})()
        lm_model.yoco_prefill_only = False
        lm_model.compute_logits_local = compute_local
        lm_model.lm_head = lm_head
        lm_model.logits_processor = lp
        self.model = type(
            "Model",
            (),
            {"language_model": lm_model, "compute_logits_local": compute_local},
        )()

        top_k_val = org_vocab if top_k is None else int(top_k)
        ss_n = max(num_reqs, len(temps), rows)
        self.ss = _SamplingStates(
            ss_n, temps, vocab_size=int(org_vocab), top_p=top_p,
            top_k=top_k_val, min_p=min_p,
        )
        if not temp_contig:
            self.ss.temperature = _Arr(self.ss.temperature.np, contiguous=False)
        if not top_p_contig:
            self.ss.top_p = _Arr(self.ss.top_p.np, contiguous=False)
        if not top_k_contig:
            self.ss.top_k = _Arr(self.ss.top_k.np, contiguous=False)

        self.sampler = type("Sampler", (), {})()
        self.sampler.compute_nans = False
        self.sampler.return_sampling_mask = False
        self.sampler.trace_replay_state = None
        self.sampler.use_fp64_gumbel = False
        self.sampler.sampling_states = self.ss
        if may_mask is None:
            may_mask = bool(
                (float(top_p) < 1.0)
                or (int(top_k_val) < int(org_vocab))
                or (float(min_p) > 0.0)
                or penalty
                or logit_bias
                or bad_words
                or thinking_budget
                or custom_proc
            )
        self.sampler.may_mask_logits = np.full((ss_n,), bool(may_mask), dtype=bool)
        tbs = type("ThinkingBudgetState", (), {})()
        tbs.enabled = bool(thinking_budget)
        tbs.use_thinking_budget = np.full((ss_n,), bool(thinking_budget), dtype=bool)
        self.sampler.thinking_budget_state = tbs
        lbs = type("LogitBiasState", (), {})()
        lbs.use_logit_bias = np.full((ss_n,), bool(logit_bias), dtype=bool)
        ps = type("PenaltiesState", (), {})()
        ps.use_penalty = np.full((ss_n,), bool(penalty), dtype=bool)
        bws = type("BadWordsState", (), {})()
        bws.num_bad_words = type(
            "NBW", (), {"np": np.full((ss_n,), 1 if bad_words else 0, dtype=np.int32)}
        )()
        if not missing_lps:
            procs = [lbs, ps, bws]
            if custom_proc:
                procs.append(type("CustomLogitsProcessor", (), {})())
            self.sampler.logits_processors = procs
        self.sampler.get_logprobs_dims = lambda idx: logprobs_dims
        self.sampler.req_states = type(
            "ReqStates",
            (),
            {"prefill_len": type("P", (), {"gpu": _CT(torch.zeros((4,), dtype=torch.int32))})()},
        )()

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
        self.runner.model_state = type("ModelState", (), {"num_new_sampled_tokens_per_step": 1})()
        if spec:
            rs = type("RejectionSampler", (), {})()
            rs.use_block_verification = False
            rs.watermark_key = None
            rs.synthetic_conditional_rates = None
            rs.fly_window_size = 0
            rs.num_speculative_steps = width - 1
            self.runner.rejection_sampler = rs
            self.runner.speculator = type("Spec", (), {"draft_logits": object() if draft_logits else None})()
            self.runner.decode_query_len = width

        slots = list(range(num_reqs))
        idx_gpu = _CT(torch.tensor(slots, dtype=torch.int32))
        ib = type("InputBatch", (), {})()
        ib.num_reqs = num_reqs
        ib.num_draft_tokens = width - 1 if spec else 0
        ib.logits_indices = _CT(torch.arange(rows, dtype=torch.int64))
        ib.idx_mapping_np = np.asarray(slots, dtype=np.int64)
        ib.expanded_idx_mapping = _CT(torch.arange(rows, dtype=torch.int32))
        ib.idx_mapping = idx_gpu
        ib.positions = _CT(torch.arange(rows, dtype=torch.int64))
        ib.seq_lens = _CT(torch.full((num_reqs,), 8, dtype=torch.int32))
        ib.cu_num_logits = _CT(torch.arange(num_reqs + 1, dtype=torch.int32) * (width if spec else 1))
        ib.cu_num_logits_np = np.arange(num_reqs + 1, dtype=np.int64) * (width if spec else 1)
        ib.input_ids = _CT(torch.zeros((rows,), dtype=torch.int32))
        ib.expanded_local_pos = _CT(torch.zeros((rows,), dtype=torch.int32))
        self.input_batch = ib
        self.hidden_states = _CT(torch.zeros((rows, 8), dtype=torch.bfloat16))
        self.ag = _StubAG(tp)
        self.nsr = _StubNSR()
        self.gds = _StubGDS(rows)
        self.grammar = grammar
        # install cached mock lib on the fixture class
        ns["GPUModelRunner"]._opt_topp_lib_state = (so_path, self.lib)

    def stubs(self):
        cols = type("ColumnsMod", (), {})()
        cols.all_gather_columns = self.ag
        ibm = type("InputBatchMod", (), {})()
        ibm.get_num_sampled_and_rejected = self.nsr
        rsm = type("RejMod", (), {})()
        rsm.gather_draft_sampled = self.gds
        return {
            "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.columns": cols,
            "vllm.v1.worker.gpu.input_batch": ibm,
            "vllm.v1.worker.gpu.spec_decode.rejection_sampler": rsm,
        }

    def call(self):
        with env(**self.env), fake_modules(self.stubs()):
            return self.runner._try_tp_local_topp_sample(
                self.hidden_states, self.input_batch, self.grammar
            )

    def expect_none_pre_gemm(self):
        out = self.call()
        if out is not None:
            return False, f"expected None, got {type(out)}"
        if self.logits_calls != 0:
            return False, f"GEMM ran {self.logits_calls}x before guard"
        if self.lib.total_calls() != 0:
            return False, f"{self.lib.total_calls()} kernel calls before guard"
        if self.ag.calls:
            return False, "collective ran before guard"
        return True, "None, 0 GEMM / 0 kernel / 0 collective"

    def expect_none_uncertified(self):
        _FAKE_TORCH.ones_item = 0
        try:
            out = self.call()
        finally:
            _FAKE_TORCH.ones_item = 1
        if out is not None:
            return False, f"expected None when all_certified=0, got {type(out)}"
        if self.logits_calls != 1:
            return False, f"expected 1 GEMM, got {self.logits_calls}"
        return True, "all_certified=0 -> None (fallback)"

    def expect_fast(self):
        out = self.call()
        if out is None:
            return False, "fell back"
        if len(out) != 3:
            return False, f"expected 3-tuple, got {len(out)}"
        snout, ns, nr = out
        if getattr(snout, "sampled_token_ids", None) is None:
            return False, "SamplerOutput.sampled_token_ids is None"
        if ns is None or nr is None:
            return False, "num_sampled/num_rejected None"
        if self.logits_calls != 1:
            return False, f"GEMM ran {self.logits_calls}x"
        for name, spec in SPEC_EXPECTED.items():
            calls = self.lib.kernels[name].calls
            for c in calls:
                if len(c) != len(spec):
                    return False, f"{name}: called with {len(c)} args, want {len(spec)}"
        return True, "fast path returned SamplerOutput, arg counts match ABI"


def _selftest_guards(td: str) -> None:
    suite = "guards"
    # load fixture namespace once with fake torch bound to its `torch` global
    with open(os.path.join(td, "model_runner.py"), "w", encoding="utf-8") as f:
        f.write(FIXTURE_MODEL_RUNNER)
    mr = os.path.join(td, "model_runner.py")
    with contextlib.redirect_stdout(io.StringIO()):
        P.patch_model_runner(mr)
    src = open(mr, encoding="utf-8").read()
    ns = {"__name__": "topp_fixture_model_runner"}
    old_torch = sys.modules.get("torch")
    sys.modules["torch"] = _FAKE_TORCH
    try:
        exec(compile(src, mr, "exec"), ns)
    finally:
        if old_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = old_torch

    cases = [
        ("env=0", dict(enabled=False)),
        ("min_p>0", dict(min_p=0.05)),
        ("top_p<=0", dict(top_p=0.0)),
        ("top_p=NaN", dict(top_p=float("nan"))),
        ("top_k<=0", dict(top_k=0)),
        ("PenaltiesState active", dict(penalty=True)),
        ("LogitBiasState active", dict(logit_bias=True)),
        ("BadWordsState active", dict(bad_words=True)),
        ("ThinkingBudgetState active", dict(thinking_budget=True)),
        ("custom LogitsProcessor", dict(custom_proc=True)),
        ("missing logits_processors", dict(missing_lps=True)),
        ("logprobs", dict(logprobs_dims=(0, 1))),
        ("grammar", dict(grammar=object())),
        ("draft_logits", dict(spec=True, draft_logits=True, rows=18, num_reqs=3)),
        ("LoRA", dict(lora=True)),
        ("top_p=1 & top_k=V (prob-sample owns it)", dict(top_p=1.0, top_k=250)),
        ("non-contiguous temp", dict(temp_contig=False)),
        ("non-contiguous top_p", dict(top_p_contig=False)),
        ("non-contiguous top_k", dict(top_k_contig=False)),
    ]
    for label, kw in cases:
        c = _Case(ns, **kw)
        require(suite, label, c.expect_none_pre_gemm)

    # uncertified all_certified=0 non-spec and spec
    require(suite, "uncertified non-spec -> None", _Case(ns).expect_none_uncertified)
    spec_bad = _Case(ns, spec=True, rows=18, num_reqs=3, width=6)
    require(suite, "uncertified spec -> None", spec_bad.expect_none_uncertified)

    # success non-spec and spec
    ok_non = _Case(ns)
    require(suite, "fast path non-spec succeeds", ok_non.expect_fast)

    def _check_non_calls():
        c = _Case(ns)
        o, msg = c.expect_fast()
        assert o, msg
        assert len(c.lib.kernels["sm80_tp_local_topk64_lse"].calls) == 1
        assert len(c.lib.kernels["sm80_tp_topk_topp_sample"].calls) == 1
        assert len(c.ag.calls) == 1
        return True, "local+AG+sample exactly once"

    require(suite, "non-spec kernel call counts", _check_non_calls)

    ok_spec = _Case(ns, spec=True, rows=18, num_reqs=3, width=6)
    require(suite, "fast path spec succeeds", ok_spec.expect_fast)

    def _check_spec_calls():
        c = _Case(ns, spec=True, rows=18, num_reqs=3, width=6)
        o, msg = c.expect_fast()
        assert o, msg
        assert len(c.lib.kernels["sm80_tp_local_topk64_lse"].calls) == 1
        assert len(c.lib.kernels["sm80_tp_topk_topp_verify_spec"].calls) == 1
        assert len(c.ag.calls) == 1
        return True, "local+AG+verify_spec exactly once"

    require(suite, "spec kernel call counts", _check_spec_calls)


def _run_cpu_selftest() -> int:
    with tempfile.TemporaryDirectory(prefix="verify_topp_") as td:
        _selftest_patcher(td)
        _selftest_guards(td)
    failed = [r for r in _RESULTS if not r[1]]
    print(
        f"\n[cpu-selftest] {len(_RESULTS) - len(failed)}/{len(_RESULTS)} checks passed"
    )
    return 1 if failed else 0


# ===========================================================================
# GPU test (CUDA box)
# ===========================================================================
def _ref_nucleus(logits_f32, T, top_p, top_k):
    """Exact FP64 top-k/top-p nucleus: returns (ids, probs) per row."""
    z = logits_f32.double()
    if T > 0:
        z = z / float(T)
    V = z.shape[-1]
    k = int(top_k) if (0 < int(top_k) < V) else V
    vals, idx = torch.sort(z, dim=-1, descending=True, stable=True)
    if k < V:
        vals = vals[:, :k]
        idx = idx[:, :k]
        m = vals.max(dim=-1, keepdim=True).values
        p = torch.exp(vals - m)
        p = p / p.sum(dim=-1, keepdim=True)
    else:
        lse = torch.logsumexp(z, dim=-1, keepdim=True)
        p = torch.exp(vals - lse)
    out_ids, out_p = [], []
    for r in range(z.shape[0]):
        pr = p[r]
        if top_p < 1.0:
            c = torch.cumsum(pr, dim=0)
            mm = int((c >= float(top_p)).nonzero()[0].item())
            pr = pr[: mm + 1]
            ii = idx[r, : mm + 1]
            pr = pr / pr.sum()
        else:
            ii = idx[r]
        out_ids.append(ii)
        out_p.append(pr)
    return out_ids, out_p


def _bind_lib(path: str):
    lib = ctypes.CDLL(path)
    for name, at in P.ARG_TYPES.items():
        fn = getattr(lib, name)
        fn.argtypes = list(at)
        fn.restype = ctypes.c_int
    return lib


def _stream_ptr():
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


def _pack_local(lib, full_logits, tp, T, valid_cols=None, seeds=None, **kw):
    """Run local top-64 on TP shards (simulated) and gather packets."""
    M, V = full_logits.shape
    part = V // tp
    assert part * tp == V
    pkt_rows = []
    rank_data = []
    temp = torch.full((M,), float(T), dtype=torch.float32, device="cuda")
    idx_map = torch.arange(M, dtype=torch.int32, device="cuda")
    for r in range(tp):
        shard = full_logits[:, r * part: (r + 1) * part].contiguous()
        pkt = torch.zeros((M, 132), dtype=torch.float32, device="cuda")
        rc = lib.sm80_tp_local_topk64_lse(
            shard.data_ptr(), shard.stride(0) * shard.element_size(),
            1 if shard.dtype == torch.bfloat16 else
            2 if shard.dtype == torch.float16 else 0,
            None, idx_map.data_ptr(), 0, temp.data_ptr(), pkt.data_ptr(),
            M, M, part if valid_cols is None else valid_cols, r * part, _stream_ptr(),
        )
        assert rc == 0, f"local kernel rc={rc}"
        pkt_rows.append(pkt)
        rank_data.append(shard)
    gathered = torch.cat(pkt_rows, dim=1).contiguous()
    return gathered, temp, idx_map, rank_data, pkt_rows


def _check_top64_invariant(pkt_rows, rank_data, T):
    eps = 1e-5
    ok = True
    for pkt, shard in zip(pkt_rows, rank_data):
        M, valid = shard.shape
        cut = pkt[:, 130]
        # exact sorted values (scaled), 65th largest (index 64) must be <= cut
        z = shard.float()
        if T > 0:
            z = z / float(T)
        sorted_vals = torch.sort(z, dim=1, descending=True).values
        if valid > 64:
            omitted_max = sorted_vals[:, 64]
            if not bool(torch.all(omitted_max <= cut + eps)):
                return False
        # top-64 sorted descending values from packet
        pv = pkt[:, :64]
        if valid >= 64:
            true64 = sorted_vals[:, :64]
            # for non-overflow packets values should match exactly (within fp32)
            if not bool(torch.all((pv - true64).abs() <= eps)):
                # overflow packets may pick arbitrary members inside cutoff bin:
                # still packet sorted descending and cut >= max omitted
                d = pv[:, :-1] - pv[:, 1:]
                if not bool(torch.all(d >= -eps)):
                    return False
    return ok


def _sample_with_packets(lib, gathered, M, tp, T, top_p, top_k, seeds=None, pos=None):
    dev = "cuda"
    temp = torch.full((M,), float(T), dtype=torch.float32, device=dev)
    idx_map = torch.arange(M, dtype=torch.int32, device=dev)
    top_p_t = torch.full((M,), float(top_p), dtype=torch.float32, device=dev)
    top_k_t = torch.full((M,), int(top_k), dtype=torch.int32, device=dev)
    if seeds is None:
        seeds = torch.arange(M, dtype=torch.int64, device=dev) + 42
    if pos is None:
        pos = torch.arange(M, dtype=torch.int64, device=dev)
    sampled = torch.full((M, 1), -1, dtype=torch.int64, device=dev)
    cert = torch.ones((1,), dtype=torch.int32, device=dev)
    rc = lib.sm80_tp_topk_topp_sample(
        gathered.data_ptr(), idx_map.data_ptr(), 0, temp.data_ptr(),
        top_p_t.data_ptr(), top_k_t.data_ptr(), seeds.data_ptr(), pos.data_ptr(),
        sampled.data_ptr(), cert.data_ptr(), M, tp, int(1), _stream_ptr(),
    )
    # vocab_size patched below via extra helper when needed
    return rc, sampled, cert


def _call_sample(lib, gathered, M, tp, vocab, T, top_p, top_k, seeds, pos, idx_map=None):
    dev = "cuda"
    temp = torch.full((M,), float(T), dtype=torch.float32, device=dev)
    if idx_map is None:
        idx_map = torch.arange(M, dtype=torch.int32, device=dev)
    n = int(idx_map.max().item()) + 1 if M > 0 else 1
    top_p_t = torch.full((n,), float(top_p), dtype=torch.float32, device=dev)
    top_k_t = torch.full((n,), int(top_k), dtype=torch.int32, device=dev)
    temp_t = torch.full((n,), float(T), dtype=torch.float32, device=dev)
    sampled = torch.full((M, 1), -1, dtype=torch.int64, device=dev)
    cert = torch.ones((1,), dtype=torch.int32, device=dev)
    rc = lib.sm80_tp_topk_topp_sample(
        gathered.data_ptr(), idx_map.data_ptr(), 0, temp_t.data_ptr(),
        top_p_t.data_ptr(), top_k_t.data_ptr(), seeds.data_ptr(), pos.data_ptr(),
        sampled.data_ptr(), cert.data_ptr(), M, tp, int(vocab), _stream_ptr(),
    )
    return rc, sampled, cert


def _run_gpu_test(lib_path: str) -> int:
    lib = _bind_lib(lib_path)
    torch.manual_seed(0)
    V = 129280
    TP = 4
    part = V // TP
    dev = "cuda"

    def _logits(M, peaked=True):
        x = torch.randn((M, V), dtype=torch.float32, device=dev)
        if peaked:
            top = torch.randint(0, V, (M, 10), device=dev)
            x.scatter_(1, top, x.gather(1, top) + 14.0)
        return x

    # -- 1. top-64 / cut invariant + greedy exact -------------------------
    def _invariant_and_greedy():
        M = 6
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            full = _logits(M).to(dt)
            for T in (0.0, 0.7, 1.0):
                g, temp, idx_map, rdata, pkts = _pack_local(lib, full, TP, T)
                assert _check_top64_invariant(pkts, rdata, T), (dt, T)
                if T == 0.0:
                    seeds = torch.arange(M, dtype=torch.int64, device=dev)
                    pos = torch.arange(M, dtype=torch.int64, device=dev)
                    rc, sampled, cert = _call_sample(
                        lib, g, M, TP, V, 0.0, 0.95, V, seeds, pos, idx_map
                    )
                    assert rc == 0 and int(cert.item()) == 1
                    ref = full.float().argmax(dim=-1)
                    assert torch.equal(sampled[:, 0], ref), (
                        f"greedy mismatch {dt} {sampled[:,0].tolist()} vs {ref.tolist()}"
                    )
        return True, "BF16/FP16/FP32, top64 invariant + greedy bit-exact"

    require("gpu", "top64 invariant + greedy exact", _invariant_and_greedy)

    # -- 2. dtype/T/top_p/top_k sweep -------------------------------------
    def _sweep():
        M = 6
        n_ok = 0
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            full = _logits(M).to(dt)
            for T in (0.0, 0.7, 1.0):
                g, _, idx_map, rdata, pkts = _pack_local(lib, full, TP, T)
                assert _check_top64_invariant(pkts, rdata, T), (dt, T)
                for top_p in (0.5, 0.9, 0.95, 0.99):
                    for top_k in (1, 10, 50, V):
                        seeds = torch.arange(M, dtype=torch.int64, device=dev) + 7
                        pos = torch.arange(M, dtype=torch.int64, device=dev)
                        rc, sampled, cert = _call_sample(
                            lib, g, M, TP, V, T, top_p, top_k, seeds, pos, idx_map
                        )
                        assert rc == 0
                        if T > 0 and int(cert.item()) == 0:
                            continue
                        n_ok += 1
                        if T == 0.0:
                            ref = full.float().argmax(dim=-1)
                            assert torch.equal(sampled[:, 0], ref)
                        else:
                            # every sampled id must belong to the exact FP64 nucleus
                            ids_list, _ = _ref_nucleus(full.float(), T, top_p, top_k)
                            for r in range(M):
                                assert int(sampled[r, 0].item()) in set(
                                    ids_list[r].tolist()
                                )
        return True, f"sweep passed, {n_ok}/144 certified+exact"

    require("gpu", "dtype/T/top_p/top_k sweep", _sweep)

    # -- 3. pathological fail-closed --------------------------------------
    def _pathological():
        M = 4
        seeds = torch.arange(M, dtype=torch.int64, device=dev)
        pos = torch.arange(M, dtype=torch.int64, device=dev)
        # uniform logits -> all_certified == 0
        full = torch.zeros((M, V), dtype=torch.float32, device=dev)
        g, _, idx_map, _, _ = _pack_local(lib, full, TP, 1.0)
        rc, _, cert = _call_sample(lib, g, M, TP, V, 1.0, 0.95, V, seeds, pos, idx_map)
        assert rc == 0 and int(cert.item()) == 0, "uniform must fail closed"
        # flat 500 equal top tokens -> fail closed
        full = torch.randn((M, V), dtype=torch.float32, device=dev) * 0.01
        for r in range(M):
            full[r, :500] = 10.0
        g, _, idx_map, _, _ = _pack_local(lib, full, TP, 1.0)
        rc, _, cert = _call_sample(lib, g, M, TP, V, 1.0, 0.95, V, seeds, pos, idx_map)
        assert rc == 0 and int(cert.item()) == 0, "500-tie flat must fail closed"
        # NaN injection -> fail closed
        full = _logits(M)
        full[0, 123] = float("nan")
        g, _, idx_map, _, _ = _pack_local(lib, full, TP, 1.0)
        rc, _, cert = _call_sample(lib, g, M, TP, V, 1.0, 0.95, V, seeds, pos, idx_map)
        assert rc == 0 and int(cert.item()) == 0, "NaN must fail closed"
        # tie-breaking determinism (two equal top tokens -> smaller global id)
        full = _logits(M)
        full[:, 10] = 50.0
        full[:, 5] = 50.0
        full[:, 500] = 50.0
        for T in (0.0,):
            g, _, idx_map, _, _ = _pack_local(lib, full, TP, T)
            rc, s1, cert = _call_sample(lib, g, M, TP, V, T, 0.95, V, seeds, pos, idx_map)
            rc2, s2, _ = _call_sample(lib, g, M, TP, V, T, 0.95, V, seeds, pos, idx_map)
            assert rc == 0 and rc2 == 0 and int(cert.item()) == 1
            assert torch.equal(s1, s2), "not deterministic"
            assert bool(torch.all(s1[:, 0] == 5)), f"tie-break wrong: {s1[:,0].tolist()}"
        return True, "uniform/500-tie/NaN fail closed; tie-break deterministic"

    require("gpu", "pathological fail-closed + tie-break", _pathological)

    # -- 4. seeded determinism --------------------------------------------
    def _determinism():
        M = 12
        full = _logits(M)
        g, _, idx_map, _, _ = _pack_local(lib, full, TP, 1.0)
        seeds = torch.arange(M, dtype=torch.int64, device=dev) + 99
        pos = torch.arange(M, dtype=torch.int64, device=dev) + 3
        rc, s1, c1 = _call_sample(lib, g, M, TP, V, 1.0, 0.95, V, seeds, pos, idx_map)
        rc2, s2, c2 = _call_sample(lib, g, M, TP, V, 1.0, 0.95, V, seeds, pos, idx_map)
        assert rc == 0 and rc2 == 0 and int(c1.item()) == 1 and int(c2.item()) == 1
        assert torch.equal(s1, s2), "seeded draws not bit-identical"
        return True, "two identical runs bit-identical"

    require("gpu", "seeded determinism", _determinism)

    # -- 5. Monte Carlo statistical exactness -----------------------------
    def _monte_carlo():
        N = 20000
        # 10-token peaked nucleus, top_p=0.95
        row = torch.full((1, V), -20.0, dtype=torch.bfloat16, device=dev)
        top_ids = torch.tensor([10, 20, 30, 40, 50, 60, 70, 80, 90, 100], device=dev)
        vals = torch.tensor([3.0, 2.8, 2.6, 2.4, 2.2, 2.0, 1.9, 1.8, 1.7, 1.6], device=dev)
        row[0, top_ids] = vals.to(torch.bfloat16)
        g1, _, _, _, _ = _pack_local(lib, row, TP, 1.0)
        ids_ref, probs_ref = _ref_nucleus(row.float(), 1.0, 0.95, V)
        ids_ref = ids_ref[0].cpu().tolist()
        probs_ref = probs_ref[0].cpu().numpy()
        assert len(ids_ref) >= 2 and len(ids_ref) <= 10
        # non-spec: 20k independent rows sharing the same packet
        g_big = g1.repeat(N, 1).contiguous()
        seeds = torch.arange(N, dtype=torch.int64, device=dev) + 1000
        pos = torch.arange(N, dtype=torch.int64, device=dev)
        rc, sampled, cert = _call_sample(
            lib, g_big, N, TP, V, 1.0, 0.95, V, seeds, pos, None
        )
        assert rc == 0 and int(cert.item()) == 1
        s = sampled[:, 0].cpu().numpy()
        for tok, p in zip(ids_ref, probs_ref):
            cnt = int((s == tok).sum())
            exp = N * p
            sigma = max(1.0, (N * p * (1 - p)) ** 0.5)
            assert abs(cnt - exp) <= 4.0 * sigma, (
                f"non-spec tok={tok} cnt={cnt} exp={exp:.1f} sigma={sigma:.1f}"
            )
        # spec verify+residual: width=2, proposal q on same 10 tokens, slot0
        # marginal must equal p exactly (Leviathan residual identity).
        R = N
        g_spec = g1.repeat(2 * R, 1).contiguous()
        cu = torch.arange(R + 1, dtype=torch.int32, device=dev) * 2
        idx_map = torch.arange(R, dtype=torch.int32, device=dev)
        temp_t = torch.full((R,), 1.0, dtype=torch.float32, device=dev)
        top_p_t = torch.full((R,), 0.95, dtype=torch.float32, device=dev)
        top_k_t = torch.full((R,), V, dtype=torch.int32, device=dev)
        seeds_s = torch.arange(R, dtype=torch.int64, device=dev) + 5000
        pos_s = torch.arange(2 * R, dtype=torch.int64, device=dev)
        # proposal draft token per request: uniform over the 10 nucleus tokens.
        # Matches vLLM `gather_draft_sampled`: slot `2*r` holds input token
        # (poisoned with non-nucleus sentinel 99999), slot `2*r + 1` holds the
        # proposed draft token verified against row `2*r`.
        draft = torch.tensor(ids_ref, dtype=torch.int32, device=dev)
        draft_rows = draft[torch.arange(R, device=dev) % len(ids_ref)]
        draft_sampled = torch.full((2 * R,), 99999, dtype=torch.int32, device=dev)
        draft_sampled[1::2] = draft_rows
        sampled_s = torch.full((R, 2), -1, dtype=torch.int64, device=dev)
        out_ns = torch.zeros((R,), dtype=torch.int32, device=dev)
        cert_s = torch.ones((1,), dtype=torch.int32, device=dev)
        rc = lib.sm80_tp_topk_topp_verify_spec(
            g_spec.data_ptr(), draft_sampled.data_ptr(), 1, cu.data_ptr(),
            idx_map.data_ptr(), 0, temp_t.data_ptr(), top_p_t.data_ptr(),
            top_k_t.data_ptr(), seeds_s.data_ptr(), pos_s.data_ptr(),
            sampled_s.data_ptr(), out_ns.data_ptr(), cert_s.data_ptr(),
            R, TP, 2, V, _stream_ptr(),
        )
        assert rc == 0 and int(cert_s.item()) == 1
        # Verify real draft acceptance matches analytical sum_d (1/K)*p(d) = 1/K
        # (proving slot `m + 1` was read, NOT poisoned slot `m`).
        exp_acc = 1.0 / len(ids_ref)
        got_acc = float((out_ns == 2).float().mean().item())
        acc_sigma = (exp_acc * (1.0 - exp_acc) / R) ** 0.5
        assert abs(got_acc - exp_acc) <= 5.0 * acc_sigma, (
            f"spec accept rate {got_acc:.4f} != {exp_acc:.4f} (draft_sampled offset bug?)"
        )
        # Also verify placeholder draft (-1 at slot 1::2) always rejects (out_ns == 1).
        ph_draft = torch.full((2 * 64,), 10, dtype=torch.int32, device=dev)
        ph_draft[1::2] = -1
        ph_s = torch.full((64, 2), -1, dtype=torch.int64, device=dev)
        ph_ns = torch.zeros((64,), dtype=torch.int32, device=dev)
        ph_cert = torch.ones((1,), dtype=torch.int32, device=dev)
        rc_ph = lib.sm80_tp_topk_topp_verify_spec(
            g_spec[:128].data_ptr(), ph_draft.data_ptr(), 1, cu[:65].data_ptr(),
            idx_map[:64].data_ptr(), 0, temp_t[:64].data_ptr(), top_p_t[:64].data_ptr(),
            top_k_t[:64].data_ptr(), seeds_s[:64].data_ptr(), pos_s[:128].data_ptr(),
            ph_s.data_ptr(), ph_ns.data_ptr(), ph_cert.data_ptr(),
            64, TP, 2, V, _stream_ptr(),
        )
        assert rc_ph == 0 and int(ph_cert.item()) == 1
        assert bool(torch.all(ph_ns == 1)), f"placeholder draft not rejected: {ph_ns.tolist()[:8]}"
        s0 = sampled_s[:, 0].cpu().numpy()
        for tok, p in zip(ids_ref, probs_ref):
            cnt = int((s0 == tok).sum())
            exp = R * p
            sigma = max(1.0, (R * p * (1 - p)) ** 0.5)
            assert abs(cnt - exp) <= 4.0 * sigma, (
                f"spec tok={tok} cnt={cnt} exp={exp:.1f} sigma={sigma:.1f}"
            )
        return True, "20k-draw non-spec + spec slot0 match analytical p within 4σ"

    require("gpu", "Monte Carlo exactness (non-spec + spec residual)", _monte_carlo)

    # -- 6. latency microbench --------------------------------------------
    def _bench():
        Ms = (1, 6, 48, 192)
        out = []
        for M in Ms:
            full = _logits(M).to(torch.bfloat16)
            shards = [
                full[:, r * part: (r + 1) * part].contiguous().t().contiguous().t()
                for r in range(TP)
            ]
            shards = [s.contiguous() for s in shards]
            pkts = [
                torch.zeros((M, 132), dtype=torch.float32, device=dev)
                for _ in range(TP)
            ]
            temp = torch.full((M,), 1.0, dtype=torch.float32, device=dev)
            idx_map = torch.arange(M, dtype=torch.int32, device=dev)
            for _ in range(5):
                for r in range(TP):
                    lib.sm80_tp_local_topk64_lse(
                        shards[r].data_ptr(),
                        shards[r].stride(0) * shards[r].element_size(), 1,
                        None, idx_map.data_ptr(), 0, temp.data_ptr(),
                        pkts[r].data_ptr(), M, M, part, r * part, _stream_ptr(),
                    )
            torch.cuda.synchronize()
            iters = 20
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(iters):
                for r in range(TP):
                    lib.sm80_tp_local_topk64_lse(
                        shards[r].data_ptr(),
                        shards[r].stride(0) * shards[r].element_size(), 1,
                        None, idx_map.data_ptr(), 0, temp.data_ptr(),
                        pkts[r].data_ptr(), M, M, part, r * part, _stream_ptr(),
                    )
            ev1.record()
            torch.cuda.synchronize()
            ms = ev0.elapsed_time(ev1) / iters
            out.append(f"M={M}: {ms:.3f} ms")
        print("  [gpu] latency (local top64+lse, 4 ranks total): " + ", ".join(out))
        return True, ", ".join(out)

    require("gpu", "latency microbench M=1/6/48/192", _bench)

    failed = [r for r in _RESULTS if not r[1]]
    print(f"\n[gpu-test] {len(_RESULTS) - len(failed)}/{len(_RESULTS)} checks passed")
    return 1 if failed else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-selftest", action="store_true")
    ap.add_argument("--gpu-test", action="store_true")
    ap.add_argument("--lib", default="/opt/opt20pct/libtp_local_topp_sm80.so")
    args = ap.parse_args(argv)
    if not args.cpu_selftest and not args.gpu_test:
        ap.error("choose --cpu-selftest and/or --gpu-test")
    rc = 0
    if args.cpu_selftest:
        rc |= _run_cpu_selftest()
    if args.gpu_test:
        rc |= _run_gpu_test(args.lib)
    print(f"\nTOTAL: {len(_RESULTS)} checks, {sum(1 for r in _RESULTS if not r[1])} failed")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
