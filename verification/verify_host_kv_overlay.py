#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU + GPU verifier for the Dual-NV12 `host_kv_offload.py` overlay.

Usage:
  python3 opt20pct/verify_host_kv_overlay.py [--cpu-selftest] [--gpu-test]
      [--orig-file <path>] [--patched-file <path>]

Default (no mode flag): --cpu-selftest.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import importlib
import importlib.util
import io
import os
import py_compile
import stat
import struct
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PATCHER_PATH = HERE / "patch_host_kv_offload.py"
DEFAULT_ORIG = HERE / "hostkv_ref" / "host_kv_offload.orig.py"
REPO_ORIG_FALLBACK = HERE / "hostkv_ref" / "host_kv_offload.orig.py"
NVFP4_RECORD_BYTES = 288


# ---------------------------------------------------------------------------
# Small test utilities
# ---------------------------------------------------------------------------


class Runner:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.failures: list[tuple[str, str]] = []

    def check(self, name: str, fn) -> None:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            self.failed += 1
            detail = f"{type(exc).__name__}: {exc}"
            self.failures.append((name, detail))
            print(f"[FAIL] {name}: {detail}")
        else:
            self.passed += 1
            print(f"[PASS] {name}")

    def summary(self) -> int:
        total = self.passed + self.failed
        print(f"\n{self.passed}/{total} PASS")
        if self.failures:
            print("Failures:")
            for name, detail in self.failures:
                print(f"  - {name}: {detail}")
            return 1
        return 0


@contextlib.contextmanager
def env_override(mapping: dict[str, str | None]):
    old = {k: os.environ.get(k) for k in mapping}
    try:
        for k, v in mapping.items():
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


@contextlib.contextmanager
def set_attrs(obj, **attrs):
    missing = []
    old = {}
    for k, v in attrs.items():
        if hasattr(obj, k):
            old[k] = getattr(obj, k)
        else:
            missing.append(k)
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)
        for k in missing:
            try:
                delattr(obj, k)
            except Exception:
                pass


class CudaLikeTensor(torch.Tensor):
    @property
    def is_cuda(self):
        return True


def _build_synthetic_orig(patcher) -> str:
    """Minimal CPU-importable fixture containing all exact patcher anchors."""
    parts: list[str] = []
    parts.append(
        '''#!/usr/bin/env python3
from __future__ import annotations

import mmap
import os
import tempfile
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.host_memory import pin_tensor, unpin_tensor

logger = init_logger(__name__)

NVFP4_RECORD_BYTES = 288
ACTIVE_TAIL_BLOCKS = 2
PREFILL_ALLGATHER_MIN_ROWS = 768
DEFAULT_KV_SOURCE_LAYERS = (2, 8, 14, 20)


def host_kv_offload_enabled() -> bool:
    return os.environ.get("VLLM_DSV41_HOST_KV_OFFLOAD", "0") == "1"


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw is not None and raw.strip() != "" else default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw is not None and raw.strip() != "" else default


def _read_mem_available_bytes() -> int | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    return int(parts[1]) * 1024
    except OSError:
        return None
    return None


@triton.jit
def _build_scratch_slot_mapping_kernel(
    in_slot_ptr,
    positions_ptr,
    out_slot_ptr,
    num_tokens,
    compress_ratio,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < num_tokens
    s = tl.load(in_slot_ptr + offs, mask=m, other=-1)
    p = tl.load(positions_ptr + offs, mask=m, other=0)
'''
    )
    parts.append(patcher.KERNEL_ANCHOR)
    parts.append(
        '''


@dataclass(frozen=True)
class SourceLayerSpec:
    layer_id: int
    compress_ratio: int
    block_size: int
    hot_slots_per_req: int

    @property
    def states_per_block(self) -> int:
        return self.block_size // self.compress_ratio

    @property
    def cmp_block_bytes(self) -> int:
        return self.states_per_block * NVFP4_RECORD_BYTES


class SharedHostKVPool:
    """1x shared POSIX `/dev/shm` pinned Host RAM pool across local TP ranks."""

    def __init__(
        self,
        specs: list[SourceLayerSpec],
        host_num_blocks: int,
        tp_group: dist.ProcessGroup | None,
        tp_rank: int,
        tp_size: int,
    ) -> None:
        self.specs = specs
        self.host_num_blocks = host_num_blocks
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        offset = 0
        self.cmp_layout: dict[int, tuple[int, int, int]] = {}
        for sp in specs:
            rows = host_num_blocks * sp.states_per_block
            nbytes = rows * NVFP4_RECORD_BYTES
            self.cmp_layout[sp.layer_id] = (offset, rows, nbytes)
            offset = ((offset + nbytes + 4095) // 4096) * 4096
        self.total_bytes = max(4096, offset)
        if tp_rank == 0:
            avail = _read_mem_available_bytes()
            min_headroom = 6 * 1024**3
            if avail is not None and self.total_bytes + min_headroom > avail:
                logger.warning(
                    "DSV41 Host KV pool requesting %.2f GiB with %.2f GiB "
                    "MemAvailable; ensure sufficient RAM/swap.",
                    self.total_bytes / 1024**3,
                    avail / 1024**3,
                )
'''
    )
    parts.append(patcher.NUMA_POOL_ANCHOR)
    parts.append(
        '''

        # Pin the single shared mapping sequentially across TP ranks to avoid
        # concurrent cudaHostRegister driver lock failures on multi-GPU hosts.
        if tp_group is not None and tp_size > 1:
            for r in range(tp_size):
                if tp_rank == r:
                    pin_tensor(self._raw_tensor)
                dist.barrier(group=tp_group)
        else:
            pin_tensor(self._raw_tensor)
        self._pinned = True

        self.cmp_caches: dict[int, torch.Tensor] = {}
        for lid, (off, rows, nbytes) in self.cmp_layout.items():
            self.cmp_caches[lid] = self._raw_tensor[off : off + nbytes].view(
                rows, NVFP4_RECORD_BYTES
            )

        if tp_rank == 0:
            logger.info(
                "Allocated 1x shared DSV41 Host KV pool: %.2f GiB (%d blocks, shm=%s)",
                self.total_bytes / 1024**3,
                host_num_blocks,
                shm_path,
            )

    @property
    def raw_tensor(self) -> torch.Tensor | None:
        return getattr(self, "_raw_tensor", None)

    def close(self) -> None:
        if getattr(self, "_pinned", False):
            try:
                unpin_tensor(self._raw_tensor)
            except Exception:
                pass
            self._pinned = False
        self.cmp_caches.clear()
        if hasattr(self, "_raw_tensor"):
            del self._raw_tensor
        if hasattr(self, "_mm"):
            try:
                self._mm.close()
            except BufferError:
                pass
        if hasattr(self, "_fd"):
            try:
                os.close(self._fd)
            except OSError:
                pass
'''
    )
    parts.append(patcher.CLOSE_POOL_ANCHOR)
    parts.append(
        '''
            try:
                os.unlink(self.shm_path)
            except OSError:
                pass


class SourceLayerOffloadState:
    """Per-source-layer GPU slab (Resident Tail + Hot-Buffer) & LRU state."""

    def __init__(
        self,
        spec: SourceLayerSpec,
        host_cache: torch.Tensor,
        max_num_reqs: int,
        max_num_pages: int,
        max_decode_tokens: int,
        topk: int,
        device: torch.device,
        hi_tier_max_reqs: int = 0,
        hi_hot_slots_per_req: int = 0,
    ) -> None:
        self.spec = spec
        self.host_cache = host_cache
        self.max_num_reqs = max_num_reqs
        self.max_num_pages = max_num_pages
        self.max_decode_tokens = max_decode_tokens
        self.topk = topk
        self.device = device
        blk_sz = spec.states_per_block
        hot_blks = max(1, spec.hot_slots_per_req // blk_sz)
        total_gpu_blocks = 1 + max_num_reqs * ACTIVE_TAIL_BLOCKS + max_num_reqs * hot_blks
        self.gpu_slab = torch.zeros(
            (total_gpu_blocks, blk_sz, NVFP4_RECORD_BYTES),
            dtype=torch.uint8,
            device=device,
        )
        self.resident_bt = torch.zeros(
            (max_num_reqs, max_num_pages), dtype=torch.int32, device=device
        )
        self.hot_indices = torch.empty(
            (max_decode_tokens, topk), dtype=torch.int32, device=device
        )
        self.valid_counts = torch.empty(
            (max_decode_tokens,), dtype=torch.int32, device=device
        )
        self.swap_h = torch.empty(
            (max_decode_tokens, topk), dtype=torch.int32, device=device
        )
        self.swap_d = torch.empty(
            (max_decode_tokens, topk), dtype=torch.int32, device=device
        )
        self.swap_c = torch.empty(
            (max_decode_tokens,), dtype=torch.int32, device=device
        )


class DSV41HostKVOffloadManager:
    """Process-local coordinator for V4.1-Native 4-Source-Layer Host KV Offload."""

    def __init__(
        self,
        *,
        specs: list[SourceLayerSpec],
        host_num_blocks: int,
        max_num_reqs: int,
        max_model_len: int,
        max_decode_tokens: int,
        max_decode_query_len: int,
        topk: int,
        device: torch.device,
        tp_group: dist.ProcessGroup | None = None,
        tp_cpu_group: dist.ProcessGroup | None = None,
        tp_rank: int = 0,
        tp_size: int = 1,
    ) -> None:
        self.device = device
        self.tp_group = tp_group
        self.tp_cpu_group = tp_cpu_group
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.max_num_reqs = max_num_reqs
        self.max_decode_query_len = max_decode_query_len
        self.topk = topk
        self.host_pool = SharedHostKVPool(
            specs=specs,
            host_num_blocks=host_num_blocks,
            tp_group=tp_cpu_group if tp_cpu_group is not None else tp_group,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
        block_size = specs[0].block_size if specs else 128
        max_num_pages = (max_model_len + block_size - 1) // block_size + 2
        self.layers: dict[int, SourceLayerOffloadState] = {}
        for sp in specs:
            self.layers[sp.layer_id] = SourceLayerOffloadState(
                spec=sp,
                host_cache=self.host_pool.cmp_caches[sp.layer_id],
                max_num_reqs=max_num_reqs,
                max_num_pages=max_num_pages,
                max_decode_tokens=max_decode_tokens,
                topk=topk,
                device=device,
            )
        self.request_state_indices = torch.full(
            (max_num_reqs,), -1, dtype=torch.int32, device=device
        )
        self.max_num_pages = max_num_pages
'''
    )
    parts.append(patcher.INIT_ANCHOR)
    parts.append(
        '''

    def on_add_request(self, state_idx: int) -> None:
        for st in self.layers.values():
            st.resident_bt[state_idx].zero_()

    def publish_compressed_records(
        self,
        layer_id: int,
        latent: torch.Tensor,
        positions: torch.Tensor,
        host_slot_mapping: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        token_to_req_indices: torch.Tensor,
        is_prefill: bool = False,
        num_decode_tokens: int | None = None,
        num_decodes: int = 0,
        num_prefills: int = 0,
        seq_lens: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
    ) -> None:
        from .quantize import store_compressed_records_offload

        st = self.layers[layer_id]
        tokens = host_slot_mapping.numel()
        if tokens == 0:
            return
        tail_tokens = (
            tokens
            if not is_prefill
            else (0 if num_decode_tokens is None else int(num_decode_tokens))
        )
'''
    )
    parts.append(patcher.PUBLISH_ANCHOR)
    parts.append(
        '''

    def flush_block_d2h(
        self,
        layer_id: int,
        tail_block_ids: list[int],
        host_block_ids: list[int],
    ) -> None:
        """Asynchronously flush completed whole blocks to shared Host RAM."""
'''
    )
    parts.append(patcher.FLUSH_ANCHOR)
    parts.append(
        '''
        if not pairs:
            return
        mapping = torch.tensor(pairs, dtype=torch.int64)
        blk_bytes = st.spec.cmp_block_bytes
        src_view = st.gpu_slab.view(-1, blk_bytes)
        dst_view = st.host_cache.view(-1, blk_bytes)
        compute_stream = torch.cuda.current_stream(self.device)
        ev = torch.cuda.Event()
        ev.record(compute_stream)
        with torch.cuda.stream(self.dma_stream):
            self.dma_stream.wait_event(ev)
            torch.ops._C_cache_ops.swap_blocks(src_view, dst_view, blk_bytes, mapping)

    def prepare_step(self, idx_mapping, num_reqs: int, req_ids=None) -> None:
        if torch.cuda.is_current_stream_capturing():
            return
        n = min(max(num_reqs, 0), self.max_num_reqs)
        if n == 0:
            self.request_state_indices.fill_(-1)
            return

    def resolve_and_fetch_decode(
        self,
        layer_id: int,
        local_topk: torch.Tensor,
        req_ids: torch.Tensor,
        gpu_indexer_block_table: torch.Tensor,
        num_valid_rows: int | torch.Tensor | None = None,
        use_resident_tail: bool = True,
        num_reqs: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Resolve residency + fetch missed rows for decode."""
        st = self.layers[layer_id]
        T, topk = local_topk.shape
        assert topk == self.topk
        hot_indices = st.hot_indices[:T]
        valid_counts = st.valid_counts[:T]
        swap_h = st.swap_h[:T]
        swap_d = st.swap_d[:T]
        swap_c = st.swap_c[:T]
'''
    )
    parts.append(patcher.DECODE_ANCHOR)
    parts.append(
        '''

        g_idx = local_topk
        g_lens = req_ids
        if False:
            if False:
                return self.resolve_and_fetch_prefill(
                    layer_id, g_idx, g_lens, distributed=True
                )
        return st.gpu_slab, hot_indices, valid_counts

    def resolve_and_fetch_prefill(
        self,
        layer_id: int,
        global_host_indices: torch.Tensor,
        compressed_lens: torch.Tensor,
        distributed: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sparse prefill gather with deduplication into a temporary staging slab."""
        st = self.layers[layer_id]
        blk_sz = st.spec.states_per_block
        T, topk = global_host_indices.shape
'''
    )
    parts.append(patcher.PREFILL_AG_ANCHOR)
    parts.append("\n\n")
    parts.append(patcher.CLOSE_MGR_ANCHOR)
    parts.append("\n")
    return "".join(parts)


def load_patcher():
    spec = importlib.util.spec_from_file_location(
        "hostkv_overlay_patcher", str(PATCHER_PATH)
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["hostkv_overlay_patcher"] = mod
    spec.loader.exec_module(mod)
    return mod


class FakeLogger:
    def __init__(self, name: str) -> None:
        self.name = name
        self.warnings: list[str] = []
        self.infos: list[str] = []
        self.errors: list[str] = []

    def warning(self, msg, *args) -> None:
        self.warnings.append(msg % args if args else str(msg))

    def info(self, msg, *args) -> None:
        self.infos.append(msg % args if args else str(msg))

    def error(self, msg, *args) -> None:
        self.errors.append(msg % args if args else str(msg))

    def debug(self, msg, *args) -> None:
        pass


class _FakeTriton:
    @staticmethod
    def jit(fn=None, **kwargs):
        if fn is not None and callable(fn):
            return fn
        return lambda f: f

    @staticmethod
    def next_power_of_2(n: int) -> int:
        p = 1
        while p < n:
            p *= 2
        return p

    @staticmethod
    def cdiv(a: int, b: int) -> int:
        return (a + b - 1) // b


class _FakeTL:
    int64 = int
    int32 = int
    int16 = int
    uint8 = int
    uint32 = int
    constexpr = object


def _install_cpu_stubs() -> dict:
    """Install lightweight stubs for vllm modules + frozen quantize helper."""
    vllm = types.ModuleType("vllm")
    vllm.__path__ = []
    sys.modules["vllm"] = vllm

    logger_mod = types.ModuleType("vllm.logger")
    loggers: dict[str, FakeLogger] = {}

    def init_logger(name: str) -> FakeLogger:
        if name not in loggers:
            loggers[name] = FakeLogger(name)
        return loggers[name]

    logger_mod.init_logger = init_logger
    sys.modules["vllm.logger"] = logger_mod
    vllm.logger = logger_mod

    triton_mod = types.ModuleType("vllm.triton_utils")
    triton_mod.tl = _FakeTL()
    triton_mod.triton = _FakeTriton()
    sys.modules["vllm.triton_utils"] = triton_mod
    vllm.triton_utils = triton_mod

    vllm_utils = types.ModuleType("vllm.utils")
    vllm_utils.__path__ = []
    sys.modules["vllm.utils"] = vllm_utils
    vllm.utils = vllm_utils
    host_memory = types.ModuleType("vllm.utils.host_memory")
    host_memory.pin_tensor = lambda t: None
    host_memory.unpin_tensor = lambda t: None
    sys.modules["vllm.utils.host_memory"] = host_memory
    vllm_utils.host_memory = host_memory

    dist_mod = types.ModuleType("vllm.distributed")
    dist_mod._tp_group = None

    def get_tp_group():
        if dist_mod._tp_group is None:
            raise RuntimeError("no tp group configured in CPU stub")
        return dist_mod._tp_group

    dist_mod.get_tp_group = get_tp_group
    sys.modules["vllm.distributed"] = dist_mod
    vllm.distributed = dist_mod

    pkg = types.ModuleType("hostkv_testpkg")
    pkg.__path__ = []
    sys.modules["hostkv_testpkg"] = pkg
    quantize = types.ModuleType("hostkv_testpkg.quantize")
    quantize.store_calls = []

    def store_compressed_records_offload(**kwargs):
        quantize.store_calls.append(kwargs)

    quantize.store_compressed_records_offload = store_compressed_records_offload
    sys.modules["hostkv_testpkg.quantize"] = quantize
    pkg.quantize = quantize

    return {
        "loggers": loggers,
        "dist_stub": dist_mod,
        "quantize": quantize,
    }


_OP_STATE = {"gather_calls": [], "swap_calls": []}


def _register_fake_gather_op():
    """CPU implementation of hisparse_gather_compact (dst[miss_d]=host[miss_h])."""
    lib = torch.library.Library("_C_cache_ops", "DEF")
    lib.define(
        "hisparse_gather_compact(Tensor host_cache, Tensor dst, Tensor h, "
        "Tensor d, Tensor c) -> ()"
    )

    def _impl(host_cache, dst, h, d, c):
        n = int(c.reshape(-1)[0].item())
        hh = h.reshape(-1)
        dd = d.reshape(-1)
        _OP_STATE["gather_calls"].append(
            (tuple(host_cache.shape), tuple(dst.shape), int(n))
        )
        dst_rows = dst.reshape(-1, dst.shape[-1])
        idx = dd[:n].to(torch.long)
        src = hh[:n].to(torch.long)
        dst_rows[idx] = host_cache[src]

    lib.impl("hisparse_gather_compact", _impl, "CPU")
    lib.define(
        "swap_blocks(Tensor src, Tensor dst, int blk_bytes, Tensor mapping) -> ()"
    )

    def _swap_impl(src, dst, blk_bytes, mapping):
        _OP_STATE["swap_calls"].append(mapping.tolist())

    lib.impl("swap_blocks", _swap_impl, "CPU")
    lib.define(
        "hisparse_resolve_residency(Tensor a, Tensor b, Tensor c, Tensor d, "
        "Tensor e, Tensor f, Tensor g, Tensor h, int i, int j, Tensor k, "
        "Tensor? l, int m, Tensor n, Tensor o, int p, Tensor q, Tensor r, "
        "Tensor s, Tensor t, Tensor? u, int v, Tensor? w) -> ()"
    )

    def _resolve_noop(*args, **kwargs):
        pass

    lib.impl("hisparse_resolve_residency", _resolve_noop, "CPU")
    return lib


_DIST_STATE = {"calls": 0, "context": None, "forbid": False}


def _fake_all_gather_into_tensor(ag_out, shard_2d, group=None, async_op=False):
    _DIST_STATE["calls"] += 1
    if _DIST_STATE["forbid"]:
        raise AssertionError("unexpected dist.all_gather_into_tensor call")
    ctx = _DIST_STATE["context"]
    if ctx is None:
        raise AssertionError("dist context not configured")
    rank = ctx["rank"]
    padded_u = ctx["padded_u"]
    shard = ctx["shard"]
    host_cache = ctx["host_cache"]
    tp_size = ctx["tp_size"]
    rows_3d = host_cache[padded_u].view(tp_size, shard, NVFP4_RECORD_BYTES)
    expected_local = rows_3d[rank]
    if tuple(shard_2d.shape) != (shard, NVFP4_RECORD_BYTES):
        raise AssertionError(
            f"dist shard shape {tuple(shard_2d.shape)} != {(shard, NVFP4_RECORD_BYTES)}"
        )
    if not torch.equal(shard_2d, expected_local):
        raise AssertionError(f"dist local shard mismatch on rank {rank}")
    if tuple(ag_out.shape) != (tp_size, shard, NVFP4_RECORD_BYTES):
        raise AssertionError(f"dist ag_out shape {tuple(ag_out.shape)} mismatch")
    ag_out.copy_(rows_3d)


class FakeHostShmComm:
    def __init__(
        self,
        *,
        disallowed: bool = False,
        hier_mode: bool = True,
        world_size: int = 4,
        hier_ag_max: int = 4 * 1024 * 1024,
        should_host_ag_ret: bool = True,
        host_cache: torch.Tensor | None = None,
    ) -> None:
        self.disabled = disallowed
        self._hier_mode = hier_mode
        self.world_size = world_size
        self.hier_ag_max = hier_ag_max
        self.should_host_ag_ret = should_host_ag_ret
        self.host_cache = host_cache
        self.reset_run(0, None, 1)

    def reset_run(self, rank: int, padded_u: torch.Tensor | None, shard: int) -> None:
        self._run_rank = rank
        self._run_shard = shard
        self._run_offset = 0
        if padded_u is not None and self.host_cache is not None:
            # Shape: [tp_size, shard, 288]
            self._rows_3d = self.host_cache[padded_u].view(-1, shard, NVFP4_RECORD_BYTES)
        else:
            self._rows_3d = None
        self.should_host_ag_calls: list[tuple[tuple[int, ...], int]] = []
        self.host_all_gather_calls: list[tuple[tuple[int, ...], int]] = []
        self.chunk_bytes: list[int] = []

    def should_host_ag(self, inp: torch.Tensor) -> bool:
        nbytes = inp.numel() * inp.element_size()
        self.should_host_ag_calls.append((tuple(inp.shape), nbytes))
        if not inp.is_contiguous():
            raise AssertionError("should_host_ag received non-contiguous tensor")
        if not self.should_host_ag_ret:
            return False
        return 0 < nbytes <= self.hier_ag_max and (nbytes % 16) == 0

    def host_all_gather(self, inp: torch.Tensor) -> torch.Tensor:
        nbytes = inp.numel() * inp.element_size()
        if nbytes > self.hier_ag_max:
            raise AssertionError(
                f"host_all_gather chunk {nbytes} bytes > hier_ag_max {self.hier_ag_max}"
            )
        if (nbytes % 16) != 0:
            raise AssertionError(f"host_all_gather chunk {nbytes} not 16B aligned")
        if not inp.is_contiguous():
            raise AssertionError("host_all_gather received non-contiguous chunk")
        if self._rows_3d is None:
            raise AssertionError("host_all_gather called without reset_run context")
        rows = int(inp.shape[0])
        lo = self._run_offset
        if rows <= 0 or lo + rows > self._run_shard:
            raise AssertionError(
                f"bad chunk rows={rows} lo={lo} shard={self._run_shard}"
            )
        expected_local = self._rows_3d[self._run_rank, lo : lo + rows]
        if not torch.equal(inp, expected_local):
            raise AssertionError(
                f"host_all_gather local chunk mismatch rank={self._run_rank} lo={lo} rows={rows}"
            )
        gathered = self._rows_3d[:, lo : lo + rows].contiguous()
        self._run_offset += rows
        self.chunk_bytes.append(nbytes)
        self.host_all_gather_calls.append((tuple(inp.shape), nbytes))
        return gathered


class BarrierComm:
    def __init__(
        self,
        *,
        disallowed: bool = False,
        hier_mode: bool = True,
        world_size: int = 4,
        should_host_ag_ret: bool = True,
    ) -> None:
        self.disabled = disallowed
        self._hier_mode = hier_mode
        self.world_size = world_size
        self.should_host_ag_ret = should_host_ag_ret
        self.should_host_ag_calls: list[dict] = []
        self.host_all_gather_calls: list[dict] = []

    def should_host_ag(self, inp: torch.Tensor) -> bool:
        if not (
            inp.dtype == torch.uint8
            and tuple(inp.shape) == (16,)
            and inp.is_contiguous()
        ):
            raise AssertionError(
                f"barrier tensor must be contiguous uint8[16], got "
                f"dtype={inp.dtype} shape={tuple(inp.shape)}"
            )
        self.should_host_ag_calls.append(
            {"dtype": str(inp.dtype), "shape": tuple(inp.shape)}
        )
        return self.should_host_ag_ret

    def host_all_gather(self, inp: torch.Tensor) -> torch.Tensor:
        if not (
            inp.dtype == torch.uint8
            and tuple(inp.shape) == (16,)
            and inp.is_contiguous()
        ):
            raise AssertionError(
                f"barrier tensor must be contiguous uint8[16], got "
                f"dtype={inp.dtype} shape={tuple(inp.shape)}"
            )
        self.host_all_gather_calls.append(
            {"dtype": str(inp.dtype), "shape": tuple(inp.shape)}
        )
        return torch.zeros((self.world_size, 16), dtype=torch.uint8)


def _set_tp_group(env: dict, device_communicator=None) -> None:
    env["dist_stub"]._tp_group = types.SimpleNamespace(
        device_communicator=device_communicator
    )


def _set_tp_group_with_comm(env: dict, comm) -> None:
    _set_tp_group(env, types.SimpleNamespace(hostshm_comm=comm))


def _make_dummy_manager(mod, *, tp_rank=0, tp_size=4, st=None, max_num_reqs=64):
    mgr = object.__new__(mod.DSV41HostKVOffloadManager)
    mgr.device = torch.device("cpu")
    mgr.tp_rank = tp_rank
    mgr.tp_size = tp_size
    mgr.tp_group = object()  # non-None sentinel
    mgr.tp_cpu_group = None
    mgr.max_num_reqs = max_num_reqs
    mgr.max_decode_query_len = 1
    mgr.topk = 512
    mgr._prefill_staging = None
    mgr._prefill_staging_rows = 0
    mgr._barrier_16b = torch.zeros((16,), dtype=torch.uint8)
    mgr._hostkv_prof_pub_calls = 0
    mgr._hostkv_prof_pub_ms = 0.0
    mgr._hostkv_prof_fetch_calls = 0
    mgr._hostkv_prof_fetch_ms = 0.0
    mgr._hostkv_prof_fetch_rows = 0
    mgr._warned_invalid_prefill_mode = False
    mgr._hostkv_lib = None
    mgr.two_tier = False
    mgr.hi_tier_max_reqs = 0
    mgr._active_tier = "lo"
    mgr._nv12_decode_ready = False
    mgr._nv12_prefill_ready = False
    mgr._nv12_peer_slabs = {}
    mgr._nv12_sync_dec = None
    mgr._nv12_peer_sync_dec = 0
    mgr._nv12_sync_pre = None
    mgr._nv12_peer_sync_pre = 0
    mgr._nv12_peer_prefill_staging = 0
    mgr._nv12_ipc_opened_ptrs = []
    mgr._nv12_spin_cycles = 5 * 1500000000
    mgr._nv12_err_check_counter = 0
    mgr._dedup_row_to_slot = None
    mgr._dedup_unique_buf = None
    mgr._dedup_counters = None
    mgr.request_state_indices = torch.full(
        (max_num_reqs,), -1, dtype=torch.int32
    )
    mgr.layers = {0: st} if st is not None else {}
    return mgr


def _make_fetch_inputs(num_unique: int, *, host_rows: int = 40000, seed: int = 7):
    gen = torch.Generator().manual_seed(seed)
    host_cache = torch.randint(
        0, 256, (host_rows, NVFP4_RECORD_BYTES), dtype=torch.uint8, generator=gen
    )
    perm = torch.randperm(host_rows, generator=gen)[:num_unique].to(torch.int32)
    sorted_unique = torch.unique(perm)
    if int(sorted_unique.numel()) != num_unique:
        raise AssertionError("test input unique count mismatch")
    topk = 512
    T = (num_unique + topk - 1) // topk
    flat = torch.full((T * topk,), -1, dtype=torch.int32)
    flat[:num_unique] = perm
    global_indices = flat.view(T, topk)
    compressed_lens = torch.full((T,), num_unique, dtype=torch.int32)
    return host_cache, global_indices, compressed_lens, sorted_unique


def _make_layer_state(host_cache: torch.Tensor, *, blk_sz: int = 64, cr: int = 2):
    return types.SimpleNamespace(
        spec=types.SimpleNamespace(
            states_per_block=blk_sz,
            compress_ratio=cr,
            cmp_block_bytes=blk_sz * NVFP4_RECORD_BYTES,
        ),
        host_cache=host_cache,
        gpu_slab=torch.zeros((8, blk_sz, NVFP4_RECORD_BYTES), dtype=torch.uint8),
        resident_bt=torch.zeros((8, 4), dtype=torch.int32),
        max_num_pages=4,
        max_decode_tokens=8,
        max_num_reqs=8,
        topk=512,
        device=torch.device("cpu"),
        hot_indices=torch.zeros((8, 512), dtype=torch.int32),
        valid_counts=torch.zeros((8,), dtype=torch.int32),
        swap_h=torch.zeros((8, 512), dtype=torch.int32),
        swap_d=torch.zeros((8, 512), dtype=torch.int32),
        swap_c=torch.zeros((8,), dtype=torch.int32),
        hot_bt_batch=torch.zeros((8, 1), dtype=torch.int32),
        dgi=torch.zeros((8, 1024), dtype=torch.int32),
        lru=torch.zeros((8, 1024), dtype=torch.int16),
        hot_size=1024,
        stats=torch.zeros((2,), dtype=torch.uint64),
    )


def _padded_unique(sorted_unique: torch.Tensor, tp_size: int):
    num_unique = int(sorted_unique.numel())
    shard = (num_unique + tp_size - 1) // tp_size
    padded = shard * tp_size
    padded_u = torch.zeros((padded,), dtype=torch.int32)
    padded_u[:num_unique] = sorted_unique
    return padded_u, shard, padded


def _ref_rows(
    host_cache: torch.Tensor,
    sorted_unique: torch.Tensor,
    *,
    use_dist: bool,
    tp_size: int = 4,
) -> torch.Tensor:
    if not use_dist:
        return host_cache[sorted_unique].contiguous()
    padded_u, shard, _ = _padded_unique(sorted_unique, tp_size)
    parts = [
        host_cache[padded_u[s * shard : (s + 1) * shard]] for s in range(tp_size)
    ]
    return torch.cat(parts, dim=0)[: int(sorted_unique.numel())]


def _run_fetch_once(
    mod,
    *,
    host_cache,
    global_indices,
    compressed_lens,
    tp_rank: int = 0,
    tp_size: int = 4,
    blk_sz: int = 64,
    cr: int = 2,
    mgr=None,
):
    if mgr is None:
        st = _make_layer_state(host_cache, blk_sz=blk_sz, cr=cr)
        mgr = _make_dummy_manager(
            mod, tp_rank=tp_rank, tp_size=tp_size, st=st, max_num_reqs=16
        )
    out_slab, remapped, out_lens = mgr.resolve_and_fetch_prefill(
        0, global_indices, compressed_lens, distributed=True
    )
    return mgr, out_slab, remapped, out_lens


# ---------------------------------------------------------------------------
# CPU selftest: patcher checks
# ---------------------------------------------------------------------------


def _patcher_checks(runner: Runner, patcher, orig_text: str) -> None:
    names = [reg[0] for reg in patcher.REGIONS]

    def abi_export():
        expected = {
            "sm80_ipc_get_handle": [ctypes.c_void_p, ctypes.c_void_p],
            "sm80_ipc_open_handle": [ctypes.c_void_p, ctypes.c_void_p],
            "sm80_ipc_close_handle": [ctypes.c_uint64],
            "sm80_hisparse_gather_nv12_split": [
                ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p,
            ],
            "sm80_prefill_gather_nv12_split": [
                ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p,
            ],
            "sm80_prefill_gather_nv12_split_dev": [
                ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                ctypes.c_uint64, ctypes.c_void_p,
            ],
            "sm80_prefill_dedup_remap": [
                ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
                ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p,
            ],
            "sm80_prefill_dedup_nv12_split": [
                ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
                ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                ctypes.c_uint64, ctypes.c_void_p,
            ],
            "sm80_nv12_island_barrier": [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
                ctypes.c_void_p,
            ],
        }
        got = patcher.HOSTKV_SM80_ARG_TYPES
        assert set(got) == set(expected), f"ABI symbols {sorted(got)}"
        for name, argtypes in expected.items():
            assert list(got[name]) == argtypes, f"ABI argtypes mismatch for {name}"

    runner.check("patcher: hostkv_sm80_abi_argtypes_exact", abi_export)

    def apply_compiles():
        with tempfile.TemporaryDirectory() as td:
            copy = Path(td) / "host_kv_offload.py"
            copy.write_text(orig_text, encoding="utf-8")
            rc = patcher.main([str(copy)])
            assert rc == 0, f"apply rc={rc}"
            patched = copy.read_text(encoding="utf-8")
            assert patched != orig_text
            for name in names:
                assert patched.count(patcher.begin_marker(name)) == 1
                assert patched.count(patcher.end_marker(name)) == 1
            py_compile.compile(str(copy), doraise=True)

    runner.check("patcher: apply_to_orig_compiles", apply_compiles)

    def check_exit_codes():
        with tempfile.TemporaryDirectory() as td:
            copy = Path(td) / "host_kv_offload.py"
            copy.write_text(orig_text, encoding="utf-8")
            res = subprocess.run(
                [sys.executable, str(PATCHER_PATH), str(copy), "--check"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert res.returncode == 1, f"unpatched --check rc={res.returncode}"
            rc = patcher.main([str(copy)])
            assert rc == 0
            res2 = subprocess.run(
                [sys.executable, str(PATCHER_PATH), str(copy), "--check"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert res2.returncode == 0, f"patched --check rc={res2.returncode}"

    runner.check("patcher: check_exit_codes_unpatched_1_patched_0", check_exit_codes)

    def reapply_idempotent():
        with tempfile.TemporaryDirectory() as td:
            copy = Path(td) / "host_kv_offload.py"
            copy.write_text(orig_text, encoding="utf-8")
            assert patcher.main([str(copy)]) == 0
            first = copy.read_bytes()
            assert patcher.main([str(copy)]) == 0
            second = copy.read_bytes()
            assert first == second, "second patch changed bytes"
            assert patcher.main([str(copy)]) == 0
            assert copy.read_bytes() == first

    runner.check("patcher: reapply_idempotent_byte_identical", reapply_idempotent)

    def upgrade_stale_blocks():
        canonical = patcher.patch_text(orig_text)
        stale = canonical
        for name in names:
            b = patcher.begin_marker(name)
            e = patcher.end_marker(name)
            bi = stale.index(b)
            ei = stale.index(e)
            stale = (
                stale[: bi + len(b)]
                + f"\n    # stale code for {name}\n\n\n"
                + stale[ei:]
            )
        assert stale != canonical
        upgraded = patcher.patch_text(stale)
        assert upgraded == canonical, "stale upgrade drifted from canonical bytes"
        # Also verify no blank-line accumulation across two marker replacements.
        assert patcher.patch_text(upgraded) == canonical

    runner.check("patcher: upgrade_stale_marked_blocks_zero_drift", upgrade_stale_blocks)

    patched_text = patcher.patch_text(orig_text)

    def duplicate_begin():
        b = patcher.begin_marker("kernel")
        bad = patched_text.replace(b, b + "\n" + b, 1)
        try:
            patcher.patch_text(bad)
        except RuntimeError:
            return
        raise AssertionError("duplicate BEGIN marker did not raise RuntimeError")

    runner.check("patcher: malformed_duplicate_begin_raises", duplicate_begin)

    def missing_end():
        e = patcher.end_marker("kernel")
        bad = patched_text.replace(e, "", 1)
        try:
            patcher.patch_text(bad)
        except RuntimeError:
            return
        raise AssertionError("missing END marker did not raise RuntimeError")

    runner.check("patcher: malformed_missing_end_raises", missing_end)

    def only_end():
        e = patcher.end_marker("kernel")
        bad = orig_text.replace(
            patcher.KERNEL_ANCHOR, patcher.KERNEL_ANCHOR + "\n" + e, 1
        )
        try:
            patcher.patch_text(bad)
        except RuntimeError:
            return
        raise AssertionError("only END marker did not raise RuntimeError")

    runner.check("patcher: malformed_only_end_raises", only_end)

    def reversed_markers():
        b = patcher.begin_marker("publish")
        e = patcher.end_marker("publish")
        bad = (
            patched_text.replace(b, "__TMP_BEGIN__", 1)
            .replace(e, b, 1)
            .replace("__TMP_BEGIN__", e, 1)
        )
        try:
            patcher.patch_text(bad)
        except RuntimeError:
            return
        raise AssertionError("reversed markers did not raise RuntimeError")

    runner.check("patcher: malformed_reversed_markers_raises", reversed_markers)

    def missing_anchors():
        for name, anchor, _body, _ins, _pref in patcher.REGIONS:
            bad = orig_text.replace(anchor, "# anchor removed by test", 1)
            assert bad.count(anchor) == 0, f"anchor removal failed for {name}"
            try:
                patcher.patch_text(bad)
            except RuntimeError:
                continue
            raise AssertionError(f"missing anchor for {name} did not raise RuntimeError")

    runner.check("patcher: missing_anchor_raises_all_regions", missing_anchors)

    def dry_run_no_modify():
        with tempfile.TemporaryDirectory() as td:
            copy = Path(td) / "host_kv_offload.py"
            copy.write_text(orig_text, encoding="utf-8")
            before = copy.read_bytes()
            rc = patcher.main([str(copy), "--dry-run"])
            assert rc == 0, f"dry-run rc={rc}"
            assert copy.read_bytes() == before
            entries = sorted(p.name for p in Path(td).iterdir())
            assert entries == [copy.name], f"dry-run left files: {entries}"
            broken = Path(td) / "broken.py"
            marker = patcher.begin_marker("init")
            broken.write_text(
                patched_text.replace(marker, marker + "\n" + marker, 1),
                encoding="utf-8",
            )
            broken_before = broken.read_bytes()
            rc_bad = patcher.main([str(broken), "--dry-run"])
            assert rc_bad != 0, "dry-run on malformed source returned 0"
            assert broken.read_bytes() == broken_before

    runner.check("patcher: dry_run_validates_without_modifying", dry_run_no_modify)

    def mode_bits_preserved():
        with tempfile.TemporaryDirectory() as td:
            copy = Path(td) / "host_kv_offload.py"
            copy.write_text(orig_text, encoding="utf-8")
            os.chmod(copy, 0o640)
            assert patcher.main([str(copy)]) == 0
            mode = stat.S_IMODE(copy.stat().st_mode)
            assert mode == 0o640, f"mode {oct(mode)} != 0o640"
            assert patcher.main([str(copy)]) == 0
            assert stat.S_IMODE(copy.stat().st_mode) == 0o640

    runner.check("patcher: mode_bits_preserved_on_overwrite", mode_bits_preserved)

    def output_parent_and_write():
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "host_kv_offload.py"
            src.write_text(orig_text, encoding="utf-8")
            dst = Path(td) / "nested" / "deep" / "host_kv_offload_patched.py"
            rc = patcher.main([str(src), "--output", str(dst)])
            assert rc == 0, f"output rc={rc}"
            assert dst.exists()
            assert src.read_text(encoding="utf-8") == orig_text
            assert dst.read_text(encoding="utf-8") == patched_text
            py_compile.compile(str(dst), doraise=True)
            assert patcher.main([str(src), "--output", str(dst), "--check"]) == 0

    runner.check("patcher: output_creates_parents_and_checks", output_parent_and_write)


# ---------------------------------------------------------------------------
# CPU selftest: behavioral checks
# ---------------------------------------------------------------------------


def _behavior_checks(runner: Runner, mod, env: dict) -> None:
    dist_stub = env["dist_stub"]
    quantize = env["quantize"]

    # ---- Env helper contract ------------------------------------------------
    def env_helpers():
        with env_override(
            {
                "VLLM_DSV41_HOST_KV_PREFILL_MODE": None,
                "VLLM_DSV41_HOST_KV_GPU_BARRIER": None,
                "VLLM_DSV41_HOST_KV_PROFILE": None,
                "VLLM_DSV41_HOST_KV_NUMA_MIRROR": None,
                "VLLM_DSV41_HOST_KV_NVLINK_DECODE": None,
                "VLLM_DSV41_HOST_KV_FAST_UNIQUE": None,
                "VLLM_DSV41_HOST_KV_ZERO_SYNC_PREFILL": None,
            }
        ):
            assert mod._prefill_ag_mode() == ("nv12_split", True)
            assert mod._gpu_barrier_enabled() is True
            assert mod._hostkv_profile_enabled() is False
            assert mod._numa_mirror_enabled() is True
            assert mod._nvlink_decode_enabled() is False
            assert mod._zero_sync_prefill_enabled() is True
        with env_override({"VLLM_DSV41_HOST_KV_NVLINK_DECODE": "1"}):
            assert mod._nvlink_decode_enabled() is True
        with env_override({"VLLM_DSV41_HOST_KV_ZERO_SYNC_PREFILL": "0"}):
            assert mod._zero_sync_prefill_enabled() is False
            assert mod._fast_unique_enabled() is True
        with env_override({"VLLM_DSV41_HOST_KV_PREFILL_MODE": "  LOCAL "}):
            assert mod._prefill_ag_mode() == ("local", True)
        with env_override({"VLLM_DSV41_HOST_KV_PREFILL_MODE": "PyNCCL"}):
            assert mod._prefill_ag_mode() == ("pynccl", True)
        with env_override({"VLLM_DSV41_HOST_KV_PREFILL_MODE": "NV12_SPLIT"}):
            assert mod._prefill_ag_mode() == ("nv12_split", True)
        with env_override({"VLLM_DSV41_HOST_KV_PREFILL_MODE": "bogus"}):
            assert mod._prefill_ag_mode() == ("pynccl", False)
        with env_override({"VLLM_DSV41_HOST_KV_GPU_BARRIER": "0"}):
            assert mod._gpu_barrier_enabled() is False
        with env_override({"VLLM_DSV41_HOST_KV_PROFILE": "1"}):
            assert mod._hostkv_profile_enabled() is True
        with env_override(
            {
                "VLLM_DSV41_HOST_KV_NUMA_MIRROR": "0",
                "VLLM_DSV41_HOST_KV_NVLINK_DECODE": "0",
                "VLLM_DSV41_HOST_KV_FAST_UNIQUE": "0",
            }
        ):
            assert mod._numa_mirror_enabled() is False
            assert mod._nvlink_decode_enabled() is False
            assert mod._fast_unique_enabled() is False

    runner.check("helpers: env_contract_defaults_and_fail_closed", env_helpers)

    def optional_dev_loader_symbol():
        core = (
            "sm80_ipc_get_handle",
            "sm80_ipc_open_handle",
            "sm80_ipc_close_handle",
            "sm80_hisparse_gather_nv12_split",
            "sm80_prefill_gather_nv12_split",
            "sm80_prefill_dedup_remap",
            "sm80_prefill_dedup_nv12_split",
        )

        class FakeFn:
            def __init__(self):
                self.argtypes = None
                self.restype = None

        def make_fake_lib(with_dev: bool, with_island: bool):
            lib = types.SimpleNamespace()
            for sym in core:
                setattr(lib, sym, FakeFn())
            if with_dev:
                setattr(lib, "sm80_prefill_gather_nv12_split_dev", FakeFn())
            if with_island:
                setattr(lib, "sm80_nv12_island_barrier", FakeFn())
            return lib

        for with_dev, with_island in (
            (False, False),
            (True, False),
            (True, True),
            (False, True),
        ):
            fake = make_fake_lib(with_dev, with_island)
            with env_override({"HOSTKV_SM80_LIB": "/fake/libhostkv_sm80.so"}):
                with set_attrs(
                    mod,
                    _HOSTKV_SM80_LIB_CACHE=None,
                    _HOSTKV_SM80_LIB_TRIED=False,
                    _HOSTKV_SM80_LIB_PATH=None,
                ):
                    with set_attrs(mod.ctypes, CDLL=lambda path, lib=fake: lib):
                        with set_attrs(
                            mod.os.path,
                            exists=lambda p: str(p) == "/fake/libhostkv_sm80.so",
                        ):
                            got = mod._load_hostkv_sm80_lib()
            assert got is fake, f"loader failed with_dev={with_dev}"
            assert hasattr(got, "sm80_prefill_gather_nv12_split_dev") is with_dev
            assert hasattr(got, "sm80_nv12_island_barrier") is with_island
            for sym in core:
                assert list(getattr(got, sym).argtypes) == list(
                    mod.HOSTKV_SM80_ARG_TYPES[sym]
                ), f"core ABI not bound for {sym}"
            if with_dev:
                assert list(
                    got.sm80_prefill_gather_nv12_split_dev.argtypes
                ) == list(
                    mod.HOSTKV_SM80_ARG_TYPES[
                        "sm80_prefill_gather_nv12_split_dev"
                    ]
                )
            if with_island:
                assert list(
                    got.sm80_nv12_island_barrier.argtypes
                ) == list(
                    mod.HOSTKV_SM80_ARG_TYPES["sm80_nv12_island_barrier"]
                )

    runner.check(
        "loader: optional sm80_prefill_gather_nv12_split_dev backwards compatible",
        optional_dev_loader_symbol,
    )

    def patched_abi_dict():
        patcher = sys.modules.get("hostkv_overlay_patcher")
        assert patcher is not None
        got = mod.HOSTKV_SM80_ARG_TYPES
        assert set(got) == set(patcher.HOSTKV_SM80_ARG_TYPES)
        for name, argtypes in patcher.HOSTKV_SM80_ARG_TYPES.items():
            assert list(got[name]) == list(argtypes), f"{name} ABI drift"

    runner.check("abi: patched_module_exports_exact_sm80_argtypes", patched_abi_dict)

    # ---- NUMA / affinity / mbind / loader helpers ---------------------------
    def numa_helpers():
        def fake_exists(node1=True, node0=True):
            def _f(path):
                p = str(path)
                if p == "/sys/devices/system/node/node1":
                    return node1
                if p == "/sys/devices/system/node/node0":
                    return node0
                return False
            return _f

        with set_attrs(mod.torch.cuda, is_available=lambda: False):
            with set_attrs(mod.os.path, exists=fake_exists(node1=False)):
                for r in range(4):
                    assert mod._detect_gpu_numa_node(None, r) is None
            with set_attrs(mod.os.path, exists=fake_exists(node1=True, node0=True)):
                for r in range(4):
                    assert mod._detect_gpu_numa_node(None, r) == r // 2
            # Explicit PCI bus-id numa_node resolution (lowercases bus id)
            def fake_open(path, *a, **k):
                if str(path) == "/sys/bus/pci/devices/0000:0b:00.0/numa_node":
                    return io.StringIO("1\n")
                raise FileNotFoundError(path)

            def fake_exists_pci(path):
                p = str(path)
                if p in (
                    "/sys/devices/system/node/node0",
                    "/sys/devices/system/node/node1",
                    "/sys/bus/pci/devices/0000:0b:00.0/numa_node",
                ):
                    return True
                return False

            with set_attrs(mod.torch.cuda, is_available=lambda: True, get_device_properties=lambda idx: types.SimpleNamespace(pci_bus_id="0000:0B:00.0")):
                with set_attrs(mod.os.path, exists=fake_exists_pci):
                    with set_attrs(mod, open=fake_open):
                        assert mod._detect_gpu_numa_node(torch.device("cuda", 0), 0) == 1
            with set_attrs(
                mod.torch.cuda,
                is_available=lambda: True,
                get_device_properties=lambda idx: types.SimpleNamespace(
                    pci_bus_id=0x0B, pci_domain_id=0, pci_device_id=0
                ),
            ):
                with set_attrs(mod.os.path, exists=fake_exists_pci):
                    with set_attrs(mod, open=fake_open):
                        assert mod._detect_gpu_numa_node(torch.device("cuda", 0), 0) == 1

        # _parse_cpulist parsing and missing path
        def fake_open_cpu(path, *a, **k):
            p = str(path)
            if p.endswith("/node1/cpulist"):
                return io.StringIO("0-11,24-35\n")
            raise FileNotFoundError(p)

        with set_attrs(mod, open=fake_open_cpu):
            assert mod._parse_cpulist(1) == set(range(0, 12)) | set(range(24, 36))
            assert mod._parse_cpulist(0) is None

        # _bind_vma_numa_node syscall wrapper
        syscall_calls = []

        class FakeSyscall:
            restype = None

            def __call__(self, *args):
                syscall_calls.append(args)
                return 0

        class FakeLibc:
            def __init__(self):
                self.syscall = FakeSyscall()

        with set_attrs(mod.ctypes, CDLL=lambda name: FakeLibc()):
            assert mod._bind_vma_numa_node(0x1000, 0x2000, 1) is True
            assert len(syscall_calls) == 1
            args = syscall_calls[0]
            assert args[0] == 237
            assert args[3].value == 2
            assert args[5].value == 64
            assert args[6].value == 2
            assert mod._bind_vma_numa_node(0, 0x2000, 1) is False
            assert mod._bind_vma_numa_node(0x1000, 0x2000, 64) is False
            assert mod._bind_vma_numa_node(0x1000, -1, 0) is False

        class FailSystemCall:
            restype = None

            def __call__(self, *args):
                raise OSError("ENOSYS")

        class FailLibc:
            def __init__(self):
                self.syscall = FailSystemCall()

        with set_attrs(mod.ctypes, CDLL=lambda name: FailLibc()):
            assert mod._bind_vma_numa_node(0x1000, 0x2000, 0) is False

        # _pin_cpus_for_node restore on normal exit and exception
        affinity_calls = []

        def get_aff(pid):
            return {99, 100}

        def set_aff(pid, cpus):
            affinity_calls.append(set(cpus))

        with set_attrs(mod, _parse_cpulist=lambda node: {1, 3} if node == 2 else None):
            with set_attrs(
                mod.os,
                sched_getaffinity=get_aff,
                sched_setaffinity=set_aff,
            ):
                affinity_calls.clear()
                with mod._pin_cpus_for_node(2):
                    assert affinity_calls == [{1, 3}]
                assert affinity_calls == [{1, 3}, {99, 100}]
                affinity_calls.clear()
                try:
                    with mod._pin_cpus_for_node(2):
                        assert affinity_calls == [{1, 3}]
                        raise ValueError("boom")
                except ValueError:
                    pass
                assert affinity_calls == [{1, 3}, {99, 100}]
                affinity_calls.clear()
                with mod._pin_cpus_for_node(5):
                    pass
                assert affinity_calls == []

        # _load_hostkv_sm80_lib fail-closed on absent .so
        with env_override({"HOSTKV_SM80_LIB": "/nonexistent/libhostkv_sm80.so"}):
            with set_attrs(
                mod,
                _HOSTKV_SM80_LIB_CACHE=None,
                _HOSTKV_SM80_LIB_TRIED=False,
                _HOSTKV_SM80_LIB_PATH=None,
            ):
                assert mod._load_hostkv_sm80_lib() is None

    runner.check("helpers: numa_detect_cpulist_mbind_pin_and_lib_fail_closed", numa_helpers)

    # ---- NUMA-local 2x HostKV pool activation / fail-closed -----------------
    def numa_pool_behavior():
        spec = mod.SourceLayerSpec(0, 2, 128, 128)

        @contextlib.contextmanager
        def fake_pool_dist(nodes, *, mem_ok=True, env_ok=True):
            stem = "hostkv_unittest_stem"
            calls = {"all_gather": 0, "broadcast": 0, "barrier": 0}

            def all_gather_object(out_list, obj, group=None, **kw):
                calls["all_gather"] += 1
                if isinstance(obj, dict):
                    payload = []
                    for r in range(4):
                        item = dict(obj)
                        item["node"] = nodes[r]
                        item["env"] = env_ok
                        item["tp_size"] = 4
                        item["mem_ok"] = mem_ok if r == 0 else obj.get("mem_ok", True)
                        payload.append(item)
                    out_list[:] = payload
                else:
                    out_list[:] = [obj for _ in range(4)]

            def broadcast_object_list(objs, src=0, group=None, **kw):
                calls["broadcast"] += 1
                if objs:
                    objs[0] = stem

            def barrier(*a, **kw):
                calls["barrier"] += 1

            with set_attrs(
                mod.dist,
                all_gather_object=all_gather_object,
                broadcast_object_list=broadcast_object_list,
                barrier=barrier,
            ):
                yield calls

        def make_pool(
            rank,
            tp_size,
            *,
            nodes=None,
            mem_ok=True,
            env_numa="1",
            expected_nodes_reported=None,
        ):
            events = {"bind": [], "pin": [], "detect": []}

            def fake_bind(addr, length, node):
                events["bind"].append((int(addr), int(length), int(node)))
                return True

            def fake_detect(device, r):
                events["detect"].append(r)
                if expected_nodes_reported is None:
                    return None
                return expected_nodes_reported[r]

            @contextlib.contextmanager
            def fake_pin(node):
                events["pin"].append(int(node))
                yield

            with env_override({"VLLM_DSV41_HOST_KV_NUMA_MIRROR": env_numa}):
                with set_attrs(
                    mod,
                    _bind_vma_numa_node=fake_bind,
                    _detect_gpu_numa_node=fake_detect,
                    _read_mem_available_bytes=(lambda: None if mem_ok else 1),
                    _pin_cpus_for_node=fake_pin,
                ):
                    pool = mod.SharedHostKVPool(
                        specs=[spec],
                        host_num_blocks=2,
                        tp_group=object(),
                        tp_rank=rank,
                        tp_size=tp_size,
                    )
            return pool, events

        # Active: 4 ranks -> 2 islands, NUMA-local 2x mirrors
        logger = mod.logger
        pools = []
        info_start_active = len(logger.infos)
        try:
            with fake_pool_dist([0, 0, 1, 1], mem_ok=True) as calls:
                for r in range(4):
                    pool, ev = make_pool(
                        r, 4, nodes=None, mem_ok=True, expected_nodes_reported=[0, 0, 1, 1]
                    )
                    pools.append(pool)
                    assert pool.numa_mirror_active is True
                    assert pool.island_id == r // 2
                    assert pool.numa_node == [0, 0, 1, 1][r]
                    assert pool.is_shm_owner == (r % 2 == 0)
                    assert pool.write_rank == (r % 2)
                    assert pool.write_world == 2
                    assert pool.shm_path.endswith(f"_i{r // 2}.bin")
                    assert os.path.exists(pool.shm_path)
                    assert len(ev["bind"]) == (1 if r % 2 == 0 else 0)
                    if r % 2 == 0:
                        assert ev["bind"][0][2] == r // 2
                    assert ev["pin"] == [r // 2]
            assert pools[0].shm_path == pools[1].shm_path
            assert pools[2].shm_path == pools[3].shm_path
            assert pools[0].shm_path != pools[2].shm_path
            active_infos = logger.infos[info_start_active:]
            assert any(
                "Allocated 2x NUMA-mirrored DSV41 Host KV pools" in msg
                and "GiB/island" in msg
                for msg in active_infos
            ), f"missing 2x NUMA log: {active_infos}"
            assert not any(
                "Allocated 1x shared DSV41 Host KV pool" in msg
                for msg in active_infos
            ), f"misleading 1x shared log active: {active_infos}"
            # Non-owner close must NOT unlink; island owner close unlinks.
            pools[1].close()
            assert os.path.exists(pools[0].shm_path)
            pools[0].close()
            assert not os.path.exists(pools[0].shm_path)
            pools[3].close()
            assert os.path.exists(pools[2].shm_path)
            pools[2].close()
            assert not os.path.exists(pools[2].shm_path)
            pools.clear()
        finally:
            for p in pools:
                try:
                    p.close()
                except Exception:
                    pass

        # Inactive fallbacks: env=0, single socket, low MemAvailable
        for label, kwargs, dist_nodes in (
            ("env0", dict(env_numa="0", mem_ok=True, expected_nodes_reported=[0, 0, 1, 1]), [0, 0, 1, 1]),
            ("single_node", dict(env_numa="1", mem_ok=True, expected_nodes_reported=[None] * 4), [None] * 4),
            ("low_mem", dict(env_numa="1", mem_ok=False, expected_nodes_reported=[0, 0, 1, 1]), [0, 0, 1, 1]),
        ):
            pool = None
            info_start = len(logger.infos)
            try:
                with fake_pool_dist(dist_nodes, mem_ok=kwargs["mem_ok"]):
                    pool, ev = make_pool(0, 4, **kwargs)
                inactive_infos = logger.infos[info_start:]
                assert any(
                    "Allocated 1x shared DSV41 Host KV pool" in msg
                    for msg in inactive_infos
                ), f"{label}: missing 1x shared log: {inactive_infos}"
                assert not any(
                    "Allocated 2x NUMA-mirrored DSV41 Host KV pools" in msg
                    for msg in inactive_infos
                ), f"{label}: unexpected 2x log: {inactive_infos}"
                assert pool.numa_mirror_active is False, label
                assert pool.island_id == 0, label
                assert pool.numa_node == -1, label
                assert pool.is_shm_owner is True, label
                assert pool.write_rank == 0, label
                assert pool.write_world == 4, label
                assert f"_i{0}.bin" not in pool.shm_path, label
                assert ev["bind"] == [], label
                assert ev["pin"] == [], label
            finally:
                if pool is not None:
                    try:
                        pool.close()
                    except Exception:
                        pass

        # tp_size != 4 -> inactive even with env=1 and valid nodes
        pool = None
        try:
            with fake_pool_dist([0, 0, 1, 1], mem_ok=True):
                pool, ev = make_pool(0, 2, nodes=None, mem_ok=True, expected_nodes_reported=[0, 1])
            assert pool.numa_mirror_active is False
            assert pool.write_rank == 0
            assert pool.write_world == 2
            assert pool.is_shm_owner is True
            assert ev["bind"] == []
        finally:
            if pool is not None:
                try:
                    pool.close()
                except Exception:
                    pass

    runner.check("numa_pool: 2x_islands_active_owner_close_and_fail_closed", numa_pool_behavior)

    # ---- HierNv12 chunked bit-exactness matrix -----------------------------
    matrix_values = [1, 767, 768, 769, 1000, 14563, 14564, 30000]
    matrix_limits = [4 * 1024 * 1024, 5760]

    def make_hier_combo(num_unique: int, hier_ag_max: int):
        def _run():
            host_cache, gidx, clens, sorted_unique = _make_fetch_inputs(
                num_unique, seed=11 + num_unique % 97
            )
            use_dist = num_unique >= mod.PREFILL_ALLGATHER_MIN_ROWS
            ref = _ref_rows(host_cache, sorted_unique, use_dist=use_dist, tp_size=4)
            comm = FakeHostShmComm(
                hier_ag_max=hier_ag_max, host_cache=host_cache, world_size=4
            )
            _set_tp_group_with_comm(env, comm)
            padded_u, shard, _padded = _padded_unique(sorted_unique, 4)
            max_chunk_rows = hier_ag_max // NVFP4_RECORD_BYTES
            if use_dist:
                assert max_chunk_rows > 0
                expected_chunks = (shard + max_chunk_rows - 1) // max_chunk_rows
            else:
                expected_chunks = 0
            with env_override(
                {
                    "VLLM_DSV41_HOST_KV_PREFILL_MODE": "hier_ag",
                    "VLLM_DSV41_HOST_KV_PROFILE": "0",
                }
            ):
                for rank in range(4):
                    comm.reset_run(rank, padded_u, shard)
                    _DIST_STATE["calls"] = 0
                    _DIST_STATE["forbid"] = True
                    _DIST_STATE["context"] = None
                    mgr, out_slab, remapped, out_lens = _run_fetch_once(
                        mod,
                        host_cache=host_cache,
                        global_indices=gidx,
                        compressed_lens=clens,
                        tp_rank=rank,
                        tp_size=4,
                        blk_sz=64,
                        cr=2,
                    )
                    assert _DIST_STATE["calls"] == 0, (
                        f"rank {rank}: hierarchical path called dist "
                        f"{_DIST_STATE['calls']} times"
                    )
                    assert len(comm.host_all_gather_calls) == expected_chunks, (
                        f"rank {rank}: chunks={len(comm.host_all_gather_calls)} "
                        f"expected={expected_chunks}"
                    )
                    if use_dist:
                        assert len(comm.should_host_ag_calls) == 1
                    else:
                        assert len(comm.should_host_ag_calls) == 0
                    assert len(comm.chunk_bytes) == expected_chunks
                    for nbytes in comm.chunk_bytes:
                        assert nbytes <= hier_ag_max, (
                            f"chunk {nbytes} > hier_ag_max {hier_ag_max}"
                        )
                        assert nbytes % 16 == 0, f"chunk {nbytes} not 16B multiple"
                    flat_out = out_slab.reshape(-1, NVFP4_RECORD_BYTES)[:num_unique]
                    assert torch.equal(flat_out, ref), (
                        f"rank {rank}: staging output mismatch "
                        f"num_unique={num_unique} hier_ag_max={hier_ag_max}"
                    )
                    assert tuple(remapped.shape) == tuple(gidx.shape)
                    assert tuple(out_lens.shape) == tuple(clens.shape)

        return _run

    for num_unique in matrix_values:
        for hier_ag_max in matrix_limits:
            label = (
                f"hier_ag: bit_exact num_unique={num_unique} "
                f"hier_ag_max={hier_ag_max}"
            )
            runner.check(label, make_hier_combo(num_unique, hier_ag_max))

    # ---- padded > cap_rows case (force dist path via min_rows override) -----
    def padded_overflow_case():
        host_cache, gidx, clens, sorted_unique = _make_fetch_inputs(
            13, host_rows=1000, seed=41
        )
        padded_u, shard, padded = _padded_unique(sorted_unique, 4)
        assert padded == 16 and shard == 4
        cap_rows = ((13 + 3 - 1) // 3) * 3
        assert cap_rows == 15 and padded > cap_rows
        ref = _ref_rows(host_cache, sorted_unique, use_dist=True, tp_size=4)
        saved_min = mod.PREFILL_ALLGATHER_MIN_ROWS
        mod.PREFILL_ALLGATHER_MIN_ROWS = 1
        try:
            # 1) hierarchical chunked path with tiny hier_ag_max=288 (1 row/chunk)
            for hier_ag_max, expected_chunks in ((4 * 1024 * 1024, 1), (5760, 1), (288, 4)):
                comm = FakeHostShmComm(
                    hier_ag_max=hier_ag_max, host_cache=host_cache, world_size=4
                )
                _set_tp_group_with_comm(env, comm)
                with env_override(
                    {"VLLM_DSV41_HOST_KV_PREFILL_MODE": "hier_ag"}
                ):
                    for rank in range(4):
                        comm.reset_run(rank, padded_u, shard)
                        _DIST_STATE["calls"] = 0
                        _DIST_STATE["forbid"] = True
                        _DIST_STATE["context"] = None
                        _mgr, out_slab, _r, _l = _run_fetch_once(
                            mod,
                            host_cache=host_cache,
                            global_indices=gidx,
                            compressed_lens=clens,
                            tp_rank=rank,
                            tp_size=4,
                            blk_sz=3,
                            cr=2,
                        )
                        out = out_slab.reshape(-1, NVFP4_RECORD_BYTES)[:13]
                        assert torch.equal(out, ref), (
                            f"padded hier rank {rank} hier_ag_max={hier_ag_max} mismatch"
                        )
                        assert _DIST_STATE["calls"] == 0
                        assert len(comm.host_all_gather_calls) == expected_chunks
            # 2) pynccl fallback path on same padded overflow case
            comm = FakeHostShmComm(
                hier_ag_max=4 * 1024 * 1024, host_cache=host_cache, world_size=4
            )
            _set_tp_group_with_comm(env, comm)
            with env_override({"VLLM_DSV41_HOST_KV_PREFILL_MODE": "pynccl"}):
                for rank in range(4):
                    comm.reset_run(rank, padded_u, shard)
                    _DIST_STATE["calls"] = 0
                    _DIST_STATE["forbid"] = False
                    _DIST_STATE["context"] = {
                        "rank": rank,
                        "padded_u": padded_u,
                        "shard": shard,
                        "host_cache": host_cache,
                        "tp_size": 4,
                    }
                    _mgr, out_slab, _r, _l = _run_fetch_once(
                        mod,
                        host_cache=host_cache,
                        global_indices=gidx,
                        compressed_lens=clens,
                        tp_rank=rank,
                        tp_size=4,
                        blk_sz=3,
                        cr=2,
                    )
                    out = out_slab.reshape(-1, NVFP4_RECORD_BYTES)[:13]
                    assert torch.equal(out, ref), f"padded pynccl rank {rank} mismatch"
                    assert _DIST_STATE["calls"] == 1
                    assert len(comm.host_all_gather_calls) == 0
        finally:
            mod.PREFILL_ALLGATHER_MIN_ROWS = saved_min
            _DIST_STATE["forbid"] = False

    runner.check("hier_ag: padded_gt_cap_rows blk_sz=3 tp=4 num_unique=13", padded_overflow_case)

    # ---- healthy mock uses host_all_gather, zero dist -----------------------
    def healthy_uses_host_ag():
        host_cache, gidx, clens, sorted_unique = _make_fetch_inputs(1000, seed=5)
        comm = FakeHostShmComm(
            hier_ag_max=5760, host_cache=host_cache, world_size=4
        )
        _set_tp_group_with_comm(env, comm)
        padded_u, shard, _ = _padded_unique(sorted_unique, 4)
        with env_override({"VLLM_DSV41_HOST_KV_PREFILL_MODE": "hier_ag"}):
            comm.reset_run(0, padded_u, shard)
            _DIST_STATE["calls"] = 0
            _DIST_STATE["forbid"] = True
            _DIST_STATE["context"] = None
            _mgr, out_slab, _r, _l = _run_fetch_once(
                mod,
                host_cache=host_cache,
                global_indices=gidx,
                compressed_lens=clens,
                tp_rank=0,
                tp_size=4,
            )
        assert len(comm.host_all_gather_calls) > 0
        assert _DIST_STATE["calls"] == 0
        ref = _ref_rows(host_cache, sorted_unique, use_dist=True)
        assert torch.equal(
            out_slab.reshape(-1, NVFP4_RECORD_BYTES)[:1000], ref
        )
        _DIST_STATE["forbid"] = False

    runner.check("hier_ag: healthy_comm_uses_host_all_gather_zero_dist", healthy_uses_host_ag)

    # ---- fail-closed guards -------------------------------------------------
    def run_fallback_guard(
        *,
        comm: FakeHostShmComm | None,
        tp_communicator=None,
        expect_should_calls: int,
    ):
        num_unique = 1000
        host_cache, gidx, clens, sorted_unique = _make_fetch_inputs(
            num_unique, seed=23
        )
        ref = _ref_rows(host_cache, sorted_unique, use_dist=True, tp_size=4)
        padded_u, shard, _ = _padded_unique(sorted_unique, 4)
        if comm is not None:
            _set_tp_group_with_comm(env, comm)
            comm.reset_run(0, padded_u, shard)
        else:
            _set_tp_group(env, tp_communicator)
        with env_override(
            {"VLLM_DSV41_HOST_KV_PREFILL_MODE": "hier_ag", "VLLM_DSV41_HOST_KV_PROFILE": "0"}
        ):
            for rank in range(4):
                if comm is not None:
                    comm.reset_run(rank, padded_u, shard)
                _DIST_STATE["calls"] = 0
                _DIST_STATE["forbid"] = False
                _DIST_STATE["context"] = {
                    "rank": rank,
                    "padded_u": padded_u,
                    "shard": shard,
                    "host_cache": host_cache,
                    "tp_size": 4,
                }
                _mgr, out_slab, _r, _l = _run_fetch_once(
                    mod,
                    host_cache=host_cache,
                    global_indices=gidx,
                    compressed_lens=clens,
                    tp_rank=rank,
                    tp_size=4,
                )
                assert _DIST_STATE["calls"] == 1, (
                    f"rank {rank}: dist calls={_DIST_STATE['calls']} expected 1"
                )
                if comm is not None:
                    assert len(comm.host_all_gather_calls) == 0
                    assert len(comm.should_host_ag_calls) == expect_should_calls, (
                        f"rank {rank}: should_host_ag calls="
                        f"{len(comm.should_host_ag_calls)} expected={expect_should_calls}"
                    )
                out = out_slab.reshape(-1, NVFP4_RECORD_BYTES)[:num_unique]
                assert torch.equal(out, ref), f"rank {rank}: fallback output mismatch"
        _DIST_STATE["forbid"] = False

    def disabled_guard():
        run_fallback_guard(
            comm=FakeHostShmComm(disallowed=True),
            expect_should_calls=0,
        )

    runner.check("fail_closed: hier_ag comm.disabled=True -> dist", disabled_guard)

    def hier_mode_false_guard():
        run_fallback_guard(
            comm=FakeHostShmComm(hier_mode=False),
            expect_should_calls=0,
        )

    runner.check("fail_closed: hier_ag _hier_mode=False -> dist", hier_mode_false_guard)

    def world_mismatch_guard():
        run_fallback_guard(
            comm=FakeHostShmComm(world_size=2),
            expect_should_calls=0,
        )

    runner.check("fail_closed: hier_ag world_size_mismatch -> dist", world_mismatch_guard)

    def should_host_ag_false_guard():
        run_fallback_guard(
            comm=FakeHostShmComm(should_host_ag_ret=False),
            expect_should_calls=1,
        )

    runner.check("fail_closed: hier_ag should_host_ag=False -> dist", should_host_ag_false_guard)

    def hier_ag_max_too_small_guard():
        run_fallback_guard(
            comm=FakeHostShmComm(hier_ag_max=128),
            expect_should_calls=0,
        )

    runner.check("fail_closed: hier_ag hier_ag_max=128 -> dist", hier_ag_max_too_small_guard)

    def missing_hostshm_guard():
        run_fallback_guard(
            comm=None,
            tp_communicator=types.SimpleNamespace(),
            expect_should_calls=0,
        )

    runner.check("fail_closed: hier_ag missing hostshm_comm -> dist", missing_hostshm_guard)

    def get_comm_not_cached():
        num_unique = 1000
        host_cache, gidx, clens, sorted_unique = _make_fetch_inputs(
            num_unique, seed=31
        )
        ref = _ref_rows(host_cache, sorted_unique, use_dist=True, tp_size=4)
        padded_u, shard, _ = _padded_unique(sorted_unique, 4)
        comm_bad = FakeHostShmComm(disallowed=True)
        comm_good = FakeHostShmComm(hier_ag_max=5760, host_cache=host_cache)
        st = _make_layer_state(host_cache)
        mgr = _make_dummy_manager(mod, tp_rank=0, tp_size=4, st=st, max_num_reqs=16)
        with env_override({"VLLM_DSV41_HOST_KV_PREFILL_MODE": "hier_ag"}):
            # First call: disabled comm -> None -> dist fallback
            _set_tp_group_with_comm(env, comm_bad)
            _DIST_STATE["calls"] = 0
            _DIST_STATE["forbid"] = False
            _DIST_STATE["context"] = {
                "rank": 0,
                "padded_u": padded_u,
                "shard": shard,
                "host_cache": host_cache,
                "tp_size": 4,
            }
            _mgr, out1, _r, _l = _run_fetch_once(
                mod,
                host_cache=host_cache,
                global_indices=gidx,
                compressed_lens=clens,
                tp_rank=0,
                tp_size=4,
                mgr=mgr,
            )
            assert _DIST_STATE["calls"] == 1
            assert torch.equal(
                out1.reshape(-1, NVFP4_RECORD_BYTES)[:num_unique], ref
            )
            # Second call on SAME manager: healthy comm now -> host_all_gather
            _set_tp_group_with_comm(env, comm_good)
            comm_good.reset_run(0, padded_u, shard)
            _DIST_STATE["calls"] = 0
            _DIST_STATE["forbid"] = True
            _DIST_STATE["context"] = None
            _mgr, out2, _r, _l = _run_fetch_once(
                mod,
                host_cache=host_cache,
                global_indices=gidx,
                compressed_lens=clens,
                tp_rank=0,
                tp_size=4,
                mgr=mgr,
            )
            assert _DIST_STATE["calls"] == 0
            assert len(comm_good.host_all_gather_calls) > 0
            assert torch.equal(
                out2.reshape(-1, NVFP4_RECORD_BYTES)[:num_unique], ref
            )
        _DIST_STATE["forbid"] = False

    runner.check("fail_closed: _get_hostshm_comm_rechecked_not_cached", get_comm_not_cached)

    # ---- local / pynccl / invalid modes -------------------------------------
    def local_mode_check():
        num_unique = 1000
        host_cache, gidx, clens, sorted_unique = _make_fetch_inputs(
            num_unique, seed=37
        )
        ref = host_cache[sorted_unique].contiguous()
        comm = FakeHostShmComm(hier_ag_max=5760, host_cache=host_cache)
        _set_tp_group_with_comm(env, comm)
        padded_u, shard, _ = _padded_unique(sorted_unique, 4)
        with env_override({"VLLM_DSV41_HOST_KV_PREFILL_MODE": "local"}):
            for rank in range(4):
                comm.reset_run(rank, padded_u, shard)
                _DIST_STATE["calls"] = 0
                _DIST_STATE["forbid"] = True
                _DIST_STATE["context"] = None
                _mgr, out_slab, _r, _l = _run_fetch_once(
                    mod,
                    host_cache=host_cache,
                    global_indices=gidx,
                    compressed_lens=clens,
                    tp_rank=rank,
                    tp_size=4,
                )
                assert _DIST_STATE["calls"] == 0
                assert len(comm.host_all_gather_calls) == 0
                assert len(comm.should_host_ag_calls) == 0
                out = out_slab.reshape(-1, NVFP4_RECORD_BYTES)[:num_unique]
                assert torch.equal(out, ref), f"local rank {rank} mismatch"
        _DIST_STATE["forbid"] = False

    runner.check("mode: local direct gather matches unique_rows zero collectives", local_mode_check)

    def pynccl_mode_check():
        num_unique = 1000
        host_cache, gidx, clens, sorted_unique = _make_fetch_inputs(
            num_unique, seed=43
        )
        ref = _ref_rows(host_cache, sorted_unique, use_dist=True, tp_size=4)
        comm = FakeHostShmComm(hier_ag_max=5760, host_cache=host_cache)
        _set_tp_group_with_comm(env, comm)
        padded_u, shard, _ = _padded_unique(sorted_unique, 4)
        with env_override({"VLLM_DSV41_HOST_KV_PREFILL_MODE": "pynccl"}):
            for rank in range(4):
                comm.reset_run(rank, padded_u, shard)
                _DIST_STATE["calls"] = 0
                _DIST_STATE["forbid"] = False
                _DIST_STATE["context"] = {
                    "rank": rank,
                    "padded_u": padded_u,
                    "shard": shard,
                    "host_cache": host_cache,
                    "tp_size": 4,
                }
                _mgr, out_slab, _r, _l = _run_fetch_once(
                    mod,
                    host_cache=host_cache,
                    global_indices=gidx,
                    compressed_lens=clens,
                    tp_rank=rank,
                    tp_size=4,
                )
                assert _DIST_STATE["calls"] == 1
                assert len(comm.host_all_gather_calls) == 0
                out = out_slab.reshape(-1, NVFP4_RECORD_BYTES)[:num_unique]
                assert torch.equal(out, ref), f"pynccl rank {rank} mismatch"

    runner.check("mode: pynccl uses dist.all_gather_into_tensor zero host_ag", pynccl_mode_check)

    def invalid_mode_warn_once():
        num_unique = 1000
        host_cache, gidx, clens, sorted_unique = _make_fetch_inputs(
            num_unique, seed=47
        )
        ref = _ref_rows(host_cache, sorted_unique, use_dist=True, tp_size=4)
        comm = FakeHostShmComm(hier_ag_max=5760, host_cache=host_cache)
        _set_tp_group_with_comm(env, comm)
        padded_u, shard, _ = _padded_unique(sorted_unique, 4)
        logger = mod.logger
        assert isinstance(logger, FakeLogger)
        warn_before = len(logger.warnings)
        st = _make_layer_state(host_cache)
        mgr = _make_dummy_manager(mod, tp_rank=0, tp_size=4, st=st, max_num_reqs=16)
        with env_override({"VLLM_DSV41_HOST_KV_PREFILL_MODE": "bogus"}):
            for run_idx in range(2):
                comm.reset_run(0, padded_u, shard)
                _DIST_STATE["calls"] = 0
                _DIST_STATE["forbid"] = False
                _DIST_STATE["context"] = {
                    "rank": 0,
                    "padded_u": padded_u,
                    "shard": shard,
                    "host_cache": host_cache,
                    "tp_size": 4,
                }
                _mgr, out_slab, _r, _l = _run_fetch_once(
                    mod,
                    host_cache=host_cache,
                    global_indices=gidx,
                    compressed_lens=clens,
                    tp_rank=0,
                    tp_size=4,
                    mgr=mgr,
                )
                assert _DIST_STATE["calls"] == 1, (
                    f"bogus mode run {run_idx}: dist calls={_DIST_STATE['calls']}"
                )
                assert len(comm.host_all_gather_calls) == 0
                assert len(logger.warnings) == warn_before + 1, (
                    f"bogus mode run {run_idx}: warning count "
                    f"{len(logger.warnings)} != {warn_before + 1}"
                )
                out = out_slab.reshape(-1, NVFP4_RECORD_BYTES)[:num_unique]
                assert torch.equal(out, ref)
        assert "Invalid" in logger.warnings[-1]

    runner.check("mode: invalid_bogus warns_once_and_fails_closed_to_dist", invalid_mode_warn_once)

    # ---- Publish rank/world + flush write_rank/write_world ------------------
    def publish_and_flush_numa_write_rank():
        comm = BarrierComm()
        res = run_publish_barrier_case(
            env_barrier="1",
            comm=comm,
            host_pool=types.SimpleNamespace(write_rank=1, write_world=2),
        )
        assert res["store_calls"] == 1
        assert res["last_store"]["rank"] == 1
        assert res["last_store"]["world"] == 2
        res_default = run_publish_barrier_case(env_barrier="1", comm=BarrierComm())
        assert res_default["last_store"]["rank"] == 0
        assert res_default["last_store"]["world"] == 4

        host_cache = torch.zeros((1024, NVFP4_RECORD_BYTES), dtype=torch.uint8)
        st = _make_layer_state(host_cache, blk_sz=64, cr=2)
        mgr = _make_dummy_manager(mod, tp_rank=1, tp_size=4, st=st, max_num_reqs=8)
        mgr.host_pool = types.SimpleNamespace(write_rank=1, write_world=2)
        mgr.dma_stream = types.SimpleNamespace(wait_event=lambda ev: None)

        class FakeEvent:
            def record(self, stream):
                pass

        @contextlib.contextmanager
        def fake_cuda_stream(s):
            yield

        _OP_STATE["swap_calls"].clear()
        with set_attrs(
            mod.torch.cuda,
            current_stream=lambda device=None: object(),
            Event=FakeEvent,
            stream=fake_cuda_stream,
        ):
            mgr.flush_block_d2h(0, tail_block_ids=[1, 2, 3, 4], host_block_ids=[0, 1, 2, 3])
        assert _OP_STATE["swap_calls"] == [[[2, 1], [4, 3]]]

        # Inactive/default: rank=tp_rank, world=tp_size
        mgr2 = _make_dummy_manager(mod, tp_rank=1, tp_size=4, st=st, max_num_reqs=8)
        mgr2.dma_stream = types.SimpleNamespace(wait_event=lambda ev: None)
        _OP_STATE["swap_calls"].clear()
        with set_attrs(
            mod.torch.cuda,
            current_stream=lambda device=None: object(),
            Event=FakeEvent,
            stream=fake_cuda_stream,
        ):
            mgr2.flush_block_d2h(0, tail_block_ids=[1, 2, 3, 4], host_block_ids=[0, 1, 2, 3])
        assert _OP_STATE["swap_calls"] == [[[2, 1]]]

    # ---- NV12 decode gather dispatch + fallback -----------------------------
    def decode_nv12_dispatch_and_fallback():
        class FakeDecodeLib:
            def __init__(self, rc=0):
                self.calls = []
                self.rc = rc
                self.closes = []

            def sm80_hisparse_gather_nv12_split(self, *args):
                self.calls.append(args)
                return self.rc

            def sm80_ipc_close_handle(self, ptr):
                self.closes.append(int(ptr))
                return 0

        def make_mgr(lib, *, ready=True, peer_slabs=None, host_cache=None, swap_h=None):
            hc = (
                host_cache
                if host_cache is not None
                else torch.zeros((32, NVFP4_RECORD_BYTES), dtype=torch.uint8)
            )
            st = _make_layer_state(hc)
            st.swap_h = (
                swap_h
                if swap_h is not None
                else torch.arange(2 * 512, dtype=torch.int32).view(2, 512)
            )
            st.swap_d = torch.zeros((2, 512), dtype=torch.int32)
            st.swap_c = torch.tensor([3, 0], dtype=torch.int32)
            mgr = _make_dummy_manager(mod, tp_rank=1, tp_size=4, st=st, max_num_reqs=8)
            mgr._hostkv_lib = lib
            mgr._nv12_decode_ready = ready
            mgr._nv12_peer_slabs = {0: 0x12340000} if peer_slabs is None else peer_slabs
            mgr._nv12_sync_dec = torch.zeros((16,), dtype=torch.int32)
            mgr._nv12_peer_sync_dec = 0x123456
            mgr._nv12_spin_cycles = 999
            return mgr, st

        local_topk = torch.zeros((2, 512), dtype=torch.int32)
        req_ids = torch.zeros((2,), dtype=torch.int32)
        bt = torch.zeros((2, 4), dtype=torch.int32)
        fake_stream = types.SimpleNamespace(cuda_stream=4242)

        lib = FakeDecodeLib(rc=0)
        mgr, st = make_mgr(lib)
        _OP_STATE["gather_calls"].clear()
        with env_override({"VLLM_DSV41_HOST_KV_NVLINK_DECODE": "1"}):
            with set_attrs(
                mod.torch.cuda,
                current_stream=lambda device=None: fake_stream,
                is_current_stream_capturing=lambda: False,
            ):
                mgr.resolve_and_fetch_decode(0, local_topk, req_ids, bt)
        assert len(lib.calls) == 1
        args = lib.calls[0]
        assert len(args) == 15
        assert args[0] == st.host_cache.data_ptr()
        assert args[1] == 32
        assert args[2] == st.gpu_slab.data_ptr()
        assert args[3] == 0x12340000
        assert args[4] == int(st.gpu_slab.shape[0] * st.gpu_slab.shape[1])
        assert args[5] == st.swap_h.data_ptr()
        assert args[6] == st.swap_d.data_ptr()
        assert args[7] == st.swap_c.data_ptr()
        assert args[8] == 2
        assert args[9] == 512
        assert args[10] == mgr._nv12_sync_dec.data_ptr()
        assert args[11] == 0x123456
        assert args[12] == 1
        assert args[13] == 999
        assert args[14] == 4242
        assert len(_OP_STATE["gather_calls"]) == 0

        def expect_fallback(label, mgr2, lib2, env_dec="1"):
            _OP_STATE["gather_calls"].clear()
            with env_override({"VLLM_DSV41_HOST_KV_NVLINK_DECODE": env_dec}):
                with set_attrs(
                    mod.torch.cuda,
                    current_stream=lambda device=None: fake_stream,
                    is_current_stream_capturing=lambda: False,
                ):
                    mgr2.resolve_and_fetch_decode(0, local_topk, req_ids, bt)
            assert len(lib2.calls) == 0, f"{label}: lib unexpectedly called"
            assert len(_OP_STATE["gather_calls"]) == 1, f"{label}: no compact fallback"

        lib = FakeDecodeLib()
        mgr, _ = make_mgr(lib)
        expect_fallback("env0", mgr, lib, env_dec="0")

        lib = FakeDecodeLib()
        mgr, _ = make_mgr(lib, ready=False)
        expect_fallback("not_ready", mgr, lib)

        lib = FakeDecodeLib()
        mgr, _ = make_mgr(lib, peer_slabs={})
        expect_fallback("missing_peer_slab", mgr, lib)

        lib = FakeDecodeLib()
        base = torch.zeros((32 * NVFP4_RECORD_BYTES + 16,), dtype=torch.uint8)
        unaligned = base[1 : 1 + 32 * NVFP4_RECORD_BYTES].view(32, NVFP4_RECORD_BYTES)
        assert (unaligned.data_ptr() % 16) != 0
        mgr, _ = make_mgr(lib, host_cache=unaligned)
        expect_fallback("unaligned_host_ptr", mgr, lib)

        lib = FakeDecodeLib()
        mgr, _ = make_mgr(lib)
        noncontig = torch.zeros((2, 1024), dtype=torch.int32)[:, ::2]
        assert not noncontig.is_contiguous()
        mgr.layers[0].swap_h = noncontig
        expect_fallback("noncontiguous_swap", mgr, lib)

        lib = FakeDecodeLib(rc=7)
        mgr, _ = make_mgr(lib)
        try:
            with env_override({"VLLM_DSV41_HOST_KV_NVLINK_DECODE": "1"}):
                with set_attrs(
                    mod.torch.cuda,
                    current_stream=lambda device=None: fake_stream,
                    is_current_stream_capturing=lambda: False,
                ):
                    mgr.resolve_and_fetch_decode(0, local_topk, req_ids, bt)
        except RuntimeError as exc:
            assert "rc=7" in str(exc)
        else:
            raise AssertionError("nonzero rc did not raise RuntimeError")

    runner.check("decode_gather: nv12_dispatch_and_fail_closed_fallback", decode_nv12_dispatch_and_fallback)

    # ---- Fast GPU dedup normal + overflow/error fallback --------------------
    def prefill_fast_dedup():
        class FakeDedupLib:
            def __init__(self, mode="normal"):
                self.mode = mode
                self.calls = []

            def sm80_prefill_dedup_remap(self, *args):
                self.calls.append(args)
                if self.mode == "error":
                    return 5
                (
                    flat_ptr,
                    n,
                    row_ptr,
                    host_rows,
                    uniq_ptr,
                    remap_ptr,
                    cnt_ptr,
                    overflow_ptr,
                    max_rows,
                    stream,
                ) = args
                assert int(overflow_ptr) == int(cnt_ptr) + 4
                arr = (ctypes.c_int32 * int(n)).from_address(int(flat_ptr))
                vals = [int(arr[i]) for i in range(int(n))]
                if self.mode == "overflow":
                    ctypes.c_int32.from_address(int(cnt_ptr)).value = int(max_rows) + 1
                    ctypes.c_int32.from_address(int(overflow_ptr)).value = 1
                    return 0
                uniq_sorted = sorted({v for v in vals if v >= 0})
                if len(uniq_sorted) > int(max_rows):
                    ctypes.c_int32.from_address(int(cnt_ptr)).value = len(uniq_sorted)
                    ctypes.c_int32.from_address(int(overflow_ptr)).value = 1
                    return 0
                uc = (ctypes.c_int32 * int(max_rows)).from_address(int(uniq_ptr))
                for j, v in enumerate(uniq_sorted):
                    uc[j] = int(v)
                rmap = {v: j for j, v in enumerate(uniq_sorted)}
                rc = (ctypes.c_int32 * int(n)).from_address(int(remap_ptr))
                for i, v in enumerate(vals):
                    rc[i] = int(rmap.get(v, -1)) if v >= 0 else -1
                ctypes.c_int32.from_address(int(cnt_ptr)).value = len(uniq_sorted)
                ctypes.c_int32.from_address(int(overflow_ptr)).value = 0
                return 0

        def make_inputs(*, cuda_like=True):
            gen = torch.Generator().manual_seed(123)
            host_cache = torch.randint(
                0, 256, (1000, NVFP4_RECORD_BYTES), dtype=torch.uint8, generator=gen
            )
            T, topk = 2, 512
            flat = torch.full((T * topk,), -1, dtype=torch.int32)
            vals = torch.randint(0, 500, (40,), dtype=torch.int32, generator=gen)
            flat[:40] = vals
            gidx = flat.view(T, topk).clone()
            if cuda_like:
                gidx = torch.Tensor._make_subclass(CudaLikeTensor, gidx)
            clens = torch.full((T,), 40, dtype=torch.int32)
            unique_sorted, inverse = torch.unique(
                flat[flat >= 0], return_inverse=True
            )
            remapped_ref = torch.full_like(flat, -1)
            remapped_ref[flat >= 0] = inverse.to(torch.int32)
            return host_cache, gidx, clens, unique_sorted, remapped_ref.view(T, topk)

        fake_stream = types.SimpleNamespace(cuda_stream=8080)

        def run_case(lib, *, mode_env=None, distributed=False, cuda_like=True, expect_fast=True):
            host_cache, gidx, clens, unique_sorted, remapped_ref = make_inputs(
                cuda_like=cuda_like
            )
            st = _make_layer_state(host_cache, blk_sz=64, cr=2)
            mgr = _make_dummy_manager(mod, tp_rank=0, tp_size=4, st=st, max_num_reqs=8)
            mgr._hostkv_lib = lib
            mgr._dedup_row_to_slot = None
            mgr._dedup_unique_buf = None
            mgr._dedup_counters = None
            _OP_STATE["gather_calls"].clear()
            _DIST_STATE["forbid"] = True
            _DIST_STATE["calls"] = 0
            try:
                with env_override(
                    {
                        "VLLM_DSV41_HOST_KV_FAST_UNIQUE": "1",
                        "VLLM_DSV41_HOST_KV_PREFILL_MODE": mode_env,
                        "VLLM_DSV41_HOST_KV_PROFILE": "0",
                    }
                ):
                    with set_attrs(mod.torch.cuda, current_stream=lambda device=None: fake_stream):
                        out_slab, remapped, out_lens = mgr.resolve_and_fetch_prefill(
                            0, gidx, clens, distributed=distributed
                        )
            finally:
                _DIST_STATE["forbid"] = False
            if expect_fast:
                assert len(lib.calls) == 1
                args = lib.calls[0]
                assert len(args) == 10
                assert args[1] == 1024
                assert args[3] == 1000
                assert args[6] == mgr._dedup_counters.data_ptr()
                assert args[7] == args[6] + 4
                assert args[8] == (48 * 1024 * 1024) // NVFP4_RECORD_BYTES
                assert args[9] == 8080
                assert mgr._dedup_row_to_slot is not None
                assert mgr._dedup_row_to_slot.shape[0] >= 1000
                assert mgr._dedup_unique_buf is not None
                assert mgr._dedup_counters is not None
            assert torch.equal(remapped, remapped_ref)
            num_unique = int(unique_sorted.numel())
            flat_out = out_slab.reshape(-1, NVFP4_RECORD_BYTES)[:num_unique]
            assert torch.equal(flat_out, host_cache[unique_sorted])
            assert tuple(out_lens.shape) == tuple(clens.shape)
            assert _DIST_STATE["calls"] == 0
            return mgr

        lib = FakeDedupLib("normal")
        run_case(lib, mode_env=None, distributed=False, expect_fast=True)

        # mode=local forces fast dedup even when distributed=True (no collectives)
        lib = FakeDedupLib("normal")
        run_case(lib, mode_env="local", distributed=True, expect_fast=True)

        # overflow tile -> exact stock torch.unique fallback
        lib = FakeDedupLib("overflow")
        run_case(lib, mode_env=None, distributed=False, expect_fast=False)
        assert len(lib.calls) == 1

        # nonzero rc -> exact stock fallback
        lib = FakeDedupLib("error")
        run_case(lib, mode_env=None, distributed=False, expect_fast=False)
        assert len(lib.calls) == 1

        # distributed=True default mode -> fast dedup NOT used
        lib = FakeDedupLib("normal")
        run_case(lib, mode_env="hier_ag", distributed=True, cuda_like=True, expect_fast=False)
        assert len(lib.calls) == 0

        # _remapped_fast path must NEVER reallocate an IPC-shared static staging
        # buffer when a spike exceeds _prefill_staging_rows while nv12 is ready.
        lib = FakeDedupLib("normal")
        host_cache, gidx, clens, unique_sorted, remapped_ref = make_inputs(
            cuda_like=True
        )
        st = _make_layer_state(host_cache, blk_sz=64, cr=2)
        mgr = _make_dummy_manager(mod, tp_rank=0, tp_size=4, st=st, max_num_reqs=8)
        mgr._hostkv_lib = lib
        mgr._dedup_row_to_slot = None
        mgr._dedup_unique_buf = None
        mgr._dedup_counters = None
        orig_stage = torch.empty((16, NVFP4_RECORD_BYTES), dtype=torch.uint8)
        orig_ptr = orig_stage.data_ptr()
        mgr._prefill_staging = orig_stage
        mgr._prefill_staging_rows = 16
        mgr._nv12_prefill_ready = True
        with env_override(
            {
                "VLLM_DSV41_HOST_KV_FAST_UNIQUE": "1",
                "VLLM_DSV41_HOST_KV_PREFILL_MODE": "nv12_split",
                "VLLM_DSV41_HOST_KV_PROFILE": "0",
            }
        ):
            with set_attrs(mod.torch.cuda, current_stream=lambda device=None: fake_stream):
                out_slab, remapped, out_lens = mgr.resolve_and_fetch_prefill(
                    0, gidx, clens, distributed=False
                )
        assert len(lib.calls) == 1
        assert lib.calls[0][7] == lib.calls[0][6] + 4
        assert mgr._prefill_staging is orig_stage
        assert mgr._prefill_staging.data_ptr() == orig_ptr
        assert mgr._prefill_staging.shape[0] == 16
        assert torch.equal(remapped, remapped_ref)
        num_unique = int(unique_sorted.numel())
        assert torch.equal(
            out_slab.reshape(-1, NVFP4_RECORD_BYTES)[:num_unique],
            host_cache[unique_sorted],
        )
        assert tuple(out_lens.shape) == tuple(clens.shape)

    runner.check("prefill_fast_unique: normal_overflow_error_and_mode_local", prefill_fast_dedup)

    # ---- Prefill zero-sync dev gather (dedup -> gather_dev, 0 CPU syncs) -----
    def prefill_zero_sync_dev_gather():
        class CountersProxy:
            def __init__(self, forbid: bool = False):
                self.real = torch.zeros((2,), dtype=torch.int32)
                self.forbid = forbid
                self.tolist_calls = 0
                self.getitem_calls = 0
                self.item_calls = 0

            def data_ptr(self):
                return self.real.data_ptr()

            def tolist(self):
                self.tolist_calls += 1
                if self.forbid:
                    raise AssertionError("counters.tolist() called on zero-sync path")
                return self.real.tolist()

            def __getitem__(self, idx):
                self.getitem_calls += 1
                if self.forbid:
                    raise AssertionError("counters[...] called on zero-sync path")
                return self.real[idx]

            def item(self):
                self.item_calls += 1
                if self.forbid:
                    raise AssertionError("counters.item() called on zero-sync path")
                return self.real.item()

        class FakeCorePrefillLib:
            def __init__(self):
                self.dedup_rc = 0
                self.legacy_rc = 0
                self.inject_overflow = False
                self.dedup_calls = []
                self.gather_calls = []

            def sm80_prefill_dedup_nv12_split(self, *args):
                self.dedup_calls.append(args)
                if self.dedup_rc != 0:
                    return self.dedup_rc
                (
                    flat_ptr,
                    n,
                    _row_ptr,
                    host_rows,
                    uniq_ptr,
                    remap_ptr,
                    cnt_ptr,
                    ov_ptr,
                    max_rows,
                    _local_stg,
                    _peer_stg,
                    _stg_bytes,
                    _sync,
                    _peer_sync,
                    _parity,
                    _spin,
                    _stream,
                ) = args
                raw = (ctypes.c_int32 * int(n)).from_address(int(flat_ptr))
                vals = [int(raw[i]) for i in range(int(n))]
                valid = [v for v in vals if 0 <= v < int(host_rows)]
                uniq = sorted(set(valid), reverse=True)
                if self.inject_overflow or len(uniq) > int(max_rows):
                    ctypes.c_int32.from_address(int(cnt_ptr)).value = 0
                    ctypes.c_int32.from_address(int(ov_ptr)).value = 1
                    rm = (ctypes.c_int32 * int(n)).from_address(int(remap_ptr))
                    for i in range(int(n)):
                        rm[i] = -1
                    return 0
                uc = (ctypes.c_int32 * max(1, len(uniq))).from_address(int(uniq_ptr))
                for i, v in enumerate(uniq):
                    uc[i] = int(v)
                rmap = {v: i for i, v in enumerate(uniq)}
                rm = (ctypes.c_int32 * int(n)).from_address(int(remap_ptr))
                for i, v in enumerate(vals):
                    rm[i] = int(rmap.get(v, -1)) if 0 <= v < int(host_rows) else -1
                ctypes.c_int32.from_address(int(cnt_ptr)).value = len(uniq)
                ctypes.c_int32.from_address(int(ov_ptr)).value = 0
                return 0

            def sm80_prefill_gather_nv12_split(self, *args):
                self.gather_calls.append(args)
                if self.legacy_rc != 0:
                    return self.legacy_rc
                (
                    host_ptr,
                    host_rows,
                    stg_ptr,
                    _peer_stg,
                    _stg_rows,
                    u_ptr,
                    num_unique,
                    _sync,
                    _peer_sync,
                    _parity,
                    _spin,
                    _stream,
                ) = args
                for i in range(int(num_unique)):
                    row = (ctypes.c_int32 * 1).from_address(int(u_ptr) + 4 * i)[0]
                    if 0 <= int(row) < int(host_rows):
                        ctypes.memmove(
                            int(stg_ptr) + i * NVFP4_RECORD_BYTES,
                            int(host_ptr) + int(row) * NVFP4_RECORD_BYTES,
                            NVFP4_RECORD_BYTES,
                        )
                return 0

        class FakeDevPrefillLib(FakeCorePrefillLib):
            def __init__(self, *, dev_rc: int = 0):
                super().__init__()
                self.dev_rc = dev_rc
                self.gather_dev_calls = []

            def sm80_prefill_gather_nv12_split_dev(self, *args):
                self.gather_dev_calls.append(args)
                if self.dev_rc != 0:
                    return self.dev_rc
                (
                    host_ptr,
                    host_rows,
                    local_stg,
                    _peer_stg,
                    stg_rows,
                    uniq_ptr,
                    cnt_ptr,
                    ov_ptr,
                    _max_bound,
                    _sync,
                    _peer_sync,
                    _parity,
                    _spin,
                    _stream,
                ) = args
                ov = ctypes.c_int32.from_address(int(ov_ptr)).value
                raw_nu = ctypes.c_int32.from_address(int(cnt_ptr)).value
                if ov != 0 or raw_nu <= 0:
                    return 0
                num = min(int(raw_nu), int(stg_rows))
                for i in range(num):
                    row = (ctypes.c_int32 * 1).from_address(int(uniq_ptr) + 4 * i)[0]
                    if 0 <= int(row) < int(host_rows):
                        ctypes.memmove(
                            int(local_stg) + i * NVFP4_RECORD_BYTES,
                            int(host_ptr) + int(row) * NVFP4_RECORD_BYTES,
                            NVFP4_RECORD_BYTES,
                        )
                return 0

        def make_mgr(lib, host_cache, *, staging_rows=4096, blk_sz=64, tp_rank=0, counters):
            st = _make_layer_state(host_cache, blk_sz=blk_sz, cr=2)
            mgr = _make_dummy_manager(mod, tp_rank=tp_rank, tp_size=4, st=st, max_num_reqs=16)
            mgr._prefill_staging = torch.empty(
                (staging_rows, NVFP4_RECORD_BYTES), dtype=torch.uint8
            )
            mgr._prefill_staging_rows = staging_rows
            mgr.host_pool = types.SimpleNamespace(numa_mirror_active=True)
            mgr._nv12_prefill_ready = True
            mgr._nv12_peer_prefill_staging = 0xABC000
            mgr._nv12_sync_pre = torch.zeros((16,), dtype=torch.int32)
            mgr._nv12_peer_sync_pre = 0xDEF000
            mgr._nv12_spin_cycles = 777
            mgr._hostkv_lib = lib
            mgr._dedup_counters = counters
            return mgr

        fake_stream = types.SimpleNamespace(cuda_stream=5150)

        # 1) N <= _dedup_cap: zero host sync, only dedup + gather_dev.
        host_cache = torch.randint(
            0, 256, (40000, NVFP4_RECORD_BYTES), dtype=torch.uint8,
            generator=torch.Generator().manual_seed(9901),
        )
        T1, topk1 = 16, 8
        flat1 = torch.randint(
            0, 3000, (T1 * topk1,), dtype=torch.int32,
            generator=torch.Generator().manual_seed(9902),
        )
        flat1[::11] = -1
        gidx1 = torch.Tensor._make_subclass(
            CudaLikeTensor, flat1.view(T1, topk1).clone()
        )
        clens1 = torch.full((T1,), topk1, dtype=torch.int32)
        lib1 = FakeDevPrefillLib()
        counters1 = CountersProxy(forbid=True)
        mgr1 = make_mgr(lib1, host_cache, staging_rows=4096, blk_sz=64, counters=counters1)
        _OP_STATE["gather_calls"].clear()
        _DIST_STATE["forbid"] = True
        _DIST_STATE["calls"] = 0
        orig_tolist = torch.Tensor.tolist
        orig_item = torch.Tensor.item
        orig_unique = mod.torch.unique

        def _boom_sync(*a, **k):
            raise AssertionError("unexpected CPU sync (.tolist()/.item()) on zero-sync path")

        try:
            with env_override(
                {
                    "VLLM_DSV41_HOST_KV_FAST_UNIQUE": "1",
                    "VLLM_DSV41_HOST_KV_PREFILL_MODE": "nv12_split",
                    "VLLM_DSV41_HOST_KV_PROFILE": "0",
                    "VLLM_DSV41_HOST_KV_ZERO_SYNC_PREFILL": "1",
                }
            ):
                with set_attrs(mod.torch.cuda, current_stream=lambda device=None: fake_stream):
                    torch.Tensor.tolist = _boom_sync
                    torch.Tensor.item = _boom_sync
                    mod.torch.unique = _boom_sync
                    try:
                        out1, rem1, lens1 = mgr1.resolve_and_fetch_prefill(
                            0, gidx1, clens1, distributed=True
                        )
                    finally:
                        torch.Tensor.tolist = orig_tolist
                        torch.Tensor.item = orig_item
                        mod.torch.unique = orig_unique
        finally:
            _DIST_STATE["forbid"] = False
        assert len(lib1.dedup_calls) == 1 and len(lib1.gather_dev_calls) == 1
        assert len(lib1.gather_calls) == 0
        assert len(_OP_STATE["gather_calls"]) == 0
        assert counters1.tolist_calls == 0
        assert counters1.getitem_calls == 0
        assert counters1.item_calls == 0
        d_args1 = lib1.dedup_calls[0]
        g_args1 = lib1.gather_dev_calls[0]
        assert len(d_args1) == 17 and len(g_args1) == 14
        assert d_args1[1] == T1 * topk1 and d_args1[3] == 40000
        assert d_args1[6] == counters1.data_ptr()
        assert d_args1[7] == counters1.data_ptr() + 4
        assert d_args1[8] == 4096
        assert d_args1[9] == mgr1._prefill_staging.data_ptr()
        assert d_args1[10] == 0xABC000
        assert d_args1[11] == 4096 * NVFP4_RECORD_BYTES
        assert d_args1[12] == mgr1._nv12_sync_pre.data_ptr()
        assert d_args1[13] == 0xDEF000
        assert d_args1[14] == 0 and d_args1[15] == 777 and d_args1[16] == 5150
        assert g_args1[0] == host_cache.data_ptr()
        assert g_args1[1] == 40000
        assert g_args1[2] == mgr1._prefill_staging.data_ptr()
        assert g_args1[3] == 0xABC000
        assert g_args1[4] == 4096
        assert g_args1[5] == mgr1._dedup_unique_buf.data_ptr()
        assert g_args1[6] == counters1.data_ptr()
        assert g_args1[7] == counters1.data_ptr() + 4
        assert g_args1[8] == T1 * topk1
        assert g_args1[9] == mgr1._nv12_sync_pre.data_ptr()
        assert g_args1[10] == 0xDEF000
        assert g_args1[11] == 0 and g_args1[12] == 777 and g_args1[13] == 5150
        assert tuple(out1.shape) == (4096 // 64, 64, NVFP4_RECORD_BYTES)
        assert out1.data_ptr() == mgr1._prefill_staging.data_ptr()
        cnt1 = counters1.real.tolist()
        nu1 = int(cnt1[0])
        assert int(cnt1[1]) == 0 and nu1 > 0
        uniq1 = mgr1._dedup_unique_buf[:nu1].clone()
        out_rows1 = out1.reshape(-1, NVFP4_RECORD_BYTES)
        assert torch.equal(out_rows1[:nu1], host_cache[uniq1.to(torch.long)])
        rem_flat1 = rem1.cpu().reshape(-1)
        valid1 = flat1 >= 0
        assert torch.equal(rem_flat1[~valid1], torch.full_like(rem_flat1[~valid1], -1))
        assert torch.equal(uniq1[rem_flat1[valid1].to(torch.long)], flat1[valid1])
        assert tuple(rem1.shape) == (T1, topk1)

        # 2) N > _dedup_cap with ov == 0: dev succeeds, return full staging view.
        flat2 = (torch.arange(T1 * topk1, dtype=torch.int32) % 32).contiguous()
        gidx2 = torch.Tensor._make_subclass(
            CudaLikeTensor, flat2.view(T1, topk1).clone()
        )
        clens2 = torch.full((T1,), topk1, dtype=torch.int32)
        lib2 = FakeDevPrefillLib()
        counters2 = CountersProxy()
        mgr2 = make_mgr(lib2, host_cache, staging_rows=64, blk_sz=64, counters=counters2)
        _OP_STATE["gather_calls"].clear()
        _DIST_STATE["forbid"] = True
        _DIST_STATE["calls"] = 0
        try:
            with env_override(
                {
                    "VLLM_DSV41_HOST_KV_FAST_UNIQUE": "1",
                    "VLLM_DSV41_HOST_KV_PREFILL_MODE": "nv12_split",
                    "VLLM_DSV41_HOST_KV_PROFILE": "0",
                    "VLLM_DSV41_HOST_KV_ZERO_SYNC_PREFILL": "1",
                }
            ):
                with set_attrs(mod.torch.cuda, current_stream=lambda device=None: fake_stream):
                    mod.torch.unique = lambda *a, **k: (_ for _ in ()).throw(
                        AssertionError("torch.unique must not run on dev ov==0 path")
                    )
                    try:
                        out2, rem2, _lens2 = mgr2.resolve_and_fetch_prefill(
                            0, gidx2, clens2, distributed=True
                        )
                    finally:
                        mod.torch.unique = orig_unique
        finally:
            _DIST_STATE["forbid"] = False
        assert len(lib2.dedup_calls) == 1 and len(lib2.gather_dev_calls) == 1
        assert len(lib2.gather_calls) == 0
        assert len(_OP_STATE["gather_calls"]) == 0
        assert counters2.tolist_calls == 0
        assert counters2.getitem_calls == 1
        g_args2 = lib2.gather_dev_calls[0]
        assert g_args2[8] == 64  # min(N=128, dedup_cap=64)
        assert tuple(out2.shape) == (64 // 64, 64, NVFP4_RECORD_BYTES)
        assert out2.data_ptr() == mgr2._prefill_staging.data_ptr()
        nu2 = int(counters2.real[0])
        uniq2 = mgr2._dedup_unique_buf[:nu2].clone()
        out_rows2 = out2.reshape(-1, NVFP4_RECORD_BYTES)
        assert torch.equal(out_rows2[:nu2], host_cache[uniq2.to(torch.long)])
        rem_flat2 = rem2.cpu().reshape(-1)
        assert torch.equal(uniq2[rem_flat2.to(torch.long)], flat2)

        # 3) N > _dedup_cap with ov == 1: gather_dev early-exits, stock fallback.
        flat3 = torch.arange(T1 * topk1, dtype=torch.int32).contiguous()
        gidx3 = torch.Tensor._make_subclass(
            CudaLikeTensor, flat3.view(T1, topk1).clone()
        )
        clens3 = torch.full((T1,), topk1, dtype=torch.int32)
        lib3 = FakeDevPrefillLib()
        counters3 = CountersProxy()
        mgr3 = make_mgr(lib3, host_cache, staging_rows=64, blk_sz=64, counters=counters3)
        _OP_STATE["gather_calls"].clear()
        _DIST_STATE["forbid"] = True
        _DIST_STATE["calls"] = 0
        try:
            with env_override(
                {
                    "VLLM_DSV41_HOST_KV_FAST_UNIQUE": "1",
                    "VLLM_DSV41_HOST_KV_PREFILL_MODE": "nv12_split",
                    "VLLM_DSV41_HOST_KV_PROFILE": "0",
                    "VLLM_DSV41_HOST_KV_ZERO_SYNC_PREFILL": "1",
                }
            ):
                with set_attrs(mod.torch.cuda, current_stream=lambda device=None: fake_stream):
                    out3, rem3, _lens3 = mgr3.resolve_and_fetch_prefill(
                        0, gidx3, clens3, distributed=True
                    )
        finally:
            _DIST_STATE["forbid"] = False
        assert len(lib3.dedup_calls) == 1 and len(lib3.gather_dev_calls) == 1
        assert len(lib3.gather_calls) == 0
        assert counters3.tolist_calls == 0
        assert counters3.getitem_calls == 1
        assert int(counters3.real[1]) == 1
        assert len(_OP_STATE["gather_calls"]) == 1
        assert tuple(out3.shape) == (2, 64, NVFP4_RECORD_BYTES)
        out_rows3 = out3.reshape(-1, NVFP4_RECORD_BYTES)
        assert torch.equal(out_rows3[: T1 * topk1], host_cache[flat3.to(torch.long)])
        assert torch.equal(
            rem3.cpu().reshape(-1), torch.arange(T1 * topk1, dtype=torch.int32)
        )

        # 4) VLLM_DSV41_HOST_KV_ZERO_SYNC_PREFILL=0 -> legacy host-driven path.
        def run_legacy_case(
            lib_obj,
            *,
            zero_sync: str,
            tp_rank: int = 0,
            profile: str = "0",
        ):
            host_c, gidx_cpu, clens_c, _su = _make_fetch_inputs(1000, seed=61)
            gidx_cuda = torch.Tensor._make_subclass(
                CudaLikeTensor, gidx_cpu.clone()
            )
            counters = CountersProxy()
            mgr = make_mgr(
                lib_obj,
                host_c,
                staging_rows=4096,
                blk_sz=64,
                tp_rank=tp_rank,
                counters=counters,
            )
            _OP_STATE["gather_calls"].clear()
            _DIST_STATE["forbid"] = True
            _DIST_STATE["calls"] = 0
            try:
                with env_override(
                    {
                        "VLLM_DSV41_HOST_KV_FAST_UNIQUE": "1",
                        "VLLM_DSV41_HOST_KV_PREFILL_MODE": "nv12_split",
                        "VLLM_DSV41_HOST_KV_PROFILE": profile,
                        "VLLM_DSV41_HOST_KV_ZERO_SYNC_PREFILL": zero_sync,
                    }
                ):
                    with set_attrs(
                        mod.torch.cuda, current_stream=lambda device=None: fake_stream
                    ):
                        out, rem, _l = mgr.resolve_and_fetch_prefill(
                            0, gidx_cuda, clens_c, distributed=True
                        )
            finally:
                _DIST_STATE["forbid"] = False
            return mgr, counters, host_c, gidx_cpu, clens_c, out, rem

        lib4 = FakeDevPrefillLib()
        mgr4, counters4, hc4, gidx4, clens4, out4, rem4 = run_legacy_case(
            lib4, zero_sync="0"
        )
        assert len(lib4.dedup_calls) == 1
        assert len(lib4.gather_dev_calls) == 0
        assert len(lib4.gather_calls) == 1 and len(lib4.gather_calls[0]) == 12
        assert counters4.tolist_calls == 1
        assert len(_OP_STATE["gather_calls"]) == 0
        assert tuple(out4.shape) == (16, 64, NVFP4_RECORD_BYTES)
        nu4 = int(counters4.real.tolist()[0])
        uniq4 = mgr4._dedup_unique_buf[:nu4].clone()
        out_rows4 = out4.reshape(-1, NVFP4_RECORD_BYTES)
        assert torch.equal(out_rows4[:nu4], hc4[uniq4.to(torch.long)])
        flat4 = gidx4.reshape(-1)
        rem_flat4 = rem4.cpu().reshape(-1)
        valid4 = flat4 >= 0
        assert torch.equal(
            rem_flat4[~valid4], torch.full_like(rem_flat4[~valid4], -1)
        )
        assert torch.equal(uniq4[rem_flat4[valid4].to(torch.long)], flat4[valid4])

        # 5) Older .so missing sm80_prefill_gather_nv12_split_dev -> legacy path.
        lib5 = FakeCorePrefillLib()
        assert not hasattr(lib5, "sm80_prefill_gather_nv12_split_dev")
        mgr5, counters5, hc5, gidx5, clens5, out5, rem5 = run_legacy_case(
            lib5, zero_sync="1"
        )
        assert len(lib5.dedup_calls) == 1
        assert len(lib5.gather_calls) == 1
        assert counters5.tolist_calls == 1
        assert len(_OP_STATE["gather_calls"]) == 0
        assert tuple(out5.shape) == (16, 64, NVFP4_RECORD_BYTES)
        nu5 = int(counters5.real.tolist()[0])
        uniq5 = mgr5._dedup_unique_buf[:nu5].clone()
        assert torch.equal(
            out5.reshape(-1, NVFP4_RECORD_BYTES)[:nu5], hc5[uniq5.to(torch.long)]
        )

        # 6) gather_dev rc != 0 -> host-driven path, preserving the
        #    permutation-safe _used_nv12_dedup local compact fallback.
        lib6 = FakeDevPrefillLib(dev_rc=7)
        lib6.legacy_rc = 7
        mgr6, counters6, hc6, gidx6, clens6, out6, rem6 = run_legacy_case(
            lib6, zero_sync="1"
        )
        assert len(lib6.dedup_calls) == 1 and len(lib6.gather_dev_calls) == 1
        assert len(lib6.gather_calls) == 1
        assert counters6.tolist_calls == 1
        assert len(_OP_STATE["gather_calls"]) == 1
        assert _DIST_STATE["calls"] == 0
        nu6 = int(counters6.real.tolist()[0])
        uniq6 = mgr6._dedup_unique_buf[:nu6].clone()
        flat6 = gidx6.reshape(-1)
        rem_flat6 = rem6.cpu().reshape(-1)
        valid6 = flat6 >= 0
        assert torch.equal(
            out6.reshape(-1, NVFP4_RECORD_BYTES)[:nu6], hc6[uniq6.to(torch.long)]
        )
        assert torch.equal(uniq6[rem_flat6[valid6].to(torch.long)], flat6[valid6])

        # 7) PROFILE=1 disables dev gather on every rank (rank 1 stays symmetric).
        lib7 = FakeDevPrefillLib()
        mgr7, counters7, hc7, gidx7, clens7, out7, rem7 = run_legacy_case(
            lib7, zero_sync="1", tp_rank=1, profile="1"
        )
        assert len(lib7.dedup_calls) == 1
        assert len(lib7.gather_dev_calls) == 0
        assert len(lib7.gather_calls) == 1
        assert counters7.tolist_calls == 1
        assert len(_OP_STATE["gather_calls"]) == 0
        assert tuple(out7.shape) == (16, 64, NVFP4_RECORD_BYTES)
        nu7 = int(counters7.real.tolist()[0])
        uniq7 = mgr7._dedup_unique_buf[:nu7].clone()
        assert torch.equal(
            out7.reshape(-1, NVFP4_RECORD_BYTES)[:nu7], hc7[uniq7.to(torch.long)]
        )

        # 8) OOB v >= host_rows: real nv12 split dedup skips OOB (no overflow),
        #    remaps OOB -> -1, and dev gather proceeds bit-exact.
        host_oob = torch.randint(
            0, 256, (40000, NVFP4_RECORD_BYTES), dtype=torch.uint8,
            generator=torch.Generator().manual_seed(9911),
        )
        flat_oob = torch.tensor(
            [0, 1, 2, 3, 40000, 40005, -1, 2, 7, 8, 9, 10, 40000, 11, 12, 13],
            dtype=torch.int32,
        )
        gidx_oob = torch.Tensor._make_subclass(
            CudaLikeTensor, flat_oob.view(2, 8).clone()
        )
        clens_oob = torch.full((2,), 8, dtype=torch.int32)
        lib_oob = FakeDevPrefillLib()
        counters_oob = CountersProxy(forbid=True)
        mgr_oob = make_mgr(
            lib_oob, host_oob, staging_rows=4096, blk_sz=64, counters=counters_oob
        )
        _OP_STATE["gather_calls"].clear()
        _DIST_STATE["forbid"] = True
        _DIST_STATE["calls"] = 0
        try:
            with env_override(
                {
                    "VLLM_DSV41_HOST_KV_FAST_UNIQUE": "1",
                    "VLLM_DSV41_HOST_KV_PREFILL_MODE": "nv12_split",
                    "VLLM_DSV41_HOST_KV_PROFILE": "0",
                    "VLLM_DSV41_HOST_KV_ZERO_SYNC_PREFILL": "1",
                    "VLLM_DSV41_HOST_KV_ERR_CHECK_EVERY": "0",
                }
            ):
                with set_attrs(mod.torch.cuda, current_stream=lambda device=None: fake_stream):
                    out_oob, rem_oob, _lens_oob = mgr_oob.resolve_and_fetch_prefill(
                        0, gidx_oob, clens_oob, distributed=True
                    )
        finally:
            _DIST_STATE["forbid"] = False
        assert len(lib_oob.dedup_calls) == 1
        assert len(lib_oob.gather_dev_calls) == 1
        assert len(lib_oob.gather_calls) == 0
        assert len(_OP_STATE["gather_calls"]) == 0
        assert int(counters_oob.real[1].item()) == 0
        rem_oob_cpu = rem_oob.cpu().reshape(-1)
        oob_mask = (flat_oob >= 40000) | (flat_oob < 0)
        assert torch.equal(
            rem_oob_cpu[oob_mask], torch.full_like(rem_oob_cpu[oob_mask], -1)
        )
        valid_oob = (flat_oob >= 0) & (flat_oob < 40000)
        nu_oob = int(counters_oob.real[0].item())
        uniq_oob = mgr_oob._dedup_unique_buf[:nu_oob].clone()
        assert torch.equal(
            uniq_oob[rem_oob_cpu[valid_oob].to(torch.long)], flat_oob[valid_oob]
        )

        # 9) Explicit ov=1 injection with N <= _dedup_cap: remapped all -1
        #    (fail-closed) and staging untouched.
        flat_ov_inj = torch.tensor(
            [10, 20, 30, 40, 50, -1, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150],
            dtype=torch.int32,
        )
        gidx_ov_inj = torch.Tensor._make_subclass(
            CudaLikeTensor, flat_ov_inj.view(2, 8).clone()
        )
        clens_ov_inj = torch.full((2,), 8, dtype=torch.int32)
        lib_ov_inj = FakeDevPrefillLib()
        lib_ov_inj.inject_overflow = True
        counters_ov_inj = CountersProxy()
        mgr_ov_inj = make_mgr(
            lib_ov_inj, host_oob, staging_rows=4096, blk_sz=64,
            counters=counters_ov_inj,
        )
        mgr_ov_inj._prefill_staging.fill_(0x5A)
        _OP_STATE["gather_calls"].clear()
        _DIST_STATE["forbid"] = True
        _DIST_STATE["calls"] = 0
        try:
            with env_override(
                {
                    "VLLM_DSV41_HOST_KV_FAST_UNIQUE": "1",
                    "VLLM_DSV41_HOST_KV_PREFILL_MODE": "nv12_split",
                    "VLLM_DSV41_HOST_KV_PROFILE": "0",
                    "VLLM_DSV41_HOST_KV_ZERO_SYNC_PREFILL": "1",
                    "VLLM_DSV41_HOST_KV_ERR_CHECK_EVERY": "0",
                }
            ):
                with set_attrs(mod.torch.cuda, current_stream=lambda device=None: fake_stream):
                    out_ov_inj, rem_ov_inj, _ = mgr_ov_inj.resolve_and_fetch_prefill(
                        0, gidx_ov_inj, clens_ov_inj, distributed=True
                    )
        finally:
            _DIST_STATE["forbid"] = False
        assert len(lib_ov_inj.dedup_calls) == 1
        assert len(lib_ov_inj.gather_dev_calls) == 1
        assert len(_OP_STATE["gather_calls"]) == 0
        assert int(counters_ov_inj.real[1].item()) == 1
        assert bool(torch.all(rem_ov_inj.cpu() == -1).item())
        assert bool(torch.all(mgr_ov_inj._prefill_staging == 0x5A).item())
        assert int(out_ov_inj.shape[0]) == 4096 // 64

        # 10) force_oneshot=True never touches persistent staging or nv12 paths.
        flat_fo = torch.tensor(
            [1, 2, 2, 3, -1, 4, 5, 39999, 6, 7, 8, 9, 10, 11, 12, 13],
            dtype=torch.int32,
        )
        gidx_fo = torch.Tensor._make_subclass(
            CudaLikeTensor, flat_fo.view(2, 8).clone()
        )
        clens_fo = torch.full((2,), 8, dtype=torch.int32)
        lib_fo = FakeDevPrefillLib()
        counters_fo = CountersProxy(forbid=True)
        mgr_fo = make_mgr(
            lib_fo, host_oob, staging_rows=4096, blk_sz=64, counters=counters_fo
        )
        orig_stage_fo = mgr_fo._prefill_staging
        orig_ptr_fo = orig_stage_fo.data_ptr()
        orig_stage_fo.fill_(0x5A)
        _OP_STATE["gather_calls"].clear()
        _DIST_STATE["forbid"] = True
        _DIST_STATE["calls"] = 0
        try:
            with env_override(
                {
                    "VLLM_DSV41_HOST_KV_FAST_UNIQUE": "1",
                    "VLLM_DSV41_HOST_KV_PREFILL_MODE": "nv12_split",
                    "VLLM_DSV41_HOST_KV_PROFILE": "0",
                    "VLLM_DSV41_HOST_KV_ZERO_SYNC_PREFILL": "1",
                    "VLLM_DSV41_HOST_KV_ERR_CHECK_EVERY": "0",
                }
            ):
                with set_attrs(mod.torch.cuda, current_stream=lambda device=None: fake_stream):
                    out_fo, rem_fo, _ = mgr_fo.resolve_and_fetch_prefill(
                        0, gidx_fo, clens_fo, distributed=True, force_oneshot=True
                    )
        finally:
            _DIST_STATE["forbid"] = False
        assert len(lib_fo.dedup_calls) == 0
        assert len(lib_fo.gather_dev_calls) == 0
        assert len(lib_fo.gather_calls) == 0
        assert len(_OP_STATE["gather_calls"]) == 1
        assert mgr_fo._prefill_staging is orig_stage_fo
        assert mgr_fo._prefill_staging.data_ptr() == orig_ptr_fo
        assert int(mgr_fo._prefill_staging_rows) == 4096
        assert bool(torch.all(mgr_fo._prefill_staging == 0x5A).item())
        assert out_fo.data_ptr() != orig_ptr_fo
        assert tuple(out_fo.shape) == (1, 64, NVFP4_RECORD_BYTES)
        valid_fo = (flat_fo >= 0) & (flat_fo < 40000)
        uniq_fo = torch.unique(flat_fo[valid_fo])
        rem_fo_cpu = rem_fo.cpu().reshape(-1)
        assert torch.equal(
            rem_fo_cpu[~valid_fo], torch.full_like(rem_fo_cpu[~valid_fo], -1)
        )
        assert torch.equal(
            out_fo.reshape(-1, NVFP4_RECORD_BYTES)[:int(uniq_fo.numel())],
            host_oob[uniq_fo],
        )

        # 11) N == 0 (all -1) early-return must not reassign tiny IPC staging.
        flat_zero = torch.full((16,), -1, dtype=torch.int32)
        gidx_zero = torch.Tensor._make_subclass(
            CudaLikeTensor, flat_zero.view(2, 8).clone()
        )
        clens_zero = torch.zeros((2,), dtype=torch.int32)
        lib_zero = FakeCorePrefillLib()
        counters_zero = CountersProxy(forbid=True)
        mgr_zero = make_mgr(
            lib_zero, host_oob, staging_rows=64, blk_sz=64, counters=counters_zero
        )
        tiny_stage = torch.empty((16, NVFP4_RECORD_BYTES), dtype=torch.uint8)
        tiny_ptr = tiny_stage.data_ptr()
        mgr_zero._prefill_staging = tiny_stage
        mgr_zero._prefill_staging_rows = 16
        _OP_STATE["gather_calls"].clear()
        _DIST_STATE["forbid"] = True
        _DIST_STATE["calls"] = 0
        try:
            with env_override(
                {
                    "VLLM_DSV41_HOST_KV_FAST_UNIQUE": "1",
                    "VLLM_DSV41_HOST_KV_PREFILL_MODE": "nv12_split",
                    "VLLM_DSV41_HOST_KV_PROFILE": "0",
                    "VLLM_DSV41_HOST_KV_ZERO_SYNC_PREFILL": "1",
                    "VLLM_DSV41_HOST_KV_ERR_CHECK_EVERY": "0",
                }
            ):
                with set_attrs(mod.torch.cuda, current_stream=lambda device=None: fake_stream):
                    out_zero, rem_zero, _ = mgr_zero.resolve_and_fetch_prefill(
                        0, gidx_zero, clens_zero, distributed=True
                    )
        finally:
            _DIST_STATE["forbid"] = False
        assert mgr_zero._prefill_staging is tiny_stage
        assert mgr_zero._prefill_staging.data_ptr() == tiny_ptr
        assert int(mgr_zero._prefill_staging_rows) == 16
        assert len(lib_zero.dedup_calls) == 0
        assert len(lib_zero.gather_calls) == 0
        assert len(_OP_STATE["gather_calls"]) == 0
        assert out_zero.data_ptr() != tiny_ptr
        assert tuple(out_zero.shape) == (1, 64, NVFP4_RECORD_BYTES)
        assert bool(torch.all(rem_zero.cpu() == -1).item())

        mgr_zero._prefill_staging = None
        mgr_zero._prefill_staging_rows = 0
        with env_override(
            {
                "VLLM_DSV41_HOST_KV_FAST_UNIQUE": "1",
                "VLLM_DSV41_HOST_KV_PREFILL_MODE": "nv12_split",
                "VLLM_DSV41_HOST_KV_PROFILE": "0",
                "VLLM_DSV41_HOST_KV_ZERO_SYNC_PREFILL": "1",
                "VLLM_DSV41_HOST_KV_ERR_CHECK_EVERY": "0",
            }
        ):
            with set_attrs(mod.torch.cuda, current_stream=lambda device=None: fake_stream):
                out_zero2, _r, _ = mgr_zero.resolve_and_fetch_prefill(
                    0, gidx_zero, clens_zero, distributed=True
                )
        assert mgr_zero._prefill_staging is None
        assert int(mgr_zero._prefill_staging_rows) == 0
        assert tuple(out_zero2.shape) == (1, 64, NVFP4_RECORD_BYTES)

    runner.check(
        "prefill_zero_sync_dev: zero_sync_legacy_overflow_old_so_and_rc_fallback",
        prefill_zero_sync_dev_gather,
    )

    # ---- Prefill nv12_split -> hier_ag -> pynccl chain ----------------------
    def prefill_nv12_dispatch_and_fallback():
        class FakePrefillLib:
            def __init__(self, rc=0):
                self.rc = rc
                self.calls = []

            def sm80_prefill_gather_nv12_split(self, *args):
                self.calls.append(args)
                if self.rc != 0:
                    return self.rc
                (
                    host_ptr,
                    host_rows,
                    staging_ptr,
                    peer_ptr,
                    staging_rows,
                    u_ptr,
                    num_unique,
                    sync_ptr,
                    peer_sync,
                    parity,
                    spin,
                    stream,
                ) = args
                for i in range(int(num_unique)):
                    row = (ctypes.c_int32 * 1).from_address(
                        int(u_ptr) + 4 * i
                    )[0]
                    ctypes.memmove(
                        int(staging_ptr) + i * NVFP4_RECORD_BYTES,
                        int(host_ptr) + int(row) * NVFP4_RECORD_BYTES,
                        NVFP4_RECORD_BYTES,
                    )
                return 0

        fake_stream = types.SimpleNamespace(cuda_stream=5150)

        def make_mgr(lib, *, ready=True, numa=True, peer_stage=0xABC000, rows=4096, staging=None):
            host_cache, gidx, clens, sorted_unique = _make_fetch_inputs(1000, seed=61)
            st = _make_layer_state(host_cache, blk_sz=64, cr=2)
            mgr = _make_dummy_manager(mod, tp_rank=1, tp_size=4, st=st, max_num_reqs=16)
            if staging is None:
                staging = torch.empty((rows, NVFP4_RECORD_BYTES), dtype=torch.uint8)
            mgr._prefill_staging = staging
            mgr._prefill_staging_rows = int(staging.shape[0])
            mgr.host_pool = types.SimpleNamespace(numa_mirror_active=numa)
            mgr._nv12_prefill_ready = ready
            mgr._nv12_peer_prefill_staging = peer_stage
            mgr._nv12_sync_pre = torch.zeros((16,), dtype=torch.int32)
            mgr._nv12_peer_sync_pre = 0xDEF000
            mgr._nv12_spin_cycles = 777
            mgr._hostkv_lib = lib
            return mgr, host_cache, gidx, clens, sorted_unique

        # 1) Successful nv12_split path: zero dist, zero compact gather
        lib = FakePrefillLib(rc=0)
        mgr, host_cache, gidx, clens, sorted_unique = make_mgr(lib)
        ref = _ref_rows(host_cache, sorted_unique, use_dist=True, tp_size=4)
        _OP_STATE["gather_calls"].clear()
        _DIST_STATE["forbid"] = True
        _DIST_STATE["calls"] = 0
        try:
            with env_override(
                {
                    "VLLM_DSV41_HOST_KV_PREFILL_MODE": "nv12_split",
                    "VLLM_DSV41_HOST_KV_PROFILE": "0",
                }
            ):
                with set_attrs(mod.torch.cuda, current_stream=lambda device=None: fake_stream):
                    _m, out_slab, _r, _l = _run_fetch_once(
                        mod,
                        host_cache=host_cache,
                        global_indices=gidx,
                        compressed_lens=clens,
                        tp_rank=1,
                        tp_size=4,
                        mgr=mgr,
                    )
        finally:
            _DIST_STATE["forbid"] = False
        assert len(lib.calls) == 1
        args = lib.calls[0]
        assert len(args) == 12
        assert args[0] == host_cache.data_ptr()
        assert args[1] == host_cache.shape[0]
        assert args[2] == mgr._prefill_staging.data_ptr()
        assert args[3] == 0xABC000
        assert args[4] == mgr._prefill_staging_rows
        assert args[6] == 1000
        assert args[7] == mgr._nv12_sync_pre.data_ptr()
        assert args[8] == 0xDEF000
        assert args[9] == 1
        assert args[10] == 777
        assert args[11] == 5150
        assert _DIST_STATE["calls"] == 0
        assert len(_OP_STATE["gather_calls"]) == 0
        out = out_slab.reshape(-1, NVFP4_RECORD_BYTES)[:1000]
        assert torch.equal(out, ref)

        # 2) Preconditions fail -> clean hier_ag fallback
        fallback_variants = [
            ("not_ready", dict(ready=False)),
            ("numa_inactive", dict(numa=False)),
            ("peer_staging_zero", dict(peer_stage=0)),
            ("lib_missing", dict(lib=None)),
            ("spike_gt_static_rows", dict(rows=128)),
        ]
        for label, overrides in fallback_variants:
            use_lib = overrides.pop("lib", FakePrefillLib(rc=0))
            lib2 = use_lib if use_lib is not None else FakePrefillLib(rc=0)
            # For lib_missing we keep fake lib object only to assert zero calls,
            # while clearing manager._hostkv_lib.
            mgr2, hc2, gidx2, clens2, su2 = make_mgr(lib2, **overrides)
            mgr2.tp_rank = 0
            if label == "lib_missing":
                mgr2._hostkv_lib = None
            ref2 = _ref_rows(hc2, su2, use_dist=True, tp_size=4)
            comm = FakeHostShmComm(hier_ag_max=4 * 1024 * 1024, host_cache=hc2, world_size=4)
            _set_tp_group_with_comm(env, comm)
            padded_u, shard, _p = _padded_unique(su2, 4)
            comm.reset_run(0, padded_u, shard)
            _DIST_STATE["calls"] = 0
            _DIST_STATE["forbid"] = True
            try:
                with env_override(
                    {
                        "VLLM_DSV41_HOST_KV_PREFILL_MODE": "nv12_split",
                        "VLLM_DSV41_HOST_KV_PROFILE": "0",
                    }
                ):
                    with set_attrs(mod.torch.cuda, current_stream=lambda device=None: fake_stream):
                        _m, out2, _r2, _l2 = _run_fetch_once(
                            mod,
                            host_cache=hc2,
                            global_indices=gidx2,
                            compressed_lens=clens2,
                            tp_rank=0,
                            tp_size=4,
                            mgr=mgr2,
                        )
            finally:
                _DIST_STATE["forbid"] = False
            assert len(lib2.calls) == 0, f"{label}: nv12 called despite precondition failure"
            assert len(comm.host_all_gather_calls) > 0, f"{label}: hier_ag not used"
            assert _DIST_STATE["calls"] == 0, f"{label}: fell through to dist"
            out2 = out2.reshape(-1, NVFP4_RECORD_BYTES)[:1000]
            assert torch.equal(out2, ref2), f"{label}: output mismatch"
            if label == "spike_gt_static_rows":
                assert mgr2._prefill_staging.shape[0] == 128

        # 3) rc != 0: nv12 -> hier_ag (healthy comm)
        lib_err = FakePrefillLib(rc=7)
        mgr3, hc3, gidx3, clens3, su3 = make_mgr(lib_err)
        mgr3.tp_rank = 0
        ref3 = _ref_rows(hc3, su3, use_dist=True, tp_size=4)
        comm = FakeHostShmComm(hier_ag_max=4 * 1024 * 1024, host_cache=hc3, world_size=4)
        _set_tp_group_with_comm(env, comm)
        padded_u, shard, _p = _padded_unique(su3, 4)
        comm.reset_run(0, padded_u, shard)
        _DIST_STATE["calls"] = 0
        _DIST_STATE["forbid"] = True
        try:
            with env_override(
                {
                    "VLLM_DSV41_HOST_KV_PREFILL_MODE": "nv12_split",
                    "VLLM_DSV41_HOST_KV_PROFILE": "0",
                }
            ):
                with set_attrs(mod.torch.cuda, current_stream=lambda device=None: fake_stream):
                    _m, out3, _r3, _l3 = _run_fetch_once(
                        mod,
                        host_cache=hc3,
                        global_indices=gidx3,
                        compressed_lens=clens3,
                        tp_rank=0,
                        tp_size=4,
                        mgr=mgr3,
                    )
        finally:
            _DIST_STATE["forbid"] = False
        assert len(lib_err.calls) == 1
        assert len(comm.host_all_gather_calls) > 0
        assert _DIST_STATE["calls"] == 0
        assert torch.equal(out3.reshape(-1, NVFP4_RECORD_BYTES)[:1000], ref3)

        # 4) rc != 0 + hier_ag disabled/unavailable -> pynccl dist fallback
        lib_err2 = FakePrefillLib(rc=9)
        mgr4, hc4, gidx4, clens4, su4 = make_mgr(lib_err2)
        mgr4.tp_rank = 0
        ref4 = _ref_rows(hc4, su4, use_dist=True, tp_size=4)
        comm_bad = FakeHostShmComm(disallowed=True, host_cache=hc4, world_size=4)
        _set_tp_group_with_comm(env, comm_bad)
        comm_bad.reset_run(0, padded_u, shard)
        _DIST_STATE["calls"] = 0
        _DIST_STATE["forbid"] = False
        _DIST_STATE["context"] = {
            "rank": 0,
            "padded_u": padded_u,
            "shard": shard,
            "host_cache": hc4,
            "tp_size": 4,
        }
        try:
            with env_override(
                {
                    "VLLM_DSV41_HOST_KV_PREFILL_MODE": "nv12_split",
                    "VLLM_DSV41_HOST_KV_PROFILE": "0",
                }
            ):
                with set_attrs(mod.torch.cuda, current_stream=lambda device=None: fake_stream):
                    _m, out4, _r4, _l4 = _run_fetch_once(
                        mod,
                        host_cache=hc4,
                        global_indices=gidx4,
                        compressed_lens=clens4,
                        tp_rank=0,
                        tp_size=4,
                        mgr=mgr4,
                    )
        finally:
            _DIST_STATE["forbid"] = False
            _DIST_STATE["context"] = None
        assert len(lib_err2.calls) == 1
        assert len(comm_bad.host_all_gather_calls) == 0
        assert _DIST_STATE["calls"] == 1
        assert torch.equal(out4.reshape(-1, NVFP4_RECORD_BYTES)[:1000], ref4)

        # 5) nv12_split dedup succeeds with island-local permutation, then
        #    sm80_prefill_gather_nv12_split fails (rc != 0): MUST fall back to
        #    local gather (0 host_all_gather, 0 dist.all_gather) so cross-island
        #    permutations are never mixed, and remapped rows match bit-exact.
        class FakeNv12DedupThenFailGather:
            def __init__(self, *, gather_rc=7):
                self.gather_rc = gather_rc
                self.dedup_calls = []
                self.gather_calls = []

            def sm80_prefill_dedup_nv12_split(self, *args):
                self.dedup_calls.append(args)
                (
                    flat_ptr,
                    n,
                    _row_ptr,
                    _host_rows,
                    uniq_ptr,
                    remap_ptr,
                    cnt_ptr,
                    overflow_ptr,
                    max_rows,
                    _stg_ptr,
                    _peer_stg_ptr,
                    _stg_bytes,
                    _sync_ptr,
                    _peer_sync_ptr,
                    _parity,
                    _spin,
                    _stream,
                ) = args
                assert int(overflow_ptr) == int(cnt_ptr) + 4
                arr = (ctypes.c_int32 * int(n)).from_address(int(flat_ptr))
                vals = [int(arr[i]) for i in range(int(n))]
                # Reverse order intentionally simulates an island-local
                # atomicCAS permutation distinct from torch.unique's order.
                uniq_perm = sorted({v for v in vals if v >= 0}, reverse=True)
                assert len(uniq_perm) <= int(max_rows)
                uc = (ctypes.c_int32 * int(max_rows)).from_address(int(uniq_ptr))
                for j, v in enumerate(uniq_perm):
                    uc[j] = int(v)
                rmap = {v: j for j, v in enumerate(uniq_perm)}
                rc_buf = (ctypes.c_int32 * int(n)).from_address(int(remap_ptr))
                for i, v in enumerate(vals):
                    rc_buf[i] = int(rmap.get(v, -1)) if v >= 0 else -1
                ctypes.c_int32.from_address(int(cnt_ptr)).value = len(uniq_perm)
                ctypes.c_int32.from_address(int(overflow_ptr)).value = 0
                return 0

            def sm80_prefill_gather_nv12_split(self, *args):
                self.gather_calls.append(args)
                return self.gather_rc

        lib_perm = FakeNv12DedupThenFailGather(gather_rc=11)
        mgr5, hc5, gidx5, clens5, su5 = make_mgr(lib_perm, rows=4096)
        mgr5.tp_rank = 0
        gidx5_cuda = torch.Tensor._make_subclass(CudaLikeTensor, gidx5.clone())
        comm5 = FakeHostShmComm(hier_ag_max=4 * 1024 * 1024, host_cache=hc5, world_size=4)
        _set_tp_group_with_comm(env, comm5)
        _OP_STATE["gather_calls"].clear()
        _DIST_STATE["calls"] = 0
        _DIST_STATE["forbid"] = True
        try:
            with env_override(
                {
                    "VLLM_DSV41_HOST_KV_FAST_UNIQUE": "1",
                    "VLLM_DSV41_HOST_KV_PREFILL_MODE": "nv12_split",
                    "VLLM_DSV41_HOST_KV_PROFILE": "0",
                }
            ):
                with set_attrs(mod.torch.cuda, current_stream=lambda device=None: fake_stream):
                    _m, out5, rem5, _l5 = _run_fetch_once(
                        mod,
                        host_cache=hc5,
                        global_indices=gidx5_cuda,
                        compressed_lens=clens5,
                        tp_rank=0,
                        tp_size=4,
                        mgr=mgr5,
                    )
        finally:
            _DIST_STATE["forbid"] = False
        assert len(lib_perm.dedup_calls) == 1
        assert len(lib_perm.gather_calls) == 1
        assert len(comm5.host_all_gather_calls) == 0, "must NOT cross-island hier_ag after nv12 dedup"
        assert _DIST_STATE["calls"] == 0, "must NOT cross-island dist.all_gather after nv12 dedup"
        assert len(_OP_STATE["gather_calls"]) == 1, "must fall back to local hisparse_gather_compact"
        flat_out5 = out5.reshape(-1, NVFP4_RECORD_BYTES)
        flat_g5 = gidx5.reshape(-1)
        flat_r5 = rem5.reshape(-1)
        valid_mask5 = flat_g5 >= 0
        assert torch.equal(flat_r5[~valid_mask5], torch.full_like(flat_r5[~valid_mask5], -1))
        assert torch.equal(flat_out5[flat_r5[valid_mask5]], hc5[flat_g5[valid_mask5]])

        # 6) When numa_mirror_active=False, sm80_prefill_dedup_nv12_split MUST NOT run.
        lib_no_numa = FakeNv12DedupThenFailGather(gather_rc=0)
        mgr6, hc6, gidx6, clens6, su6 = make_mgr(lib_no_numa, numa=False, rows=4096)
        mgr6.tp_rank = 0
        gidx6_cuda = torch.Tensor._make_subclass(CudaLikeTensor, gidx6.clone())
        comm6 = FakeHostShmComm(hier_ag_max=4 * 1024 * 1024, host_cache=hc6, world_size=4)
        _set_tp_group_with_comm(env, comm6)
        padded_u6, shard6, _p6 = _padded_unique(su6, 4)
        comm6.reset_run(0, padded_u6, shard6)
        _DIST_STATE["calls"] = 0
        _DIST_STATE["forbid"] = True
        try:
            with env_override(
                {
                    "VLLM_DSV41_HOST_KV_FAST_UNIQUE": "1",
                    "VLLM_DSV41_HOST_KV_PREFILL_MODE": "nv12_split",
                    "VLLM_DSV41_HOST_KV_PROFILE": "0",
                }
            ):
                with set_attrs(mod.torch.cuda, current_stream=lambda device=None: fake_stream):
                    _m, out6, _r6, _l6 = _run_fetch_once(
                        mod,
                        host_cache=hc6,
                        global_indices=gidx6_cuda,
                        compressed_lens=clens6,
                        tp_rank=0,
                        tp_size=4,
                        mgr=mgr6,
                    )
        finally:
            _DIST_STATE["forbid"] = False
        assert len(lib_no_numa.dedup_calls) == 0, "nv12 dedup must not run when numa_mirror_active=False"
        assert len(comm6.host_all_gather_calls) > 0
        assert torch.equal(out6.reshape(-1, NVFP4_RECORD_BYTES)[:1000], _ref_rows(hc6, su6, use_dist=True, tp_size=4))

    runner.check("prefill_nv12: dispatch_hier_ag_pynccl_fallback_chain", prefill_nv12_dispatch_and_fallback)

    # ---- NV12 IPC setup + manager close ------------------------------------
    def nv12_ipc_setup_and_close():
        class FakeIpcLib:
            def __init__(self, fail_open=False):
                self.opens = []
                self.closes = []
                self.fail_open = fail_open

            def sm80_ipc_get_handle(self, ptr, out_addr):
                ctypes.memmove(
                    int(out_addr),
                    struct.pack("<Q", int(ptr)) + b"\x00" * 56,
                    64,
                )
                return 0

            def sm80_ipc_open_handle(self, handle_addr, out_addr):
                if self.fail_open:
                    return 3
                raw = ctypes.string_at(int(handle_addr), 64)
                hval = struct.unpack("<Q", raw[:8])[0]
                self.opens.append(hval)
                ctypes.c_uint64.from_address(int(out_addr)).value = hval + 0x1000
                return 0

            def sm80_ipc_close_handle(self, ptr):
                self.closes.append(int(ptr))
                return 0

        def run_setup(
            *,
            tp_rank=0,
            fail_open=False,
            agree_fail=False,
            env_mode="nv12_split",
            layer_specs=None,
            env_extra=None,
        ):
            lib = FakeIpcLib(fail_open=fail_open)
            mgr = _make_dummy_manager(mod, tp_rank=tp_rank, tp_size=4, st=None, max_num_reqs=8)
            if layer_specs is None:
                layer_specs = [(0, 2, 128, 128)]
            mgr.layers = {}
            for _lid, _cr, _bsz, _hot in layer_specs:
                _spec = mod.SourceLayerSpec(_lid, _cr, _bsz, _hot)
                _st = _make_layer_state(
                    torch.zeros((1024, NVFP4_RECORD_BYTES), dtype=torch.uint8),
                    blk_sz=_spec.states_per_block,
                    cr=_cr,
                )
                _st.spec = _spec
                mgr.layers[_lid] = _st
            st = mgr.layers[layer_specs[0][0]]
            mgr.tp_cpu_group = object()
            mgr._hostkv_lib = lib
            mgr._prefill_staging = None
            mgr._prefill_staging_rows = 0
            state = {"calls": 0}
            rank_offset = 0x100000000

            def bump(entry, r):
                if entry is None:
                    return None
                if isinstance(entry, dict):
                    h = entry["h"]
                    off = entry["off"]
                    if r == tp_rank:
                        return {"h": h, "off": off}
                    val = struct.unpack("<Q", h[:8])[0]
                    return {
                        "h": struct.pack("<Q", val + r * rank_offset) + h[8:],
                        "off": off,
                    }
                if r == tp_rank:
                    return entry
                val = struct.unpack("<Q", entry[:8])[0]
                return struct.pack("<Q", val + r * rank_offset) + entry[8:]

            def all_gather_object(out, obj, group=None, **kw):
                idx = state["calls"]
                state["calls"] += 1
                if isinstance(obj, dict):
                    payload = []
                    for r in range(4):
                        item = {
                            "slabs": {
                                lid: bump(h, r)
                                for lid, h in (obj.get("slabs") or {}).items()
                            },
                            "sync_dec": bump(obj.get("sync_dec"), r),
                            "sync_pre": bump(obj.get("sync_pre"), r),
                            "staging": bump(obj.get("staging"), r),
                        }
                        payload.append(item)
                    out[:] = payload
                else:
                    if agree_fail:
                        out[:] = [
                            (False, False) if r == 2 else obj for r in range(4)
                        ]
                    else:
                        out[:] = [obj for _ in range(4)]

            _env_map = {
                "VLLM_DSV41_HOST_KV_PREFILL_MODE": env_mode,
                "VLLM_DSV41_HOST_KV_NVLINK_DECODE": "1",
            }
            if env_extra:
                _env_map.update(env_extra)
            with env_override(_env_map):
                with set_attrs(mod.dist, all_gather_object=all_gather_object):
                    mgr._setup_nv12_ipc()
            return mgr, lib, st

        mgr, lib, st = run_setup(tp_rank=0)
        assert mgr._prefill_staging is not None
        assert mgr._prefill_staging.shape[1] == NVFP4_RECORD_BYTES
        expected_rows = ((((48 * 1024 * 1024) // NVFP4_RECORD_BYTES) + 63) // 64) * 64
        assert mgr._prefill_staging_rows == expected_rows
        assert mgr._prefill_staging.shape[0] == expected_rows
        assert mgr._nv12_decode_ready is True
        assert mgr._nv12_prefill_ready is True
        assert len(mgr._nv12_ipc_opened_ptrs) == 3  # 1 slab + 1 shared sync + staging
        assert set(mgr._nv12_peer_slabs) == {0}
        expected_slab = st.gpu_slab.data_ptr() + 1 * 0x100000000 + 0x1000
        assert mgr._nv12_peer_slabs[0] == expected_slab
        assert mgr._nv12_peer_slabs[0] != st.gpu_slab.data_ptr() + 0x1000
        assert mgr._nv12_peer_sync_dec == mgr._nv12_sync_dec.data_ptr() + 0x100000000 + 0x1000
        assert mgr._nv12_peer_sync_pre == mgr._nv12_peer_sync_dec + 64
        assert mgr._nv12_peer_sync_pre == mgr._nv12_sync_pre.data_ptr() + 0x100000000 + 0x1000
        assert mgr._nv12_peer_prefill_staging == mgr._prefill_staging.data_ptr() + 0x100000000 + 0x1000
        assert lib.opens[0] == st.gpu_slab.data_ptr() + 0x100000000

        # close_mgr closes all opened IPC handles before host_pool.close
        order = []
        class FakePool:
            def close(self):
                order.append("pool_close")
        mgr.host_pool = FakePool()
        opened = list(mgr._nv12_ipc_opened_ptrs)
        orig_close = lib.sm80_ipc_close_handle

        def record_close(ptr):
            order.append(("close", int(ptr)))
            return orig_close(ptr)

        lib.sm80_ipc_close_handle = record_close
        mgr.close()
        assert [o[1] for o in order if isinstance(o, tuple)] == opened
        assert order[-1] == "pool_close"
        assert mgr._nv12_decode_ready is False
        assert mgr._nv12_prefill_ready is False
        assert mgr._nv12_peer_slabs == {}

        # Open failure on partner -> all flags fail closed
        mgr_fail, lib_fail, _st_fail = run_setup(fail_open=True)
        assert mgr_fail._nv12_decode_ready is False
        assert mgr_fail._nv12_prefill_ready is False
        assert mgr_fail._nv12_peer_slabs == {}
        assert mgr_fail._nv12_peer_prefill_staging == 0

        # Rank disagreement on agreement gather -> ALL ranks false
        mgr_dis, lib_dis, _st_dis = run_setup(agree_fail=True)
        assert mgr_dis._nv12_decode_ready is False
        assert mgr_dis._nv12_prefill_ready is False

        # Mode hier_ag with decode enabled: no static staging alloc, decode ready
        mgr_ha, lib_ha, st_ha = run_setup(env_mode="hier_ag")
        assert mgr_ha._prefill_staging is None
        assert mgr_ha._nv12_decode_ready is True
        assert mgr_ha._nv12_prefill_ready is False
        assert len(mgr_ha._nv12_ipc_opened_ptrs) == 2  # slab + 1 shared sync handle


        # 4-layer L2/L8/L14=64 + L20 cr=1 blk_sz=128 => LCM staging align 128
        mgr_l20, lib_l20, _st_l20 = run_setup(
            tp_rank=0,
            layer_specs=[
                (2, 2, 128, 128),
                (8, 2, 128, 128),
                (14, 2, 128, 128),
                (20, 1, 128, 128),
            ],
        )
        _max48 = (48 * 1024 * 1024) // NVFP4_RECORD_BYTES
        _expected128 = ((_max48 + 127) // 128) * 128
        assert mgr_l20._prefill_staging_rows == _expected128
        assert mgr_l20._prefill_staging_rows % 128 == 0
        assert mgr_l20._prefill_staging_rows % 64 == 0
        assert int(mgr_l20.layers[20].spec.states_per_block) == 128
        assert set(mgr_l20._nv12_peer_slabs) == {2, 8, 14, 20}

        class _L20DevLib:
            def __init__(self):
                self.dedup_calls = []
                self.gather_dev_calls = []

            def sm80_prefill_dedup_nv12_split(self, *args):
                self.dedup_calls.append(args)
                (
                    flat_ptr, n, _row_ptr, host_rows, uniq_ptr, remap_ptr,
                    cnt_ptr, ov_ptr, max_rows, _local_stg, _peer_stg,
                    _stg_bytes, _sync, _peer_sync, _parity, _spin, _stream,
                ) = args
                raw = (ctypes.c_int32 * int(n)).from_address(int(flat_ptr))
                vals = [int(raw[i]) for i in range(int(n))]
                uniq = sorted([v for v in vals if 0 <= v < int(host_rows)], reverse=True)
                assert len(uniq) <= int(max_rows)
                uc = (ctypes.c_int32 * max(1, len(uniq))).from_address(int(uniq_ptr))
                for i, v in enumerate(uniq):
                    uc[i] = int(v)
                rmap = {v: i for i, v in enumerate(uniq)}
                rm = (ctypes.c_int32 * int(n)).from_address(int(remap_ptr))
                for i, v in enumerate(vals):
                    rm[i] = int(rmap.get(v, -1)) if 0 <= v < int(host_rows) else -1
                ctypes.c_int32.from_address(int(cnt_ptr)).value = len(uniq)
                ctypes.c_int32.from_address(int(ov_ptr)).value = 0
                return 0

            def sm80_prefill_gather_nv12_split_dev(self, *args):
                self.gather_dev_calls.append(args)
                (
                    host_ptr, host_rows, local_stg, _peer_stg, stg_rows,
                    uniq_ptr, cnt_ptr, ov_ptr, _max_unique, _sync, _peer_sync,
                    _parity, _spin, _stream,
                ) = args
                ov = ctypes.c_int32.from_address(int(ov_ptr)).value
                raw_nu = ctypes.c_int32.from_address(int(cnt_ptr)).value
                if ov != 0 or raw_nu <= 0:
                    return 0
                for i in range(min(int(raw_nu), int(stg_rows))):
                    row = (ctypes.c_int32 * 1).from_address(int(uniq_ptr) + 4 * i)[0]
                    if 0 <= int(row) < int(host_rows):
                        ctypes.memmove(
                            int(local_stg) + i * NVFP4_RECORD_BYTES,
                            int(host_ptr) + int(row) * NVFP4_RECORD_BYTES,
                            NVFP4_RECORD_BYTES,
                        )
                return 0

        l20lib = _L20DevLib()
        host_l20 = torch.randint(
            0, 256, (40000, NVFP4_RECORD_BYTES), dtype=torch.uint8,
            generator=torch.Generator().manual_seed(5521),
        )
        mgr_l20.layers[20].host_cache = host_l20
        mgr_l20._hostkv_lib = l20lib
        mgr_l20.host_pool = types.SimpleNamespace(numa_mirror_active=True)
        mgr_l20._nv12_prefill_ready = True
        flat_l20 = torch.tensor(
            [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
            dtype=torch.int32,
        )
        gidx_l20 = torch.Tensor._make_subclass(
            CudaLikeTensor, flat_l20.view(2, 8).clone()
        )
        clens_l20 = torch.full((2,), 8, dtype=torch.int32)
        _l20_stream = types.SimpleNamespace(cuda_stream=5150)
        with env_override(
            {
                "VLLM_DSV41_HOST_KV_FAST_UNIQUE": "1",
                "VLLM_DSV41_HOST_KV_PREFILL_MODE": "nv12_split",
                "VLLM_DSV41_HOST_KV_PROFILE": "0",
                "VLLM_DSV41_HOST_KV_ZERO_SYNC_PREFILL": "1",
                "VLLM_DSV41_HOST_KV_ERR_CHECK_EVERY": "0",
            }
        ):
            with set_attrs(mod.torch.cuda, current_stream=lambda device=None: _l20_stream):
                out_l20, rem_l20, _ = mgr_l20.resolve_and_fetch_prefill(
                    20, gidx_l20, clens_l20, distributed=True
                )
        assert len(l20lib.dedup_calls) == 1
        assert len(l20lib.gather_dev_calls) == 1
        d_l20 = l20lib.dedup_calls[0]
        g_l20 = l20lib.gather_dev_calls[0]
        assert int(d_l20[8]) == _expected128
        assert int(d_l20[11]) == _expected128 * NVFP4_RECORD_BYTES
        assert int(g_l20[4]) == _expected128
        assert tuple(out_l20.shape) == (_expected128 // 128, 128, NVFP4_RECORD_BYTES)
        nu_l20 = int(ctypes.c_int32.from_address(int(d_l20[6])).value)
        uniq_l20 = torch.tensor(
            [
                ctypes.c_int32.from_address(int(d_l20[4]) + 4 * i).value
                for i in range(nu_l20)
            ],
            dtype=torch.int32,
        )
        assert torch.equal(
            out_l20.reshape(-1, NVFP4_RECORD_BYTES)[:nu_l20],
            host_l20[uniq_l20.to(torch.long)],
        )
        rem_l20_cpu = rem_l20.cpu().reshape(-1)
        assert torch.equal(uniq_l20[rem_l20_cpu.to(torch.long)], flat_l20)

        # STAGING_MB=64 gives full 64 MiB capacity (uncapped dedup cap).
        mgr64, lib64, _st64 = run_setup(
            tp_rank=0, env_extra={"VLLM_DSV41_HOST_KV_NV12_STAGING_MB": "64"}
        )
        _expected64 = ((((64 * 1024 * 1024) // NVFP4_RECORD_BYTES) + 63) // 64) * 64
        assert mgr64._prefill_staging_rows == _expected64
        assert mgr64._prefill_staging_rows > _max48

        class _CapLib:
            def __init__(self):
                self.dedup_calls = []

            def sm80_prefill_dedup_nv12_split(self, *args):
                self.dedup_calls.append(args)
                ctypes.c_int32.from_address(int(args[6])).value = 0
                ctypes.c_int32.from_address(int(args[7])).value = 0
                return 0

        caplib = _CapLib()
        mgr64.layers[0].host_cache = torch.zeros((40000, NVFP4_RECORD_BYTES), dtype=torch.uint8)
        mgr64._hostkv_lib = caplib
        mgr64.host_pool = types.SimpleNamespace(numa_mirror_active=True)
        mgr64._nv12_prefill_ready = True
        gidx64 = torch.Tensor._make_subclass(
            CudaLikeTensor, torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)
        )
        clens64 = torch.tensor([4], dtype=torch.int32)
        with env_override(
            {
                "VLLM_DSV41_HOST_KV_FAST_UNIQUE": "1",
                "VLLM_DSV41_HOST_KV_PREFILL_MODE": "nv12_split",
                "VLLM_DSV41_HOST_KV_PROFILE": "0",
                "VLLM_DSV41_HOST_KV_ZERO_SYNC_PREFILL": "1",
                "VLLM_DSV41_HOST_KV_ERR_CHECK_EVERY": "0",
            }
        ):
            with set_attrs(mod.torch.cuda, current_stream=lambda device=None: _l20_stream):
                mgr64.resolve_and_fetch_prefill(0, gidx64, clens64, distributed=True)
        assert len(caplib.dedup_calls) == 1
        assert int(caplib.dedup_calls[0][8]) == _expected64
        assert int(caplib.dedup_calls[0][11]) == _expected64 * NVFP4_RECORD_BYTES

    runner.check("init_ipc: setup_handles_partner_agreement_spike_cap_and_close", nv12_ipc_setup_and_close)

    # ---- Barrier dispatch in publish_compressed_records ---------------------
    def run_publish_barrier_case(
        *,
        env_barrier: str | None,
        comm: BarrierComm,
        is_prefill: bool = True,
        host_pool=None,
        lib=None,
        env_publish: str | None = None,
        nv12_ready: bool = False,
        peer_sync_pre: int = 0,
        spin_cycles: int | None = None,
    ):
        st = _make_layer_state(torch.zeros((1024, NVFP4_RECORD_BYTES), dtype=torch.uint8))
        mgr = _make_dummy_manager(mod, tp_rank=0, tp_size=4, st=st, max_num_reqs=8)
        if host_pool is not None:
            mgr.host_pool = host_pool
        if lib is not None:
            mgr._hostkv_lib = lib
            mgr._nv12_prefill_ready = nv12_ready
            mgr._nv12_sync_pre = torch.zeros((16,), dtype=torch.int32)
            mgr._nv12_peer_sync_pre = int(peer_sync_pre)
            if spin_cycles is not None:
                mgr._nv12_spin_cycles = int(spin_cycles)
        _set_tp_group_with_comm(env, comm)

        class FakeStream:
            def __init__(self):
                self.sync_calls = 0
                self.cuda_stream = 7777

            def synchronize(self):
                self.sync_calls += 1

        stream = FakeStream()
        barrier_calls = {"n": 0}

        def fake_barrier(*args, **kwargs):
            barrier_calls["n"] += 1

        orig_current_stream = torch.cuda.current_stream
        orig_dist_barrier = torch.distributed.barrier
        quantize.store_calls.clear()
        try:
            torch.cuda.current_stream = lambda device=None: stream
            torch.distributed.barrier = fake_barrier
            with env_override(
                {
                    "VLLM_DSV41_HOST_KV_GPU_BARRIER": env_barrier,
                    "VLLM_DSV41_HOST_KV_PROFILE": "0",
                    "VLLM_DSV41_HOST_KV_NV12_PUBLISH_BARRIER": env_publish,
                }
            ):
                mgr.publish_compressed_records(
                    layer_id=0,
                    latent=torch.zeros((1, 4), dtype=torch.float32),
                    positions=torch.zeros((1,), dtype=torch.int64),
                    host_slot_mapping=torch.zeros((1,), dtype=torch.int64),
                    cos_sin_cache=torch.zeros((1,), dtype=torch.float32),
                    token_to_req_indices=torch.zeros((1,), dtype=torch.int32),
                    is_prefill=is_prefill,
                    num_decode_tokens=None,
                    num_decodes=0,
                    num_prefills=0,
                    seq_lens=None,
                    block_table=None,
                )
        finally:
            torch.cuda.current_stream = orig_current_stream
            torch.distributed.barrier = orig_dist_barrier
        return {
            "stream_sync": stream.sync_calls,
            "barrier": barrier_calls["n"],
            "host_calls": list(comm.host_all_gather_calls),
            "should_calls": list(comm.should_host_ag_calls),
            "store_calls": len(quantize.store_calls),
            "last_store": dict(quantize.store_calls[-1]) if quantize.store_calls else None,
            "mgr": mgr,
            "local_sync_ptr": (
                int(mgr._nv12_sync_pre.data_ptr())
                if getattr(mgr, "_nv12_sync_pre", None) is not None
                else 0
            ),
        }

    def barrier_healthy():
        comm = BarrierComm()
        res = run_publish_barrier_case(env_barrier="1", comm=comm)
        assert res["store_calls"] == 1
        assert res["stream_sync"] == 0, f"stream.sync={res['stream_sync']}"
        assert res["barrier"] == 0, f"dist.barrier={res['barrier']}"
        assert len(res["host_calls"]) == 1, f"host_ag={res['host_calls']}"
        assert len(res["should_calls"]) == 1
        call = res["host_calls"][0]
        assert call["dtype"] == "torch.uint8" and call["shape"] == (16,)

    runner.check(
        "publish_barrier: gpu_barrier=1 healthy_comm uses 16B host_all_gather no sync",
        barrier_healthy,
    )

    def barrier_env_disabled():
        comm = BarrierComm()
        res = run_publish_barrier_case(env_barrier="0", comm=comm)
        assert res["stream_sync"] == 1
        assert res["barrier"] == 1
        assert len(res["host_calls"]) == 0
        assert len(res["should_calls"]) == 0

    runner.check(
        "publish_barrier: gpu_barrier=0 falls back stream.sync + dist.barrier",
        barrier_env_disabled,
    )

    def barrier_comm_disabled():
        comm = BarrierComm(disallowed=True)
        res = run_publish_barrier_case(env_barrier="1", comm=comm)
        assert res["stream_sync"] == 1
        assert res["barrier"] == 1
        assert len(res["host_calls"]) == 0
        assert len(res["should_calls"]) == 0

    runner.check(
        "publish_barrier: comm.disabled=True falls back to sync + dist.barrier",
        barrier_comm_disabled,
    )

    def barrier_should_host_ag_false():
        comm = BarrierComm(should_host_ag_ret=False)
        res = run_publish_barrier_case(env_barrier="1", comm=comm)
        assert res["stream_sync"] == 1
        assert res["barrier"] == 1
        assert len(res["host_calls"]) == 0
        assert len(res["should_calls"]) == 1

    runner.check(
        "publish_barrier: should_host_ag=False falls back to sync + dist.barrier",
        barrier_should_host_ag_false,
    )

    def barrier_decode_skip():
        comm = BarrierComm()
        res = run_publish_barrier_case(env_barrier="1", comm=comm, is_prefill=False)
        assert res["stream_sync"] == 0
        assert res["barrier"] == 0
        assert len(res["host_calls"]) == 0
        assert len(res["should_calls"]) == 0

    runner.check(
        "publish_barrier: is_prefill=False issues zero barriers",
        barrier_decode_skip,
    )
    class _PublishIslandLib:
        def __init__(self, rc: int = 0):
            self.rc = rc
            self.calls = []

        def sm80_nv12_island_barrier(self, *args):
            self.calls.append(args)
            return self.rc

    def publish_barrier_island_dispatch():
        active_pool = types.SimpleNamespace(
            numa_mirror_active=True, write_rank=0, write_world=4
        )
        inactive_pool = types.SimpleNamespace(
            numa_mirror_active=False, write_rank=0, write_world=4
        )
        # 1) NUMA mirror active + island barrier available -> 2-rank island call,
        #    zero 4-rank host_all_gather calls.
        lib = _PublishIslandLib(rc=0)
        comm = BarrierComm()
        res = run_publish_barrier_case(
            env_barrier="1",
            comm=comm,
            host_pool=active_pool,
            lib=lib,
            nv12_ready=True,
            peer_sync_pre=0xDEF000,
            spin_cycles=123,
        )
        assert len(lib.calls) == 1
        assert len(comm.host_all_gather_calls) == 0
        assert len(comm.should_host_ag_calls) == 0
        assert res["stream_sync"] == 0 and res["barrier"] == 0
        args = lib.calls[0]
        assert args[0] == res["local_sync_ptr"] and args[0] != 0
        assert args[1] == 0xDEF000
        assert args[2] == 123
        assert args[3] == 7777
        # 2) numa_mirror_active=False -> 4-rank host_all_gather, no island call.
        lib2 = _PublishIslandLib(rc=0)
        comm2 = BarrierComm()
        res2 = run_publish_barrier_case(
            env_barrier="1",
            comm=comm2,
            host_pool=inactive_pool,
            lib=lib2,
            nv12_ready=True,
            peer_sync_pre=0xDEF000,
        )
        assert len(lib2.calls) == 0
        assert len(comm2.host_all_gather_calls) == 1
        assert res2["stream_sync"] == 0 and res2["barrier"] == 0
        # 3) island kernel rc != 0 -> clean fallback to host_all_gather.
        lib3 = _PublishIslandLib(rc=7)
        comm3 = BarrierComm()
        res3 = run_publish_barrier_case(
            env_barrier="1",
            comm=comm3,
            host_pool=active_pool,
            lib=lib3,
            nv12_ready=True,
            peer_sync_pre=0xDEF000,
        )
        assert len(lib3.calls) == 1
        assert len(comm3.host_all_gather_calls) == 1
        assert res3["stream_sync"] == 0 and res3["barrier"] == 0
        # 4) env disabled -> host_all_gather.
        lib4 = _PublishIslandLib(rc=0)
        comm4 = BarrierComm()
        run_publish_barrier_case(
            env_barrier="1",
            comm=comm4,
            host_pool=active_pool,
            lib=lib4,
            nv12_ready=True,
            peer_sync_pre=0xDEF000,
            env_publish="0",
        )
        assert len(lib4.calls) == 0
        assert len(comm4.host_all_gather_calls) == 1
        # 5) older .so missing sm80_nv12_island_barrier -> host_all_gather.
        lib5 = types.SimpleNamespace()
        comm5 = BarrierComm()
        run_publish_barrier_case(
            env_barrier="1",
            comm=comm5,
            host_pool=active_pool,
            lib=lib5,
            nv12_ready=True,
            peer_sync_pre=0xDEF000,
        )
        assert len(comm5.host_all_gather_calls) == 1
        # 6) prefill not nv12-ready -> host_all_gather.
        lib6 = _PublishIslandLib(rc=0)
        comm6 = BarrierComm()
        run_publish_barrier_case(
            env_barrier="1",
            comm=comm6,
            host_pool=active_pool,
            lib=lib6,
            nv12_ready=False,
            peer_sync_pre=0xDEF000,
        )
        assert len(lib6.calls) == 0
        assert len(comm6.host_all_gather_calls) == 1

    runner.check(
        "publish_barrier: island_2rank_when_numa_mirror_active_vs_4rank_fallback",
        publish_barrier_island_dispatch,
    )

    def nv12_sync_err_check_fail_closed():
        class _ErrLib:
            def __init__(self):
                self.prefill_calls = []
                self.decode_calls = []

            def sm80_prefill_dedup_nv12_split(self, *args):
                self.prefill_calls.append(args)
                return 11

            def sm80_hisparse_gather_nv12_split(self, *args):
                self.decode_calls.append(args)
                return 11

        fake_stream = types.SimpleNamespace(cuda_stream=4242)
        host_cache = torch.randint(
            0, 256, (1024, NVFP4_RECORD_BYTES), dtype=torch.uint8,
            generator=torch.Generator().manual_seed(8811),
        )
        lib = _ErrLib()
        st = _make_layer_state(host_cache)
        mgr = _make_dummy_manager(mod, tp_rank=0, tp_size=4, st=st, max_num_reqs=8)
        mgr._hostkv_lib = lib
        mgr.host_pool = types.SimpleNamespace(numa_mirror_active=True)
        mgr._prefill_staging = torch.empty(
            (4096, NVFP4_RECORD_BYTES), dtype=torch.uint8
        )
        mgr._prefill_staging_rows = 4096
        mgr._nv12_prefill_ready = True
        mgr._nv12_decode_ready = True
        mgr._nv12_peer_prefill_staging = 0xABC000
        mgr._nv12_peer_sync_pre = 0xDEF000
        mgr._nv12_peer_sync_dec = 0x123456
        mgr._nv12_peer_slabs = {0: 0x12340000}
        mgr._nv12_sync_pre = torch.zeros((16,), dtype=torch.int32)
        mgr._nv12_sync_dec = torch.zeros((16,), dtype=torch.int32)
        mgr._nv12_sync_pre[5] = 1
        logger = mod.logger
        err_before = len(logger.errors)

        flat = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.int32)
        gidx = torch.Tensor._make_subclass(
            CudaLikeTensor, flat.view(2, 4).clone()
        )
        clens = torch.full((2,), 4, dtype=torch.int32)
        _OP_STATE["gather_calls"].clear()
        _DIST_STATE["forbid"] = True
        _DIST_STATE["calls"] = 0
        raised_prefill = False
        try:
            with env_override(
                {
                    "VLLM_DSV41_HOST_KV_FAST_UNIQUE": "1",
                    "VLLM_DSV41_HOST_KV_PREFILL_MODE": "nv12_split",
                    "VLLM_DSV41_HOST_KV_PROFILE": "0",
                    "VLLM_DSV41_HOST_KV_ZERO_SYNC_PREFILL": "1",
                    "VLLM_DSV41_HOST_KV_ERR_CHECK_EVERY": "1",
                }
            ):
                with set_attrs(
                    mod.torch.cuda,
                    current_stream=lambda device=None: fake_stream,
                    is_current_stream_capturing=lambda: False,
                ):
                    try:
                        mgr.resolve_and_fetch_prefill(0, gidx, clens, distributed=True)
                    except RuntimeError as exc:
                        raised_prefill = True
                        assert "sticky" in str(exc)
                        assert "prefill_err=1" in str(exc)
        finally:
            _DIST_STATE["forbid"] = False
        assert raised_prefill is True
        assert mgr._nv12_prefill_ready is False
        assert mgr._nv12_decode_ready is False
        assert len(lib.prefill_calls) == 0
        assert len(logger.errors) == err_before + 1
        assert "prefill_err=1" in logger.errors[-1]

        # prepare_step non-capturing sticky check -> raise + both flags False.
        mgr._nv12_decode_ready = True
        mgr._nv12_prefill_ready = True
        mgr._nv12_sync_pre[5] = 0
        mgr._nv12_sync_dec[5] = 1
        mgr._nv12_err_check_counter = 0
        st.swap_h = torch.arange(2 * 512, dtype=torch.int32).view(2, 512)
        st.swap_d = torch.zeros((2, 512), dtype=torch.int32)
        st.swap_c = torch.tensor([3, 0], dtype=torch.int32)
        local_topk = torch.zeros((2, 512), dtype=torch.int32)
        req_ids = torch.zeros((2,), dtype=torch.int32)
        bt = torch.zeros((2, 4), dtype=torch.int32)
        _OP_STATE["gather_calls"].clear()
        raised_prepare = False
        with env_override(
            {
                "VLLM_DSV41_HOST_KV_NVLINK_DECODE": "1",
                "VLLM_DSV41_HOST_KV_ERR_CHECK_EVERY": "1",
            }
        ):
            with set_attrs(
                mod.torch.cuda,
                current_stream=lambda device=None: fake_stream,
                is_current_stream_capturing=lambda: False,
            ):
                try:
                    mgr.prepare_step(torch.zeros((0,), dtype=torch.int32), 0)
                except RuntimeError as exc:
                    raised_prepare = True
                    assert "sticky" in str(exc)
                    assert "decode_err=1" in str(exc)
        assert raised_prepare is True
        assert mgr._nv12_decode_ready is False
        assert mgr._nv12_prefill_ready is False
        assert len(logger.errors) == err_before + 2
        assert "decode_err=1" in logger.errors[-1]

        # No-op when both NV12 flags are already False: no tensor read/raise.
        mgr._nv12_decode_ready = False
        mgr._nv12_prefill_ready = False
        mgr._nv12_sync_dec[5] = 1
        mgr._nv12_sync_pre[5] = 1
        mgr._nv12_err_check_counter = 0
        with env_override({"VLLM_DSV41_HOST_KV_ERR_CHECK_EVERY": "1"}):
            with set_attrs(
                mod.torch.cuda,
                is_current_stream_capturing=lambda: False,
            ):
                mgr._check_nv12_sync_errors()
                assert int(mgr._nv12_err_check_counter) == 0
        assert mgr._nv12_decode_ready is False
        assert mgr._nv12_prefill_ready is False

        # Strictly non-capturing: during capture helper skips tensor reads.
        mgr._nv12_decode_ready = True
        mgr._nv12_prefill_ready = True
        mgr._nv12_sync_dec[5] = 3
        mgr._nv12_sync_pre[5] = 3
        mgr._nv12_err_check_counter = 0
        with env_override({"VLLM_DSV41_HOST_KV_ERR_CHECK_EVERY": "1"}):
            with set_attrs(
                mod.torch.cuda,
                is_current_stream_capturing=lambda: True,
            ):
                mgr._check_nv12_sync_errors()
            assert mgr._nv12_decode_ready is True
            assert mgr._nv12_prefill_ready is True
            assert int(mgr._nv12_err_check_counter) == 0
            # Periodic N=2: first call no-op, second raises fail-closed.
            mgr._nv12_sync_dec[5] = 1
            mgr._nv12_err_check_counter = 0
            raised_periodic = False
            with set_attrs(
                mod.torch.cuda,
                is_current_stream_capturing=lambda: False,
            ):
                with env_override({"VLLM_DSV41_HOST_KV_ERR_CHECK_EVERY": "2"}):
                    mgr._check_nv12_sync_errors()
                    assert mgr._nv12_decode_ready is True
                    try:
                        mgr._check_nv12_sync_errors()
                    except RuntimeError:
                        raised_periodic = True
                    assert raised_periodic is True
                    assert mgr._nv12_decode_ready is False
                    assert mgr._nv12_prefill_ready is False

    runner.check(
        "nv12_sync_err: periodic_non_capturing_sticky_flag_fail_closed",
        nv12_sync_err_check_fail_closed,
    )

    runner.check(
        "numa_write: publish_and_flush_use_write_rank_world",
        publish_and_flush_numa_write_rank,
    )


def run_cpu_selftest(orig_path: Path) -> int:
    patcher = load_patcher()
    if orig_path is not None and Path(orig_path).exists():
        orig_text = Path(orig_path).read_text(encoding="utf-8")
    else:
        print(f"[info] orig file missing ({orig_path}); using synthetic fixture")
        orig_text = _build_synthetic_orig(patcher)
        for name, anchor, _body, _ins, _pref in patcher.REGIONS:
            assert orig_text.count(anchor) == 1, f"synthetic fixture anchor {name}"

    runner = Runner()
    _patcher_checks(runner, patcher, orig_text)

    patched_text = patcher.patch_text(orig_text)
    with tempfile.TemporaryDirectory() as td:
        patched_path = Path(td) / "host_kv_offload.py"
        patched_path.write_text(patched_text, encoding="utf-8")
        env = _install_cpu_stubs()
        gather_lib = _register_fake_gather_op()  # noqa: F841 - keep alive
        orig_ag = torch.distributed.all_gather_into_tensor
        torch.distributed.all_gather_into_tensor = _fake_all_gather_into_tensor
        try:
            spec = importlib.util.spec_from_file_location(
                "hostkv_testpkg.host_kv_offload", str(patched_path)
            )
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules["hostkv_testpkg.host_kv_offload"] = mod
            spec.loader.exec_module(mod)
            _behavior_checks(runner, mod, env)
        finally:
            torch.distributed.all_gather_into_tensor = orig_ag
            _DIST_STATE["forbid"] = False
            _DIST_STATE["context"] = None

    return runner.summary()


# ---------------------------------------------------------------------------
# GPU test: _populate_prefill_tail_kernel vs stock Python reference
# ---------------------------------------------------------------------------


def _install_gpu_compat_stubs_if_needed() -> None:
    """If vllm/triton are not importable in this container, stub only the
    non-triton vllm modules while using the REAL triton package."""
    required = ("vllm.logger", "vllm.triton_utils", "vllm.utils.host_memory")
    need_stub = False
    for modname in required:
        try:
            importlib.import_module(modname)
        except Exception:
            need_stub = True
            break
    if not need_stub:
        return

    import triton  # noqa: F401
    import triton.language as real_tl

    for modname in ("vllm", "vllm.logger", "vllm.triton_utils", "vllm.utils", "vllm.utils.host_memory"):
        sys.modules.pop(modname, None)

    vllm = types.ModuleType("vllm")
    vllm.__path__ = []
    sys.modules["vllm"] = vllm

    logger_mod = types.ModuleType("vllm.logger")

    class _GpuLogger:
        def __init__(self, name):
            self.name = name

        def warning(self, *a, **k):
            pass

        def info(self, *a, **k):
            pass

        def debug(self, *a, **k):
            pass

    logger_mod.init_logger = lambda name: _GpuLogger(name)
    sys.modules["vllm.logger"] = logger_mod
    vllm.logger = logger_mod

    triton_mod = types.ModuleType("vllm.triton_utils")
    triton_mod.tl = real_tl
    triton_mod.triton = triton
    sys.modules["vllm.triton_utils"] = triton_mod
    vllm.triton_utils = triton_mod

    vllm_utils = types.ModuleType("vllm.utils")
    vllm_utils.__path__ = []
    sys.modules["vllm.utils"] = vllm_utils
    vllm.utils = vllm_utils
    host_memory = types.ModuleType("vllm.utils.host_memory")
    host_memory.pin_tensor = lambda t: None
    host_memory.unpin_tensor = lambda t: None
    sys.modules["vllm.utils.host_memory"] = host_memory
    vllm_utils.host_memory = host_memory


def _load_gpu_patched_module(patched_path: Path):
    _install_gpu_compat_stubs_if_needed()
    name = "hostkv_gpu_patched"
    sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location(name, str(patched_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _gpu_reference_loop(
    request_state_indices,
    seq_lens,
    src_bt,
    resident_bt_init,
    gpu_slab_init,
    host_cache,
    *,
    num_decodes: int,
    num_prefills: int,
    max_num_reqs: int,
    max_pages: int,
    cr: int,
    blk_sz: int,
):
    resident_bt = resident_bt_init.clone()
    gpu_slab = gpu_slab_init.clone()
    state_ids = request_state_indices[
        num_decodes : num_decodes + num_prefills
    ].tolist()
    slens = seq_lens[num_decodes : num_decodes + num_prefills].tolist()
    for idx_in_p, (s_idx, slen) in enumerate(zip(state_ids, slens)):
        if s_idx < 0 or s_idx >= max_num_reqs or slen <= 0:
            continue
        resident_bt[s_idx].zero_()
        last_page = ((slen - 1) // cr) // blk_sz
        if 0 <= last_page < max_pages and last_page < src_bt.shape[1]:
            r = num_decodes + idx_in_p
            host_blk = int(src_bt[r, last_page].item())
            tail_blk = 1 + s_idx * 2 + (last_page & 1)
            if (
                host_blk > 0
                and (host_blk + 1) * blk_sz <= host_cache.shape[0]
                and tail_blk > 0
                and tail_blk < gpu_slab.shape[0]
            ):
                h_start = host_blk * blk_sz
                gpu_slab[tail_blk].copy_(host_cache[h_start : h_start + blk_sz])
                resident_bt[s_idx, last_page] = tail_blk
    return resident_bt, gpu_slab


def _gpu_run_one_case(mod, *, cr: int, blk_sz: int, dtype: torch.dtype) -> None:
    device = torch.device("cuda")
    num_decodes = 3
    num_prefills = 8
    max_num_reqs = 16
    max_pages = 2048
    total_gpu_blocks = 1 + max_num_reqs * 2 + 8
    host_num_rows = 8192

    host_cache = torch.empty(
        (host_num_rows, NVFP4_RECORD_BYTES), dtype=torch.uint8, pin_memory=True
    )
    pattern = (
        (torch.arange(host_num_rows * NVFP4_RECORD_BYTES, dtype=torch.int64) % 251)
        .to(torch.uint8)
        .view(host_num_rows, NVFP4_RECORD_BYTES)
    )
    host_cache.copy_(pattern)

    request_state_indices = torch.full(
        (max_num_reqs,), -1, dtype=torch.int32, device=device
    )
    # rows [num_decodes : num_decodes + num_prefills]
    state_ids = [-1, 0, 1, 2, 3, 4, 5, 6]
    slens = [100, 0, 1, 127, 128, 129, 129, 200000]
    host_blks = [5, 5, 7, 9, 11, 0, host_num_rows // blk_sz + 5, 13]
    request_state_indices[num_decodes : num_decodes + num_prefills] = torch.tensor(
        state_ids, dtype=torch.int32, device=device
    )
    seq_lens = torch.tensor(
        [10] * num_decodes + slens, dtype=dtype, device=device
    )
    src_bt = torch.zeros(
        (num_decodes + num_prefills, max_pages), dtype=dtype, device=device
    )
    # Fill host_blk per prefill row at its computed last_page (plus page 0
    # fallback for skipped rows so host_blk=0/slen=0 paths are exercised too).
    for i, (sl, hb) in enumerate(zip(slens, host_blks)):
        r = num_decodes + i
        src_bt[r, 0] = hb
        if sl > 0:
            lp = ((sl - 1) // cr) // blk_sz
            if 0 <= lp < max_pages:
                src_bt[r, lp] = hb
    # Also populate row for s_idx=-1 case (row 3) with slen=100 -> last_page
    lp3 = ((100 - 1) // cr) // blk_sz
    src_bt[num_decodes, lp3] = 5

    resident_bt_init = torch.full(
        (max_num_reqs, max_pages), 777, dtype=torch.int32, device=device
    )
    gen = torch.Generator(device="cpu").manual_seed(99)
    slab_pattern = torch.randint(
        0, 256, (total_gpu_blocks, blk_sz, NVFP4_RECORD_BYTES), dtype=torch.uint8, generator=gen
    )
    gpu_slab_init = slab_pattern.to(device)

    resident_bt_triton = resident_bt_init.clone()
    gpu_slab_triton = gpu_slab_init.clone()

    mod._populate_prefill_tail_kernel[(num_prefills,)](
        request_state_indices,
        seq_lens,
        src_bt,
        int(src_bt.stride(0)),
        int(src_bt.stride(1)),
        int(src_bt.shape[1]),
        resident_bt_triton,
        int(resident_bt_triton.stride(0)),
        int(max_pages),
        int(host_cache.data_ptr()),
        int(host_cache.shape[0]),
        int(gpu_slab_triton.data_ptr()),
        int(gpu_slab_triton.stride(0) // 4),
        int(gpu_slab_triton.shape[0]),
        int(num_decodes),
        int(max_num_reqs),
        int(cr),
        int(blk_sz),
        TAIL_BLOCKS=2,
        ROW_U32=NVFP4_RECORD_BYTES // 4,
        BLOCK_P=256,
        BLOCK_U32=256,
        num_warps=4,
    )
    torch.cuda.synchronize()

    resident_bt_ref, gpu_slab_ref = _gpu_reference_loop(
        request_state_indices,
        seq_lens,
        src_bt,
        resident_bt_init,
        gpu_slab_init,
        host_cache,
        num_decodes=num_decodes,
        num_prefills=num_prefills,
        max_num_reqs=max_num_reqs,
        max_pages=max_pages,
        cr=cr,
        blk_sz=blk_sz,
    )
    if not torch.equal(gpu_slab_triton, gpu_slab_ref):
        diff = (gpu_slab_triton != gpu_slab_ref).sum().item()
        raise AssertionError(
            f"gpu_slab mismatch cr={cr} blk_sz={blk_sz} dtype={dtype}: {diff} bytes differ"
        )
    if not torch.equal(resident_bt_triton, resident_bt_ref):
        diff = (resident_bt_triton != resident_bt_ref).sum().item()
        raise AssertionError(
            f"resident_bt mismatch cr={cr} blk_sz={blk_sz} dtype={dtype}: {diff} entries differ"
        )


def run_gpu_test(args) -> int:
    if not torch.cuda.is_available():
        print("[FAIL] --gpu-test requires CUDA (torch.cuda.is_available() is False)")
        print("0/1 PASS")
        return 1

    patcher = load_patcher()
    orig_path = (
        Path(args.orig_file)
        if args.orig_file
        else (DEFAULT_ORIG if DEFAULT_ORIG.exists() else REPO_ORIG_FALLBACK)
    )
    tmp_ctx = tempfile.TemporaryDirectory()
    tmp_dir = Path(tmp_ctx.name)
    try:
        if args.patched_file:
            patched_path = Path(args.patched_file)
            if not patched_path.exists():
                print(f"[FAIL] patched file missing: {patched_path}")
                print("0/1 PASS")
                return 1
        else:
            if orig_path.exists():
                orig_text = orig_path.read_text(encoding="utf-8")
            else:
                orig_text = _build_synthetic_orig(patcher)
            patched_text = patcher.patch_text(orig_text)
            patched_path = tmp_dir / "host_kv_offload.py"
            patched_path.write_text(patched_text, encoding="utf-8")

        try:
            mod = _load_gpu_patched_module(patched_path)
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] load patched module: {type(exc).__name__}: {exc}")
            print("0/1 PASS")
            return 1
        if not hasattr(mod, "_populate_prefill_tail_kernel"):
            print("[FAIL] patched module missing _populate_prefill_tail_kernel")
            print("0/1 PASS")
            return 1

        runner = Runner()
        for cr, blk_sz in ((2, 64), (1, 128)):
            for dtype in (torch.int32, torch.int64):
                label = (
                    f"gpu_tail_kernel: cr={cr} blk_sz={blk_sz} "
                    f"dtype={str(dtype).replace('torch.', '')}"
                )
                runner.check(
                    label,
                    lambda cr=cr, blk_sz=blk_sz, dtype=dtype: _gpu_run_one_case(
                        mod, cr=cr, blk_sz=blk_sz, dtype=dtype
                    ),
                )
        return runner.summary()
    finally:
        tmp_ctx.cleanup()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify Dual-NV12 host_kv_offload.py patcher/overlay"
    )
    parser.add_argument("--cpu-selftest", action="store_true")
    parser.add_argument("--gpu-test", action="store_true")
    parser.add_argument("--orig-file", default=None)
    parser.add_argument("--patched-file", default=None)
    args = parser.parse_args(argv)

    if not args.cpu_selftest and not args.gpu_test:
        args.cpu_selftest = True

    rc = 0
    if args.cpu_selftest:
        orig_path = (
            Path(args.orig_file)
            if args.orig_file
            else (
                DEFAULT_ORIG
                if DEFAULT_ORIG.exists()
                else REPO_ORIG_FALLBACK
            )
        )
        rc = run_cpu_selftest(orig_path)
        if rc != 0:
            return rc
    if args.gpu_test:
        rc = run_gpu_test(args)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
