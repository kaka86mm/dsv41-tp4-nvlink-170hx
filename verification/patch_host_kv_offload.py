#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent, fail-closed overlay patcher for `host_kv_offload.py` (Dual-NV12 TP=4).

Injects explicitly marked regions:
  - kernel        : env helpers, NUMA/IPC helpers, Triton prefill tail kernel
  - numa_pool     : per-island NUMA-local 2x HostKV mirrors in SharedHostKVPool
  - close_pool    : island-owner shm unlink in SharedHostKVPool.close
  - init          : barrier, profiler, NV12 IPC setup, GPU dedup buffers
  - publish       : NUMA write_rank/write_world + GPU barrier + async tail copy
  - flush         : NUMA write_rank/write_world D2H selection
  - decode_gather : NV12 1/2-split decode gather + fail-closed compact fallback
  - prefill_ag    : fast GPU dedup, NV12 split, HierNv12 chunked AG, fail-closed
  - close_mgr     : close opened NV12 IPC handles before pool close

CLI:
  python3 opt20pct/patch_host_kv_offload.py <target> [--output <dst>] [--dry-run] [--check]
"""

from __future__ import annotations

import argparse
import ctypes
import os
import py_compile
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

PATCH_TAG = "HOSTKV_DUALNV12_PATCH"

# Exact C ABI of /opt/opt20pct/libhostkv_sm80.so (see opt20pct/hostkv_sm80_kernels.cu).
# Exported at module top-level for automated ABI verification.
HOSTKV_SM80_ARG_TYPES: dict[str, tuple[Any, ...]] = {
    "sm80_ipc_get_handle": (
        ctypes.c_void_p,
        ctypes.c_void_p,
    ),
    "sm80_ipc_open_handle": (
        ctypes.c_void_p,
        ctypes.c_void_p,
    ),
    "sm80_ipc_close_handle": (
        ctypes.c_uint64,
    ),
    "sm80_hisparse_gather_nv12_split": (
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ),
    "sm80_prefill_gather_nv12_split": (
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ),
    "sm80_prefill_gather_nv12_split_dev": (
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ),
    "sm80_prefill_dedup_remap": (
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ),
    "sm80_prefill_dedup_nv12_split": (
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ),
    "sm80_nv12_island_barrier": (
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ),
}


def begin_marker(name: str) -> str:
    return f"# >>> {PATCH_TAG}:{name} BEGIN"


def end_marker(name: str) -> str:
    return f"# <<< {PATCH_TAG}:{name} END"


# ---------------------------------------------------------------------------
# Region 1: kernel (env/NUMA/IPC helpers + Triton tail-populate kernel)
# ---------------------------------------------------------------------------

KERNEL_ANCHOR = """    ok = m & (s >= 0) & (((p + 1) % compress_ratio) == 0)
    tl.store(out_slot_ptr + offs, tl.where(ok, offs, -1), mask=m)"""

KERNEL_BODY = r'''import ctypes
import math
import time
from contextlib import contextmanager


HOSTKV_SM80_ARG_TYPES = {
    "sm80_ipc_get_handle": (ctypes.c_void_p, ctypes.c_void_p),
    "sm80_ipc_open_handle": (ctypes.c_void_p, ctypes.c_void_p),
    "sm80_ipc_close_handle": (ctypes.c_uint64,),
    "sm80_hisparse_gather_nv12_split": (
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ),
    "sm80_prefill_gather_nv12_split": (
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ),
    "sm80_prefill_gather_nv12_split_dev": (
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ),
    "sm80_prefill_dedup_remap": (
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ),
    "sm80_prefill_dedup_nv12_split": (
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ),
    "sm80_nv12_island_barrier": (
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ),
}

_HOSTKV_SM80_LIB_CACHE: Any = None
_HOSTKV_SM80_LIB_TRIED = False
_HOSTKV_SM80_LIB_PATH: str | None = None


def _numa_mirror_enabled() -> bool:
    return os.environ.get("VLLM_DSV41_HOST_KV_NUMA_MIRROR", "1").strip() == "1"


def _nvlink_decode_enabled() -> bool:
    # Default OFF: upstream `hisparse_resolve_residency` uses parallel warp
    # atomics for Hot-Buffer LRU residency and is non-deterministic across
    # GPUs (verified GPU0 vs GPU1: diffs_swap_h=45/50, diffs_swap_c=12/50,
    # diffs_dgi=34/50). Cross-rank NV12 decode writes would write wrong KV
    # rows into peer gpu_slab slots and deadlock on asymmetric s_any==0 exits.
    # With NUMA-local 2x mirrors active, local `hisparse_gather_compact` reads
    # local NUMA RAM directly (~9 us on 0 misses, zero NV12 barriers).
    return os.environ.get("VLLM_DSV41_HOST_KV_NVLINK_DECODE", "0").strip() == "1"


def _fast_unique_enabled() -> bool:
    return os.environ.get("VLLM_DSV41_HOST_KV_FAST_UNIQUE", "1").strip() == "1"


def _zero_sync_prefill_enabled() -> bool:
    return os.environ.get("VLLM_DSV41_HOST_KV_ZERO_SYNC_PREFILL", "1").strip() == "1"


def _prefill_ag_mode() -> tuple[str, bool]:
    mode = os.environ.get("VLLM_DSV41_HOST_KV_PREFILL_MODE", "nv12_split").strip().lower()
    if mode in ("nv12_split", "hier_ag", "local", "pynccl"):
        return mode, True
    return "pynccl", False


def _gpu_barrier_enabled() -> bool:
    return os.environ.get("VLLM_DSV41_HOST_KV_GPU_BARRIER", "1").strip() == "1"


def _hostkv_profile_enabled() -> bool:
    return os.environ.get("VLLM_DSV41_HOST_KV_PROFILE", "0").strip() == "1"


def _detect_gpu_numa_node(device: torch.device | None, tp_rank: int) -> int | None:
    try:
        if not os.path.exists("/sys/devices/system/node/node1"):
            return None
    except Exception:
        return None
    try:
        node0 = os.path.exists("/sys/devices/system/node/node0")
    except Exception:
        node0 = False
    idx = None
    if device is not None:
        try:
            idx = device.index if getattr(device, "index", None) is not None else (
                torch.cuda.current_device() if torch.cuda.is_available() else None
            )
        except Exception:
            idx = None
    if idx is None and torch.cuda.is_available():
        try:
            idx = torch.cuda.current_device()
        except Exception:
            idx = None
    if idx is not None:
        try:
            props = torch.cuda.get_device_properties(idx)
            pci = getattr(props, "pci_bus_id", None)
            if isinstance(pci, int) and not isinstance(pci, bool):
                _domain = int(getattr(props, "pci_domain_id", 0) or 0)
                _device = int(getattr(props, "pci_device_id", 0) or 0)
                pci = f"{_domain:04x}:{pci:02x}:{_device:02x}.0"
            if pci:
                pci = str(pci).strip().lower()
                numa_path = f"/sys/bus/pci/devices/{pci}/numa_node"
                if os.path.exists(numa_path):
                    with open(numa_path, encoding="utf-8") as f:
                        node = int(f.read().strip())
                    if node >= 0:
                        return node
        except Exception:
            pass
    if node0 and os.path.exists("/sys/devices/system/node/node1"):
        return int(tp_rank) // 2
    return None


def _bind_vma_numa_node(addr: int, length: int, node: int) -> bool:
    if addr == 0 or length <= 0 or node < 0 or node >= 64:
        return False
    try:
        libc = ctypes.CDLL("libc.so.6")
        syscall = libc.syscall
        syscall.restype = ctypes.c_long
        nodemask = ctypes.c_ulong(1 << int(node))
        rc = syscall(
            237,
            ctypes.c_void_p(int(addr)),
            ctypes.c_size_t(int(length)),
            ctypes.c_int(2),
            ctypes.byref(nodemask),
            ctypes.c_ulong(64),
            ctypes.c_uint(2),
        )
        return int(rc) == 0
    except Exception:
        return False


def _parse_cpulist(node: int) -> set[int] | None:
    path = f"/sys/devices/system/node/node{int(node)}/cpulist"
    try:
        with open(path, encoding="utf-8") as f:
            raw = f.read().strip()
    except Exception:
        return None
    if not raw:
        return None
    cpus: set[int] = set()
    try:
        for part in raw.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo_s, hi_s = part.split("-", 1)
                lo, hi = int(lo_s), int(hi_s)
                if hi < lo:
                    return None
                cpus.update(range(lo, hi + 1))
            else:
                cpus.add(int(part))
    except Exception:
        return None
    return cpus if cpus else None


@contextmanager
def _pin_cpus_for_node(node: int):
    orig = None
    changed = False
    try:
        cpus = _parse_cpulist(node) if node is not None and int(node) >= 0 else None
        if cpus:
            try:
                if hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
                    orig = os.sched_getaffinity(0)
                    os.sched_setaffinity(0, cpus)
                    changed = True
            except Exception:
                orig = None
                changed = False
        yield
    finally:
        if changed and orig is not None:
            try:
                os.sched_setaffinity(0, orig)
            except Exception:
                pass


def _load_hostkv_sm80_lib():
    global _HOSTKV_SM80_LIB_CACHE, _HOSTKV_SM80_LIB_TRIED, _HOSTKV_SM80_LIB_PATH
    path = os.environ.get("HOSTKV_SM80_LIB", "/opt/opt20pct/libhostkv_sm80.so")
    if _HOSTKV_SM80_LIB_TRIED and _HOSTKV_SM80_LIB_PATH == path:
        return _HOSTKV_SM80_LIB_CACHE
    _HOSTKV_SM80_LIB_TRIED = True
    _HOSTKV_SM80_LIB_PATH = path
    _HOSTKV_SM80_LIB_CACHE = None
    try:
        if not os.path.exists(path):
            return None
        lib = ctypes.CDLL(path)
        required = (
            "sm80_ipc_get_handle",
            "sm80_ipc_open_handle",
            "sm80_ipc_close_handle",
            "sm80_hisparse_gather_nv12_split",
            "sm80_prefill_gather_nv12_split",
            "sm80_prefill_dedup_remap",
            "sm80_prefill_dedup_nv12_split",
        )
        for sym in required:
            fn = getattr(lib, sym)
            fn.argtypes = list(HOSTKV_SM80_ARG_TYPES[sym])
            fn.restype = ctypes.c_int
        for sym, argtypes in HOSTKV_SM80_ARG_TYPES.items():
            if sym in required:
                continue
            fn = getattr(lib, sym, None)
            if fn is None:
                continue
            fn.argtypes = list(argtypes)
            fn.restype = ctypes.c_int
        _HOSTKV_SM80_LIB_CACHE = lib
    except Exception:
        _HOSTKV_SM80_LIB_CACHE = None
    return _HOSTKV_SM80_LIB_CACHE


@triton.jit
def _populate_prefill_tail_kernel(
    req_state_idx_ptr,
    seq_lens_ptr,
    src_bt_ptr,
    src_bt_stride_r: tl.int64,
    src_bt_stride_c: tl.int64,
    src_bt_cols: tl.int64,
    resident_bt_ptr,
    resident_bt_stride: tl.int64,
    max_pages: tl.int64,
    host_ptr_i64: tl.int64,
    host_num_rows: tl.int64,
    gpu_slab_ptr_i64: tl.int64,
    slab_blk_stride_u32: tl.int64,
    total_gpu_blocks: tl.int64,
    num_decodes: tl.int32,
    max_num_reqs: tl.int64,
    cr: tl.int64,
    blk_sz: tl.int64,
    TAIL_BLOCKS: tl.constexpr,
    ROW_U32: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_U32: tl.constexpr,
):
    r = num_decodes + tl.program_id(0)
    s_idx = tl.load(req_state_idx_ptr + r).to(tl.int64)
    slen = tl.load(seq_lens_ptr + r).to(tl.int64)
    if s_idx < 0 or s_idx >= max_num_reqs or slen <= 0:
        return
    rb_base = resident_bt_ptr + s_idx * resident_bt_stride
    p = 0
    while p < max_pages:
        offs = p + tl.arange(0, BLOCK_P)
        m = offs < max_pages
        tl.store(rb_base + offs, tl.zeros((BLOCK_P,), dtype=tl.int32), mask=m)
        p += BLOCK_P
    last_page = ((slen - 1) // cr) // blk_sz
    if last_page >= 0 and last_page < max_pages and last_page < src_bt_cols:
        host_blk = tl.load(
            src_bt_ptr + r * src_bt_stride_r + last_page * src_bt_stride_c
        ).to(tl.int64)
        tail_blk = 1 + s_idx * TAIL_BLOCKS + (last_page & (TAIL_BLOCKS - 1))
        if (
            host_blk > 0
            and (host_blk + 1) * blk_sz <= host_num_rows
            and tail_blk > 0
            and tail_blk < total_gpu_blocks
        ):
            host_base = tl.cast(host_ptr_i64, tl.pointer_type(tl.uint32))
            gpu_base = tl.cast(gpu_slab_ptr_i64, tl.pointer_type(tl.uint32))
            total_u32 = blk_sz * ROW_U32
            host_blk_off = host_blk * total_u32
            gpu_blk_off = tail_blk * slab_blk_stride_u32
            i = 0
            while i < total_u32:
                offs_u = i + tl.arange(0, BLOCK_U32)
                m_u = offs_u < total_u32
                vals = tl.load(
                    host_base + host_blk_off + offs_u,
                    mask=m_u,
                    other=0,
                    cache_modifier=".cg",
                )
                tl.store(gpu_base + gpu_blk_off + offs_u, vals, mask=m_u)
                i += BLOCK_U32
            t0 = tl.arange(0, 1)
            tl.store(rb_base + last_page + t0, tail_blk.to(tl.int32))'''

# ---------------------------------------------------------------------------
# Region 2: numa_pool (per-island NUMA-local 2x mirrors in SharedHostKVPool)
# ---------------------------------------------------------------------------

NUMA_POOL_ANCHOR = r'''        # Coordinate /dev/shm file path across TP ranks
        shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
        shm_path = (
            os.path.join(shm_dir, f"vllm_dsv41_host_kv_{os.getpid()}.bin")
            if tp_rank == 0
            else ""
        )
        if tp_group is not None and tp_size > 1:
            paths = [shm_path]
            dist.broadcast_object_list(paths, src=0, group=tp_group)
            shm_path = paths[0]
        self.shm_path = shm_path

        flags = os.O_RDWR | (os.O_CREAT if tp_rank == 0 else 0)
        if tp_rank == 0:
            self._fd = os.open(shm_path, flags, 0o600)
            os.ftruncate(self._fd, self.total_bytes)
        if tp_group is not None and tp_size > 1:
            dist.barrier(group=tp_group)
        if tp_rank != 0:
            self._fd = os.open(shm_path, os.O_RDWR, 0o600)

        self._mm = mmap.mmap(
            self._fd, self.total_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE
        )
        # Parallel pre-fault across ranks (each rank touches 1/tp_size of pages)
        mv = memoryview(self._mm)
        self._raw_tensor = torch.frombuffer(mv, dtype=torch.uint8)
        chunk = (self.total_bytes + tp_size - 1) // tp_size
        lo = tp_rank * chunk
        hi = min(self.total_bytes, lo + chunk)
        if hi > lo:
            # Touch 4 KiB stride to commit physical pages quickly without blowing cache
            self._raw_tensor[lo:hi:4096].zero_()
        if tp_group is not None and tp_size > 1:
            dist.barrier(group=tp_group)'''

NUMA_POOL_BODY = r'''        shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
        _numa_active = False
        _numa_nodes: list[int] = []
        if _numa_mirror_enabled() and tp_size == 4 and tp_group is not None:
            _dev = None
            try:
                if torch.cuda.is_available():
                    _dev = torch.device("cuda", tp_rank)
            except Exception:
                _dev = None
            _my_node = _detect_gpu_numa_node(_dev, tp_rank)
            _mem_ok = True
            if tp_rank == 0:
                try:
                    _avail = _read_mem_available_bytes()
                    _mem_ok = (
                        _avail is None
                        or _avail >= 2 * self.total_bytes + 8 * 1024**3
                    )
                except Exception:
                    _mem_ok = False
            _local_info = {
                "node": _my_node,
                "env": _numa_mirror_enabled(),
                "mem_ok": _mem_ok,
                "tp_size": tp_size,
            }
            _gathered: list[Any] = [None] * 4
            try:
                dist.all_gather_object(_gathered, _local_info, group=tp_group)
            except Exception:
                _gathered = [None] * 4
            _ok = (
                all(isinstance(x, dict) and x.get("env", False) for x in _gathered)
                and all(x.get("tp_size", 0) == 4 for x in _gathered)
                and bool(_gathered[0].get("mem_ok", False))
            )
            if _ok:
                _raw_nodes = [x.get("node") for x in _gathered]
                if all(
                    isinstance(n, int) and not isinstance(n, bool) and n >= 0
                    for n in _raw_nodes
                ):
                    _numa_nodes = [int(n) for n in _raw_nodes]
                    _ok = (
                        _numa_nodes[0] == _numa_nodes[1]
                        and _numa_nodes[2] == _numa_nodes[3]
                        and _numa_nodes[0] != _numa_nodes[2]
                    )
                else:
                    _ok = False
            _numa_active = bool(_ok)

        if _numa_active:
            self.numa_mirror_active = True
            self.island_id = tp_rank // 2
            self.numa_node = _numa_nodes[tp_rank]
            self.is_shm_owner = (tp_rank % 2 == 0)
            self.write_rank = tp_rank % 2
            self.write_world = 2
            stem = f"vllm_dsv41_host_kv_{os.getpid()}" if tp_rank == 0 else ""
            _stems = [stem]
            dist.broadcast_object_list(_stems, src=0, group=tp_group)
            stem = _stems[0]
            self.shm_path = os.path.join(
                shm_dir, f"{stem}_i{self.island_id}.bin"
            )
            shm_path = self.shm_path
            if self.is_shm_owner:
                self._fd = os.open(
                    self.shm_path, os.O_RDWR | os.O_CREAT, 0o600
                )
                os.ftruncate(self._fd, self.total_bytes)
            dist.barrier(group=tp_group)
            if not self.is_shm_owner:
                self._fd = os.open(self.shm_path, os.O_RDWR, 0o600)
            self._mm = mmap.mmap(
                self._fd,
                self.total_bytes,
                mmap.MAP_SHARED,
                mmap.PROT_READ | mmap.PROT_WRITE,
            )
            self._raw_tensor = torch.frombuffer(
                memoryview(self._mm), dtype=torch.uint8
            )
            _mbind_ok = False
            if self.is_shm_owner:
                _mbind_ok = _bind_vma_numa_node(
                    int(self._raw_tensor.data_ptr()),
                    int(self.total_bytes),
                    int(self.numa_node),
                )
            _local_idx = tp_rank % 2
            _half = (self.total_bytes + 1) // 2
            _lo = _local_idx * _half
            _hi = min(self.total_bytes, _lo + _half)
            with _pin_cpus_for_node(self.numa_node):
                if _hi > _lo:
                    self._raw_tensor[_lo:_hi:4096].zero_()
            dist.barrier(group=tp_group)
            if tp_rank in (0, 2):
                logger.info(
                    "Allocated NUMA-local island-%d Host KV mirror on node %d "
                    "(%.2f GiB, shm=%s, mbind=%s)",
                    self.island_id,
                    self.numa_node,
                    self.total_bytes / 1024**3,
                    self.shm_path,
                    _mbind_ok,
                )
        else:
            self.numa_mirror_active = False
            self.island_id = 0
            self.numa_node = -1
            self.is_shm_owner = (tp_rank == 0)
            self.write_rank = tp_rank
            self.write_world = tp_size
            shm_path = (
                os.path.join(shm_dir, f"vllm_dsv41_host_kv_{os.getpid()}.bin")
                if tp_rank == 0
                else ""
            )
            if tp_group is not None and tp_size > 1:
                paths = [shm_path]
                dist.broadcast_object_list(paths, src=0, group=tp_group)
                shm_path = paths[0]
            self.shm_path = shm_path

            flags = os.O_RDWR | (os.O_CREAT if tp_rank == 0 else 0)
            if tp_rank == 0:
                self._fd = os.open(shm_path, flags, 0o600)
                os.ftruncate(self._fd, self.total_bytes)
            if tp_group is not None and tp_size > 1:
                dist.barrier(group=tp_group)
            if tp_rank != 0:
                self._fd = os.open(shm_path, os.O_RDWR, 0o600)

            self._mm = mmap.mmap(
                self._fd,
                self.total_bytes,
                mmap.MAP_SHARED,
                mmap.PROT_READ | mmap.PROT_WRITE,
            )
            mv = memoryview(self._mm)
            self._raw_tensor = torch.frombuffer(mv, dtype=torch.uint8)
            chunk = (self.total_bytes + tp_size - 1) // tp_size
            lo = tp_rank * chunk
            hi = min(self.total_bytes, lo + chunk)
            if hi > lo:
                self._raw_tensor[lo:hi:4096].zero_()
            if tp_group is not None and tp_size > 1:
                dist.barrier(group=tp_group)'''

CLOSE_POOL_ANCHOR = (
    '        if self.tp_rank == 0 and getattr(self, "shm_path", "") '
    "and os.path.exists(self.shm_path):"
)
CLOSE_POOL_BODY = r'''        if (
            getattr(self, "is_shm_owner", self.tp_rank == 0)
            and getattr(self, "shm_path", "")
            and os.path.exists(self.shm_path)
        ):'''

# ---------------------------------------------------------------------------
# Region 4: init (NV12 IPC setup + dedup buffers after _prefill_staging)
# ---------------------------------------------------------------------------

INIT_ANCHOR = """        # Shared prefill sparse staging slab (grows on demand, never pollutes decode hot)
        self._prefill_staging_rows = 0
        self._prefill_staging: torch.Tensor | None = None"""

INIT_BODY = r'''        self._barrier_16b = torch.zeros((16,), dtype=torch.uint8, device=device)
        self._hostkv_prof_pub_calls = 0
        self._hostkv_prof_pub_ms = 0.0
        self._hostkv_prof_fetch_calls = 0
        self._hostkv_prof_fetch_ms = 0.0
        self._hostkv_prof_fetch_rows = 0
        self._warned_invalid_prefill_mode = False
        self._hostkv_lib = _load_hostkv_sm80_lib()
        self._nv12_decode_ready = False
        self._nv12_prefill_ready = False
        self._nv12_peer_slabs: dict[int, int] = {}
        self._nv12_sync_buf: torch.Tensor | None = None
        self._nv12_sync_dec: torch.Tensor | None = None
        self._nv12_peer_sync_dec: int = 0
        self._nv12_sync_pre: torch.Tensor | None = None
        self._nv12_peer_sync_pre: int = 0
        self._nv12_peer_prefill_staging: int = 0
        self._nv12_ipc_opened_ptrs: list[int] = []
        self._nv12_spin_cycles = int(
            os.environ.get("VLLM_HOSTKV_NV12_SPIN_CYCLES", str(5 * 1500000000))
        )
        self._nv12_err_check_counter = 0
        self._dedup_row_to_slot: torch.Tensor | None = None
        self._dedup_unique_buf: torch.Tensor | None = None
        self._dedup_counters: torch.Tensor | None = None
        self._setup_nv12_ipc()

    def _get_hostshm_comm(self) -> Any | None:
        try:
            from vllm.distributed import get_tp_group

            tp = get_tp_group()
        except Exception:
            return None
        comm = getattr(getattr(tp, "device_communicator", None), "hostshm_comm", None)
        if comm is None:
            return None
        if getattr(comm, "disabled", True):
            return None
        if not bool(getattr(comm, "_hier_mode", False)):
            return None
        if int(getattr(comm, "world_size", 0)) != self.tp_size:
            return None
        if not callable(getattr(comm, "should_host_ag", None)):
            return None
        if not callable(getattr(comm, "host_all_gather", None)):
            return None
        return comm

    def _check_nv12_sync_errors(self) -> None:
        if not (
            getattr(self, "_nv12_decode_ready", False)
            or getattr(self, "_nv12_prefill_ready", False)
        ):
            return
        try:
            capturing = bool(torch.cuda.is_current_stream_capturing())
        except Exception:
            return
        if capturing:
            return
        try:
            _every = int(
                os.environ.get("VLLM_DSV41_HOST_KV_ERR_CHECK_EVERY", "256")
            )
        except ValueError:
            _every = 256
        if _every <= 0:
            return
        _count = int(getattr(self, "_nv12_err_check_counter", 0)) + 1
        self._nv12_err_check_counter = _count
        if (_count % _every) != 0:
            return
        _errs: list[str] = []
        _sync_dec = getattr(self, "_nv12_sync_dec", None)
        if _sync_dec is not None:
            try:
                _v = int(_sync_dec[5])
            except Exception:
                _v = 0
            if _v != 0:
                _errs.append(f"decode_err={_v}")
        _sync_pre = getattr(self, "_nv12_sync_pre", None)
        if _sync_pre is not None:
            try:
                _v = int(_sync_pre[5])
            except Exception:
                _v = 0
            if _v != 0:
                _errs.append(f"prefill_err={_v}")
        if _errs:
            _err_msg = ", ".join(_errs)
            logger.error(
                "HostKV NV12 sync error flag sticky (%s); fail closed",
                _err_msg,
            )
            self._nv12_decode_ready = False
            self._nv12_prefill_ready = False
            raise RuntimeError(
                f"HostKV NV12 sync error flag sticky ({_err_msg}); fail closed"
            )

    def _setup_nv12_ipc(self) -> None:
        lib = getattr(self, "_hostkv_lib", None)
        if not (
            lib is not None
            and getattr(self, "tp_size", 1) == 4
            and getattr(self, "tp_cpu_group", None) is not None
            and (
                _nvlink_decode_enabled()
                or _prefill_ag_mode()[0] == "nv12_split"
            )
        ):
            return
        _opened: list[int] = []
        try:
            # Single 128 B sync tensor sliced into decode [0:16] and prefill [16:32]
            # so they never open two separate IPC handles on the same caching block.
            self._nv12_sync_buf = torch.zeros(
                (32,), dtype=torch.int32, device=self.device
            )
            self._nv12_sync_dec = self._nv12_sync_buf[:16]
            self._nv12_sync_pre = self._nv12_sync_buf[16:32]
            _want_prefill = _prefill_ag_mode()[0] == "nv12_split"
            _layers = getattr(self, "layers", {}) or {}
            _layer_ids = sorted(_layers.keys())
            if _want_prefill and getattr(self, "_prefill_staging", None) is None:
                try:
                    _raw_stg_mb = int(
                        os.environ.get(
                            "VLLM_DSV41_HOST_KV_NV12_STAGING_MB", "48"
                        ).strip()
                    )
                except ValueError:
                    _raw_stg_mb = 48
                _nv12_stg_mb = max(16, min(64, _raw_stg_mb))
                _max_rows = (_nv12_stg_mb * 1024 * 1024) // NVFP4_RECORD_BYTES
                _blk_sz = 1
                for _lid in _layer_ids:
                    _spec = getattr(_layers[_lid], "spec", None)
                    _cand = int(getattr(_spec, "states_per_block", 1) or 1)
                    if _cand > 0:
                        _blk_sz = math.lcm(_blk_sz, _cand)
                _alloc_rows = (
                    (_max_rows + _blk_sz - 1) // _blk_sz
                ) * _blk_sz
                self._prefill_staging = torch.empty(
                    (_alloc_rows, NVFP4_RECORD_BYTES),
                    dtype=torch.uint8,
                    device=self.device,
                )
                self._prefill_staging_rows = _alloc_rows

            _cu_addr_range = None
            if getattr(self.device, "type", None) == "cuda":
                try:
                    _libcuda = ctypes.CDLL("libcuda.so.1")
                    _fn = _libcuda.cuMemGetAddressRange_v2
                    _fn.argtypes = [
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_uint64,
                    ]
                    _fn.restype = ctypes.c_int
                    _cu_addr_range = _fn
                except Exception:
                    _cu_addr_range = None

            _base_handles: dict[int, bytes] = {}

            def _get_handle(ptr: int, label: str) -> dict[str, Any] | None:
                try:
                    _p = int(ptr)
                    _base = _p
                    _off = 0
                    if _cu_addr_range is not None:
                        _b = ctypes.c_uint64(0)
                        _sz = ctypes.c_size_t(0)
                        if (
                            int(
                                _cu_addr_range(
                                    ctypes.byref(_b),
                                    ctypes.byref(_sz),
                                    ctypes.c_uint64(_p),
                                )
                            )
                            == 0
                            and int(_b.value) != 0
                            and _p >= int(_b.value)
                        ):
                            _base = int(_b.value)
                            _off = _p - _base
                    _h = _base_handles.get(_base)
                    if _h is None:
                        hbuf = ctypes.create_string_buffer(64)
                        rc = int(
                            lib.sm80_ipc_get_handle(
                                _base, ctypes.addressof(hbuf)
                            )
                        )
                        if rc != 0:
                            logger.warning(
                                "HostKV NV12 IPC get_handle(%s) failed rc=%d (rank=%d)",
                                label,
                                rc,
                                int(self.tp_rank),
                            )
                            return None
                        _h = hbuf.raw
                        _base_handles[_base] = _h
                    return {"h": _h, "off": int(_off)}
                except Exception as _exc:
                    logger.warning(
                        "HostKV NV12 IPC get_handle(%s) exception: %s",
                        label,
                        _exc,
                    )
                    return None

            _sync_dec_h = _get_handle(
                self._nv12_sync_dec.data_ptr(), "sync_dec"
            )
            if _sync_dec_h is not None:
                _sync_pre_h = {
                    "h": _sync_dec_h["h"],
                    "off": int(_sync_dec_h["off"]) + 64,
                }
            else:
                _sync_pre_h = None

            _local: dict[str, Any] = {
                "slabs": {},
                "sync_dec": _sync_dec_h,
                "sync_pre": _sync_pre_h,
                "staging": (
                    _get_handle(self._prefill_staging.data_ptr(), "staging")
                    if getattr(self, "_prefill_staging", None) is not None
                    else None
                ),
            }
            _want_decode = _nvlink_decode_enabled()
            if _want_decode:
                for _lid in _layer_ids:
                    _local["slabs"][_lid] = _get_handle(
                        _layers[_lid].gpu_slab.data_ptr(), f"slab_L{_lid}"
                    )
            _gathered: list[Any] = [None] * 4
            try:
                dist.all_gather_object(
                    _gathered, _local, group=self.tp_cpu_group
                )
            except Exception:
                _gathered = [None] * 4
            _partner = int(self.tp_rank) ^ 1
            _peer = (
                _gathered[_partner]
                if 0 <= _partner < len(_gathered)
                else None
            )
            _opened = []
            _opened_by_handle: dict[bytes, int] = {}

            def _open_handle(entry: Any, label: str) -> int | None:
                if not entry:
                    return None
                if isinstance(entry, dict):
                    handle_bytes = entry.get("h")
                    off = int(entry.get("off", 0) or 0)
                else:
                    handle_bytes = entry
                    off = 0
                if not handle_bytes or off < 0:
                    return None
                _key = bytes(handle_bytes)
                _cached = _opened_by_handle.get(_key)
                if _cached is not None:
                    return _cached + off
                try:
                    hbuf = ctypes.create_string_buffer(_key, 64)
                    pout = ctypes.c_uint64(0)
                    rc = int(
                        lib.sm80_ipc_open_handle(
                            ctypes.addressof(hbuf),
                            ctypes.addressof(pout),
                        )
                    )
                    ptr = int(pout.value or 0)
                    if rc != 0 or ptr == 0:
                        logger.warning(
                            "HostKV NV12 IPC open_handle(%s) failed rc=%d (rank=%d)",
                            label,
                            rc,
                            int(self.tp_rank),
                        )
                        return None
                    _opened_by_handle[_key] = ptr
                    _opened.append(ptr)
                    return ptr + off
                except Exception as _exc:
                    logger.warning(
                        "HostKV NV12 IPC open_handle(%s) exception: %s",
                        label,
                        _exc,
                    )
                    return None

            _dec_slabs_ok = _want_decode
            if isinstance(_peer, dict):
                if _want_decode:
                    for _lid in _layer_ids:
                        _h = (_peer.get("slabs") or {}).get(_lid)
                        _ptr = _open_handle(_h, f"slab_L{_lid}")
                        if _ptr is not None:
                            self._nv12_peer_slabs[_lid] = _ptr
                        else:
                            _dec_slabs_ok = False
                    _ptr = _open_handle(_peer.get("sync_dec"), "sync_dec")
                    if _ptr is not None and _ptr != 0:
                        self._nv12_peer_sync_dec = _ptr
                    else:
                        self._nv12_peer_sync_dec = 0
                        _dec_slabs_ok = False
                else:
                    self._nv12_peer_sync_dec = 0
                _ptr = _open_handle(_peer.get("sync_pre"), "sync_pre")
                if _ptr is not None and _ptr != 0:
                    self._nv12_peer_sync_pre = _ptr
                else:
                    self._nv12_peer_sync_pre = 0
                _ptr = _open_handle(_peer.get("staging"), "staging")
                if _ptr is not None and _ptr != 0:
                    self._nv12_peer_prefill_staging = _ptr
                else:
                    self._nv12_peer_prefill_staging = 0
            else:
                _dec_slabs_ok = False
                self._nv12_peer_sync_dec = 0
                self._nv12_peer_sync_pre = 0
                self._nv12_peer_prefill_staging = 0
            _decode_ok = bool(
                _nvlink_decode_enabled()
                and _dec_slabs_ok
                and isinstance(_peer, dict)
                and _peer.get("sync_dec") is not None
                and self._nv12_peer_sync_dec != 0
            )
            _prefill_ok = bool(
                _want_prefill
                and getattr(self, "_prefill_staging", None) is not None
                and isinstance(_peer, dict)
                and _peer.get("staging") is not None
                and self._nv12_peer_prefill_staging != 0
                and self._nv12_peer_sync_pre != 0
            )
            _agree: list[Any] = [None] * 4
            try:
                dist.all_gather_object(
                    _agree,
                    (bool(_decode_ok), bool(_prefill_ok)),
                    group=self.tp_cpu_group,
                )
            except Exception:
                _agree = [None] * 4
            _all_decode = len(_agree) == 4 and all(
                isinstance(x, tuple)
                and len(x) == 2
                and bool(x[0])
                for x in _agree
            )
            _all_prefill = len(_agree) == 4 and all(
                isinstance(x, tuple)
                and len(x) == 2
                and bool(x[1])
                for x in _agree
            )
            self._nv12_decode_ready = bool(_all_decode and _decode_ok)
            self._nv12_prefill_ready = bool(_all_prefill and _prefill_ok)
            if not self._nv12_decode_ready:
                self._nv12_peer_slabs.clear()
            if not self._nv12_prefill_ready:
                self._nv12_peer_prefill_staging = 0
            self._nv12_ipc_opened_ptrs.extend(_opened)
            if int(self.tp_rank) == 0:
                logger.info(
                    "HostKV NV12 IPC initialized: decode=%s prefill=%s "
                    "(slabs=%d, unique_ipc=%d, fast_unique=%s, numa_mirror=%s)",
                    self._nv12_decode_ready,
                    self._nv12_prefill_ready,
                    len(self._nv12_peer_slabs),
                    len(self._nv12_ipc_opened_ptrs),
                    _fast_unique_enabled(),
                    bool(
                        getattr(
                            getattr(self, "host_pool", None),
                            "numa_mirror_active",
                            False,
                        )
                    ),
                )
        except Exception as _exc:
            logger.warning(
                "HostKV NV12 IPC setup exception (rank=%d): %s",
                int(getattr(self, "tp_rank", -1)),
                _exc,
            )
            self._nv12_decode_ready = False
            self._nv12_prefill_ready = False
            self._nv12_peer_slabs = {}
            self._nv12_peer_prefill_staging = 0
            self._nv12_peer_sync_dec = 0
            self._nv12_peer_sync_pre = 0
            for _ptr in _opened:
                try:
                    lib.sm80_ipc_close_handle(int(_ptr))
                except Exception:
                    pass'''

# ---------------------------------------------------------------------------
# Region 5: publish (NUMA write_rank/write_world + GPU barrier + tail copy)
# ---------------------------------------------------------------------------

PUBLISH_ANCHOR = r'''        store_compressed_records_offload(
            latent=latent,
            positions=positions,
            slot_mapping=host_slot_mapping,
            token_to_req=token_to_req_indices,
            req_state_idx=self.request_state_indices,
            gpu_slab=st.gpu_slab,
            resident_bt=st.resident_bt,
            host_cache=st.host_cache,
            cos_sin_cache=cos_sin_cache,
            compress_ratio=st.spec.compress_ratio,
            rank=self.tp_rank,
            world=self.tp_size,
            num_tail_tokens=tail_tokens,
        )
        # For prefill chunks across TP>1, ensure all 4 ranks' 1/4 writes have
        # reached Host RAM before any rank reads newly written prefill blocks.
        if is_prefill:
            if self.tp_size > 1 and self.tp_group is not None:
                torch.cuda.current_stream(self.device).synchronize()
                dist.barrier(group=self.tp_cpu_group or self.tp_group)
            # Populate each prefill request's clean 1-page active tail from
            # pristine Host RAM (so partial last pages seamlessly transition to
            # decode without any stale resident_bt entries on earlier pages).
            src_bt = block_table
            if (
                num_prefills > 0
                and seq_lens is not None
                and src_bt is not None
            ):
                blk_sz = st.spec.states_per_block
                cr = st.spec.compress_ratio
                r_end = min(num_decodes + num_prefills, self.max_num_reqs)
                if r_end > num_decodes:
                    state_ids = self.request_state_indices[num_decodes:r_end].tolist()
                    slens = seq_lens[num_decodes:r_end].tolist()
                    for idx_in_p, (s_idx, slen) in enumerate(zip(state_ids, slens)):
                        if s_idx < 0 or slen <= 0:
                            continue
                        st.resident_bt[s_idx].zero_()
                        last_page = ((slen - 1) // cr) // blk_sz
                        if 0 <= last_page < st.max_num_pages and last_page < src_bt.shape[1]:
                            r = num_decodes + idx_in_p
                            host_blk = int(src_bt[r, last_page].item())
                            if host_blk > 0:
                                tail_blk = (
                                    1
                                    + s_idx * ACTIVE_TAIL_BLOCKS
                                    + (last_page & 1)
                                )
                                h_start = host_blk * blk_sz
                                st.gpu_slab[tail_blk].copy_(
                                    st.host_cache[h_start : h_start + blk_sz],
                                    non_blocking=True,
                                )
                                st.resident_bt[s_idx, last_page] = tail_blk'''

PUBLISH_BODY = r'''        _hk_pool = getattr(self, "host_pool", None)
        _hk_wrank = getattr(_hk_pool, "write_rank", self.tp_rank)
        _hk_wworld = getattr(_hk_pool, "write_world", self.tp_size)
        store_compressed_records_offload(
            latent=latent,
            positions=positions,
            slot_mapping=host_slot_mapping,
            token_to_req=token_to_req_indices,
            req_state_idx=self.request_state_indices,
            gpu_slab=st.gpu_slab,
            resident_bt=st.resident_bt,
            host_cache=st.host_cache,
            cos_sin_cache=cos_sin_cache,
            compress_ratio=st.spec.compress_ratio,
            rank=_hk_wrank,
            world=_hk_wworld,
            num_tail_tokens=tail_tokens,
        )
        if is_prefill:
            _hk_prof = _hostkv_profile_enabled() and self.tp_rank == 0
            _hk_t0 = time.perf_counter() if _hk_prof else 0.0
            if self.tp_size > 1 and self.tp_group is not None:
                if _gpu_barrier_enabled():
                    _hk_pool_b = getattr(self, "host_pool", None)
                    _hk_lib_b = getattr(self, "_hostkv_lib", None)
                    _hk_sync_pre_b = getattr(self, "_nv12_sync_pre", None)
                    _hk_peer_sync_pre_b = int(
                        getattr(self, "_nv12_peer_sync_pre", 0)
                    )
                    _hk_island_barrier_ok = False
                    if (
                        getattr(_hk_pool_b, "numa_mirror_active", False)
                        and getattr(self, "_nv12_prefill_ready", False)
                        and _hk_lib_b is not None
                        and getattr(
                            _hk_lib_b, "sm80_nv12_island_barrier", None
                        ) is not None
                        and os.environ.get(
                            "VLLM_DSV41_HOST_KV_NV12_PUBLISH_BARRIER", "1"
                        ).strip() == "1"
                        and _hk_sync_pre_b is not None
                        and _hk_peer_sync_pre_b != 0
                    ):
                        try:
                            _rc_b = int(
                                _hk_lib_b.sm80_nv12_island_barrier(
                                    int(_hk_sync_pre_b.data_ptr()),
                                    _hk_peer_sync_pre_b,
                                    int(
                                        getattr(
                                            self,
                                            "_nv12_spin_cycles",
                                            5 * 1500000000,
                                        )
                                    ),
                                    int(
                                        torch.cuda.current_stream(
                                            self.device
                                        ).cuda_stream
                                    ),
                                )
                            )
                            _hk_island_barrier_ok = _rc_b == 0
                        except Exception:
                            _hk_island_barrier_ok = False
                    if _hk_island_barrier_ok:
                        pass
                    else:
                        comm = self._get_hostshm_comm()
                        if comm is not None and comm.should_host_ag(self._barrier_16b):
                            _ = comm.host_all_gather(self._barrier_16b)
                        else:
                            torch.cuda.current_stream(self.device).synchronize()
                            dist.barrier(group=self.tp_cpu_group or self.tp_group)
                else:
                    torch.cuda.current_stream(self.device).synchronize()
                    dist.barrier(group=self.tp_cpu_group or self.tp_group)
            src_bt = block_table
            if num_prefills > 0 and seq_lens is not None and src_bt is not None:
                blk_sz = st.spec.states_per_block
                cr = st.spec.compress_ratio
                r_end = min(
                    num_decodes + num_prefills,
                    self.max_num_reqs,
                    int(seq_lens.shape[0]),
                    int(src_bt.shape[0]),
                )
                n_prefill = r_end - num_decodes
                if n_prefill > 0:
                    _gpu_tail_ok = (
                        _gpu_barrier_enabled()
                        and seq_lens.is_cuda
                        and seq_lens.is_contiguous()
                        and src_bt.is_cuda
                        and src_bt.ndim == 2
                        and self.request_state_indices.is_cuda
                        and self.request_state_indices.is_contiguous()
                        and st.resident_bt.is_cuda
                        and st.resident_bt.stride(1) == 1
                        and st.gpu_slab.is_cuda
                        and st.gpu_slab.is_contiguous()
                        and st.gpu_slab.ndim == 3
                        and st.gpu_slab.shape[1] == blk_sz
                        and st.gpu_slab.shape[2] == NVFP4_RECORD_BYTES
                        and st.host_cache.is_contiguous()
                        and st.host_cache.ndim == 2
                        and st.host_cache.shape[1] == NVFP4_RECORD_BYTES
                        and (st.gpu_slab.data_ptr() % 4) == 0
                        and (st.host_cache.data_ptr() % 4) == 0
                        and (st.gpu_slab.stride(0) % 4) == 0
                        and ACTIVE_TAIL_BLOCKS == 2
                    )
                    if _gpu_tail_ok:
                        _populate_prefill_tail_kernel[(n_prefill,)](
                            self.request_state_indices,
                            seq_lens,
                            src_bt,
                            int(src_bt.stride(0)),
                            int(src_bt.stride(1)),
                            int(src_bt.shape[1]),
                            st.resident_bt,
                            int(st.resident_bt.stride(0)),
                            int(st.max_num_pages),
                            int(st.host_cache.data_ptr()),
                            int(st.host_cache.shape[0]),
                            int(st.gpu_slab.data_ptr()),
                            int(st.gpu_slab.stride(0) // 4),
                            int(st.gpu_slab.shape[0]),
                            int(num_decodes),
                            int(self.max_num_reqs),
                            int(cr),
                            int(blk_sz),
                            TAIL_BLOCKS=ACTIVE_TAIL_BLOCKS,
                            ROW_U32=NVFP4_RECORD_BYTES // 4,
                            BLOCK_P=256,
                            BLOCK_U32=256,
                            num_warps=4,
                        )
                    else:
                        state_ids = self.request_state_indices[num_decodes:r_end].tolist()
                        slens = seq_lens[num_decodes:r_end].tolist()
                        for idx_in_p, (s_idx, slen) in enumerate(zip(state_ids, slens)):
                            if s_idx < 0 or slen <= 0:
                                continue
                            st.resident_bt[s_idx].zero_()
                            last_page = ((slen - 1) // cr) // blk_sz
                            if 0 <= last_page < st.max_num_pages and last_page < src_bt.shape[1]:
                                r = num_decodes + idx_in_p
                                host_blk = int(src_bt[r, last_page].item())
                                if host_blk > 0:
                                    tail_blk = (
                                        1
                                        + s_idx * ACTIVE_TAIL_BLOCKS
                                        + (last_page & 1)
                                    )
                                    h_start = host_blk * blk_sz
                                    st.gpu_slab[tail_blk].copy_(
                                        st.host_cache[h_start : h_start + blk_sz],
                                        non_blocking=True,
                                    )
                                    st.resident_bt[s_idx, last_page] = tail_blk
            if _hk_prof:
                self._hostkv_prof_pub_calls += 1
                self._hostkv_prof_pub_ms += (time.perf_counter() - _hk_t0) * 1000.0
                if self._hostkv_prof_pub_calls % 100 == 0:
                    logger.info(
                        "DSV41 HostKV publish prefill: calls=%d avg_ms=%.3f",
                        self._hostkv_prof_pub_calls,
                        self._hostkv_prof_pub_ms / self._hostkv_prof_pub_calls,
                    )'''

# ---------------------------------------------------------------------------
# Region 6: flush (NUMA write_rank/write_world D2H selection)
# ---------------------------------------------------------------------------

FLUSH_ANCHOR = """        st = self.layers[layer_id]
        pairs = [
            (tb, hb)
            for tb, hb in zip(tail_block_ids, host_block_ids)
            if hb >= 0 and tb > 0 and (hb % self.tp_size == self.tp_rank)
        ]"""

FLUSH_BODY = r'''        st = self.layers[layer_id]
        _hk_pool = getattr(self, "host_pool", None)
        w_world = getattr(_hk_pool, "write_world", self.tp_size)
        w_rank = getattr(_hk_pool, "write_rank", self.tp_rank)
        pairs = [
            (tb, hb)
            for tb, hb in zip(tail_block_ids, host_block_ids)
            if hb >= 0 and tb > 0 and (hb % w_world == w_rank)
        ]'''

# ---------------------------------------------------------------------------
# Region 7: decode_gather (NV12 1/2-split + fail-closed compact fallback)
# ---------------------------------------------------------------------------

DECODE_ANCHOR = r'''        # 2. Direct 16B uint4 UVA gather (`hisparse_gather_compact`) into hot slab
        torch.ops._C_cache_ops.hisparse_gather_compact(
            st.host_cache, st.gpu_slab, swap_h, swap_d, swap_c
        )'''

DECODE_BODY = r'''        _hk_lib = getattr(self, "_hostkv_lib", None)
        _hk_peer_slabs = getattr(self, "_nv12_peer_slabs", {}) or {}
        _hk_sync = getattr(self, "_nv12_sync_dec", None)
        _hk_sync_ptr = int(_hk_sync.data_ptr()) if _hk_sync is not None else 0
        _hk_peer_sync = int(getattr(self, "_nv12_peer_sync_dec", 0))
        _hk_nv12 = (
            _nvlink_decode_enabled()
            and getattr(self, "_nv12_decode_ready", False)
            and _hk_lib is not None
            and layer_id in _hk_peer_slabs
            and (st.host_cache.data_ptr() % 16) == 0
            and (st.gpu_slab.data_ptr() % 16) == 0
            and st.gpu_slab.is_contiguous()
            and swap_h.is_contiguous()
            and swap_d.is_contiguous()
            and swap_c.is_contiguous()
            and _hk_sync_ptr != 0
            and _hk_peer_sync != 0
        )
        if _hk_nv12:
            _hk_spin = int(getattr(self, "_nv12_spin_cycles", 5 * 1500000000))
            _hk_stream = int(torch.cuda.current_stream(self.device).cuda_stream)
            _hk_slab_rows = int(st.gpu_slab.shape[0] * st.gpu_slab.shape[1])
            rc = int(
                _hk_lib.sm80_hisparse_gather_nv12_split(
                    int(st.host_cache.data_ptr()),
                    int(st.host_cache.shape[0]),
                    int(st.gpu_slab.data_ptr()),
                    int(_hk_peer_slabs[layer_id]),
                    _hk_slab_rows,
                    int(swap_h.data_ptr()),
                    int(swap_d.data_ptr()),
                    int(swap_c.data_ptr()),
                    int(T),
                    int(topk),
                    _hk_sync_ptr,
                    _hk_peer_sync,
                    int(self.tp_rank & 1),
                    _hk_spin,
                    _hk_stream,
                )
            )
            if rc != 0:
                raise RuntimeError(
                    f"sm80_hisparse_gather_nv12_split failed rc={rc}"
                )
        else:
            torch.ops._C_cache_ops.hisparse_gather_compact(
                st.host_cache, st.gpu_slab, swap_h, swap_d, swap_c
            )'''

# ---------------------------------------------------------------------------
# Region 8: prefill_ag (fast unique + nv12_split + hier_ag + fallbacks)
# ---------------------------------------------------------------------------

PREFILL_AG_ANCHOR = r'''        flat = global_host_indices.reshape(-1)
        valid_mask = flat >= 0
        valid_rows = flat[valid_mask]
        if valid_rows.numel() == 0:
            # Return minimal 1-block dummy slab
            if self._prefill_staging is None or self._prefill_staging_rows < blk_sz:
                self._prefill_staging = torch.empty(
                    (blk_sz, NVFP4_RECORD_BYTES), dtype=torch.uint8, device=self.device
                )
                self._prefill_staging_rows = blk_sz
            slab = self._prefill_staging[:blk_sz].view(1, blk_sz, NVFP4_RECORD_BYTES)
            return slab, global_host_indices, compressed_lens

        unique_rows, inverse = torch.unique(valid_rows, return_inverse=True)
        num_unique = int(unique_rows.numel())
        num_stg_blks = (num_unique + blk_sz - 1) // blk_sz
        cap_rows = num_stg_blks * blk_sz
        # Keep persistent staging slab capped at <= 48 MiB (~174K rows); any
        # transient ultra-high-entropy 1M spike uses a one-shot buffer that
        # releases immediately after this chunk (zero permanent VRAM creep).
        max_persist_rows = (48 * 1024 * 1024) // NVFP4_RECORD_BYTES
        if cap_rows > max_persist_rows:
            staging_buf = torch.empty(
                (cap_rows, NVFP4_RECORD_BYTES), dtype=torch.uint8, device=self.device
            )
        else:
            if self._prefill_staging is None or self._prefill_staging_rows < cap_rows:
                alloc_rows = max(cap_rows, 4096)
                alloc_rows = ((alloc_rows + blk_sz - 1) // blk_sz) * blk_sz
                self._prefill_staging = torch.empty(
                    (alloc_rows, NVFP4_RECORD_BYTES), dtype=torch.uint8, device=self.device
                )
                self._prefill_staging_rows = alloc_rows
            staging_buf = self._prefill_staging[:cap_rows]

        staging_slab = staging_buf.view(num_stg_blks, blk_sz, NVFP4_RECORD_BYTES)

        # Fetch unique_rows from Host RAM (1/4 UVA + AllGather when TP>1 and large)
        u_i32 = unique_rows.to(dtype=torch.int32)
        if (
            distributed
            and self.tp_size > 1
            and self.tp_group is not None
            and num_unique >= PREFILL_ALLGATHER_MIN_ROWS
        ):
            shard = (num_unique + self.tp_size - 1) // self.tp_size
            padded = shard * self.tp_size
            if padded > cap_rows:
                ag_flat = torch.empty(
                    (padded, NVFP4_RECORD_BYTES), dtype=torch.uint8, device=self.device
                )
            else:
                ag_flat = staging_buf[:padded]
            padded_u = torch.zeros((padded,), dtype=torch.int32, device=self.device)
            padded_u[:num_unique] = u_i32
            my_u = padded_u[self.tp_rank * shard : (self.tp_rank + 1) * shard].view(1, shard).contiguous()
            my_d = torch.arange(shard, dtype=torch.int32, device=self.device).view(1, shard)
            my_c = torch.tensor([shard], dtype=torch.int32, device=self.device)
            shard_buf = torch.empty((1, shard, NVFP4_RECORD_BYTES), dtype=torch.uint8, device=self.device)
            torch.ops._C_cache_ops.hisparse_gather_compact(
                st.host_cache, shard_buf, my_u, my_d, my_c
            )
            ag_out = ag_flat.view(self.tp_size, shard, NVFP4_RECORD_BYTES)
            dist.all_gather_into_tensor(ag_out, shard_buf.view(shard, NVFP4_RECORD_BYTES), group=self.tp_group)
            if padded > cap_rows:
                staging_buf[:num_unique].copy_(ag_flat[:num_unique])
        else:
            miss_h = u_i32.view(1, num_unique).contiguous()
            miss_d = torch.arange(num_unique, dtype=torch.int32, device=self.device).view(1, num_unique)
            miss_c = torch.tensor([num_unique], dtype=torch.int32, device=self.device)
            torch.ops._C_cache_ops.hisparse_gather_compact(
                st.host_cache, staging_slab, miss_h, miss_d, miss_c
            )

        remapped = torch.full_like(flat, -1)
        remapped[valid_mask] = inverse.to(dtype=torch.int32)
        return staging_slab, remapped.view(T, topk), compressed_lens'''

PREFILL_AG_BODY = r'''        self._check_nv12_sync_errors()
        _hk_mode, _hk_valid = _prefill_ag_mode()
        flat = global_host_indices.reshape(-1)
        _hk_lib = getattr(self, "_hostkv_lib", None)
        _sync_pre_t = getattr(self, "_nv12_sync_pre", None)
        _sync_pre_ptr_d = int(_sync_pre_t.data_ptr()) if _sync_pre_t is not None else 0
        _peer_sync_pre_d = int(getattr(self, "_nv12_peer_sync_pre", 0))
        _peer_stg_ptr_d = int(getattr(self, "_nv12_peer_prefill_staging", 0))
        _blk_sz_local = int(blk_sz)
        _view_rows = (
            (int(getattr(self, "_prefill_staging_rows", 0)) // _blk_sz_local)
            * _blk_sz_local
        ) if _blk_sz_local > 0 else 0
        _fast_nv12_ok = (
            (not force_oneshot)
            and _fast_unique_enabled()
            and distributed
            and _hk_mode == "nv12_split"
            and getattr(self, "_nv12_prefill_ready", False)
            and getattr(getattr(self, "host_pool", None), "numa_mirror_active", False)
            and self._prefill_staging is not None
            and _view_rows >= _blk_sz_local
            and _peer_stg_ptr_d != 0
            and _sync_pre_ptr_d != 0
            and _peer_sync_pre_d != 0
            and _hk_lib is not None
            and hasattr(_hk_lib, "sm80_prefill_dedup_nv12_split")
            and global_host_indices.is_cuda
            and global_host_indices.dtype == torch.int32
            and (st.host_cache.data_ptr() % 16) == 0
            and (self._prefill_staging.data_ptr() % 16) == 0
        )
        _fast_local_ok = (
            _fast_unique_enabled()
            and (not distributed or _hk_mode == "local")
            and _hk_lib is not None
            and global_host_indices.is_cuda
            and global_host_indices.dtype == torch.int32
        )
        _can_dev_gather = (
            (not force_oneshot)
            and _fast_nv12_ok
            and _zero_sync_prefill_enabled()
            and not _hostkv_profile_enabled()
            and hasattr(_hk_lib, "sm80_prefill_gather_nv12_split_dev")
            and _view_rows >= _blk_sz_local
        )
        _num_unique_fast = None
        _u_i32_fast = None
        _remapped_fast = None
        _used_nv12_dedup = False
        if _fast_nv12_ok or _fast_local_ok:
            try:
                _host_num_rows = int(st.host_cache.shape[0])
                _max_persist_rows = max(
                    (48 * 1024 * 1024) // NVFP4_RECORD_BYTES,
                    int(getattr(self, "_prefill_staging_rows", 0)),
                )
                _dedup_cap = (
                    min(_view_rows, _max_persist_rows)
                    if _fast_nv12_ok
                    else _max_persist_rows
                )
                if (
                    getattr(self, "_dedup_row_to_slot", None) is None
                    or self._dedup_row_to_slot.numel() < _host_num_rows
                ):
                    self._dedup_row_to_slot = torch.full(
                        (_host_num_rows,),
                        -1,
                        dtype=torch.int32,
                        device=self.device,
                    )
                if (
                    getattr(self, "_dedup_unique_buf", None) is None
                    or self._dedup_unique_buf.numel() < _max_persist_rows
                ):
                    self._dedup_unique_buf = torch.empty(
                        (_max_persist_rows,),
                        dtype=torch.int32,
                        device=self.device,
                    )
                if getattr(self, "_dedup_counters", None) is None:
                    self._dedup_counters = torch.zeros(
                        (2,), dtype=torch.int32, device=self.device
                    )
                _flat_c = flat.contiguous()
                if int(_flat_c.numel()) == 0:
                    if force_oneshot or (
                        getattr(self, "_nv12_prefill_ready", False)
                        and int(getattr(self, "_prefill_staging_rows", 0)) < blk_sz
                    ):
                        _slab0 = torch.empty(
                            (1, blk_sz, NVFP4_RECORD_BYTES),
                            dtype=torch.uint8,
                            device=self.device,
                        )
                        return _slab0, global_host_indices, compressed_lens
                    if (
                        self._prefill_staging is None
                        or self._prefill_staging_rows < blk_sz
                    ):
                        self._prefill_staging = torch.empty(
                            (blk_sz, NVFP4_RECORD_BYTES),
                            dtype=torch.uint8,
                            device=self.device,
                        )
                        self._prefill_staging_rows = blk_sz
                    _slab0 = self._prefill_staging[:blk_sz].view(
                        1, blk_sz, NVFP4_RECORD_BYTES
                    )
                    return _slab0, global_host_indices, compressed_lens
                _remapped_buf = torch.empty_like(_flat_c, dtype=torch.int32)
                _stream = int(torch.cuda.current_stream(self.device).cuda_stream)
                if _fast_nv12_ok:
                    _spin_d = int(
                        getattr(self, "_nv12_spin_cycles", 5 * 1500000000)
                    )
                    _stg_bytes = int(_view_rows) * NVFP4_RECORD_BYTES
                    _rc = int(
                        _hk_lib.sm80_prefill_dedup_nv12_split(
                            int(_flat_c.data_ptr()),
                            int(_flat_c.numel()),
                            int(self._dedup_row_to_slot.data_ptr()),
                            int(_host_num_rows),
                            int(self._dedup_unique_buf.data_ptr()),
                            int(_remapped_buf.data_ptr()),
                            int(self._dedup_counters.data_ptr()),
                            int(self._dedup_counters.data_ptr()) + 4,
                            int(_dedup_cap),
                            int(self._prefill_staging.data_ptr()),
                            _peer_stg_ptr_d,
                            _stg_bytes,
                            _sync_pre_ptr_d,
                            _peer_sync_pre_d,
                            int(self.tp_rank & 1),
                            _spin_d,
                            _stream,
                        )
                    )
                else:
                    _rc = int(
                        _hk_lib.sm80_prefill_dedup_remap(
                            int(_flat_c.data_ptr()),
                            int(_flat_c.numel()),
                            int(self._dedup_row_to_slot.data_ptr()),
                            int(_host_num_rows),
                            int(self._dedup_unique_buf.data_ptr()),
                            int(_remapped_buf.data_ptr()),
                            int(self._dedup_counters.data_ptr()),
                            int(self._dedup_counters.data_ptr()) + 4,
                            int(_dedup_cap),
                            _stream,
                        )
                    )
                if _rc == 0 and _can_dev_gather:
                    _rc_g = int(
                        _hk_lib.sm80_prefill_gather_nv12_split_dev(
                            int(st.host_cache.data_ptr()),
                            int(st.host_cache.shape[0]),
                            int(self._prefill_staging.data_ptr()),
                            _peer_stg_ptr_d,
                            int(_view_rows),
                            int(self._dedup_unique_buf.data_ptr()),
                            int(self._dedup_counters.data_ptr()),
                            int(self._dedup_counters.data_ptr()) + 4,
                            min(int(_flat_c.numel()), int(_dedup_cap)),
                            _sync_pre_ptr_d,
                            _peer_sync_pre_d,
                            int(self.tp_rank & 1),
                            int(getattr(self, "_nv12_spin_cycles", 5 * 1500000000)),
                            _stream,
                        )
                    )
                    if _rc_g == 0:
                        if int(_flat_c.numel()) <= int(_dedup_cap):
                            _slab_fast = self._prefill_staging[:_view_rows].view(
                                -1, blk_sz, NVFP4_RECORD_BYTES
                            )
                            return (
                                _slab_fast,
                                _remapped_buf.view(T, topk),
                                compressed_lens,
                            )
                        _ov_g = int(self._dedup_counters[1])
                        if _ov_g == 0:
                            _slab_fast = self._prefill_staging[:_view_rows].view(
                                -1, blk_sz, NVFP4_RECORD_BYTES
                            )
                            return (
                                _slab_fast,
                                _remapped_buf.view(T, topk),
                                compressed_lens,
                            )
                        _rc = -1
                if _rc == 0:
                    _cnt = self._dedup_counters.tolist()
                    _nu = int(_cnt[0])
                    _ov = int(_cnt[1])
                    if _ov == 0:
                        if _nu == 0:
                            if force_oneshot or (
                                getattr(self, "_nv12_prefill_ready", False)
                                and int(getattr(self, "_prefill_staging_rows", 0)) < blk_sz
                            ):
                                slab = torch.empty(
                                    (1, blk_sz, NVFP4_RECORD_BYTES),
                                    dtype=torch.uint8,
                                    device=self.device,
                                )
                                return slab, global_host_indices, compressed_lens
                            if (
                                self._prefill_staging is None
                                or self._prefill_staging_rows < blk_sz
                            ):
                                self._prefill_staging = torch.empty(
                                    (blk_sz, NVFP4_RECORD_BYTES),
                                    dtype=torch.uint8,
                                    device=self.device,
                                )
                                self._prefill_staging_rows = blk_sz
                            slab = self._prefill_staging[:blk_sz].view(
                                1, blk_sz, NVFP4_RECORD_BYTES
                            )
                            return slab, global_host_indices, compressed_lens
                        _num_unique_fast = _nu
                        _u_i32_fast = self._dedup_unique_buf[:_nu].contiguous()
                        _remapped_fast = _remapped_buf
                        _used_nv12_dedup = bool(_fast_nv12_ok)
                        flat = _flat_c
            except Exception:
                _num_unique_fast = None
                _u_i32_fast = None
                _remapped_fast = None
                _used_nv12_dedup = False

        _had_static_staging = (
            self._prefill_staging is not None and not force_oneshot
        )
        if _remapped_fast is not None:
            num_unique = int(_num_unique_fast)
            num_stg_blks = (num_unique + blk_sz - 1) // blk_sz
            cap_rows = num_stg_blks * blk_sz
            max_persist_rows = max(
                (48 * 1024 * 1024) // NVFP4_RECORD_BYTES,
                int(getattr(self, "_prefill_staging_rows", 0)),
            )
            _need_oneshot = force_oneshot or cap_rows > max_persist_rows
            if (
                not _need_oneshot
                and self._prefill_staging is not None
                and cap_rows > _view_rows
                and _hk_mode == "nv12_split"
                and getattr(self, "_nv12_prefill_ready", False)
            ):
                _need_oneshot = True
            if _need_oneshot:
                staging_buf = torch.empty(
                    (cap_rows, NVFP4_RECORD_BYTES),
                    dtype=torch.uint8,
                    device=self.device,
                )
            else:
                if (
                    self._prefill_staging is None
                    or self._prefill_staging_rows < cap_rows
                ):
                    alloc_rows = max(cap_rows, 4096)
                    alloc_rows = ((alloc_rows + blk_sz - 1) // blk_sz) * blk_sz
                    self._prefill_staging = torch.empty(
                        (alloc_rows, NVFP4_RECORD_BYTES),
                        dtype=torch.uint8,
                        device=self.device,
                    )
                    self._prefill_staging_rows = alloc_rows
                staging_buf = self._prefill_staging[:cap_rows]
            staging_slab = staging_buf.view(
                num_stg_blks, blk_sz, NVFP4_RECORD_BYTES
            )
            u_i32 = _u_i32_fast
            remapped = _remapped_fast
        else:
            valid_mask = flat >= 0
            valid_rows = flat[valid_mask]
            if valid_rows.numel() == 0:
                # Return minimal 1-block dummy slab
                if force_oneshot or (
                    getattr(self, "_nv12_prefill_ready", False)
                    and int(getattr(self, "_prefill_staging_rows", 0)) < blk_sz
                ):
                    slab = torch.empty(
                        (1, blk_sz, NVFP4_RECORD_BYTES), dtype=torch.uint8, device=self.device
                    )
                    return slab, global_host_indices, compressed_lens
                if self._prefill_staging is None or self._prefill_staging_rows < blk_sz:
                    self._prefill_staging = torch.empty(
                        (blk_sz, NVFP4_RECORD_BYTES), dtype=torch.uint8, device=self.device
                    )
                    self._prefill_staging_rows = blk_sz
                slab = self._prefill_staging[:blk_sz].view(1, blk_sz, NVFP4_RECORD_BYTES)
                return slab, global_host_indices, compressed_lens

            unique_rows, inverse = torch.unique(valid_rows, return_inverse=True)
            num_unique = int(unique_rows.numel())
            num_stg_blks = (num_unique + blk_sz - 1) // blk_sz
            cap_rows = num_stg_blks * blk_sz
            # Keep persistent staging slab capped at <= 48 MiB (~174K rows); any
            # transient ultra-high-entropy 1M spike uses a one-shot buffer that
            # releases immediately after this chunk (zero permanent VRAM creep).
            max_persist_rows = max(
                (48 * 1024 * 1024) // NVFP4_RECORD_BYTES,
                int(getattr(self, "_prefill_staging_rows", 0)),
            )
            _need_oneshot = force_oneshot or cap_rows > max_persist_rows
            if (
                not _need_oneshot
                and self._prefill_staging is not None
                and cap_rows > _view_rows
                and _hk_mode == "nv12_split"
                and getattr(self, "_nv12_prefill_ready", False)
            ):
                _need_oneshot = True
            if _need_oneshot:
                staging_buf = torch.empty(
                    (cap_rows, NVFP4_RECORD_BYTES), dtype=torch.uint8, device=self.device
                )
            else:
                if self._prefill_staging is None or self._prefill_staging_rows < cap_rows:
                    alloc_rows = max(cap_rows, 4096)
                    alloc_rows = ((alloc_rows + blk_sz - 1) // blk_sz) * blk_sz
                    self._prefill_staging = torch.empty(
                        (alloc_rows, NVFP4_RECORD_BYTES), dtype=torch.uint8, device=self.device
                    )
                    self._prefill_staging_rows = alloc_rows
                staging_buf = self._prefill_staging[:cap_rows]

            staging_slab = staging_buf.view(num_stg_blks, blk_sz, NVFP4_RECORD_BYTES)
            u_i32 = unique_rows.to(dtype=torch.int32)
            remapped = torch.full_like(flat, -1)
            remapped[valid_mask] = inverse.to(dtype=torch.int32)

        _hk_prof = _hostkv_profile_enabled() and self.tp_rank == 0
        _hk_t0 = time.perf_counter() if _hk_prof else 0.0
        if not _hk_valid and not getattr(self, "_warned_invalid_prefill_mode", False):
            logger.warning(
                "Invalid VLLM_DSV41_HOST_KV_PREFILL_MODE; failing closed to pynccl"
            )
            self._warned_invalid_prefill_mode = True
        if not _hk_valid:
            _hk_mode = "pynccl"
        use_dist = (
            (_hk_mode != "local")
            and distributed
            and self.tp_size > 1
            and self.tp_group is not None
            and num_unique >= PREFILL_ALLGATHER_MIN_ROWS
        )
        if use_dist:
            _used_nv12 = False
            u_i32 = u_i32.contiguous()
            if (
                _hk_mode == "nv12_split"
                and getattr(self, "_nv12_prefill_ready", False)
                and getattr(getattr(self, "host_pool", None), "numa_mirror_active", False)
                and _hk_lib is not None
                and getattr(self, "_nv12_peer_prefill_staging", 0) != 0
                and _had_static_staging
                and self._prefill_staging is not None
                and cap_rows <= _view_rows
                and staging_buf.data_ptr() == self._prefill_staging.data_ptr()
                and (st.host_cache.data_ptr() % 16) == 0
                and (staging_buf.data_ptr() % 16) == 0
            ):
                try:
                    _sync_pre = getattr(self, "_nv12_sync_pre", None)
                    _sync_pre_ptr = (
                        int(_sync_pre.data_ptr()) if _sync_pre is not None else 0
                    )
                    _peer_sync_pre = int(
                        getattr(self, "_nv12_peer_sync_pre", 0)
                    )
                    _spin = int(
                        getattr(self, "_nv12_spin_cycles", 5 * 1500000000)
                    )
                    _stream = int(
                        torch.cuda.current_stream(self.device).cuda_stream
                    )
                    _rc = int(
                        _hk_lib.sm80_prefill_gather_nv12_split(
                            int(st.host_cache.data_ptr()),
                            int(st.host_cache.shape[0]),
                            int(staging_buf.data_ptr()),
                            int(getattr(self, "_nv12_peer_prefill_staging", 0)),
                            int(self._prefill_staging_rows),
                            int(u_i32.data_ptr()),
                            int(num_unique),
                            _sync_pre_ptr,
                            _peer_sync_pre,
                            int(self.tp_rank & 1),
                            _spin,
                            _stream,
                        )
                    )
                    _used_nv12 = _rc == 0
                except Exception:
                    _used_nv12 = False
            if not _used_nv12:
                if _used_nv12_dedup:
                    # sm80_prefill_dedup_nv12_split constructs an island-local
                    # atomicCAS unique permutation (Island 0 vs Island 1 may
                    # differ). Cross-island 4-rank all_gather would mix two
                    # incompatible permutations, so fail closed to local gather
                    # matching this rank's own u_i32 / remapped indices.
                    miss_h = u_i32.view(1, num_unique).contiguous()
                    miss_d = torch.arange(
                        num_unique, dtype=torch.int32, device=self.device
                    ).view(1, num_unique)
                    miss_c = torch.tensor(
                        [num_unique], dtype=torch.int32, device=self.device
                    )
                    torch.ops._C_cache_ops.hisparse_gather_compact(
                        st.host_cache, staging_slab, miss_h, miss_d, miss_c
                    )
                else:
                    shard = (num_unique + self.tp_size - 1) // self.tp_size
                    padded = shard * self.tp_size
                    if padded > cap_rows:
                        ag_flat = torch.empty(
                            (padded, NVFP4_RECORD_BYTES), dtype=torch.uint8, device=self.device
                        )
                    else:
                        ag_flat = staging_buf[:padded]
                    padded_u = torch.zeros((padded,), dtype=torch.int32, device=self.device)
                    padded_u[:num_unique] = u_i32
                    my_u = padded_u[self.tp_rank * shard : (self.tp_rank + 1) * shard].view(1, shard).contiguous()
                    my_d = torch.arange(shard, dtype=torch.int32, device=self.device).view(1, shard)
                    my_c = torch.tensor([shard], dtype=torch.int32, device=self.device)
                    shard_buf = torch.empty((1, shard, NVFP4_RECORD_BYTES), dtype=torch.uint8, device=self.device)
                    torch.ops._C_cache_ops.hisparse_gather_compact(
                        st.host_cache, shard_buf, my_u, my_d, my_c
                    )
                    ag_out = ag_flat.view(self.tp_size, shard, NVFP4_RECORD_BYTES)
                    shard_2d = shard_buf.view(shard, NVFP4_RECORD_BYTES)
                    used_hier = False
                    if _hk_mode in ("hier_ag", "nv12_split"):
                        comm = self._get_hostshm_comm()
                        hier_ag_max = int(getattr(comm, "hier_ag_max", 0)) if comm is not None else 0
                        max_chunk_rows = hier_ag_max // NVFP4_RECORD_BYTES
                        if (
                            comm is not None
                            and max_chunk_rows > 0
                            and (NVFP4_RECORD_BYTES % 16) == 0
                        ):
                            first_hi = min(max_chunk_rows, shard)
                            first_chunk = shard_2d[:first_hi]
                            if comm.should_host_ag(first_chunk):
                                for lo in range(0, shard, max_chunk_rows):
                                    hi = min(lo + max_chunk_rows, shard)
                                    chunk = shard_2d[lo:hi]
                                    if not chunk.is_contiguous():
                                        chunk = chunk.contiguous()
                                    gathered = comm.host_all_gather(chunk)
                                    ag_out[:, lo:hi].copy_(gathered)
                                    del gathered
                                used_hier = True
                    if not used_hier:
                        dist.all_gather_into_tensor(ag_out, shard_2d, group=self.tp_group)
                    if padded > cap_rows:
                        staging_buf[:num_unique].copy_(ag_flat[:num_unique])
        else:
            miss_h = u_i32.view(1, num_unique).contiguous()
            miss_d = torch.arange(num_unique, dtype=torch.int32, device=self.device).view(1, num_unique)
            miss_c = torch.tensor([num_unique], dtype=torch.int32, device=self.device)
            torch.ops._C_cache_ops.hisparse_gather_compact(
                st.host_cache, staging_slab, miss_h, miss_d, miss_c
            )
        if _hk_prof:
            self._hostkv_prof_fetch_calls += 1
            self._hostkv_prof_fetch_ms += (time.perf_counter() - _hk_t0) * 1000.0
            self._hostkv_prof_fetch_rows += num_unique
            if self._hostkv_prof_fetch_calls % 100 == 0:
                logger.info(
                    "DSV41 HostKV prefill fetch: calls=%d avg_ms=%.3f rows=%d",
                    self._hostkv_prof_fetch_calls,
                    self._hostkv_prof_fetch_ms / self._hostkv_prof_fetch_calls,
                    self._hostkv_prof_fetch_rows,
                )
        return staging_slab, remapped.view(T, topk), compressed_lens'''

# ---------------------------------------------------------------------------
# Region 9: close_mgr (close NV12 IPC handles before host_pool.close)
# ---------------------------------------------------------------------------

CLOSE_MGR_ANCHOR = """    def close(self) -> None:
        self.host_pool.close()"""

CLOSE_MGR_BODY = r'''    def close(self) -> None:
        _hk_lib = getattr(self, "_hostkv_lib", None)
        if _hk_lib is not None:
            for _ptr in getattr(self, "_nv12_ipc_opened_ptrs", []) or []:
                try:
                    _hk_lib.sm80_ipc_close_handle(int(_ptr))
                except Exception:
                    pass
            self._nv12_ipc_opened_ptrs = []
        self._nv12_decode_ready = False
        self._nv12_prefill_ready = False
        self._nv12_peer_slabs = {}
        self._nv12_peer_prefill_staging = 0
        self._nv12_peer_sync_dec = 0
        self._nv12_peer_sync_pre = 0
        self.host_pool.close()'''

NUMA_LOG_ANCHOR = '''        if tp_rank == 0:
            logger.info(
                "Allocated 1x shared DSV41 Host KV pool: %.2f GiB (%d blocks, shm=%s)",
                self.total_bytes / 1024**3,
                host_num_blocks,
                shm_path,
            )'''
NUMA_LOG_BODY = r'''        if tp_rank == 0:
            if getattr(self, "numa_mirror_active", False):
                logger.info(
                    "Allocated 2x NUMA-mirrored DSV41 Host KV pools: %.2f GiB/island "
                    "(%.2f GiB total, %d blocks, shm=%s)",
                    self.total_bytes / 1024**3,
                    2.0 * self.total_bytes / 1024**3,
                    host_num_blocks,
                    shm_path,
                )
            else:
                logger.info(
                    "Allocated 1x shared DSV41 Host KV pool: %.2f GiB (%d blocks, shm=%s)",
                    self.total_bytes / 1024**3,
                    host_num_blocks,
                    shm_path,
                )'''

PREFILL_SIG_ANCHOR = '''    def resolve_and_fetch_prefill(
        self,
        layer_id: int,
        global_host_indices: torch.Tensor,
        compressed_lens: torch.Tensor,
        distributed: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:'''
PREFILL_SIG_BODY = '''    def resolve_and_fetch_prefill(
        self,
        layer_id: int,
        global_host_indices: torch.Tensor,
        compressed_lens: torch.Tensor,
        distributed: bool = True,
        force_oneshot: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:'''

TIER_B_ONESHOT_ANCHOR = '''                return self.resolve_and_fetch_prefill(
                    layer_id, g_idx, g_lens, distributed=True
                )'''
TIER_B_ONESHOT_BODY = '''                return self.resolve_and_fetch_prefill(
                    layer_id, g_idx, g_lens, distributed=True, force_oneshot=True
                )'''

PREPARE_ERR_CHECK_ANCHOR = '''        if torch.cuda.is_current_stream_capturing():
            return
        n = min(max(num_reqs, 0), self.max_num_reqs)'''
PREPARE_ERR_CHECK_BODY = '''        if torch.cuda.is_current_stream_capturing():
            return
        self._check_nv12_sync_errors()
        n = min(max(num_reqs, 0), self.max_num_reqs)'''

# name, anchor, body, insert_after anchor (True) or replace anchor (False), prefix
REGIONS: list[tuple[str, str, str, bool, str]] = [
    ("kernel", KERNEL_ANCHOR, KERNEL_BODY, True, "\n\n\n"),
    ("numa_pool", NUMA_POOL_ANCHOR, NUMA_POOL_BODY, False, ""),
    ("numa_log", NUMA_LOG_ANCHOR, NUMA_LOG_BODY, False, ""),
    ("close_pool", CLOSE_POOL_ANCHOR, CLOSE_POOL_BODY, False, ""),
    ("init", INIT_ANCHOR, INIT_BODY, True, "\n\n"),
    ("publish", PUBLISH_ANCHOR, PUBLISH_BODY, False, ""),
    ("flush", FLUSH_ANCHOR, FLUSH_BODY, False, ""),
    ("decode_gather", DECODE_ANCHOR, DECODE_BODY, False, ""),
    ("prepare_err_check", PREPARE_ERR_CHECK_ANCHOR, PREPARE_ERR_CHECK_BODY, False, ""),
    ("decode_tier_b_oneshot", TIER_B_ONESHOT_ANCHOR, TIER_B_ONESHOT_BODY, False, ""),
    ("prefill_sig", PREFILL_SIG_ANCHOR, PREFILL_SIG_BODY, False, ""),
    ("prefill_ag", PREFILL_AG_ANCHOR, PREFILL_AG_BODY, False, ""),
    ("close_mgr", CLOSE_MGR_ANCHOR, CLOSE_MGR_BODY, False, ""),
]


def marked_block(name: str, body: str) -> str:
    return f"{begin_marker(name)}\n{body}\n{end_marker(name)}"


def _patch_region(
    text: str,
    name: str,
    anchor: str,
    body: str,
    insert_after: bool,
    prefix: str,
) -> str:
    begin = begin_marker(name)
    end = end_marker(name)
    bcount = text.count(begin)
    ecount = text.count(end)
    block = marked_block(name, body)
    if bcount == 0 and ecount == 0:
        acount = text.count(anchor)
        if acount != 1:
            raise RuntimeError(
                f"region {name!r}: expected anchor exactly once, found {acount}"
            )
        idx = text.find(anchor)
        if insert_after:
            pos = idx + len(anchor)
            return text[:pos] + prefix + block + text[pos:]
        return text[:idx] + block + text[idx + len(anchor) :]
    if bcount != 1 or ecount != 1:
        raise RuntimeError(
            f"region {name!r}: malformed markers "
            f"(begin count={bcount}, end count={ecount})"
        )
    bi = text.find(begin)
    ei = text.find(end)
    if bi >= ei:
        raise RuntimeError(f"region {name!r}: markers are reversed or overlapping")
    return text[:bi] + block + text[ei + len(end) :]


def patch_text(text: str) -> str:
    for name, anchor, body, insert_after, prefix in REGIONS:
        text = _patch_region(text, name, anchor, body, insert_after, prefix)
    return text


def _compile_check(candidate: str, work_dir: Path, file_name: str = "candidate.py") -> None:
    tmp_path = work_dir / file_name
    tmp_path.write_bytes(candidate.encode("utf-8"))
    py_compile.compile(str(tmp_path), doraise=True)


def _compile_in_system_temp(candidate: str) -> None:
    with tempfile.TemporaryDirectory() as td:
        _compile_check(candidate, Path(td))


def _apply_atomic(src: Path, dst: Path, candidate: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    candidate_bytes = candidate.encode("utf-8")
    with tempfile.TemporaryDirectory(dir=str(dst.parent)) as td:
        tmp_path = Path(td) / dst.name
        tmp_path.write_bytes(candidate_bytes)
        py_compile.compile(str(tmp_path), doraise=True)
        if src.exists():
            shutil.copymode(src, tmp_path)
        os.replace(str(tmp_path), str(dst))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Patch host_kv_offload.py with Dual-NV12 TP=4 overlay"
    )
    parser.add_argument("target", help="source host_kv_offload.py to patch")
    parser.add_argument("--output", default=None, help="destination path (default: in place)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="validate anchors/markers and compile-check without modifying any file",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="exit 0 iff destination already equals the patched output byte-for-byte",
    )
    args = parser.parse_args(argv)

    target = Path(args.target)
    dst = Path(args.output) if args.output is not None else target

    try:
        src_text = target.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"ERROR: cannot read target {target}: {exc}", file=sys.stderr)
        return 1

    try:
        candidate = patch_text(src_text)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    candidate_bytes = candidate.encode("utf-8")

    try:
        if args.check:
            _compile_in_system_temp(candidate)
            if not dst.exists():
                print(f"check: destination missing: {dst}")
                return 1
            same = dst.read_bytes() == candidate_bytes
            print("check: up-to-date" if same else "check: differs")
            return 0 if same else 1
        if args.dry_run:
            _compile_in_system_temp(candidate)
            print(f"dry-run OK: {len(candidate_bytes)} bytes")
            return 0
        _apply_atomic(target, dst, candidate)
        print(f"patched {dst} ({len(candidate_bytes)} bytes)")
        return 0
    except Exception as exc:  # noqa: BLE001 - fail loudly and non-zero
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
