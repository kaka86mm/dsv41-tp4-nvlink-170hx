# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V4.1-Native 4-Source-Layer Host-RAM Sparse KV Offload for SM80 (Ampere).

Architecture overview:
  DeepSeek-V4.1-Flash allocates compressed global KV (288 B NVFP4) and
  Indexer K (68 B MXFP4) on ONLY 4 source layers: [2, 8, 14, 20]
  (L2/L8/L14 with compress_ratio=2 -> 18,432 B/128-tok block;
   L20 with compress_ratio=1 -> 36,864 B/128-tok block).
  Compressed KV accounts for 720 B/tok (80.9% of token-scaling KV).

  When enabled (`VLLM_DSV41_HOST_KV_OFFLOAD=1`):
    1. Only the 4 compressed KV source layers are offloaded to a single 1x
       shared POSIX `/dev/shm` pinned mmap across all TP ranks (`SharedHostKVPool`).
    2. Indexer K (176 B/tok) and SWA-128 remain in GPU HBM; the tiny 3 MiB
       `CompressorStateCache` is allocated statically outside the HMA pool so
       Indexer K keeps clean block granularity with <1% padding overhead.
       On 2.20 GB GPU KV budget this expands active GPU-indexed capacity from
       2.01M -> ~8.3M-10.7M tokens (and 3.07M -> 12.26M-15.92M on 4D 3.10 GB).
    3. Each source layer owns one unified GPU slab (`gpu_slab`) holding:
         - block 0: null block
         - blocks [1 .. 1 + 2*max_reqs): per-request GPU Resident Active Tail
           (newest 2 blocks = 256 tokens/req, eliminating same-layer & next-step
            RAW races and enabling whole-block 512B-aligned 1/4 D2H flushes)
         - remaining blocks: per-request GPU Hot-Buffer (default 2-Tier:
           4096 slots/req for c<=32, 1024 for c=33..64, sharing 144 MiB).
       Because Resident Tail and Hot-Buffer share one base pointer and
       `cmp_block_bytes` stride, `SparseMlaPartial` / `SparseMlaMerge` CuTe DSL
       kernels require ZERO modifications.
    4. Decode reads use compiled `hisparse_resolve_residency` (passing
       `source_block_size = block_size // compress_ratio`) followed by direct
       16B `uint4` UVA `__ldcg` gather via `hisparse_gather_compact`
       (~2 us on 0 misses, ~13-15 us in FULL CUDA Graph on small misses).
    5. Prefill uses the same sparse Top-512 gather into a separate temporary
       GPU staging buffer (SM80 prefill is already sparse and never needs to
       stage full context KV).
"""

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
# Default KV source layers in DeepSeek-V4.1-Flash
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
def _prepare_step_offload_kernel(
    idx_mapping_ptr,
    req_state_ptr,
    hot_bt_a_ptr,
    hot_bt_b_ptr,
    num_reqs: tl.int32,
    max_reqs: tl.int32,
    hot_base: tl.int32,
    blks_a: tl.constexpr,
    blks_a_pad: tl.constexpr,
    blks_b: tl.constexpr,
    blks_b_pad: tl.constexpr,
    HAS_B: tl.constexpr,
    MAX_R: tl.constexpr,
):
    """Single-CTA fused prepare_step: updates request_state_indices and
    shared hot_bt_batch tables in 1 kernel launch (~8 us, zero allocations)."""
    r = tl.arange(0, MAX_R)
    m_all = r < max_reqs
    m_act = r < num_reqs
    idx = tl.load(idx_mapping_ptr + r, mask=m_act, other=-1).to(tl.int32)
    tl.store(req_state_ptr + r, tl.where(m_act, idx, -1), mask=m_all)
    s = tl.maximum(tl.minimum(idx, max_reqs - 1), 0)
    cols_a = tl.arange(0, blks_a_pad)
    ma = m_act[:, None] & (cols_a[None, :] < blks_a)
    vals_a = hot_base + s[:, None] * blks_a + cols_a[None, :]
    tl.store(hot_bt_a_ptr + r[:, None] * blks_a + cols_a[None, :], vals_a, mask=ma)
    if HAS_B:
        cols_b = tl.arange(0, blks_b_pad)
        mb = m_act[:, None] & (cols_b[None, :] < blks_b)
        vals_b = hot_base + s[:, None] * blks_b + cols_b[None, :]
        tl.store(
            hot_bt_b_ptr + r[:, None] * blks_b + cols_b[None, :], vals_b, mask=mb
        )


@triton.jit
def _sync_resident_bt_hi_kernel(
    resident_bt_ptr,        # [max_reqs, max_pages] int32
    resident_bt_hi_ptr,     # [hi_max_reqs, max_pages] int32
    req_state_ptr,          # [max_reqs] int32
    hi_state_ptr,           # [hi_max_reqs] int32
    num_reqs: tl.int32,
    max_pages: tl.int32,
    BLOCK_P: tl.constexpr,
):
    """Copy active requests' resident active-tail page table rows into the
    compact Tier-A (<=32 reqs) table (~1.5 us, 100% CUDA Graph safe)."""
    r = tl.program_id(0)
    if r >= num_reqs:
        return
    src_s = tl.load(req_state_ptr + r)
    dst_s = tl.load(hi_state_ptr + r)
    if src_s < 0 or dst_s < 0:
        return
    src_base = resident_bt_ptr + src_s.to(tl.int64) * max_pages
    dst_base = resident_bt_hi_ptr + dst_s.to(tl.int64) * max_pages
    p = 0
    while p < max_pages:
        offs = p + tl.arange(0, BLOCK_P)
        m = offs < max_pages
        v = tl.load(src_base + offs, mask=m, other=0)
        tl.store(dst_base + offs, v, mask=m)
        p += BLOCK_P


@triton.jit
def _remap_tail_slot_mapping_kernel(
    in_slot_mapping_ptr,
    token_to_req_ptr,
    req_state_idx_ptr,
    host_block_table_ptr,
    host_bt_stride,
    resident_bt_ptr,
    resident_bt_stride,
    out_tail_slot_ptr,
    num_tokens,
    states_per_block: tl.int32,
    TAIL_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Map compressed Host slot_mapping -> GPU Resident Active Tail slot_mapping.

    Each persistent request `state_idx` owns `TAIL_BLOCKS` (2) ring blocks at
    `tail_blk = 1 + state_idx * TAIL_BLOCKS + (logical_page & 1)`.
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < num_tokens
    slot = tl.load(in_slot_mapping_ptr + offs, mask=m, other=-1)
    req = tl.load(token_to_req_ptr + offs, mask=m, other=-1)
    valid = m & (slot >= 0) & (req >= 0)
    state_idx = tl.load(req_state_idx_ptr + tl.where(valid, req, 0), mask=valid, other=-1)
    valid = valid & (state_idx >= 0)

    # Host block ID is slot // states_per_block; lookup its resident tail block
    # directly via resident_bt[state_idx, page] if pre-populated, else derive
    # deterministic ring slot from host_blk % TAIL_BLOCKS.
    host_blk = slot // states_per_block
    rem = slot % states_per_block
    tail_blk = 1 + state_idx * TAIL_BLOCKS + (host_blk & (TAIL_BLOCKS - 1))
    out_slot = tl.where(valid, tail_blk * states_per_block + rem, -1)
    tl.store(out_tail_slot_ptr + offs, out_slot, mask=m)


@triton.jit
def _publish_new_records_kernel(
    scratch_u32_ptr,        # [T, ROW_U32] newly quantized 288B NVFP4 rows on GPU
    host_slot_mapping_ptr,  # [T] int32/int64 compressed host slot (-1 = skip)
    positions_ptr,          # [T] int64 token positions
    token_to_req_ptr,       # [T] int32 batch req index
    req_state_idx_ptr,      # [max_reqs] int32 persistent req state slot
    gpu_slab_u32_ptr,       # [total_gpu_blks, states_per_block, ROW_U32]
    resident_bt_ptr,        # [max_reqs, max_pages] int32
    resident_bt_stride: tl.int64,
    host_ptr_i64: tl.int64, # pinned shared Host RAM [host_rows, ROW_U32]
    num_tokens: tl.int32,
    compress_ratio: tl.int32,
    states_per_block: tl.int32,
    slab_blk_stride_u32: tl.int64,
    max_pages: tl.int32,
    rank: tl.int32,
    world: tl.int32,
    write_host_uva: tl.int32,  # 1 = write 1/world to pinned Host via UVA
    TAIL_BLOCKS: tl.constexpr,
    ROW_U32: tl.constexpr,
    BLOCK_U32: tl.constexpr,
):
    """Publish newly quantized 288 B NVFP4 rows into:
      1) GPU Resident Active Tail (`gpu_slab`) on ALL TP ranks, updating
         `resident_bt[state_idx, logical_page]` and retiring `logical_page - 2`;
      2) Shared pinned Host RAM (`host_cache[host_slot]`) ONLY on the owning
         rank `(host_slot // states_per_block) % world == rank` (1/4 D2H,
         strictly 512B block-aligned, zero cross-GPU false sharing!).
    """
    pid = tl.program_id(0)
    if pid >= num_tokens:
        return
    host_slot = tl.load(host_slot_mapping_ptr + pid).to(tl.int64)
    pos = tl.load(positions_ptr + pid).to(tl.int64)
    if host_slot < 0 or ((pos + 1) % compress_ratio) != 0:
        return

    offs = tl.arange(0, BLOCK_U32)
    mask = offs < ROW_U32
    vals = tl.load(scratch_u32_ptr + pid.to(tl.int64) * ROW_U32 + offs, mask=mask, other=0)

    # 1) Write to GPU Resident Active Tail on ALL ranks (eliminates RAW race!)
    req = tl.load(token_to_req_ptr + pid)
    if req >= 0:
        state_idx = tl.load(req_state_idx_ptr + req)
        if state_idx >= 0:
            cpos = pos // compress_ratio
            logical_page = (cpos // states_per_block).to(tl.int32)
            rem = (cpos % states_per_block).to(tl.int64)
            if logical_page >= 0 and logical_page < max_pages:
                tail_blk = 1 + state_idx * TAIL_BLOCKS + (logical_page & (TAIL_BLOCKS - 1))
                tl.store(
                    gpu_slab_u32_ptr
                    + tail_blk.to(tl.int64) * slab_blk_stride_u32
                    + rem * ROW_U32
                    + offs,
                    vals,
                    mask=mask,
                )
                # Update resident_bt[state_idx, logical_page] = tail_blk & retire page-2
                rb_base = resident_bt_ptr + state_idx.to(tl.int64) * resident_bt_stride
                t0 = tl.arange(0, 1)
                tl.store(rb_base + logical_page + t0, tail_blk)
                if logical_page >= TAIL_BLOCKS:
                    tl.store(rb_base + (logical_page - TAIL_BLOCKS) + t0, 0)

    # 2) Symmetric 1/4 D2H write-through to shared pinned Host RAM
    if write_host_uva != 0:
        host_blk = (host_slot // states_per_block).to(tl.int32)
        if (host_blk % world) == rank:
            host_base = tl.cast(host_ptr_i64, tl.pointer_type(tl.uint32))
            tl.store(
                host_base + host_slot * ROW_U32 + offs,
                vals,
                mask=mask,
                cache_modifier=".cg",
            )


@triton.jit
def _build_scratch_slot_mapping_kernel(
    in_slot_ptr,
    positions_ptr,
    out_slot_ptr,
    num_tokens: tl.int32,
    compress_ratio: tl.int32,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < num_tokens
    s = tl.load(in_slot_ptr + offs, mask=m, other=-1)
    p = tl.load(positions_ptr + offs, mask=m, other=0)
    ok = m & (s >= 0) & (((p + 1) % compress_ratio) == 0)
    tl.store(out_slot_ptr + offs, tl.where(ok, offs, -1), mask=m)


# >>> HOSTKV_DUALNV12_PATCH:kernel BEGIN
import ctypes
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
            tl.store(rb_base + last_page + t0, tail_blk.to(tl.int32))
# <<< HOSTKV_DUALNV12_PATCH:kernel END


@triton.jit
def _compressor_static_ring_slots_kernel(
    token_to_req_ptr,
    req_state_idx_ptr,
    positions_ptr,
    swa_slot_mapping_ptr,
    out_slot_mapping_ptr,
    num_tokens,
    CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Compute CompressorStateCache ring slots using static per-request state
    rows `[max_num_seqs + 1, CAPACITY, 1024]` (row 0 = null block), keeping
    CompressorStateCache outside the HMA block pool.

    Uses `swa_slot_mapping >= 0` (device tensor, -1 for padded tokens) so this
    kernel is 100% safe inside PIECEWISE BreakableCUDAGraph captures where
    `num_actual_tokens` varies across replays.
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < num_tokens
    swa_slot = tl.load(swa_slot_mapping_ptr + offs, mask=m, other=-1)
    active = m & (swa_slot >= 0)
    req = tl.load(token_to_req_ptr + offs, mask=active, other=-1)
    valid = active & (req >= 0)
    state_idx = tl.load(req_state_idx_ptr + tl.where(valid, req, 0), mask=valid, other=-1)
    valid = valid & (state_idx >= 0)
    pos = tl.load(positions_ptr + offs, mask=valid, other=0)
    slot = (state_idx.to(tl.int64) + 1) * CAPACITY + (pos % CAPACITY)
    tl.store(out_slot_mapping_ptr + offs, tl.where(valid, slot, -1), mask=m)


@dataclass(frozen=True)
class SourceLayerSpec:
    layer_id: int
    compress_ratio: int
    block_size: int  # token block size (128)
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

        # Compute page-aligned offsets for each layer tensor inside one /dev/shm file
        offset = 0
        self.cmp_layout: dict[int, tuple[int, int, int]] = {}  # lid -> (off, rows, bytes)
        for sp in specs:
            rows = host_num_blocks * sp.states_per_block
            nbytes = rows * NVFP4_RECORD_BYTES
            self.cmp_layout[sp.layer_id] = (offset, rows, nbytes)
            offset = ((offset + nbytes + 4095) // 4096) * 4096
        self.total_bytes = max(4096, offset)

        # Safety check against MemAvailable on rank 0
        if tp_rank == 0:
            avail = _read_mem_available_bytes()
            # Keep at least 6 GiB headroom for OS + vLLM + LMCache
            min_headroom = 6 * 1024**3
            if avail is not None and self.total_bytes + min_headroom > avail:
                logger.warning(
                    "DSV41 Host KV pool requesting %.2f GiB with %.2f GiB "
                    "MemAvailable; ensure sufficient RAM/swap.",
                    self.total_bytes / 1024**3,
                    avail / 1024**3,
                )

# >>> HOSTKV_DUALNV12_PATCH:numa_pool BEGIN
        shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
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
                dist.barrier(group=tp_group)
# <<< HOSTKV_DUALNV12_PATCH:numa_pool END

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

# >>> HOSTKV_DUALNV12_PATCH:numa_log BEGIN
        if tp_rank == 0:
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
                )
# <<< HOSTKV_DUALNV12_PATCH:numa_log END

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
# >>> HOSTKV_DUALNV12_PATCH:close_pool BEGIN
        if (
            getattr(self, "is_shm_owner", self.tp_rank == 0)
            and getattr(self, "shm_path", "")
            and os.path.exists(self.shm_path)
        ):
# <<< HOSTKV_DUALNV12_PATCH:close_pool END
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
        self.host_cache = host_cache  # [host_rows, 288] pinned CPU uint8
        self.max_num_reqs = max_num_reqs
        self.max_num_pages = max_num_pages
        self.max_decode_tokens = max_decode_tokens
        self.topk = topk
        self.device = device
        self.two_tier = hi_tier_max_reqs > 0 and hi_hot_slots_per_req > spec.hot_slots_per_req
        self.hi_tier_max_reqs = hi_tier_max_reqs if self.two_tier else 0
        self.hi_hot_size = hi_hot_slots_per_req if self.two_tier else 0

        blk_sz = spec.states_per_block
        assert spec.hot_slots_per_req % blk_sz == 0
        self.hot_blks_per_req = spec.hot_slots_per_req // blk_sz
        self.hi_hot_blks_per_req = (
            self.hi_hot_size // blk_sz if self.two_tier else 0
        )
        self.num_tail_blocks = max_num_reqs * ACTIVE_TAIL_BLOCKS
        if self.two_tier:
            assert self.hi_hot_size % blk_sz == 0
            self.num_hot_blocks = max(
                max_num_reqs * self.hot_blks_per_req,
                self.hi_tier_max_reqs * self.hi_hot_blks_per_req,
            )
        else:
            self.num_hot_blocks = max_num_reqs * self.hot_blks_per_req
        total_gpu_blocks = 1 + self.num_tail_blocks + self.num_hot_blocks

        # Unified GPU slab: block 0 = null, [1..tail] = Resident Tail,
        # [1+tail..end] = Hot-Buffer (shared across Tier-A <=32 & Tier-B >32).
        self.gpu_slab = torch.zeros(
            (total_gpu_blocks, blk_sz, NVFP4_RECORD_BYTES),
            dtype=torch.uint8,
            device=device,
        )

        # Static hot block table per persistent state_idx:
        # state_idx s -> blocks [1 + num_tail_blocks + s*hot_blks_per_req ..)
        hot_base = 1 + self.num_tail_blocks
        self.hot_bt_static = (
            torch.arange(
                hot_base,
                hot_base + max_num_reqs * self.hot_blks_per_req,
                dtype=torch.int32,
                device=device,
            )
            .view(max_num_reqs, self.hot_blks_per_req)
            .contiguous()
        )
        # Per-step batch-indexed view updated from idx_mapping
        self.hot_bt_batch = self.hot_bt_static.clone()

        # Per-request resident active-tail block table: 0 = host-only,
        # >0 = block ID inside gpu_slab's Resident Tail region.
        self.resident_bt = torch.zeros(
            (max_num_reqs, max_num_pages), dtype=torch.int32, device=device
        )

        # Host block ID currently stored in each resident tail ring slot
        # (CPU-side tracker for whole-block seal D2H flushes).
        self.tail_host_block_ids = [
            [-1] * ACTIVE_TAIL_BLOCKS for _ in range(max_num_reqs)
        ]

        # Residency / LRU tables for hisparse_resolve_residency
        self.hot_size = spec.hot_slots_per_req
        self.dgi = torch.full(
            (max_num_reqs, self.hot_size), -1, dtype=torch.int32, device=device
        )
        self.lru = (
            torch.arange(self.hot_size, dtype=torch.int16, device=device)
            .unsqueeze(0)
            .expand(max_num_reqs, -1)
            .contiguous()
        )

        # Optional Tier-A (<=32 reqs, 4096 hot slots/req) metadata sharing the
        # exact same gpu_slab Hot-Buffer (only ~0.9 MiB/layer metadata!).
        if self.two_tier:
            self.hot_bt_hi = (
                torch.arange(
                    hot_base,
                    hot_base + self.hi_tier_max_reqs * self.hi_hot_blks_per_req,
                    dtype=torch.int32,
                    device=device,
                )
                .view(self.hi_tier_max_reqs, self.hi_hot_blks_per_req)
                .contiguous()
            )
            self.dgi_hi = torch.full(
                (self.hi_tier_max_reqs, self.hi_hot_size),
                -1,
                dtype=torch.int32,
                device=device,
            )
            self.lru_hi = (
                torch.arange(self.hi_hot_size, dtype=torch.int16, device=device)
                .unsqueeze(0)
                .expand(self.hi_tier_max_reqs, -1)
                .contiguous()
            )
            self.resident_bt_hi = torch.zeros(
                (self.hi_tier_max_reqs, max_num_pages),
                dtype=torch.int32,
                device=device,
            )
        else:
            self.hot_bt_hi = None
            self.dgi_hi = None
            self.lru_hi = None
            self.resident_bt_hi = None

        # Static per-step decode workspace (FULL CUDA Graph safe)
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
        self.stats = torch.zeros((2,), dtype=torch.uint64, device=device)
        self.num_valid_rows_buf = torch.zeros((1,), dtype=torch.int32, device=device)

    def reset_request(self, state_idx: int) -> None:
        if 0 <= state_idx < self.max_num_reqs:
            self.dgi[state_idx].fill_(-1)
            self.lru[state_idx].copy_(
                torch.arange(self.hot_size, dtype=torch.int16, device=self.device)
            )
            self.resident_bt[state_idx].zero_()
            self.tail_host_block_ids[state_idx] = [-1] * ACTIVE_TAIL_BLOCKS

    def reset_hi_slot(self, hi_slot: int) -> None:
        if self.two_tier and 0 <= hi_slot < self.hi_tier_max_reqs:
            assert self.dgi_hi is not None and self.lru_hi is not None
            self.dgi_hi[hi_slot].fill_(-1)
            self.lru_hi[hi_slot].copy_(
                torch.arange(self.hi_hot_size, dtype=torch.int16, device=self.device)
            )

    def reset_all_hot_state(self) -> None:
        self.dgi.fill_(-1)
        self.lru.copy_(
            torch.arange(self.hot_size, dtype=torch.int16, device=self.device)
            .unsqueeze(0)
            .expand(self.max_num_reqs, -1)
        )
        if self.two_tier:
            assert self.dgi_hi is not None and self.lru_hi is not None
            self.dgi_hi.fill_(-1)
            self.lru_hi.copy_(
                torch.arange(self.hi_hot_size, dtype=torch.int16, device=self.device)
                .unsqueeze(0)
                .expand(self.hi_tier_max_reqs, -1)
            )
        self.stats.zero_()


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

        # 1) 1x Shared Pinned Host RAM pool across TP ranks
        self.host_pool = SharedHostKVPool(
            specs=specs,
            host_num_blocks=host_num_blocks,
            tp_group=tp_cpu_group if tp_cpu_group is not None else tp_group,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )

        # 2) Per-source-layer GPU unified slabs & residency state
        #    2-Tier Hot-Buffer Pool when max_num_reqs > 32 and per-req hot_slots
        #    is smaller than max_decode_query_len * topk (e.g. c=128 with 1024
        #    slots/req): Tier A (<=32 reqs) gets 4096 slots/req (full q=1..6),
        #    Tier B (>32 reqs) gets 1024 slots/req (q=1..2), sharing the EXACT
        #    same 144 MiB gpu_slab Hot-Buffer!
        hi_tier_max = _env_int("VLLM_DSV41_HOT_HI_TIER_MAX_REQS", 32)
        hi_hot_slots = _env_int("VLLM_DSV41_HOT_HI_SLOTS", 4096)
        min_full_q_slots = max_decode_query_len * topk
        if hi_hot_slots < min_full_q_slots:
            hi_hot_slots = ((min_full_q_slots + 1023) // 1024) * 1024
        self.two_tier = (
            max_num_reqs > hi_tier_max
            and any(sp.hot_slots_per_req < hi_hot_slots for sp in specs)
        )
        self.hi_tier_max_reqs = hi_tier_max if self.two_tier else 0
        self.hi_hot_slots = hi_hot_slots if self.two_tier else 0
        self._active_tier: str = "hi" if self.two_tier else "lo"

        block_size = specs[0].block_size
        max_num_pages = (max_model_len + block_size - 1) // block_size + 2
        self.layers: dict[int, SourceLayerOffloadState] = {}
        shared_hot_bt_by_blks: dict[int, torch.Tensor] = {}
        shared_hot_bt_hi_by_blks: dict[int, torch.Tensor] = {}
        for sp in specs:
            st = SourceLayerOffloadState(
                spec=sp,
                host_cache=self.host_pool.cmp_caches[sp.layer_id],
                max_num_reqs=max_num_reqs,
                max_num_pages=max_num_pages,
                max_decode_tokens=max_decode_tokens,
                topk=topk,
                device=device,
                hi_tier_max_reqs=self.hi_tier_max_reqs,
                hi_hot_slots_per_req=self.hi_hot_slots,
            )
            # Share hot_bt_batch across layers with identical hot_blks_per_req
            # (e.g. L2/L8/L14 all cr=2 -> 1 table; L20 cr=1 -> 1 table).
            if st.hot_blks_per_req in shared_hot_bt_by_blks:
                st.hot_bt_batch = shared_hot_bt_by_blks[st.hot_blks_per_req]
            else:
                shared_hot_bt_by_blks[st.hot_blks_per_req] = st.hot_bt_batch
            if st.two_tier and st.hot_bt_hi is not None:
                if st.hi_hot_blks_per_req in shared_hot_bt_hi_by_blks:
                    st.hot_bt_hi = shared_hot_bt_hi_by_blks[st.hi_hot_blks_per_req]
                else:
                    shared_hot_bt_hi_by_blks[st.hi_hot_blks_per_req] = st.hot_bt_hi
            self.layers[sp.layer_id] = st
        self._hot_bt_groups: list[tuple[int, torch.Tensor]] = sorted(
            shared_hot_bt_by_blks.items()
        )
        self._hot_bt_hi_groups: list[tuple[int, torch.Tensor]] = sorted(
            shared_hot_bt_hi_by_blks.items()
        )
        self._hot_base = 1 + max_num_reqs * ACTIVE_TAIL_BLOCKS
        self._max_r_pad = triton.next_power_of_2(max(1, max_num_reqs))
        self._hi_max_r_pad = triton.next_power_of_2(max(1, self.hi_tier_max_reqs or 1))
        if self.two_tier:
            # Initialize hi_state_indices to 0..hi_tier_max-1 for CUDA Graph capture
            self.hi_state_indices: torch.Tensor | None = torch.arange(
                self.hi_tier_max_reqs, dtype=torch.int32, device=device
            )
            self._hi_idx_cpu = torch.full(
                (self.hi_tier_max_reqs,), -1, dtype=torch.int32, pin_memory=True
            )
            self._req_to_hi_slot: dict[str, int] = {}
            self._free_hi_slots: list[int] = list(
                range(self.hi_tier_max_reqs - 1, -1, -1)
            )
            self._prev_hi_slots: tuple[int, ...] = ()
        else:
            self.hi_state_indices = None
            self._hi_idx_cpu = None
            self._req_to_hi_slot = {}
            self._free_hi_slots = []
            self._prev_hi_slots = ()

        # 3) Dedicated streams & events (FULL CUDA Graph fork/join safe)
        self.copy_stream = torch.cuda.Stream(device=device)
        self.dma_stream = torch.cuda.Stream(device=device)
        self._topk_ready_event = torch.cuda.Event()
        self._fetch_done_event = torch.cuda.Event()

        # 5) Static per-step request_state_indices (padded with -1 for FULL CG)
        self.request_state_indices = torch.full(
            (max_num_reqs,), -1, dtype=torch.int32, device=device
        )
        self.max_num_pages = max_num_pages

        # Pre-allocated scratch for static CompressorStateCache ring slot_mapping
        self._comp_slot_buf = torch.empty(
            (max(max_decode_tokens, 4096),), dtype=torch.int64, device=device
        )
        # Shared prefill sparse staging slab (grows on demand, never pollutes decode hot)
        self._prefill_staging_rows = 0
        self._prefill_staging: torch.Tensor | None = None

# >>> HOSTKV_DUALNV12_PATCH:init BEGIN
        self._barrier_16b = torch.zeros((16,), dtype=torch.uint8, device=device)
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
                # >>> HOSTKV_V092_PATCH:staging_cap v1 BEGIN
                _nv12_stg_mb = max(16, min(256, _raw_stg_mb))
                # <<< HOSTKV_V092_PATCH:staging_cap v1 END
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

            # >>> HOSTKV_V092_PATCH:staging_ipc_local v1 BEGIN
            _local: dict[str, Any] = {
                "slabs": {},
                "sync_dec": _sync_dec_h,
                "sync_pre": _sync_pre_h,
                "staging": (
                    _get_handle(self._prefill_staging.data_ptr(), "staging")
                    if getattr(self, "_prefill_staging", None) is not None
                    else None
                ),
                "staging_rows": int(getattr(self, "_prefill_staging_rows", 0) or (self._prefill_staging.shape[0] if getattr(self, "_prefill_staging", None) is not None else 0)),
            }
            # <<< HOSTKV_V092_PATCH:staging_ipc_local v1 END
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
            # >>> HOSTKV_V092_PATCH:staging_ipc_check v1 BEGIN
            if _prefill_ok and _peer.get("staging_rows") not in (None, _local["staging_rows"]):
                logger.warning(
                    "HostKV NV12 IPC staging_rows mismatch "
                    "(rank=%d local=%s peer=%s); failing closed",
                    int(getattr(self, "tp_rank", -1)),
                    _local["staging_rows"],
                    _peer.get("staging_rows"),
                )
                _prefill_ok = False
            _agree: list[Any] = [None] * 4
            # <<< HOSTKV_V092_PATCH:staging_ipc_check v1 END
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
                    pass
# <<< HOSTKV_DUALNV12_PATCH:init END

    def on_add_request(self, state_idx: int) -> None:
        for st in self.layers.values():
            st.reset_request(state_idx)

    def reset_capture_state(self) -> None:
        for st in self.layers.values():
            st.reset_all_hot_state()
        if self.two_tier and self.hi_state_indices is not None:
            self.hi_state_indices.copy_(
                torch.arange(
                    self.hi_tier_max_reqs, dtype=torch.int32, device=self.device
                )
            )
            self._req_to_hi_slot.clear()
            self._free_hi_slots = list(range(self.hi_tier_max_reqs - 1, -1, -1))
            self._prev_hi_slots = ()
            self._active_tier = "hi"

    def prepare_step(
        self,
        idx_mapping: torch.Tensor,
        num_reqs: int,
        req_ids: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        """Update static per-step request_state_indices & shared hot_bt_batch
        in 1 fused single-CTA Triton kernel (~8 us, zero allocations)."""
# >>> HOSTKV_DUALNV12_PATCH:prepare_err_check BEGIN
        if torch.cuda.is_current_stream_capturing():
            return
        self._check_nv12_sync_errors()
        n = min(max(num_reqs, 0), self.max_num_reqs)
# <<< HOSTKV_DUALNV12_PATCH:prepare_err_check END
        if n == 0:
            self.request_state_indices.fill_(-1)
            if self.two_tier and self.hi_state_indices is not None:
                self.hi_state_indices.fill_(-1)
            return
        blks_a, bt_a = self._hot_bt_groups[0]
        has_b = len(self._hot_bt_groups) > 1
        blks_b, bt_b = self._hot_bt_groups[1] if has_b else (1, bt_a)
        _prepare_step_offload_kernel[(1,)](
            idx_mapping,
            self.request_state_indices,
            bt_a,
            bt_b,
            n,
            self.max_num_reqs,
            self._hot_base,
            blks_a=blks_a,
            blks_a_pad=triton.next_power_of_2(blks_a),
            blks_b=blks_b,
            blks_b_pad=triton.next_power_of_2(blks_b),
            HAS_B=has_b,
            MAX_R=self._max_r_pad,
            num_warps=4,
        )
        # Fallback if >2 distinct hot_blks_per_req groups ever configured
        for blks_extra, bt_extra in self._hot_bt_groups[2:]:
            idx32 = self.request_state_indices[:n].clamp(0, self.max_num_reqs - 1)
            cols = torch.arange(blks_extra, dtype=torch.int32, device=self.device)
            bt_extra[:n].copy_(
                self._hot_base + idx32.unsqueeze(1) * blks_extra + cols.unsqueeze(0),
                non_blocking=True,
            )

        # 2-Tier Hot-Buffer Pool maintenance (zero GPU->CPU sync!)
        if self.two_tier and self.hi_state_indices is not None:
            want_tier = "hi" if n <= self.hi_tier_max_reqs else "lo"
            if want_tier != self._active_tier:
                # Tier A and Tier B share the exact same gpu_slab Hot-Buffer
                # blocks: invalidate residency tags cleanly on regime crossing.
                for st in self.layers.values():
                    if want_tier == "hi" and st.dgi_hi is not None:
                        st.dgi_hi.fill_(-1)
                    else:
                        st.dgi.fill_(-1)
                if want_tier == "lo":
                    self._req_to_hi_slot.clear()
                    self._free_hi_slots = list(
                        range(self.hi_tier_max_reqs - 1, -1, -1)
                    )
                    self._prev_hi_slots = ()
                self._active_tier = want_tier
            if want_tier == "hi":
                if req_ids is not None and len(req_ids) >= n:
                    act_rids = req_ids[:n]
                    act_set = set(act_rids)
                    for old_rid in list(self._req_to_hi_slot):
                        if old_rid not in act_set:
                            self._free_hi_slots.append(
                                self._req_to_hi_slot.pop(old_rid)
                            )
                    slots_list: list[int] = []
                    for rid in act_rids:
                        s = self._req_to_hi_slot.get(rid)
                        if s is None:
                            s = self._free_hi_slots.pop()
                            self._req_to_hi_slot[rid] = s
                            for st in self.layers.values():
                                st.reset_hi_slot(s)
                        slots_list.append(s)
                    slots_tuple = tuple(slots_list)
                else:
                    slots_tuple = tuple(range(n))
                if slots_tuple != self._prev_hi_slots:
                    assert self._hi_idx_cpu is not None
                    self._hi_idx_cpu.fill_(-1)
                    for i_r, s_val in enumerate(slots_tuple):
                        self._hi_idx_cpu[i_r] = s_val
                    self.hi_state_indices.copy_(self._hi_idx_cpu, non_blocking=True)
                    hi_blks_a, hi_bt_a = self._hot_bt_hi_groups[0]
                    hi_has_b = len(self._hot_bt_hi_groups) > 1
                    hi_blks_b, hi_bt_b = (
                        self._hot_bt_hi_groups[1] if hi_has_b else (1, hi_bt_a)
                    )
                    _prepare_step_offload_kernel[(1,)](
                        self.hi_state_indices,
                        self.hi_state_indices,
                        hi_bt_a,
                        hi_bt_b,
                        n,
                        self.hi_tier_max_reqs,
                        self._hot_base,
                        blks_a=hi_blks_a,
                        blks_a_pad=triton.next_power_of_2(hi_blks_a),
                        blks_b=hi_blks_b,
                        blks_b_pad=triton.next_power_of_2(hi_blks_b),
                        HAS_B=hi_has_b,
                        MAX_R=self._hi_max_r_pad,
                        num_warps=4,
                    )
                    self._prev_hi_slots = slots_tuple

        if (
            self.tp_rank == 0
            and os.environ.get("VLLM_DSV41_HOST_KV_STATS_LOG", "0") == "1"
        ):
            _sc = getattr(self, "_stats_log_step", 0) + 1
            self._stats_log_step = _sc
            if _sc % 500 == 0:
                parts = []
                for _lid in sorted(self.layers):
                    _st_arr = self.layers[_lid].stats.tolist()
                    _h, _m = int(_st_arr[0]), int(_st_arr[1])
                    _tot = _h + _m
                    _pct = (100.0 * _h / _tot) if _tot > 0 else 0.0
                    parts.append(f"L{_lid}:{_h}/{_tot}({_pct:.1f}%)")
                logger.info(
                    "DSV41 HostKV stats (step=%d, n_reqs=%d): %s",
                    _sc, n, " ".join(parts),
                )

    def compute_compressor_static_ring_slots(
        self,
        token_to_req_indices: torch.Tensor,
        positions: torch.Tensor,
        swa_slot_mapping: torch.Tensor,
        capacity: int,
    ) -> torch.Tensor:
        """Compute CompressorStateCache ring slots using static per-request rows
        (outside the HMA block pool)."""
        num_tokens = positions.numel()
        if num_tokens > self._comp_slot_buf.numel():
            self._comp_slot_buf = torch.empty(
                (num_tokens,), dtype=torch.int64, device=self.device
            )
        out = self._comp_slot_buf[:num_tokens]
        _compressor_static_ring_slots_kernel[(triton.cdiv(num_tokens, 256),)](
            token_to_req_indices,
            self.request_state_indices,
            positions,
            swa_slot_mapping,
            out,
            num_tokens,
            CAPACITY=capacity,
            BLOCK=256,
        )
        return out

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
        """Fused 1-kernel CuTe DSL NVFP4 quantization + publish into:
          1) GPU Resident Active Tail (`gpu_slab`) for decode tokens on ALL ranks;
          2) Shared pinned Host RAM via symmetric 1/4 D2H (`host_blk % world == rank`).
        For prefill requests, prefill tokens write ONLY to 1/4 Host RAM (avoiding
        any inter-CTA race on the 2-slot active-tail ring across multi-page prefill
        chunks), then after the host visibility barrier each prefill request copies
        ONLY its final page from Host RAM into its clean active-tail slot (~4 us).
        """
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
# >>> HOSTKV_DUALNV12_PATCH:publish BEGIN
        _hk_pool = getattr(self, "host_pool", None)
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
                    )
# <<< HOSTKV_DUALNV12_PATCH:publish END

    def flush_block_d2h(
        self,
        layer_id: int,
        tail_block_ids: list[int],
        host_block_ids: list[int],
    ) -> None:
        """Asynchronously flush completed whole blocks to shared Host RAM via
        symmetric 1/4 D2H (`host_block_id % tp_size == tp_rank`, 512B aligned)."""
# >>> HOSTKV_DUALNV12_PATCH:flush BEGIN
        st = self.layers[layer_id]
        _hk_pool = getattr(self, "host_pool", None)
        w_world = getattr(_hk_pool, "write_world", self.tp_size)
        w_rank = getattr(_hk_pool, "write_rank", self.tp_rank)
        pairs = [
            (tb, hb)
            for tb, hb in zip(tail_block_ids, host_block_ids)
            if hb >= 0 and tb > 0 and (hb % w_world == w_rank)
        ]
# <<< HOSTKV_DUALNV12_PATCH:flush END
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
        """Resolve residency + adaptively fetch missed 288 B NVFP4 rows for
        decode tokens. 100% FULL CUDA-Graph safe.

        Returns:
            (gpu_slab, hot_indices [T, topk], valid_counts [T])
            directly consumable by unmodified `sparse_mla(...)`.
        """
        st = self.layers[layer_id]
        T, topk = local_topk.shape
        assert topk == self.topk
        assert T <= st.max_decode_tokens

        source_bt = gpu_indexer_block_table
        hot_indices = st.hot_indices[:T]
        valid_counts = st.valid_counts[:T]
        swap_h = st.swap_h[:T]
        swap_d = st.swap_d[:T]
        swap_c = st.swap_c[:T]
        blk_sz = st.spec.states_per_block

        if isinstance(num_valid_rows, torch.Tensor):
            nvalid_t = num_valid_rows
        elif isinstance(num_valid_rows, int) and num_valid_rows < T:
            if not torch.cuda.is_current_stream_capturing():
                st.num_valid_rows_buf.fill_(num_valid_rows)
            nvalid_t = st.num_valid_rows_buf
        else:
            # All T rows are valid (padding rows already carry state_row == -1).
            nvalid_t = None

        is_capturing = torch.cuda.is_current_stream_capturing()
        if self.two_tier:
            if is_capturing:
                use_hi = num_reqs is not None and num_reqs <= self.hi_tier_max_reqs
            else:
                # Outside capture, stay strictly synchronized with prepare_step()
                # (handles mixed prefill+decode steps where num_decodes<=32 but
                # total num_reqs>32 cleanly via Tier B).
                use_hi = self._active_tier == "hi" and (
                    num_reqs is None or num_reqs <= self.hi_tier_max_reqs
                )
        else:
            use_hi = False
        if use_hi:
            assert (
                st.hot_bt_hi is not None
                and st.dgi_hi is not None
                and st.lru_hi is not None
                and st.resident_bt_hi is not None
                and self.hi_state_indices is not None
            )
            n_sync = (
                min(num_reqs, self.hi_tier_max_reqs)
                if num_reqs is not None and num_reqs > 0
                else self.hi_tier_max_reqs
            )
            if use_resident_tail:
                _sync_resident_bt_hi_kernel[(n_sync,)](
                    st.resident_bt,
                    st.resident_bt_hi,
                    self.request_state_indices,
                    self.hi_state_indices,
                    n_sync,
                    st.max_num_pages,
                    BLOCK_P=256,
                    num_warps=4,
                )
            hot_bt_use = st.hot_bt_hi
            source_bt_use = source_bt[: self.hi_tier_max_reqs]
            dgi_use = st.dgi_hi
            lru_use = st.lru_hi
            state_idx_use = self.hi_state_indices
            hot_size_use = st.hi_hot_size
            max_union_use = min(hot_size_use, self.max_decode_query_len * topk)
            resident_bt = st.resident_bt_hi if use_resident_tail else None
        else:
            # Safety fallback for an eager high-concurrency batch where ANY
            # single request's speculative width exceeds Tier-B hot_size // topk
            # (never traps in hisparse_resolve_residency!).
            # By pigeonhole, if T - num_reqs + 1 <= max_q_tier_b (always true
            # for uniform K=0 decode where T == num_reqs), no request can exceed
            # max_q_tier_b -> zero GPU-CPU sync on the steady-state fast path.
            max_q_tier_b = max(1, st.hot_size // topk)
            tier_b_overflow = False
            if not is_capturing:
                n_check = (
                    num_valid_rows
                    if isinstance(num_valid_rows, int) and 0 <= num_valid_rows < T
                    else T
                )
                if num_reqs is not None and num_reqs > 0:
                    if n_check > num_reqs * max_q_tier_b:
                        tier_b_overflow = True
                    elif n_check - num_reqs + 1 > max_q_tier_b:
                        rids_chk = req_ids[:n_check]
                        valid_rids = rids_chk[rids_chk >= 0]
                        if valid_rids.numel() > 0:
                            max_q_actual = int(
                                torch.bincount(valid_rids.to(torch.int64)).max().item()
                            )
                            tier_b_overflow = max_q_actual > max_q_tier_b
                elif n_check > max_q_tier_b:
                    rids_chk = req_ids[:n_check]
                    valid_rids = rids_chk[rids_chk >= 0]
                    if valid_rids.numel() > 0:
                        max_q_actual = int(
                            torch.bincount(valid_rids.to(torch.int64)).max().item()
                        )
                        tier_b_overflow = max_q_actual > max_q_tier_b
            if tier_b_overflow:
                from vllm.models.deepseek_v41.common.ops import (
                    compute_global_topk_indices_and_lens,
                )

                valid_mask_t = req_ids >= 0
                if isinstance(num_valid_rows, int) and 0 <= num_valid_rows < T:
                    valid_mask_t = valid_mask_t.clone()
                    valid_mask_t[num_valid_rows:] = False
                g_idx, g_lens = compute_global_topk_indices_and_lens(
                    local_topk, req_ids, source_bt, blk_sz, valid_mask_t
                )
# >>> HOSTKV_DUALNV12_PATCH:decode_tier_b_oneshot BEGIN
                return self.resolve_and_fetch_prefill(
                    layer_id, g_idx, g_lens, distributed=True, force_oneshot=True
                )
# <<< HOSTKV_DUALNV12_PATCH:decode_tier_b_oneshot END
            hot_bt_use = st.hot_bt_batch
            source_bt_use = source_bt
            dgi_use = st.dgi
            lru_use = st.lru
            state_idx_use = self.request_state_indices
            hot_size_use = st.hot_size
            max_union_use = min(hot_size_use, self.max_decode_query_len * topk)
            resident_bt = st.resident_bt if use_resident_tail else None

        # Execute directly on the active compute stream (avoids 16 CUDA Event
        # fork/join round-trips per step when there is no cross-stream overlap).
        # 1. Compiled SM80 residency & LRU resolution (cr=1/2 via blk_sz)
        torch.ops._C_cache_ops.hisparse_resolve_residency(
            st.host_cache,
            st.gpu_slab,
            hot_bt_use,
            local_topk,
            hot_indices,
            dgi_use,
            lru_use,
            state_idx_use,
            hot_size_use,
            max_union_use,
            st.stats,
            None,
            0,
            req_ids,
            source_bt_use,
            blk_sz,
            valid_counts,
            swap_h,
            swap_d,
            swap_c,
            resident_bt,
            blk_sz,
            nvalid_t,
        )

# >>> HOSTKV_DUALNV12_PATCH:decode_gather BEGIN
        _hk_lib = getattr(self, "_hostkv_lib", None)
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
            )
# <<< HOSTKV_DUALNV12_PATCH:decode_gather END

        return st.gpu_slab, hot_indices, valid_counts

# >>> HOSTKV_DUALNV12_PATCH:prefill_sig BEGIN
    def resolve_and_fetch_prefill(
        self,
        layer_id: int,
        global_host_indices: torch.Tensor,
        compressed_lens: torch.Tensor,
        distributed: bool = True,
        force_oneshot: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
# <<< HOSTKV_DUALNV12_PATCH:prefill_sig END
        """Sparse prefill gather: deduplicate the Top-512 host rows selected by
        the prefill indexer and fetch ONLY those unique rows into a temporary
        GPU staging slab (never touches decode Hot-Buffer, never stages full
        context!).

        Args:
            global_host_indices: [T_prefill, topk] int32 global host row IDs
                (negative = padded/invalid), as returned by
                `compute_global_topk_indices_and_lens`.
            compressed_lens: [T_prefill] int32 valid key counts.
            distributed: If True and TP>1 with large unique count, use
                symmetric 1/4 H2D + AllGather. Pass False from row-sharded
                prefill (`forward_mqa_row_sharded`) where each rank has a
                different query shard and naturally pulls only its 1/4 share.

        Returns:
            (staging_slab [num_blks, blk_sz, 288], remapped_indices [T_prefill, topk],
             compressed_lens)
        """
        st = self.layers[layer_id]
        blk_sz = st.spec.states_per_block
        T, topk = global_host_indices.shape

# >>> HOSTKV_DUALNV12_PATCH:prefill_ag BEGIN
        self._check_nv12_sync_errors()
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
        return staging_slab, remapped.view(T, topk), compressed_lens
# <<< HOSTKV_DUALNV12_PATCH:prefill_ag END

# >>> HOSTKV_DUALNV12_PATCH:close_mgr BEGIN
    def close(self) -> None:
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
        self.host_pool.close()
# <<< HOSTKV_DUALNV12_PATCH:close_mgr END


# ---------------------------------------------------------------------------
# Process-local singleton registry (wired from attention/indexer/model_state)
# ---------------------------------------------------------------------------

_REGISTERED_SOURCE_SPECS: dict[int, SourceLayerSpec] = {}
_MANAGER: DSV41HostKVOffloadManager | None = None


def register_source_layer_spec(
    layer_id: int,
    compress_ratio: int,
    block_size: int,
) -> SourceLayerSpec:
    default_hot = (
        _env_int("VLLM_DSV41_HOT_SLOTS_CR2", 4096)
        if compress_ratio > 1
        else _env_int("VLLM_DSV41_HOT_SLOTS_CR1", 4096)
    )
    sp = SourceLayerSpec(
        layer_id=layer_id,
        compress_ratio=compress_ratio,
        block_size=block_size,
        hot_slots_per_req=default_hot,
    )
    _REGISTERED_SOURCE_SPECS[layer_id] = sp
    return sp


def _resolve_hot_slots_for_reqs(compress_ratio: int, max_reqs: int) -> int:
    env_name = "VLLM_DSV41_HOT_SLOTS_CR2" if compress_ratio > 1 else "VLLM_DSV41_HOT_SLOTS_CR1"
    raw = os.environ.get(env_name)
    if raw is not None and raw.strip() != "":
        return int(raw)
    # 2-Tier Pool: for max_num_seqs > 32, default Tier-B to 1024 slots/req
    # (Tier-A <=32 automatically gets 4096 slots/req sharing the same 144 MiB slab!).
    return 1024 if max_reqs > 32 else 4096


def estimate_host_kv_offload_gpu_bytes(vllm_config: Any) -> int:
    """Exact GPU HBM reserve for Host KV Offload static buffers (Hot-Buffer,
    Resident Active Tail, residency/LRU tables, and prefill sparse staging
    headroom).

    Deducted automatically in `GPUWorker.determine_available_memory` so
    neither `--kv-cache-memory` nor `--gpu-memory-utilization` can over-commit
    VRAM or OOM under full concurrency + 1M prefill.
    """
    if not host_kv_offload_enabled() or not _REGISTERED_SOURCE_SPECS:
        return 0
    max_reqs = vllm_config.scheduler_config.max_num_seqs
    max_model_len = vllm_config.model_config.max_model_len
    blk_tok = _env_int("VLLM_DSV41_OFFLOAD_INDEXER_BLOCK_SIZE", 1024)
    max_pages = (max_model_len + blk_tok - 1) // blk_tok + 2
    hi_tier_max = _env_int("VLLM_DSV41_HOT_HI_TIER_MAX_REQS", 32)
    hi_hot_slots = _env_int("VLLM_DSV41_HOT_HI_SLOTS", 4096)

    total = 0
    for sp in _REGISTERED_SOURCE_SPECS.values():
        states_per_blk = blk_tok // sp.compress_ratio
        lo_hot = _resolve_hot_slots_for_reqs(sp.compress_ratio, max_reqs)
        two_tier = max_reqs > hi_tier_max and lo_hot < hi_hot_slots
        total_hot_slots = (
            max(max_reqs * lo_hot, hi_tier_max * hi_hot_slots)
            if two_tier
            else max_reqs * lo_hot
        )
        # Hot-Buffer + Resident Tail (2 blks/req) + null block
        hot_bytes = total_hot_slots * NVFP4_RECORD_BYTES
        tail_bytes = (1 + max_reqs * ACTIVE_TAIL_BLOCKS) * states_per_blk * NVFP4_RECORD_BYTES
        # resident_bt + dgi (int32) + lru (int16) + optional Tier-A meta + swap workspace
        meta_bytes = (
            max_reqs * max_pages * 4
            + max_reqs * lo_hot * 6
            + (hi_tier_max * max_pages * 4 + hi_tier_max * hi_hot_slots * 6 if two_tier else 0)
            + 2 * 1024 * 1024
        )
        total += hot_bytes + tail_bytes + meta_bytes

    # Reserve 48 MiB for peak sparse prefill staging buffer
    # >>> HOSTKV_V092_PATCH:staging_reserve v1 BEGIN
    try:
        _est_stg_mb = int(
            os.environ.get("VLLM_DSV41_HOST_KV_NV12_STAGING_MB", "48").strip()
        )
    except Exception:
        _est_stg_mb = 48
    _est_stg_mb = max(16, min(256, _est_stg_mb))
    total += _est_stg_mb * 1024 * 1024
    # <<< HOSTKV_V092_PATCH:staging_reserve v1 END
    return total


def get_host_kv_offload_manager() -> DSV41HostKVOffloadManager | None:
    return _MANAGER


def ensure_host_kv_offload_manager(
    *,
    num_gpu_blocks: int,
    block_size: int | None = None,
    vllm_config: Any,
    device: torch.device,
) -> DSV41HostKVOffloadManager | None:
    """Lazily construct the singleton manager once vLLM binds the GPU Indexer K
    cache (so exact `num_gpu_blocks` and resolved `block_size` are known)."""
    global _MANAGER
    if not host_kv_offload_enabled():
        return None
    if _MANAGER is not None:
        return _MANAGER
    if not _REGISTERED_SOURCE_SPECS:
        return None

    from vllm.distributed import get_tp_group

    max_num_reqs = vllm_config.scheduler_config.max_num_seqs
    specs = []
    for k in sorted(_REGISTERED_SOURCE_SPECS):
        sp = _REGISTERED_SOURCE_SPECS[k]
        resolved_blk = block_size if block_size is not None else sp.block_size
        resolved_hot = _resolve_hot_slots_for_reqs(sp.compress_ratio, max_num_reqs)
        if sp.block_size != resolved_blk or sp.hot_slots_per_req != resolved_hot:
            sp = SourceLayerSpec(
                layer_id=sp.layer_id,
                compress_ratio=sp.compress_ratio,
                block_size=resolved_blk,
                hot_slots_per_req=resolved_hot,
            )
            _REGISTERED_SOURCE_SPECS[k] = sp
        specs.append(sp)
    host_gb = _env_float("VLLM_DSV41_HOST_KV_GB", 0.0)
    bytes_per_block = sum(sp.cmp_block_bytes for sp in specs)
    if host_gb > 0.0:
        host_num_blocks = max(
            num_gpu_blocks, int((host_gb * (1024**3)) // bytes_per_block)
        )
    else:
        host_num_blocks = num_gpu_blocks

    max_model_len = vllm_config.model_config.max_model_len
    spec_cfg = vllm_config.speculative_config
    num_spec = spec_cfg.num_speculative_tokens if spec_cfg else 0
    max_decode_qlen = num_spec + 1
    max_decode_tokens = max(
        max_num_reqs * max_decode_qlen,
        vllm_config.compilation_config.max_cudagraph_capture_size or 192,
    )
    topk = getattr(vllm_config.model_config.hf_text_config, "index_topk", 512)

    try:
        tp = get_tp_group()
        tp_group = tp.device_group
        tp_cpu_group = tp.cpu_group
        tp_rank = tp.rank_in_group
        tp_size = tp.world_size
    except Exception:
        tp_group = tp_cpu_group = None
        tp_rank, tp_size = 0, 1

    _MANAGER = DSV41HostKVOffloadManager(
        specs=specs,
        host_num_blocks=host_num_blocks,
        max_num_reqs=max_num_reqs,
        max_model_len=max_model_len,
        max_decode_tokens=max_decode_tokens,
        max_decode_query_len=max_decode_qlen,
        topk=topk,
        device=device,
        tp_group=tp_group,
        tp_cpu_group=tp_cpu_group,
        tp_rank=tp_rank,
        tp_size=tp_size,
    )
    return _MANAGER

