#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent, fail-closed v0.9.0 Tiny-AG byte-safe patcher.

`overlays-1214/host_shm_all_reduce.py` previously routed HierNv12 AllGather to
`flat_ag_4` only for 16-byte-multiple payloads.  DSpark's
`select_top_tokens -> logits_processor.get_top_tokens` performs five sequential
`all_gather` calls per decode step on `local_pair` of shape `[C, 2]` float32
(`nbytes = 8 * C`).  Every odd `C` (and `C = 1`, `3`, ...) is not a multiple of
16, so those five gathers fell back to PyNCCL over cross-island PCIe/QPI.

This patcher adds:

  * `flat_ag_4_bytes`: a 256-thread kernel that accepts any
    `0 < nbytes <= ag_flat_slot` while reusing the exact same ping-pong
    `seq_ag_flat`, `ag_flat_arr`, IPC and host slots as `flat_ag_4`.  It packs
    arbitrary bytes into 4-byte words for `st.global.cg.u32` writes (no PTX
    `u8` stores, no extra alignment trap) and reads exact bytes back.
  * `launch_ag_flat`: dispatches to `flat_ag_4` for 16-byte-aligned multiples
    and to `flat_ag_4_bytes` otherwise, with no extra kernel launches, no
    allocations and 0 B extra VRAM.
  * `should_host_ag` / `host_all_gather` routing: accepts non-16B-multiple
    tiny payloads when `VLLM_HIER_AG_TINY_BYTES` (default `"1"`) is enabled,
    makes non-contiguous inputs contiguous first, and skips `_aligned()`
    staging for non-16B tiny payloads.

All edits are delimited by `V090_TINY_AG:<region> BEGIN/END` markers, so
reruns upgrade stale blocks in place. Writes are atomic (`py_compile` in a
sibling temp dir + `shutil.copymode` + `os.replace`) and malformed markers
fail closed. `--cpu-selftest` only touches temporary copies.

Usage:
    python3 opt20pct/patch_v090_tiny_ag.py --overlays-dir overlays-1214
    python3 opt20pct/patch_v090_tiny_ag.py --overlays-dir overlays-1214 --dry-run
    python3 opt20pct/patch_v090_tiny_ag.py --overlays-dir overlays-1214 --check
    python3 opt20pct/patch_v090_tiny_ag.py --overlays-dir overlays-1214 --revert
    python3 opt20pct/patch_v090_tiny_ag.py --cpu-selftest
"""

from __future__ import annotations

import argparse
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

TAG = "V090_TINY_AG"
HOST_NAME = "host_shm_all_reduce.py"
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_OVERLAYS = (
    REPO / "overlays-1214"
    if (REPO / "overlays-1214").is_dir()
    else REPO / "overlays"
)

REGIONS = ("kernel", "launch", "py_route")
REGION_PREFIX = {"kernel": "//", "launch": "//", "py_route": "#"}

_MARKER_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<prefix>#|//)[ \t]*"
    r"(?P<direction>>>>|<<<)[ \t]*"
    + re.escape(TAG)
    + r":(?P<name>[A-Za-z0-9_]+)[ \t]+(?P<kind>BEGIN|END)[ \t]*$"
)

KERNEL_ANCHOR = (
    "__global__ void __launch_bounds__(1024, 1)\n"
    "ag_stage1_nv12("
)

KERNEL_BLOCK = r'''// >>> V090_TINY_AG:kernel BEGIN
// HierNv12 v5 Tiny-AG: arbitrary-byte all-gather reusing the existing
// seq_ag_flat / ag_flat_arr ping-pong protocol and 16B-aligned IPC/host slots.
// Byte tails are zero-padded and packed into 4-byte words for coalesced
// st.global.cg.u32 writes (no PTX u8 stores), then read back byte-exactly.
__global__ void __launch_bounds__(256, 2)
flat_ag_4_bytes(const uint8_t* __restrict__ inp,
                uint8_t* __restrict__ out,
                uint8_t* __restrict__ local_ipc,
                uint8_t* __restrict__ peer_ipc,
                uint8_t* __restrict__ host0,
                uint8_t* __restrict__ host1,
                uint32_t* __restrict__ seq_ag_flat,
                int rank, int64_t nbytes,
                int64_t ipc_ag_flat_base, int64_t host_ag_flat_base,
                int64_t ag_flat_slot,
                unsigned long long spin_cycles) {
  const int tid = threadIdx.x, nt = blockDim.x;
  const uint32_t gen = seq_ag_flat[0] + 1u;
  const int p = static_cast<int>(gen & 1u);
  const int island = rank >> 1, local_idx = rank & 1;
  HostHeader* h0 = reinterpret_cast<HostHeader*>(host0);
  uint8_t* my_seg = (island == 0) ? host0 : host1;
  uint8_t* peer_seg = (island == 0) ? host1 : host0;
  uint8_t* mine = my_seg + host_ag_flat_base
                + static_cast<int64_t>(p * 2 + local_idx) * ag_flat_slot;
  uint8_t* dst_nv = peer_ipc + ipc_ag_flat_base
                  + static_cast<int64_t>(p) * ag_flat_slot;
  uint32_t* mine_u32 = reinterpret_cast<uint32_t*>(mine);
  uint32_t* dst_nv_u32 = reinterpret_cast<uint32_t*>(dst_nv);
  uint32_t* out_u32 = reinterpret_cast<uint32_t*>(out);
  const bool aligned4 =
      ((nbytes & 3) == 0) &&
      ((reinterpret_cast<uintptr_t>(inp) & 3) == 0) &&
      ((reinterpret_cast<uintptr_t>(out) & 3) == 0);

  if (aligned4) {
    const int64_t nw = nbytes >> 2;
    const uint32_t* inp_u32 = reinterpret_cast<const uint32_t*>(inp);
    for (int64_t i = tid; i < nw; i += nt) {
      const uint32_t v = inp_u32[i];
      st_cg_4(&mine_u32[i], v);
      st_cg_4(&dst_nv_u32[i], v);
      out_u32[static_cast<int64_t>(rank) * nw + i] = v;
    }
  } else {
    const int64_t nwords = (nbytes + 3) >> 2;
    for (int64_t w = tid; w < nwords; w += nt) {
      const int64_t base = w << 2;
      uint32_t v = 0u;
      if (base + 0 < nbytes) v |= static_cast<uint32_t>(inp[base + 0]);
      if (base + 1 < nbytes) v |= static_cast<uint32_t>(inp[base + 1]) << 8;
      if (base + 2 < nbytes) v |= static_cast<uint32_t>(inp[base + 2]) << 16;
      if (base + 3 < nbytes) v |= static_cast<uint32_t>(inp[base + 3]) << 24;
      st_cg_4(&mine_u32[w], v);
      st_cg_4(&dst_nv_u32[w], v);
    }
    for (int64_t i = tid; i < nbytes; i += nt) {
      out[static_cast<int64_t>(rank) * nbytes + i] = inp[i];
    }
  }

  __shared__ int aborted;
  if (tid == 0) aborted = 0;
  __syncthreads();
  if (tid == 0) st_rel(&h0->ag_flat_arr[p][rank].v, gen);
  if (tid < 4 && tid != rank) {
    if (spin_eq(&h0->ag_flat_arr[p][tid].v, gen, spin_cycles)) aborted = 1;
  }
  __syncthreads();
  if (aborted) {
    record_err(h0, rank, gen);
    if (tid == 0) seq_ag_flat[0] = gen;
    return;
  }

  const uint8_t* src_partner = local_ipc + ipc_ag_flat_base
                             + static_cast<int64_t>(p) * ag_flat_slot;
  const uint8_t* src_p0 = peer_seg + host_ag_flat_base
                        + static_cast<int64_t>(p * 2 + 0) * ag_flat_slot;
  const uint8_t* src_p1 = peer_seg + host_ag_flat_base
                        + static_cast<int64_t>(p * 2 + 1) * ag_flat_slot;
  const int partner = rank ^ 1;
  const int rem0 = (1 - island) * 2;
  const int rem1 = rem0 + 1;
  if (aligned4) {
    const int64_t nw = nbytes >> 2;
    const uint32_t* sp_u32 = reinterpret_cast<const uint32_t*>(src_partner);
    const uint32_t* s0_u32 = reinterpret_cast<const uint32_t*>(src_p0);
    const uint32_t* s1_u32 = reinterpret_cast<const uint32_t*>(src_p1);
    for (int64_t i = tid; i < nw; i += nt) {
      out_u32[static_cast<int64_t>(partner) * nw + i] = sp_u32[i];
      out_u32[static_cast<int64_t>(rem0) * nw + i] = s0_u32[i];
      out_u32[static_cast<int64_t>(rem1) * nw + i] = s1_u32[i];
    }
  } else {
    for (int64_t i = tid; i < nbytes; i += nt) {
      out[static_cast<int64_t>(partner) * nbytes + i] = src_partner[i];
      out[static_cast<int64_t>(rem0) * nbytes + i] = src_p0[i];
      out[static_cast<int64_t>(rem1) * nbytes + i] = src_p1[i];
    }
  }
  if (tid == 0) seq_ag_flat[0] = gen;
}
// <<< V090_TINY_AG:kernel END'''

LAUNCH_ORIG = '''void launch_ag_flat(at::Tensor inp, at::Tensor out,
                    int64_t local_ipc, int64_t peer_ipc,
                    int64_t host0_dev, int64_t host1_dev,
                    at::Tensor seq_ag_flat, int64_t rank,
                    int64_t ipc_ag_flat_base, int64_t host_ag_flat_base,
                    int64_t ag_flat_slot, int64_t spin_cycles) {
  const int64_t nunits = (inp.numel() * inp.element_size()) / 16;
  auto stream = c10::cuda::getCurrentCUDAStream();
  hiernv12::flat_ag_4<<<1, 512, 0, stream>>>(
      reinterpret_cast<const uint4*>(inp.data_ptr()),
      reinterpret_cast<uint4*>(out.data_ptr()),
      reinterpret_cast<uint8_t*>(local_ipc),
      reinterpret_cast<uint8_t*>(peer_ipc),
      reinterpret_cast<uint8_t*>(host0_dev),
      reinterpret_cast<uint8_t*>(host1_dev),
      reinterpret_cast<uint32_t*>(seq_ag_flat.data_ptr()),
      static_cast<int>(rank), nunits,
      ipc_ag_flat_base, host_ag_flat_base, ag_flat_slot,
      static_cast<unsigned long long>(spin_cycles));
  CUDA_CHECK(cudaGetLastError());
}
'''

LAUNCH_BLOCK = r'''// >>> V090_TINY_AG:launch BEGIN
void launch_ag_flat(at::Tensor inp, at::Tensor out,
                    int64_t local_ipc, int64_t peer_ipc,
                    int64_t host0_dev, int64_t host1_dev,
                    at::Tensor seq_ag_flat, int64_t rank,
                    int64_t ipc_ag_flat_base, int64_t host_ag_flat_base,
                    int64_t ag_flat_slot, int64_t spin_cycles) {
  const int64_t nbytes = inp.numel() * inp.element_size();
  TORCH_CHECK(nbytes > 0 && nbytes <= ag_flat_slot,
              "launch_ag_flat: invalid nbytes ", nbytes,
              " (ag_flat_slot=", ag_flat_slot, ")");
  auto stream = c10::cuda::getCurrentCUDAStream();
  const bool aligned16 =
      (nbytes % 16 == 0) &&
      ((reinterpret_cast<uintptr_t>(inp.data_ptr()) % 16) == 0) &&
      ((reinterpret_cast<uintptr_t>(out.data_ptr()) % 16) == 0);
  if (aligned16) {
    const int64_t nunits = nbytes / 16;
    hiernv12::flat_ag_4<<<1, 512, 0, stream>>>(
        reinterpret_cast<const uint4*>(inp.data_ptr()),
        reinterpret_cast<uint4*>(out.data_ptr()),
        reinterpret_cast<uint8_t*>(local_ipc),
        reinterpret_cast<uint8_t*>(peer_ipc),
        reinterpret_cast<uint8_t*>(host0_dev),
        reinterpret_cast<uint8_t*>(host1_dev),
        reinterpret_cast<uint32_t*>(seq_ag_flat.data_ptr()),
        static_cast<int>(rank), nunits,
        ipc_ag_flat_base, host_ag_flat_base, ag_flat_slot,
        static_cast<unsigned long long>(spin_cycles));
  } else {
    hiernv12::flat_ag_4_bytes<<<1, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(inp.data_ptr()),
        reinterpret_cast<uint8_t*>(out.data_ptr()),
        reinterpret_cast<uint8_t*>(local_ipc),
        reinterpret_cast<uint8_t*>(peer_ipc),
        reinterpret_cast<uint8_t*>(host0_dev),
        reinterpret_cast<uint8_t*>(host1_dev),
        reinterpret_cast<uint32_t*>(seq_ag_flat.data_ptr()),
        static_cast<int>(rank), nbytes,
        ipc_ag_flat_base, host_ag_flat_base, ag_flat_slot,
        static_cast<unsigned long long>(spin_cycles));
  }
  CUDA_CHECK(cudaGetLastError());
}
// <<< V090_TINY_AG:launch END'''

PY_ROUTE_ORIG = '''    def should_host_ag(self, inp: torch.Tensor) -> bool:
        """Whether HierNv12 AllGather serves this rank-local shard."""
        if self.disabled or not self._hier_mode or not inp.is_cuda:
            return False
        if os.environ.get("VLLM_HIER_AG_DISABLE", "0") == "1":
            return False
        nbytes = inp.numel() * inp.element_size()
        return 0 < nbytes <= self.hier_ag_max and (nbytes % 16 == 0)

    def host_all_gather(self, inp: torch.Tensor) -> torch.Tensor:
        """All-gather contiguous `inp` across world=4 into flat shape (4, *inp.shape).
        Bit-exact byte copy, CUDA-graph capturable, zero host sync."""
        if not inp.is_contiguous():
            inp = inp.contiguous()
        src = self._aligned(inp)
        out = torch.empty((self.world_size,) + tuple(inp.shape),
                          dtype=inp.dtype, device=inp.device)
        nbytes = inp.numel() * inp.element_size()
        if nbytes <= self.hier_ag_flat_max:
            self.mod.launch_ag_flat(
                src, out,
                self._hier_local_ipc, self._hier_peer_ipc,
                self._hier_host_devs[0], self._hier_host_devs[1],
                self._hier_seq_ag_flat, self.rank,
                self.hier_ipc_ag_flat_base, self.hier_host_ag_flat_base,
                self.hier_ag_flat_slot_bytes, self.spin_cycles,
            )
        # >>> HIER_V9_EXT:ag_h1_route BEGIN
        elif (
            self.hier_ag_h1
            and 0 < nbytes <= self.hier_ag_h1_max
            and (nbytes % 16) == 0
        ):
            self.mod.launch_ag_h1(
                src, out,
                self._hier_local_ipc, self._hier_peer_ipc,
                self._hier_my_host_dev, self._hier_peer_host_dev,
                self._hier_seq_ag_h1, self.rank,
                self.hier_ipc_ag_h1_base, self.hier_host_ag_h1_base,
                self.hier_ag_h1_blocks, self.spin_cycles,
                0, 0,
                int(src.shape[-1]) * int(src.element_size()) if src.dim() >= 1 else 0,
            )
        # <<< HIER_V9_EXT:ag_h1_route END
        else:
            self.mod.launch_ag_dma(
                src, out,
                self._hier_local_ipc, self._hier_peer_ipc,
                self._hier_my_host_ptr, self._hier_peer_host_ptr,
                self._hier_my_host_dev, self._hier_peer_host_dev,
                self._hier_seq_ag_dma, self.rank,
                self.hier_ipc_ag_dma_base, self.hier_host_ag_dma_base,
                self.hier_ag_dma_slot_bytes, self.hier_ag_blocks,
                self.spin_cycles, self._hier_h2d_stream,
                self._hier_ev_rs, self._hier_ev_h2d,
            )
        self.calls += 1
        if self.calls % self.check_every == 0:
            self._check_error_flags()
        return out
'''

PY_ROUTE_BLOCK = '''    # >>> V090_TINY_AG:py_route BEGIN
    def should_host_ag(self, inp: torch.Tensor) -> bool:
        """Whether HierNv12 AllGather serves this rank-local shard."""
        if self.disabled or not self._hier_mode or not inp.is_cuda:
            return False
        if os.environ.get("VLLM_HIER_AG_DISABLE", "0") == "1":
            return False
        nbytes = inp.numel() * inp.element_size()
        if (
            0 < nbytes <= self.hier_ag_flat_max
            and os.environ.get("VLLM_HIER_AG_TINY_BYTES", "1").strip() != "0"
        ):
            return True
        return 0 < nbytes <= self.hier_ag_max and (nbytes % 16 == 0)

    def host_all_gather(self, inp: torch.Tensor) -> torch.Tensor:
        """All-gather contiguous `inp` across world=4 into flat shape (4, *inp.shape).
        Bit-exact byte copy, CUDA-graph capturable, zero host sync."""
        if not inp.is_contiguous():
            inp = inp.contiguous()
        nbytes = inp.numel() * inp.element_size()
        if nbytes > self.hier_ag_flat_max or (nbytes % 16) == 0:
            src = self._aligned(inp)
        else:
            src = inp
        out = torch.empty((self.world_size,) + tuple(inp.shape),
                          dtype=inp.dtype, device=inp.device)
        if nbytes <= self.hier_ag_flat_max:
            self.mod.launch_ag_flat(
                src, out,
                self._hier_local_ipc, self._hier_peer_ipc,
                self._hier_host_devs[0], self._hier_host_devs[1],
                self._hier_seq_ag_flat, self.rank,
                self.hier_ipc_ag_flat_base, self.hier_host_ag_flat_base,
                self.hier_ag_flat_slot_bytes, self.spin_cycles,
            )
        # >>> HIER_V9_EXT:ag_h1_route BEGIN
        elif (
            self.hier_ag_h1
            and 0 < nbytes <= self.hier_ag_h1_max
            and (nbytes % 16) == 0
        ):
            self.mod.launch_ag_h1(
                src, out,
                self._hier_local_ipc, self._hier_peer_ipc,
                self._hier_my_host_dev, self._hier_peer_host_dev,
                self._hier_seq_ag_h1, self.rank,
                self.hier_ipc_ag_h1_base, self.hier_host_ag_h1_base,
                self.hier_ag_h1_blocks, self.spin_cycles,
                0, 0,
                int(src.shape[-1]) * int(src.element_size()) if src.dim() >= 1 else 0,
            )
        # <<< HIER_V9_EXT:ag_h1_route END
        else:
            self.mod.launch_ag_dma(
                src, out,
                self._hier_local_ipc, self._hier_peer_ipc,
                self._hier_my_host_ptr, self._hier_peer_host_ptr,
                self._hier_my_host_dev, self._hier_peer_host_dev,
                self._hier_seq_ag_dma, self.rank,
                self.hier_ipc_ag_dma_base, self.hier_host_ag_dma_base,
                self.hier_ag_dma_slot_bytes, self.hier_ag_blocks,
                self.spin_cycles, self._hier_h2d_stream,
                self._hier_ev_rs, self._hier_ev_h2d,
            )
        self.calls += 1
        if self.calls % self.check_every == 0:
            self._check_error_flags()
        return out
    # <<< V090_TINY_AG:py_route END'''

REGION_BLOCKS = {
    "kernel": KERNEL_BLOCK,
    "launch": LAUNCH_BLOCK,
    "py_route": PY_ROUTE_BLOCK,
}
REGION_ORIGINALS = {
    "kernel": None,
    "launch": LAUNCH_ORIG,
    "py_route": PY_ROUTE_ORIG,
}


class PatchError(RuntimeError):
    """Fail-closed patching error."""


def resolve_overlays(overlays_dir: str | None) -> Path:
    base = Path(overlays_dir) if overlays_dir else DEFAULT_OVERLAYS
    if not base.is_dir():
        raise PatchError(f"overlays directory not found: {base}")
    return base


def _validate_marker_lines(text: str) -> None:
    for line_no, raw in enumerate(text.splitlines(keepends=True), 1):
        line = raw.rstrip("\r\n")
        if TAG in line:
            m = _MARKER_RE.match(line)
            if m is None:
                raise PatchError(
                    f"malformed {TAG} marker on line {line_no}: {line!r}"
                )
            direction = m.group("direction")
            kind = m.group("kind")
            if (kind == "BEGIN" and direction != ">>>") or (
                kind == "END" and direction != "<<<"
            ):
                raise PatchError(
                    f"mismatched {TAG} arrow/kind on line {line_no}: {line!r}"
                )
            name = m.group("name")
            expected_prefix = REGION_PREFIX.get(name)
            if expected_prefix is not None and m.group("prefix") != expected_prefix:
                raise PatchError(
                    f"wrong comment prefix for {TAG}:{name} on line {line_no}: "
                    f"{line!r}"
                )


def _find_markers(text: str) -> dict[str, tuple[int, int, str]]:
    _validate_marker_lines(text)
    records: dict[str, dict[str, list[tuple[int, int, re.Match[str]]]]] = {}
    offset = 0
    for line_no, raw in enumerate(text.splitlines(keepends=True), 1):
        line = raw.rstrip("\r\n")
        if TAG in line:
            m = _MARKER_RE.match(line)
            assert m is not None
            name = m.group("name")
            if name not in REGIONS:
                raise PatchError(f"unknown {TAG} marker region: {name}")
            records.setdefault(name, {"BEGIN": [], "END": []})[
                m.group("kind")
            ].append((offset, offset + len(line), m))
        offset += len(raw)

    spans: dict[str, tuple[int, int, str]] = {}
    for name, info in records.items():
        begins = info["BEGIN"]
        ends = info["END"]
        if len(begins) != 1 or len(ends) != 1:
            raise PatchError(
                f"malformed {TAG} markers for {name}: "
                f"{len(begins)} BEGIN, {len(ends)} END"
            )
        b_start, _, begin_m = begins[0]
        _, e_end, _ = ends[0]
        if b_start >= e_end:
            raise PatchError(f"reversed {TAG} markers for {name}")
        spans[name] = (b_start, e_end, begin_m.group("indent"))
    return spans


def patch_text(text: str) -> str:
    spans = _find_markers(text)

    # 1. kernel insertion right after flat_ag_4 (before ag_stage1_nv12).
    if "kernel" in spans:
        start, end, _ = spans["kernel"]
        text = text[:start] + KERNEL_BLOCK + text[end:]
    else:
        count = text.count(KERNEL_ANCHOR)
        if count != 1:
            raise PatchError(
                f"{TAG}: kernel anchor ag_stage1_nv12 matched {count}x "
                "(expected 1)"
            )
        idx = text.index(KERNEL_ANCHOR)
        text = text[:idx] + KERNEL_BLOCK + "\n\n" + text[idx:]
    spans = _find_markers(text)

    # 2. launcher dispatch.
    if "launch" in spans:
        start, end, _ = spans["launch"]
        text = text[:start] + LAUNCH_BLOCK + text[end:]
    else:
        count = text.count(LAUNCH_ORIG)
        if count != 1:
            raise PatchError(
                f"{TAG}: launch_ag_flat anchor matched {count}x (expected 1)"
            )
        idx = text.index(LAUNCH_ORIG)
        text = text[:idx] + LAUNCH_BLOCK + "\n" + text[idx + len(LAUNCH_ORIG) :]
    spans = _find_markers(text)

    # 3. Python routing.
    if "py_route" in spans:
        start, end, _ = spans["py_route"]
        text = text[:start] + PY_ROUTE_BLOCK + text[end:]
    else:
        count = text.count(PY_ROUTE_ORIG)
        if count != 1:
            raise PatchError(
                f"{TAG}: should_host_ag/host_all_gather anchor matched "
                f"{count}x (expected 1)"
            )
        idx = text.index(PY_ROUTE_ORIG)
        text = text[:idx] + PY_ROUTE_BLOCK + "\n" + text[idx + len(PY_ROUTE_ORIG) :]

    _find_markers(text)
    return text


def revert_text(text: str) -> str:
    spans = _find_markers(text)

    if "kernel" in spans:
        start, end, _ = spans["kernel"]
        suffix = "\n\n" + KERNEL_ANCHOR
        if not text[end:].startswith(suffix):
            raise PatchError(
                f"{TAG}: unexpected text after kernel markers; refusing revert"
            )
        text = text[:start] + KERNEL_ANCHOR + text[end + len(suffix) :]
        spans = _find_markers(text)

    if "launch" in spans:
        start, end, _ = spans["launch"]
        rest = end + 1 if text[end : end + 1] == "\n" else end
        text = text[:start] + LAUNCH_ORIG + text[rest:]
        spans = _find_markers(text)

    if "py_route" in spans:
        start, end, _ = spans["py_route"]
        rest = end + 1 if text[end : end + 1] == "\n" else end
        text = text[:start] + PY_ROUTE_ORIG + text[rest:]
        spans = _find_markers(text)

    _find_markers(text)
    return text


def _compile_text(text: str, path_name: str) -> None:
    with tempfile.TemporaryDirectory(prefix=".v090_tiny_ag_chk_") as td:
        py_path = Path(td) / path_name
        py_path.write_text(text, encoding="utf-8")
        py_compile.compile(
            str(py_path),
            cfile=str(Path(td) / "candidate.pyc"),
            doraise=True,
        )


def _write_atomic(path: Path, text: str) -> None:
    with tempfile.TemporaryDirectory(
        prefix=".v090_tiny_ag_", dir=str(path.parent)
    ) as td:
        tmp = Path(td) / path.name
        tmp.write_text(text, encoding="utf-8")
        py_compile.compile(
            str(tmp),
            cfile=str(Path(td) / (path.name + "c")),
            doraise=True,
        )
        shutil.copymode(path, tmp)
        os.replace(tmp, path)


def process_file(
    path: Path,
    *,
    check: bool = False,
    dry_run: bool = False,
    revert: bool = False,
) -> bool:
    if not path.is_file():
        raise PatchError(f"missing overlay file: {path}")
    original = path.read_text(encoding="utf-8")
    updated = revert_text(original) if revert else patch_text(original)
    if check:
        if updated != original:
            raise PatchError(f"{path} is not up to date with {TAG}")
        return False
    if updated == original:
        return False
    if dry_run:
        _compile_text(updated, path.name)
        return False
    _write_atomic(path, updated)
    return True


def run_cli(args: argparse.Namespace) -> int:
    base = resolve_overlays(args.overlays_dir)
    path = base / HOST_NAME
    changed = process_file(
        path,
        check=args.check,
        dry_run=args.dry_run,
        revert=args.revert,
    )
    action = "reverted" if args.revert else "patched"
    if args.check:
        print(f"{TAG}: check passed ({path})")
    elif args.dry_run:
        print(f"{TAG}: dry-run compile passed ({path})")
    else:
        print(f"{TAG}: {action} {int(changed)}/1 file(s) ({path})")
    return 0


def stat_mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


def run_cpu_selftest(overlays_dir: str | None = None) -> int:
    base = resolve_overlays(overlays_dir)
    src_file = base / HOST_NAME
    if not src_file.is_file():
        raise PatchError(f"missing overlay file: {src_file}")
    raw_current = src_file.read_text(encoding="utf-8")
    original = (
        revert_text(raw_current)
        if f">>> {TAG}:" in raw_current
        else raw_current
    )
    script = str(Path(__file__).resolve())
    checks = 0

    def check(cond: bool, msg: str) -> None:
        nonlocal checks
        checks += 1
        if not cond:
            raise AssertionError(msg)

    patched_canonical = patch_text(original)
    check(patched_canonical != original, "patch_text did not change source")
    check(patch_text(patched_canonical) == patched_canonical,
          "patch_text is not idempotent")
    check(revert_text(patched_canonical) == original,
          "revert_text does not restore exact original bytes")
    if f">>> {TAG}:" in raw_current:
        check(patch_text(raw_current) == raw_current,
              "already-patched real overlay is not canonical")

    with tempfile.TemporaryDirectory(prefix="v090_tiny_ag_selftest_") as tds:
        td = Path(tds)
        target = td / HOST_NAME
        target.write_text(original, encoding="utf-8")
        os.chmod(target, 0o751)

        def run(*extra: str):
            return subprocess.run(
                [sys.executable, script, "--overlays-dir", str(td), *extra],
                capture_output=True,
                text=True,
                timeout=60,
            )

        r = run("--dry-run")
        check(r.returncode == 0, f"dry-run failed: {r.stderr or r.stdout}")
        check(target.read_text(encoding="utf-8") == original,
              "dry-run modified copy")
        check(sorted(p.name for p in td.iterdir()) == [HOST_NAME],
              "dry-run left extra files")
        r = run("--check")
        check(r.returncode != 0, "--check passed before patch")

        r = run()
        check(r.returncode == 0, f"apply failed: {r.stderr or r.stdout}")
        patched = target.read_text(encoding="utf-8")
        check(patched == patched_canonical, "CLI apply differs from patch_text")
        check(stat_mode(target) == 0o751, "apply changed file mode")
        _compile_text(patched, HOST_NAME)
        for region in REGIONS:
            check(patched.count(f"{TAG}:{region} BEGIN") == 1,
                  f"missing BEGIN marker for {region}")
            check(patched.count(f"{TAG}:{region} END") == 1,
                  f"missing END marker for {region}")

        r = run("--check")
        check(r.returncode == 0, f"--check failed after apply: {r.stderr}")
        r = run()
        check(r.returncode == 0, f"second apply failed: {r.stderr}")
        check(target.read_text(encoding="utf-8") == patched,
              "second apply is not byte-idempotent")

        # Stale block upgrade.
        stale = patched.replace("flat_ag_4_bytes", "flat_ag_4_bytes_STALE", 1)
        check(stale != patched, "failed to build stale kernel block")
        target.write_text(stale, encoding="utf-8")
        r = run("--check")
        check(r.returncode != 0, "stale block passed --check")
        r = run()
        check(r.returncode == 0, f"stale upgrade failed: {r.stderr}")
        check(target.read_text(encoding="utf-8") == patched,
              "stale upgrade did not restore canonical bytes")

        # Malformed marker rejection.
        malformed = {
            "missing_end": patched.replace(
                "// <<< V090_TINY_AG:kernel END\n", "", 1
            ),
            "duplicate_begin": patched.replace(
                "// >>> V090_TINY_AG:kernel BEGIN\n",
                "// >>> V090_TINY_AG:kernel BEGIN\n"
                "// >>> V090_TINY_AG:kernel BEGIN\n",
                1,
            ),
            "unknown": patched.replace(
                "V090_TINY_AG:launch BEGIN", "V090_TINY_AG:unknown BEGIN", 1
            ),
            "wrong_prefix": patched.replace(
                "    # >>> V090_TINY_AG:py_route BEGIN",
                "    // >>> V090_TINY_AG:py_route BEGIN",
                1,
            ),
        }
        for name, bad_text in malformed.items():
            try:
                patch_text(bad_text)
            except PatchError:
                check(True, f"malformed {name} rejected")
            else:
                check(False, f"malformed {name} accepted")

        r = run("--revert")
        check(r.returncode == 0, f"revert failed: {r.stderr or r.stdout}")
        check(target.read_text(encoding="utf-8") == original,
              "--revert did not restore exact original bytes")
        check(stat_mode(target) == 0o751, "revert changed file mode")
        r = run("--revert", "--check")
        check(r.returncode == 0, f"--revert --check failed: {r.stderr}")

    check(src_file.read_text(encoding="utf-8") == raw_current,
          f"real overlay changed: {src_file}")
    print(f"{TAG}: patcher selftest passed ({checks}/{checks} checks)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Apply {TAG} overlay patch")
    parser.add_argument("--overlays-dir", default=None)
    parser.add_argument("--apply", action="store_true",
                        help="apply patch (default action)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--revert", action="store_true")
    parser.add_argument("--cpu-selftest", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.cpu_selftest:
            return run_cpu_selftest(args.overlays_dir)
        return run_cli(args)
    except (PatchError, py_compile.PyCompileError, OSError, AssertionError) as exc:
        print(f"{TAG}: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
