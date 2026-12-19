#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU + GPU verifier for opt20pct/hostkv_sm80_kernels.cu.

Usage:
  python3 opt20pct/verify_hostkv_sm80.py [--cpu-selftest] [--gpu-test] [--lib <path>]

--cpu-selftest  (macOS/local CPU, no GPU required)
    * parses every `extern "C"` declaration from hostkv_sm80_kernels.cu
    * checks exact parameter count and types against exported ARG_TYPES
    * checks all six exported symbols exist
    * checks the source has no device/stream host synchronization calls
    * runs a reference simulation of dedup_remap (including overflow and
      repeated calls proving row_to_slot is restored to all -1)
    * runs reference coverage / byte-copy simulations for the NV12 1/2 split

--gpu-test   (1 GPU, or `torchrun --nproc_per_node=4` on a 4x SM80 box)
    * rank-local dedup_remap over N = 0, 1, 1000, 524288 with
      host_num_rows = 777728, duplicates, -1s, overflow, and row_to_slot
      restoration checks
    * multi-GPU (WORLD_SIZE >= 2): real CUDA IPC handle exchange for island
      partners (0<->1, 2<->3), bit-exact decode gather over T = 1, 6, 48, 192
      with swap_c in 0..512, CUDA Graph capture + 50x replay with changing
      swap_h/swap_d/swap_c, prefill gather over num_unique = 1, 768, 16384,
      65536, and a bandwidth benchmark.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes as _ct
import os
import re
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CU_PATH = (
    HERE / "hostkv_sm80_kernels.cu"
    if (HERE / "hostkv_sm80_kernels.cu").is_file()
    else HERE.parent / "kernels" / "hostkv_sm80_kernels.cu"
)
DEFAULT_LIB = (
    HERE / "libhostkv_sm80.so"
    if (HERE / "libhostkv_sm80.so").is_file()
    else HERE.parent / "overlays" / "libhostkv_sm80.so"
)

NVFP4_RECORD_BYTES = 288
UINT4S_PER_ROW = 18
SYNC_WORDS = 16
SYNC_ENTRY_FLAG = 0
SYNC_EXIT_FLAG = 1
SYNC_ENTRY_READY = 2
SYNC_DONE_CNT = 3
SYNC_SEQ = 4
SYNC_ERR_FLAG = 5
SYNC_ABORT_CNT = 6
SYNC_DEDUP_CNT = 7
SYNC_DEDUP_OV = 8

EXPECTED_SYMBOLS = (
    "sm80_ipc_get_handle",
    "sm80_ipc_open_handle",
    "sm80_ipc_close_handle",
    "sm80_hisparse_gather_nv12_split",
    "sm80_prefill_gather_nv12_split",
    "sm80_prefill_gather_nv12_split_dev",
    "sm80_prefill_dedup_remap",
    "sm80_prefill_dedup_nv12_split",
    "sm80_nv12_island_barrier",
)

# Authoritative C parameter type list for every extern "C" export.
# ARG_TYPES below is derived directly from this table so they cannot drift.
ARG_C_TYPES = {
    "sm80_ipc_get_handle": (
        "void*",
        "void*",
    ),
    "sm80_ipc_open_handle": (
        "const void*",
        "uint64_t*",
    ),
    "sm80_ipc_close_handle": ("uint64_t",),
    "sm80_hisparse_gather_nv12_split": (
        "const void*",   # host_cache
        "int64_t",       # host_num_rows
        "void*",         # local_gpu_slab
        "void*",         # peer_gpu_slab
        "int64_t",       # slab_num_slots
        "const int32_t*",  # swap_h
        "const int32_t*",  # swap_d
        "const int32_t*",  # swap_c
        "int",           # T
        "int",           # topk
        "uint32_t*",     # local_sync
        "uint32_t*",     # peer_sync
        "int",           # local_idx
        "uint64_t",      # spin_cycles
        "void*",         # stream_ptr
    ),
    "sm80_prefill_gather_nv12_split": (
        "const void*",   # host_cache
        "int64_t",       # host_num_rows
        "void*",         # local_staging
        "void*",         # peer_staging
        "int64_t",       # staging_cap_rows
        "const int32_t*",  # unique_rows
        "int",           # num_unique
        "uint32_t*",     # local_sync
        "uint32_t*",     # peer_sync
        "int",           # local_idx
        "uint64_t",      # spin_cycles
        "void*",         # stream_ptr
    ),
    "sm80_prefill_gather_nv12_split_dev": (
        "const void*",   # host_cache
        "int64_t",       # host_num_rows
        "void*",         # local_staging
        "void*",         # peer_staging
        "int64_t",       # staging_cap_rows
        "const int32_t*",  # unique_rows
        "const int32_t*",  # num_unique_ptr
        "const int32_t*",  # overflow_ptr
        "int",           # max_unique_bound
        "uint32_t*",     # local_sync
        "uint32_t*",     # peer_sync
        "int",           # local_idx
        "uint64_t",      # spin_cycles
        "void*",         # stream_ptr
    ),
    "sm80_prefill_dedup_remap": (
        "const int32_t*",  # flat_indices
        "int64_t",       # N
        "int32_t*",      # row_to_slot
        "int64_t",       # host_num_rows
        "int32_t*",      # unique_out
        "int32_t*",      # remapped_out
        "int32_t*",      # num_unique_out
        "int32_t*",      # overflow_out
        "int",           # max_unique
        "void*",         # stream_ptr
    ),
    "sm80_prefill_dedup_nv12_split": (
        "const int32_t*",  # flat_indices
        "int64_t",       # N
        "int32_t*",      # row_to_slot
        "int64_t",       # host_num_rows
        "int32_t*",      # unique_out
        "int32_t*",      # remapped_out
        "int32_t*",      # num_unique_out
        "int32_t*",      # overflow_out
        "int",           # max_unique
        "void*",         # local_staging
        "void*",         # peer_staging
        "int64_t",       # staging_cap_bytes
        "uint32_t*",     # local_sync
        "uint32_t*",     # peer_sync
        "int",           # local_idx
        "uint64_t",      # spin_cycles
        "void*",         # stream_ptr
    ),
    "sm80_nv12_island_barrier": (
        "uint32_t*",     # local_sync
        "uint32_t*",     # peer_sync
        "uint64_t",      # spin_cycles
        "void*",         # stream_ptr
    ),
}

C_TO_CTYPES = {
    "void*": _ct.c_void_p,
    "const void*": _ct.c_void_p,
    "int32_t*": _ct.c_void_p,
    "const int32_t*": _ct.c_void_p,
    "uint32_t*": _ct.c_void_p,
    "uint64_t*": _ct.c_void_p,
    "int64_t": _ct.c_int64,
    "uint64_t": _ct.c_uint64,
    "int": _ct.c_int,
    "int32_t": _ct.c_int32,
    "uint32_t": _ct.c_uint32,
}

# ctypes ABI table exported for cross-checking by patch_host_kv_offload.py.
ARG_TYPES = {
    name: tuple(C_TO_CTYPES[t] for t in types)
    for name, types in ARG_C_TYPES.items()
}


# ---------------------------------------------------------------------------
# Lightweight test runner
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


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


# ---------------------------------------------------------------------------
# Source parsing / ABI validation
# ---------------------------------------------------------------------------
def strip_comments(src: str) -> str:
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", src, flags=re.S)


def strip_literals(src: str) -> str:
    return re.sub(r'"(?:\\.|[^"\\])*"', '""', src)


def _split_params(params: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in params:
        if ch in "([{":
            depth += 1
            cur.append(ch)
        elif ch in ")]}":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def parse_param_type(param: str) -> str:
    p = param.strip()
    if "=" in p:
        p = p.split("=", 1)[0].strip()
    tokens = p.split()
    if len(tokens) >= 2 and re.fullmatch(r"[A-Za-z_]\w*", tokens[-1]):
        tokens = tokens[:-1]
    t = " ".join(tokens)
    t = re.sub(r"\s*\*\s*", "*", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def parse_extern_c_decls(src: str) -> dict[str, list[str]]:
    """Return {function_name: [normalized C parameter types]} for extern "C" block."""
    cleaned = strip_comments(src)
    funcs: dict[str, list[str]] = {}
    pos = 0
    while True:
        m = re.search(r'extern\s+"C"\s*\{', cleaned[pos:])
        if not m:
            break
        start = pos + m.end()
        depth = 1
        i = start
        while i < len(cleaned) and depth:
            c = cleaned[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            i += 1
        require(depth == 0, "unbalanced extern C block in source")
        body = cleaned[start : i - 1]
        pos = i
        j = 0
        while j < len(body):
            m2 = re.search(r"\bint\s+([A-Za-z_]\w*)\s*\(", body[j:])
            if not m2:
                break
            fname = m2.group(1)
            pstart = j + m2.end()
            pdepth = 1
            k = pstart
            while k < len(body):
                if body[k] == "(":
                    pdepth += 1
                elif body[k] == ")":
                    pdepth -= 1
                    if pdepth == 0:
                        break
                k += 1
            require(pdepth == 0, f"unbalanced parameter list for {fname}")
            params_str = body[pstart:k]
            m3 = re.search(r"[;{]", body[k + 1 :])
            require(m3 is not None, f"missing body/semicolon for {fname}")
            tok = m3.group(0)
            tok_pos = k + 1 + m3.start()
            if tok == "{":
                bdepth = 1
                p = tok_pos + 1
                while p < len(body) and bdepth:
                    if body[p] == "{":
                        bdepth += 1
                    elif body[p] == "}":
                        bdepth -= 1
                    p += 1
                require(bdepth == 0, f"unbalanced body for {fname}")
                j = p
            else:
                j = tok_pos + 1
            raw = _split_params(params_str)
            types = []
            for rp in raw:
                if not rp or rp == "void":
                    continue
                types.append(parse_param_type(rp))
            require(fname not in funcs, f"duplicate extern C function {fname}")
            funcs[fname] = types
    return funcs


# ---------------------------------------------------------------------------
# Reference simulations (CPU)
# ---------------------------------------------------------------------------
def ref_dedup_call(
    flat: list[int],
    host_num_rows: int,
    max_unique: int,
    row_to_slot: list[int],
) -> tuple[list[int], list[int], int, int]:
    """Sequential model of the three-pass claim/remap/cleanup kernels."""
    require(all(v == -1 for v in row_to_slot), "row_to_slot must start all -1")
    unique_out: list[int] = []
    num_unique = 0
    overflow = 0

    # Pass 1: dedup_claim_kernel
    for r in flat:
        if r < 0:
            continue
        if r >= host_num_rows:
            overflow = 1
            continue
        if row_to_slot[r] == -1:
            row_to_slot[r] = -2
            slot = num_unique
            num_unique += 1
            if slot < max_unique:
                require(len(unique_out) == slot, "slot order mismatch in reference")
                unique_out.append(r)
                row_to_slot[r] = slot
            else:
                overflow = 1
                row_to_slot[r] = -3

    # Pass 2: dedup_remap_kernel
    remapped: list[int] = []
    for r in flat:
        if 0 <= r < host_num_rows:
            s = row_to_slot[r]
            remapped.append(s if s >= 0 else -1)
        else:
            remapped.append(-1)

    # Pass 3: dedup_cleanup_kernel
    cnt = min(num_unique, max_unique)
    for s in range(cnt):
        row_to_slot[unique_out[s]] = -1
    if overflow:
        for r in flat:
            if 0 <= r < host_num_rows:
                row_to_slot[r] = -1

    require(all(v == -1 for v in row_to_slot), "row_to_slot must end all -1")
    return unique_out, remapped, num_unique, overflow


def u32_sequence(word: int) -> int:
    return word & 0xFFFFFFFF


def simulate_decode_handled(T: int, topk: int, counts: list[int], local_idx: int) -> list[tuple[int, int]]:
    grid = min(max(T, 1), 32)
    out: list[tuple[int, int]] = []
    for b in range(grid):
        for t in range(b, T, grid):
            cnt = max(0, min(int(counts[t]), topk))
            for wid in range(8):
                k = local_idx + 2 * wid
                while k < cnt:
                    out.append((t, k))
                    k += 16
    return out


def simulate_prefill_handled(num_unique: int, local_idx: int) -> list[int]:
    blocks = (num_unique + 7) // 8
    grid = min(max(blocks, 1), 32)
    stride = 2 * grid * 8
    out: list[int] = []
    for b in range(grid):
        for wid in range(8):
            idx = local_idx + 2 * (b * 8 + wid)
            while idx < num_unique:
                out.append(idx)
                idx += stride
    return out


# ---------------------------------------------------------------------------
# --cpu-selftest
# ---------------------------------------------------------------------------
def run_cpu_selftest(lib_hint: str | None = None) -> int:
    suite = Runner()
    src = CU_PATH.read_text(encoding="utf-8")
    cleaned = strip_comments(src)
    cleaned_no_lit = strip_literals(cleaned)
    parsed = parse_extern_c_decls(src)

    def test_parse_and_symbols() -> None:
        require(
            set(parsed) == set(EXPECTED_SYMBOLS),
            f"extern C symbol set mismatch: got {sorted(parsed)}, "
            f"want {sorted(EXPECTED_SYMBOLS)}",
        )
        require(len(EXPECTED_SYMBOLS) == 9, "must have exactly 9 exported symbols")

    suite.check("extern C exports: all 9 symbols present, no extras", test_parse_and_symbols)

    def test_arg_types() -> None:
        require(set(ARG_TYPES) == set(EXPECTED_SYMBOLS), "ARG_TYPES symbol set mismatch")
        require(set(ARG_C_TYPES) == set(EXPECTED_SYMBOLS), "ARG_C_TYPES symbol set mismatch")
        for name in EXPECTED_SYMBOLS:
            got = parsed[name]
            want_c = list(ARG_C_TYPES[name])
            require(
                got == want_c,
                f"{name}: parsed C types {got} != expected {want_c}",
            )
            want_ct = tuple(C_TO_CTYPES[t] for t in want_c)
            require(
                tuple(ARG_TYPES[name]) == want_ct,
                f"{name}: ARG_TYPES ctypes {ARG_TYPES[name]} != derived {want_ct}",
            )
        counts = {n: len(parsed[n]) for n in EXPECTED_SYMBOLS}
        require(counts["sm80_hisparse_gather_nv12_split"] == 15, "decode arity != 15")
        require(counts["sm80_prefill_gather_nv12_split"] == 12, "prefill arity != 12")
        require(counts["sm80_prefill_gather_nv12_split_dev"] == 14, "prefill dev arity != 14")
        require(counts["sm80_prefill_dedup_remap"] == 10, "dedup arity != 10")
        require(counts["sm80_prefill_dedup_nv12_split"] == 17, "dedup_nv12 arity != 17")
        require(counts["sm80_ipc_get_handle"] == 2, "get_handle arity != 2")
        require(counts["sm80_ipc_open_handle"] == 2, "open_handle arity != 2")
        require(counts["sm80_ipc_close_handle"] == 1, "close_handle arity != 1")
        require(counts["sm80_nv12_island_barrier"] == 4, "island barrier arity != 4")

    suite.check("ABI parity: exact parameter count and types match ARG_TYPES", test_arg_types)

    def test_no_host_sync() -> None:
        forbidden = re.compile(r"\bcuda(?:Device|Stream)Synchronize\b")
        require(not forbidden.search(cleaned_no_lit), "forbidden host synchronize call in source")
        require(not forbidden.search(src), "forbidden host synchronize token in raw source")
        require(not re.search(r"\bcudaMemcpy(?:Async)?\b", cleaned_no_lit),
                "unexpected cudaMemcpy in kernels source")

    suite.check("source has no device/stream host synchronization calls", test_no_host_sync)

    def test_source_early_exit_and_host_load_toggle() -> None:
        src_clean = strip_comments(src)
        require("#define HOSTKV_HOST_LD_CG 1" in src_clean, "missing HOSTKV_HOST_LD_CG default")
        require("ld_host_16" in src_clean, "missing ld_host_16 helper")
        require("ld_cg_16(src)" in src_clean, "ld_host_16 must route to ld_cg_16")

        def kernel_body(name: str) -> str:
            m = re.search(
                r"__global__[^;{]*\b" + re.escape(name) + r"\s*\(", src_clean
            )
            require(m is not None, f"kernel {name} not found")
            brace = src_clean.find("{", m.end())
            require(brace >= 0, f"kernel {name} body brace not found")
            depth = 0
            for i in range(brace, len(src_clean)):
                if src_clean[i] == "{":
                    depth += 1
                elif src_clean[i] == "}":
                    depth -= 1
                    if depth == 0:
                        return src_clean[brace : i + 1]
            raise AssertionError(f"kernel {name} body unbalanced")

        decode_body = kernel_body("hisparse_gather_nv12_split_kernel")
        ballot_pos = decode_body.find("__ballot_sync")
        s_any_pos = decode_body.find("s_any")
        entry_pos = decode_body.find("entry_barrier")
        require(ballot_pos >= 0, "decode kernel missing __ballot_sync early exit")
        require(s_any_pos >= 0, "decode kernel missing s_any early exit")
        require(entry_pos >= 0, "decode kernel missing entry_barrier")
        require(
            ballot_pos < entry_pos and s_any_pos < entry_pos,
            "decode zero-miss early exit must precede entry_barrier",
        )
        require("ld_host_16" in decode_body, "decode kernel must use ld_host_16")

        prefill_body = kernel_body("prefill_gather_nv12_split_kernel")
        require("ld_host_16" in prefill_body, "prefill kernel must use ld_host_16")

        dev_body = kernel_body("prefill_gather_nv12_split_dev_kernel")
        ov_match = re.search(r"ov\s*!=\s*0\s*\|\|\s*raw_nu\s*<=\s*0", dev_body)
        dev_entry = dev_body.find("entry_barrier")
        require(ov_match is not None, "dev kernel missing ov/raw_nu early exit")
        require(dev_entry >= 0, "dev kernel missing entry_barrier")
        require(
            ov_match.start() < dev_entry,
            "dev kernel early exit must precede entry_barrier",
        )
        require("ld_host_16" in dev_body, "dev kernel must use ld_host_16")
        require(
            re.search(r"lane\s*<\s*kUint4PerRow", dev_body) is not None,
            "dev kernel missing lane < kUint4PerRow guard",
        )

    suite.check(
        "source guards: early-exit before barrier and HOSTKV_HOST_LD_CG toggle",
        test_source_early_exit_and_host_load_toggle,
    )

    def test_layout_constants() -> None:
        require(NVFP4_RECORD_BYTES == 288, "record bytes mismatch")
        require(UINT4S_PER_ROW == 18, "uint4 count mismatch")
        require(NVFP4_RECORD_BYTES == UINT4S_PER_ROW * 16, "288 != 18*16")
        require("kRecordBytes = 288" in cleaned, "source kRecordBytes != 288")
        require("kUint4PerRow = 18" in cleaned, "source kUint4PerRow != 18")
        require(SYNC_WORDS == 16, "sync words != 16")
        for idx, name in (
            (0, "kSyncEntryFlag"),
            (1, "kSyncExitFlag"),
            (2, "kSyncEntryReady"),
            (3, "kSyncDoneCnt"),
            (4, "kSyncSeq"),
            (5, "kSyncErrFlag"),
            (6, "kSyncAbortCnt"),
            (7, "kSyncDedupCnt"),
            (8, "kSyncDedupOv"),
        ):
            require(f"{name} = {idx}" in cleaned, f"missing sync offset {name} = {idx}")

    suite.check("NVFP4 288 B record and 16-word sync layout constants", test_layout_constants)

    def test_optional_library_symbols() -> None:
        candidate = Path(lib_hint) if lib_hint else DEFAULT_LIB
        if not candidate.is_file():
            print(f"  [note] no compiled library at {candidate}; source symbol check only")
            return
        try:
            lib = ctypes.CDLL(str(candidate))
        except OSError as exc:
            raise AssertionError(f"failed to load {candidate}: {exc}") from exc
        for name in EXPECTED_SYMBOLS:
            require(hasattr(lib, name), f"missing symbol {name} in {candidate}")

    suite.check("compiled library exports all 9 symbols (when present)", test_optional_library_symbols)

    def test_dedup_reference_repeated() -> None:
        host_rows = 777728
        row_to_slot = [-1] * host_rows
        rng = random.Random(20261216)

        # N = 0
        u, remap, nu, ov = ref_dedup_call([], host_rows, 8, row_to_slot)
        require(u == [] and remap == [] and nu == 0 and ov == 0, "empty call mismatch")

        # N = 1 valid and N = 1 invalid
        u, remap, nu, ov = ref_dedup_call([12345], host_rows, 8, row_to_slot)
        require(u == [12345] and remap == [0] and nu == 1 and ov == 0, "N=1 valid mismatch")
        u, remap, nu, ov = ref_dedup_call([-1], host_rows, 8, row_to_slot)
        require(u == [] and remap == [-1] and nu == 0 and ov == 0, "N=1 invalid mismatch")

        # N = 4096 with duplicates and invalid entries, repeated calls reuse row_to_slot
        for call_idx in range(4):
            flat = [rng.randint(-30, 349) if rng.random() < 0.8 else rng.randint(0, 700) for _ in range(4096)]
            max_unique = 1024
            u, remap, nu, ov = ref_dedup_call(flat, host_rows, max_unique, row_to_slot)
            require(ov == 0, f"unexpected overflow in call {call_idx}")
            valid_rows = [r for r in flat if 0 <= r < host_rows]
            expected_unique = set(valid_rows)
            require(nu == len(expected_unique), f"unique count mismatch call {call_idx}")
            for i, r in enumerate(flat):
                if 0 <= r < host_rows:
                    s = remap[i]
                    require(s >= 0 and s < nu, f"bad remap slot at {i}: {s}")
                    require(u[s] == r, f"remapped unique mismatch at {i}")
                else:
                    require(remap[i] == -1, f"invalid remap at {i} != -1")

    suite.check("reference dedup_remap: N=0/1, duplicates, -1s, repeated calls", test_dedup_reference_repeated)

    def test_dedup_reference_overflow() -> None:
        host_rows = 777728
        row_to_slot = [-1] * host_rows

        # 200 unique rows, max_unique=50, repeated calls prove cleanup after overflow.
        flat = [(i % 200) if (i % 7) != 0 else -1 for i in range(2000)]
        for call_idx in range(3):
            require(all(v == -1 for v in row_to_slot), "row_to_slot dirty before call")
            u, remap, nu, ov = ref_dedup_call(flat, host_rows, 50, row_to_slot)
            require(ov == 1, f"overflow flag not set call {call_idx}")
            require(nu == 200, f"num_unique {nu} != 200")
            require(len(u) == 50, f"stored unique {len(u)} != 50")
            require(len(remap) == len(flat), "remap length mismatch")
            for i, r in enumerate(flat):
                if r < 0:
                    require(remap[i] == -1, "invalid row not -1 under overflow")
                else:
                    s = remap[i]
                    if s >= 0:
                        require(s < 50 and u[s] == r, "overflow remap property broken")
            # A subsequent normal call must still work on the cleaned row_to_slot.
            u2, remap2, nu2, ov2 = ref_dedup_call([7, 7, 8, -1, 9], host_rows, 100, row_to_slot)
            require(ov2 == 0 and nu2 == 3, "post-overflow normal call broken")
            for i, r in enumerate([7, 7, 8, -1, 9]):
                if r < 0:
                    require(remap2[i] == -1, "post-overflow invalid mapping")
                else:
                    require(u2[remap2[i]] == r, "post-overflow mapping mismatch")

        # Out-of-range row overflow, cleanup still leaves all -1.
        flat2 = list(range(100)) + [host_rows, host_rows + 5, -5, 3, 3]
        u, remap, nu, ov = ref_dedup_call(flat2, host_rows, 200, row_to_slot)
        require(ov == 1, "out-of-range overflow not flagged")
        require(nu == 100 and len(u) == 100, "out-of-range unique count mismatch")
        require(remap[100] == -1 and remap[101] == -1 and remap[102] == -1,
                "out-of-range rows not remapped to -1")

    suite.check("reference dedup_remap: overflow + out-of-range + cleanup to all -1", test_dedup_reference_overflow)

    def test_decode_split_coverage() -> None:
        cases = [
            (2, 1, [0, 1]),
            (6, 7, [0, 1, 7, 3, -2, 99]),
            (1, 512, [512]),
            (6, 512, [0, 1, 7, 63, 511, 512]),
            (48, 512, [(i * 37) % 513 for i in range(48)]),
            (192, 512, [((i * 101) % 513) for i in range(192)]),
        ]
        cases[4][2][0] = 0
        cases[4][2][-1] = 512
        cases[5][2][0] = 0
        cases[5][2][1] = 512
        for T, topk, counts in cases:
            h0 = simulate_decode_handled(T, topk, counts, 0)
            h1 = simulate_decode_handled(T, topk, counts, 1)
            s0, s1 = set(h0), set(h1)
            require(len(s0) == len(h0), "rank 0 duplicate k")
            require(len(s1) == len(h1), "rank 1 duplicate k")
            require(not (s0 & s1), "rank 0/1 work overlap")
            expected = set()
            for t in range(T):
                cnt = max(0, min(int(counts[t]), topk))
                expected.update((t, k) for k in range(cnt))
            require(s0 | s1 == expected, f"incomplete coverage T={T} topk={topk}")
            for t in range(T):
                c0 = sum(1 for tt, _ in h0 if tt == t)
                c1 = sum(1 for tt, _ in h1 if tt == t)
                require(abs(c0 - c1) <= 1, f"unbalanced split t={t}")
                cnt = max(0, min(int(counts[t]), topk))
                require(c0 + c1 == cnt, f"total count mismatch t={t}")
                if cnt % 2 == 0:
                    require(c0 == cnt // 2 and c1 == cnt // 2, f"non-50/50 even split t={t}")
        # exact 50/50 at full 512: 256 each
        require(len(simulate_decode_handled(1, 512, [512], 0)) == 256, "rank 0 not 256")
        require(len(simulate_decode_handled(1, 512, [512], 1)) == 256, "rank 1 not 256")

    suite.check("reference NV12 decode split: disjoint 50/50 full coverage", test_decode_split_coverage)

    def test_prefill_split_coverage() -> None:
        for num_unique in (1, 7, 8, 768, 16384, 65536):
            h0 = simulate_prefill_handled(num_unique, 0)
            h1 = simulate_prefill_handled(num_unique, 1)
            s0, s1 = set(h0), set(h1)
            require(len(s0) == len(h0) and len(s1) == len(h1), "prefill duplicate idx")
            require(not (s0 & s1), "prefill rank overlap")
            require(s0 | s1 == set(range(num_unique)), f"prefill coverage {num_unique}")
            require(abs(len(h0) - len(h1)) <= 1, f"prefill imbalance {num_unique}")

    suite.check("reference NV12 prefill split: disjoint 50/50 full coverage", test_prefill_split_coverage)

    def test_split_byte_simulation() -> None:
        host_rows = 16
        host = [bytes(((r * 31 + j * 17 + 5) & 0xFF) for j in range(NVFP4_RECORD_BYTES)) for r in range(host_rows)]
        T, topk, slab_slots = 4, 8, 40
        swap_h = [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [15, 14, -1, 12, 11, 99, 10, 9],
            [3, 3, 3, 3, 3, 3, 3, 3],
            [8, 7, 6, -5, 4, 3, 2, 1],
        ]
        swap_d = [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [8, 9, 10, 11, 12, 13, 14, 15],
            [16, 17, 18, 19, 20, 21, 22, 23],
            [24, 25, 26, 27, 28, 29, 30, 31],
        ]
        counts = [8, 6, 2, 7]
        sentinel = bytearray([0xA5] * NVFP4_RECORD_BYTES)
        slabs = [[bytearray(sentinel) for _ in range(slab_slots)] for _ in range(2)]
        # Each rank writes its own local slab and the peer slab for its k parity.
        for local_idx in (0, 1):
            for t in range(T):
                cnt = max(0, min(counts[t], topk))
                for wid in range(8):
                    k = local_idx + 2 * wid
                    while k < cnt:
                        h = swap_h[t][k]
                        d = swap_d[t][k]
                        if 0 <= h < host_rows and 0 <= d < slab_slots:
                            for target in (local_idx, 1 - local_idx):
                                slabs[target][d] = bytearray(host[h])
                        k += 16
        for target in (0, 1):
            for t in range(T):
                for k in range(topk):
                    d = swap_d[t][k]
                    if k < counts[t]:
                        h = swap_h[t][k]
                        got = bytes(slabs[target][d])
                        if 0 <= h < host_rows:
                            require(got == host[h], f"slab {target} row t={t} k={k} mismatch")
        # Every valid (t, k) copied exactly once across the two ranks.
        all_handled = simulate_decode_handled(T, topk, counts, 0) + simulate_decode_handled(T, topk, counts, 1)
        valid_handled = [
            (t, k) for (t, k) in all_handled
            if 0 <= swap_h[t][k] < host_rows and 0 <= swap_d[t][k] < slab_slots
        ]
        require(len(valid_handled) == len(set(valid_handled)), "duplicate transfer in split")

    suite.check("reference NV12 decode split byte-copy + guard simulation", test_split_byte_simulation)

    def test_prefill_byte_simulation() -> None:
        host_rows = 16
        host = [bytes(((r * 13 + j * 7 + 1) & 0xFF) for j in range(NVFP4_RECORD_BYTES)) for r in range(host_rows)]
        num_unique = 21
        cap = 24
        unique_rows = [(i * 5 + 3) % host_rows for i in range(num_unique)]
        unique_rows[4] = -1
        unique_rows[9] = 1000
        sentinel = bytearray([0x5A] * NVFP4_RECORD_BYTES)
        staging = [[bytearray(sentinel) for _ in range(cap)] for _ in range(2)]
        for local_idx in (0, 1):
            for idx in simulate_prefill_handled(num_unique, local_idx):
                if idx < cap:
                    h = unique_rows[idx]
                    if 0 <= h < host_rows:
                        for target in (local_idx, 1 - local_idx):
                            staging[target][idx] = bytearray(host[h])
        for target in (0, 1):
            for idx in range(num_unique):
                h = unique_rows[idx]
                if 0 <= h < host_rows:
                    require(bytes(staging[target][idx]) == host[h], f"staging {target} idx {idx}")
                else:
                    require(bytes(staging[target][idx]) == bytes(sentinel), "invalid row overwritten")
            for idx in range(num_unique, cap):
                require(bytes(staging[target][idx]) == bytes(sentinel), "staging tail overwritten")

    suite.check("reference NV12 prefill split byte-copy + guard simulation", test_prefill_byte_simulation)

    def test_barrier_sync_model() -> None:
        # Model both partners over 50 back-to-back generations with no host reset.
        local = [0] * SYNC_WORDS
        peer = [0] * SYNC_WORDS
        for call in range(1, 51):
            gen0 = u32_sequence(local[SYNC_SEQ] + 1)
            gen1 = u32_sequence(peer[SYNC_SEQ] + 1)
            require(gen0 == call and gen1 == call, "generation sequence diverged")
            # entry flag exchange
            peer_of_0 = peer  # rank 0 writes rank 1's buffer
            peer_of_0[SYNC_ENTRY_FLAG] = gen0
            local[SYNC_ENTRY_FLAG] = gen1
            require(local[SYNC_ENTRY_FLAG] == gen0, "entry flag mismatch")
            require(peer[SYNC_ENTRY_FLAG] == gen1, "peer entry flag mismatch")
            # exit: each side is last CTA of its own grid
            local[SYNC_DONE_CNT] = 0
            peer[SYNC_DONE_CNT] = 0
            local[SYNC_SEQ] = gen0
            peer[SYNC_SEQ] = gen1
            peer[SYNC_EXIT_FLAG] = gen0
            local[SYNC_EXIT_FLAG] = gen1
            require(local[SYNC_EXIT_FLAG] == gen0 and peer[SYNC_EXIT_FLAG] == gen1,
                    "exit flag mismatch")
            require(local[SYNC_DONE_CNT] == 0 and peer[SYNC_DONE_CNT] == 0,
                    "done counter not re-armed")

    suite.check("sync state model: 50 back-to-back graph-safe generations", test_barrier_sync_model)

    return suite.summary()


# ---------------------------------------------------------------------------
# ctypes library wrapper
# ---------------------------------------------------------------------------
class HostKVLib:
    def __init__(self, so_path: Path):
        self.so_path = so_path
        self.lib = ctypes.CDLL(str(so_path))
        for name, argtypes in ARG_TYPES.items():
            fn = getattr(self.lib, name)
            fn.argtypes = list(argtypes)
            fn.restype = ctypes.c_int

    @staticmethod
    def _p(value) -> ctypes.c_void_p:
        return ctypes.c_void_p(int(value))

    def ipc_get_handle(self, dev_ptr: int) -> tuple[int, bytes]:
        buf = (ctypes.c_uint8 * 64)()
        rc = self.lib.sm80_ipc_get_handle(
            self._p(dev_ptr), ctypes.c_void_p(ctypes.addressof(buf))
        )
        return int(rc), bytes(buf)

    def ipc_open_handle(self, raw: bytes) -> tuple[int, int]:
        require(len(raw) == 64, "IPC handle must be 64 bytes")
        buf = (ctypes.c_uint8 * 64).from_buffer_copy(raw)
        out = ctypes.c_uint64(0)
        rc = self.lib.sm80_ipc_open_handle(
            ctypes.c_void_p(ctypes.addressof(buf)),
            ctypes.c_void_p(ctypes.addressof(out)),
        )
        return int(rc), int(out.value)

    def ipc_close_handle(self, dev_ptr: int) -> int:
        return int(self.lib.sm80_ipc_close_handle(ctypes.c_uint64(int(dev_ptr))))

    def decode(
        self,
        host_ptr: int,
        host_rows: int,
        local_slab_ptr: int,
        peer_slab_ptr: int,
        slab_slots: int,
        swap_h_ptr: int,
        swap_d_ptr: int,
        swap_c_ptr: int,
        T: int,
        topk: int,
        local_sync_ptr: int,
        peer_sync_ptr: int,
        local_idx: int,
        stream_ptr: int,
        spin_cycles: int = 0,
    ) -> int:
        return int(
            self.lib.sm80_hisparse_gather_nv12_split(
                self._p(host_ptr),
                ctypes.c_int64(host_rows),
                self._p(local_slab_ptr),
                self._p(peer_slab_ptr),
                ctypes.c_int64(slab_slots),
                self._p(swap_h_ptr),
                self._p(swap_d_ptr),
                self._p(swap_c_ptr),
                ctypes.c_int(T),
                ctypes.c_int(topk),
                self._p(local_sync_ptr),
                self._p(peer_sync_ptr),
                ctypes.c_int(local_idx),
                ctypes.c_uint64(spin_cycles),
                self._p(stream_ptr),
            )
        )

    def prefill(
        self,
        host_ptr: int,
        host_rows: int,
        local_staging_ptr: int,
        peer_staging_ptr: int,
        staging_cap_rows: int,
        unique_rows_ptr: int,
        num_unique: int,
        local_sync_ptr: int,
        peer_sync_ptr: int,
        local_idx: int,
        stream_ptr: int,
        spin_cycles: int = 0,
    ) -> int:
        return int(
            self.lib.sm80_prefill_gather_nv12_split(
                self._p(host_ptr),
                ctypes.c_int64(host_rows),
                self._p(local_staging_ptr),
                self._p(peer_staging_ptr),
                ctypes.c_int64(staging_cap_rows),
                self._p(unique_rows_ptr),
                ctypes.c_int(num_unique),
                self._p(local_sync_ptr),
                self._p(peer_sync_ptr),
                ctypes.c_int(local_idx),
                ctypes.c_uint64(spin_cycles),
                self._p(stream_ptr),
            )
        )

    def prefill_dev(
        self,
        host_ptr: int,
        host_rows: int,
        local_staging_ptr: int,
        peer_staging_ptr: int,
        staging_cap_rows: int,
        unique_rows_ptr: int,
        num_unique_ptr: int,
        overflow_ptr: int,
        max_unique_bound: int,
        local_sync_ptr: int,
        peer_sync_ptr: int,
        local_idx: int,
        stream_ptr: int,
        spin_cycles: int = 0,
    ) -> int:
        return int(
            self.lib.sm80_prefill_gather_nv12_split_dev(
                self._p(host_ptr),
                ctypes.c_int64(host_rows),
                self._p(local_staging_ptr),
                self._p(peer_staging_ptr),
                ctypes.c_int64(staging_cap_rows),
                self._p(unique_rows_ptr),
                self._p(num_unique_ptr),
                self._p(overflow_ptr),
                ctypes.c_int(max_unique_bound),
                self._p(local_sync_ptr),
                self._p(peer_sync_ptr),
                ctypes.c_int(local_idx),
                ctypes.c_uint64(spin_cycles),
                self._p(stream_ptr),
            )
        )

    def dedup_nv12_split(
        self,
        flat_ptr: int,
        N: int,
        row_to_slot_ptr: int,
        host_rows: int,
        unique_ptr: int,
        remapped_ptr: int,
        num_unique_ptr: int,
        overflow_ptr: int,
        max_unique: int,
        local_staging_ptr: int,
        peer_staging_ptr: int,
        staging_cap_bytes: int,
        local_sync_ptr: int,
        peer_sync_ptr: int,
        local_idx: int,
        stream_ptr: int,
        spin_cycles: int = 0,
    ) -> int:
        return int(
            self.lib.sm80_prefill_dedup_nv12_split(
                self._p(flat_ptr),
                ctypes.c_int64(N),
                self._p(row_to_slot_ptr),
                ctypes.c_int64(host_rows),
                self._p(unique_ptr),
                self._p(remapped_ptr),
                self._p(num_unique_ptr),
                self._p(overflow_ptr),
                ctypes.c_int(max_unique),
                self._p(local_staging_ptr),
                self._p(peer_staging_ptr),
                ctypes.c_int64(staging_cap_bytes),
                self._p(local_sync_ptr),
                self._p(peer_sync_ptr),
                ctypes.c_int(local_idx),
                ctypes.c_uint64(spin_cycles),
                self._p(stream_ptr),
            )
        )

    def island_barrier(
        self,
        local_sync_ptr: int,
        peer_sync_ptr: int,
        spin_cycles: int = 0,
        stream_ptr: int = 0,
    ) -> int:
        return int(
            self.lib.sm80_nv12_island_barrier(
                self._p(local_sync_ptr),
                self._p(peer_sync_ptr),
                ctypes.c_uint64(spin_cycles),
                self._p(stream_ptr),
            )
        )

    def dedup_remap(
        self,
        flat_ptr: int,
        N: int,
        row_to_slot_ptr: int,
        host_num_rows: int,
        unique_ptr: int,
        remapped_ptr: int,
        num_unique_ptr: int,
        overflow_ptr: int,
        max_unique: int,
        stream_ptr: int,
    ) -> int:
        return int(
            self.lib.sm80_prefill_dedup_remap(
                self._p(flat_ptr),
                ctypes.c_int64(N),
                self._p(row_to_slot_ptr),
                ctypes.c_int64(host_num_rows),
                self._p(unique_ptr),
                self._p(remapped_ptr),
                self._p(num_unique_ptr),
                self._p(overflow_ptr),
                ctypes.c_int(max_unique),
                self._p(stream_ptr),
            )
        )


def compile_lib(cu_path: Path, so_path: Path, verbose: bool = True) -> None:
    cmd = [
        "nvcc",
        "-O3",
        "-std=c++17",
        "-arch=sm_80",
        "-shared",
        "-Xcompiler",
        "-fPIC",
        "-Xptxas=-v",
        "-o",
        str(so_path),
        str(cu_path),
    ]
    if verbose:
        print("$ " + " ".join(cmd), flush=True)
    try:
        res = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise SystemExit(f"nvcc not found: {exc}") from exc
    out = (res.stdout or "") + (res.stderr or "")
    if verbose:
        for line in out.splitlines():
            if any(k in line for k in ("spill", "stack frame", "registers", "entry function", "error")):
                print("  " + line.strip(), flush=True)
    if res.returncode != 0:
        raise SystemExit(f"nvcc failed ({res.returncode}):\n{out}")
    bad_lines = []
    zero_kernels = 0
    for line in out.splitlines():
        if "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in line:
            zero_kernels += 1
        if "spill" in line and "0 bytes spill stores, 0 bytes spill loads" not in line:
            bad_lines.append(line)
        m = re.search(r"(\d+) bytes stack frame", line)
        if m and int(m.group(1)) != 0:
            bad_lines.append(line)
    if bad_lines:
        raise SystemExit("nonzero stack frame or spill detected:\n" + "\n".join(bad_lines))
    if verbose:
        print(f"  -> {so_path} ({zero_kernels} kernels with 0 B stack/0 B spill)", flush=True)


# ---------------------------------------------------------------------------
# GPU test: dedup_remap (single GPU / all ranks)
# ---------------------------------------------------------------------------
def _check_row_to_slot_clean(row_to_slot, name: str) -> None:
    import torch

    if not bool(torch.all(row_to_slot == -1).item()):
        bad = int((row_to_slot != -1).sum().item())
        raise AssertionError(f"{name}: row_to_slot has {bad} non-(-1) entries")


def _check_dedup_result(
    flat_buf,
    remapped_buf,
    unique_buf,
    N: int,
    host_num_rows: int,
    max_unique: int,
    nu: int,
    ov: int,
    name: str,
    expect_overflow: bool | None = None,
) -> None:
    import torch

    if expect_overflow is not None:
        require((ov != 0) == expect_overflow, f"{name}: overflow={ov}, expected {expect_overflow}")
    require(nu >= 0, f"{name}: negative num_unique")
    if N == 0:
        require(nu == 0 and ov == 0, f"{name}: N=0 counters not zero")
        return
    flat = flat_buf[:N]
    rem = remapped_buf[:N]
    valid = (flat >= 0) & (flat < host_num_rows)
    if bool(valid.any().item()):
        require(bool(torch.all(rem[~valid] == -1).item()), f"{name}: invalid remapped != -1")
        rv = rem[valid]
        ok = rv >= 0
        require(bool(torch.all((rv == -1) | (ok & (rv < max_unique))).item()),
                f"{name}: remapped slot outside [0,max_unique)")
        if bool(ok.any().item()):
            idx = rv[ok].long()
            require(bool(torch.all(idx < max(nu, 1)).item()), f"{name}: remap >= num_unique")
            got = unique_buf[:nu][idx]
            want = flat[valid][ok]
            require(torch.equal(got, want), f"{name}: unique[remapped] != flat")
    else:
        require(bool(torch.all(rem == -1).item()), f"{name}: all-invalid remap != -1")


def run_dedup_gpu_tests(lib: HostKVLib, device, rank: int = 0) -> int:
    import torch

    passed = 0
    stream = lambda: int(torch.cuda.current_stream(device).cuda_stream)  # noqa: E731
    host_rows = 777728
    max_n = 524288
    max_unique_cap = max_n

    row_to_slot = torch.full((host_rows,), -1, dtype=torch.int32, device=device)
    unique_buf = torch.empty((max_unique_cap,), dtype=torch.int32, device=device)
    remapped_buf = torch.empty((max_n,), dtype=torch.int32, device=device)
    flat_buf = torch.empty((max_n,), dtype=torch.int32, device=device)
    num_unique = torch.zeros((1,), dtype=torch.int32, device=device)
    overflow = torch.zeros((1,), dtype=torch.int32, device=device)

    def call_dedup(N: int, max_unique: int, flat_ptr: int | None = None,
                   row_ptr: int | None = None, remapped_ptr: int | None = None,
                   max_unique_override: int | None = None) -> int:
        return lib.dedup_remap(
            flat_buf.data_ptr() if flat_ptr is None else flat_ptr,
            N,
            row_to_slot.data_ptr() if row_ptr is None else row_ptr,
            host_rows,
            unique_buf.data_ptr(),
            remapped_buf.data_ptr() if remapped_ptr is None else remapped_ptr,
            num_unique.data_ptr(),
            overflow.data_ptr(),
            max_unique if max_unique_override is None else max_unique_override,
            stream(),
        )

    def report(msg: str) -> None:
        nonlocal passed
        passed += 1
        if rank == 0:
            print(f"[PASS] {msg}", flush=True)

    # N = 0; also verify the reset kernel clears pre-dirtied counters.
    num_unique.fill_(7)
    overflow.fill_(1)
    rc = call_dedup(0, 8)
    require(rc == 0, f"dedup N=0 rc={rc}")
    torch.cuda.synchronize(device)
    require(int(num_unique.item()) == 0 and int(overflow.item()) == 0, "N=0 counter reset failed")
    _check_row_to_slot_clean(row_to_slot, "N=0")
    report("dedup_remap N=0 (counter reset, row_to_slot clean)")

    # N = 1 valid and invalid
    for flat_val, expect_nu in ((123, 1), (-7, 0)):
        flat_buf[0] = flat_val
        rc = call_dedup(1, 8)
        require(rc == 0, "dedup N=1 rc")
        torch.cuda.synchronize(device)
        nu = int(num_unique.item())
        ov = int(overflow.item())
        require(ov == 0 and nu == expect_nu, f"N=1 {flat_val}: nu={nu} ov={ov}")
        if flat_val >= 0:
            require(int(remapped_buf[0].item()) == 0 and int(unique_buf[0].item()) == flat_val,
                    "N=1 valid mapping wrong")
        else:
            require(int(remapped_buf[0].item()) == -1, "N=1 invalid mapping wrong")
        _check_row_to_slot_clean(row_to_slot, f"N=1 {flat_val}")
    report("dedup_remap N=1 valid/invalid")

    # N = 1000 with duplicates and -1s
    g = torch.Generator(device="cpu").manual_seed(101)
    flat_cpu = torch.randint(0, 300, (1000,), dtype=torch.int32, generator=g)
    neg_mask = torch.rand((1000,), generator=g) < 0.2
    flat_cpu[neg_mask] = -1
    expected_unique = int(torch.unique(flat_cpu[flat_cpu >= 0]).numel())
    flat_buf[:1000].copy_(flat_cpu)
    rc = call_dedup(1000, 10000)
    require(rc == 0, "dedup N=1000 rc")
    torch.cuda.synchronize(device)
    nu = int(num_unique.item())
    ov = int(overflow.item())
    require(ov == 0, f"N=1000 ov={ov}")
    require(nu == expected_unique, f"N=1000 nu={nu} expected {expected_unique}")
    _check_dedup_result(flat_buf, remapped_buf, unique_buf, 1000, host_rows, 10000, nu, ov,
                        "N=1000", expect_overflow=False)
    _check_row_to_slot_clean(row_to_slot, "N=1000")
    report(f"dedup_remap N=1000 duplicates/-1s (unique={nu})")

    # N = 524288 with duplicates/-1s
    gg = torch.Generator(device=device).manual_seed(4242)
    flat_buf[:max_n].copy_(torch.randint(-10, 5000, (max_n,), dtype=torch.int32,
                                         generator=gg, device=device))
    rc = call_dedup(max_n, max_n)
    require(rc == 0, "dedup N=524288 rc")
    torch.cuda.synchronize(device)
    nu = int(num_unique.item())
    ov = int(overflow.item())
    require(ov == 0, f"N=524288 ov={ov}")
    valid = flat_buf[:max_n] >= 0
    expected_unique = int(torch.unique(flat_buf[:max_n][valid]).numel())
    require(nu == expected_unique, f"N=524288 nu={nu} expected {expected_unique}")
    _check_dedup_result(flat_buf, remapped_buf, unique_buf, max_n, host_rows, max_n, nu, ov,
                        "N=524288", expect_overflow=False)
    _check_row_to_slot_clean(row_to_slot, "N=524288")
    report(f"dedup_remap N=524288 duplicates/-1s (unique={nu})")

    # Overflow: 200 unique rows but max_unique=50, repeated 3x on same row_to_slot.
    flat_ov = (torch.arange(2000, dtype=torch.int32) % 200)
    flat_ov[::7] = -1
    # Ensure all 200 values still appear after masking.
    flat_ov_cpu = flat_ov.clone()
    for i in range(200):
        if int((flat_ov_cpu == i).sum().item()) == 0:
            flat_ov_cpu[i] = i
    flat_buf[:2000].copy_(flat_ov_cpu)
    for it in range(3):
        rc = call_dedup(2000, 50)
        require(rc == 0, "dedup overflow rc")
        torch.cuda.synchronize(device)
        nu = int(num_unique.item())
        ov = int(overflow.item())
        require(ov == 1, f"overflow iter {it}: ov={ov}")
        require(nu == 200, f"overflow iter {it}: nu={nu} != 200")
        _check_dedup_result(flat_buf, remapped_buf, unique_buf, 2000, host_rows, 50, nu, ov,
                            f"overflow iter {it}", expect_overflow=True)
        _check_row_to_slot_clean(row_to_slot, f"overflow iter {it}")
    report("dedup_remap overflow (200 unique, max_unique=50, 3 repeated calls)")

    # Out-of-range row overflow + cleanup
    flat_oor = list(range(100)) + [host_rows, host_rows + 5, -5, 3, 3]
    flat_buf[:len(flat_oor)].copy_(torch.tensor(flat_oor, dtype=torch.int32))
    rc = call_dedup(len(flat_oor), 200)
    require(rc == 0, "dedup out-of-range rc")
    torch.cuda.synchronize(device)
    nu = int(num_unique.item())
    ov = int(overflow.item())
    require(ov == 1, f"out-of-range ov={ov} != 1")
    require(nu == 100, f"out-of-range nu={nu} != 100")
    _check_dedup_result(flat_buf, remapped_buf, unique_buf, len(flat_oor), host_rows, 200,
                        nu, ov, "out-of-range", expect_overflow=True)
    _check_row_to_slot_clean(row_to_slot, "out-of-range")
    require(int(remapped_buf[100].item()) == -1 and int(remapped_buf[101].item()) == -1,
            "out-of-range remap not -1")
    report("dedup_remap out-of-range row overflow + row_to_slot cleanup")

    # Normal call after overflow must still work.
    post = [7, 7, 8, -1, 9]
    flat_buf[:len(post)].copy_(torch.tensor(post, dtype=torch.int32))
    rc = call_dedup(len(post), 100)
    require(rc == 0, "dedup post-overflow rc")
    torch.cuda.synchronize(device)
    nu = int(num_unique.item())
    ov = int(overflow.item())
    require(ov == 0 and nu == 3, f"post-overflow nu={nu} ov={ov}")
    _check_dedup_result(flat_buf, remapped_buf, unique_buf, len(post), host_rows, 100, nu, ov,
                        "post-overflow", expect_overflow=False)
    _check_row_to_slot_clean(row_to_slot, "post-overflow")
    report("dedup_remap clean normal call after overflow")

    # Invalid arguments fail closed.
    bad_calls = [
        call_dedup(10, 0),  # max_unique <= 0
        call_dedup(-1, 10),  # N < 0
        call_dedup(10, 10, flat_ptr=0),  # null flat when N>0
        call_dedup(10, 10, row_ptr=row_to_slot.data_ptr() + 1),  # misaligned int32
    ]
    for rc in bad_calls:
        require(rc < 0, f"invalid dedup args returned {rc} >= 0")
    report("dedup_remap invalid args fail closed (negative rc)")

    # Island barrier invalid args fail closed (no GPU launch on bad args).
    probe = torch.zeros((32,), dtype=torch.int32, device=device)
    bad_island = [
        lib.island_barrier(0, probe.data_ptr(), 0, 0),
        lib.island_barrier(probe.data_ptr(), 0, 0, 0),
        lib.island_barrier(probe.data_ptr() + 1, probe.data_ptr() + 4, 0, 0),
        lib.island_barrier(probe.data_ptr(), probe.data_ptr() + 2, 0, 0),
    ]
    for rc in bad_island:
        require(rc < 0, f"invalid island barrier args returned {rc} >= 0")
    report("nv12_island_barrier invalid args fail closed (negative rc)")

    return passed


# ---------------------------------------------------------------------------
# GPU test: multi-GPU IPC + gather + graph + prefill + benchmark
# ---------------------------------------------------------------------------
def _make_host_cache(host_rows: int, device) -> "torch.Tensor":
    import torch

    g = torch.Generator(device="cpu").manual_seed(20261216)
    host = torch.randint(0, 256, (host_rows, NVFP4_RECORD_BYTES), dtype=torch.uint8, generator=g)
    host = host.pin_memory()
    require(host.data_ptr() % 16 == 0, "pinned host cache not 16B aligned")
    return host


def _make_swap_case(T: int, topk: int, counts: list[int], seed: int, host_rows: int):
    import torch

    g = torch.Generator(device="cpu").manual_seed(seed)
    h = torch.randint(0, host_rows, (T, topk), dtype=torch.int32, generator=g)
    d = torch.arange(T * topk, dtype=torch.int32).reshape(T, topk)
    c = torch.tensor(counts, dtype=torch.int32)
    require(c.numel() == T, "counts length mismatch")
    return h, d, c


def _build_ref_slab(
    host_cpu,
    swap_h_cpu,
    swap_d_cpu,
    swap_c_cpu,
    topk: int,
    slab_slots: int,
    ref=None,
    init_val: int = 0xA5,
):
    import torch

    if ref is None:
        ref = torch.full((slab_slots, NVFP4_RECORD_BYTES), init_val, dtype=torch.uint8)
    T = int(swap_c_cpu.numel())
    if T == 0:
        return ref
    k = torch.arange(topk, dtype=torch.int64).unsqueeze(0)
    h = swap_h_cpu.to(torch.int64)
    d = swap_d_cpu.to(torch.int64)
    c = swap_c_cpu.to(torch.int64)
    valid = (
        (k < c.unsqueeze(1))
        & (h >= 0)
        & (h < host_cpu.shape[0])
        & (d >= 0)
        & (d < slab_slots)
    )
    if bool(valid.any().item()):
        ref[d[valid]] = host_cpu[h[valid]]
    return ref


def _exchange_open(lib: HostKVLib, tensor, dist, rank: int, world: int, device, label: str) -> int:
    import torch

    rc, raw = lib.ipc_get_handle(tensor.data_ptr())
    require(rc == 0, f"{label}: ipc_get_handle rc={rc}")
    h_gpu = torch.tensor(list(raw), dtype=torch.uint8, device=device)
    gathered = [torch.empty(64, dtype=torch.uint8, device=device) for _ in range(world)]
    dist.all_gather(gathered, h_gpu)
    partner = rank ^ 1
    require(partner < world, f"bad island partner {partner} for world {world}")
    partner_raw = bytes(gathered[partner].cpu().tolist())
    rc, ptr = lib.ipc_open_handle(partner_raw)
    require(rc == 0 and ptr != 0, f"{label}: ipc_open_handle rc={rc} ptr={ptr}")
    return ptr


def _read_sync(sync_tensor, expected_seq: int | None, label: str) -> None:
    s = sync_tensor[:SYNC_WORDS].cpu().tolist()
    require(s[SYNC_DONE_CNT] == 0, f"{label}: done_cnt={s[SYNC_DONE_CNT]} != 0")
    require(s[SYNC_ERR_FLAG] == 0, f"{label}: err_flag={s[SYNC_ERR_FLAG]} != 0")
    if expected_seq is not None:
        require(s[SYNC_SEQ] == expected_seq,
                f"{label}: seq={s[SYNC_SEQ]} expected {expected_seq}")
        require(u32_sequence(s[SYNC_ENTRY_FLAG]) == expected_seq,
                f"{label}: entry_flag={s[SYNC_ENTRY_FLAG]} expected {expected_seq}")
        require(u32_sequence(s[SYNC_EXIT_FLAG]) == expected_seq,
                f"{label}: exit_flag={s[SYNC_EXIT_FLAG]} expected {expected_seq}")
        require(u32_sequence(s[SYNC_ENTRY_READY]) == expected_seq,
                f"{label}: entry_ready={s[SYNC_ENTRY_READY]} expected {expected_seq}")


def run_multi_gpu_tests(
    lib: HostKVLib,
    device,
    device_index: int,
    rank: int,
    local_rank: int,
    world: int,
    dist,
) -> int:
    import torch

    passed = 0

    def report(msg: str) -> None:
        nonlocal passed
        passed += 1
        if rank == 0:
            print(f"[PASS] {msg}", flush=True)

    host_rows = 131072
    host_cpu = _make_host_cache(host_rows, device)
    host_np = host_cpu  # CPU pinned tensor; used for references

    # Allocate IPC-exposed buffers from fresh cudaMalloc segments (each one base).
    # A single 20 MiB sync allocation (PyTorch large segment size) fills one
    # segment exactly; decode sync is at offset 0 and prefill sync at offset 64 B
    # inside the same exchange-opened allocation. Slab (27 MiB) and staging
    # (18 MiB) are then each larger than the previous segment's leftover.
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    sync_all = torch.zeros((20 * 1024 * 1024 // 4,), dtype=torch.int32, device=device)
    sync_decode = sync_all[:SYNC_WORDS]
    sync_prefill = sync_all[SYNC_WORDS : 2 * SYNC_WORDS]
    local_slab = torch.empty((192 * 512, NVFP4_RECORD_BYTES), dtype=torch.uint8, device=device)
    local_staging = torch.empty((65536, NVFP4_RECORD_BYTES), dtype=torch.uint8, device=device)
    slab_slots = 192 * 512
    staging_cap = 65536
    local_idx = local_rank & 1
    require(local_idx == (rank & 1), "expected single-node rank==local_rank")

    # Exchange real CUDA IPC handles with the island partner (0<->1, 2<->3).
    partner = rank ^ 1
    require(partner < world and (partner & 1) == (rank & 1) ^ 1, "bad island pair mapping")
    peer_sync_all = _exchange_open(lib, sync_all, dist, rank, world, device, "sync_all")
    peer_sync_decode = peer_sync_all
    peer_sync_prefill = peer_sync_all + SYNC_WORDS * 4
    peer_slab = _exchange_open(lib, local_slab, dist, rank, world, device, "local_slab")
    peer_staging = _exchange_open(lib, local_staging, dist, rank, world, device, "local_staging")
    opened_ptrs = [peer_sync_all, peer_slab, peer_staging]
    dist.barrier()
    report(f"CUDA IPC handle exchange (rank {rank} partner {partner}, 3 buffers)")

    try:
        # ------------------------------------------------------------------
        # Decode gather sweep: T = 1, 6, 48, 192, swap_c in 0..512
        # ------------------------------------------------------------------
        expected_seq_decode = 0
        topk = 512
        cases = []
        cases.append((1, [512], 3101))
        cases.append((6, [0, 1, 7, 63, 511, 512], 3102))
        c48 = [(i * 37) % 513 for i in range(48)]
        c48[0] = 0
        c48[-1] = 512
        cases.append((48, c48, 3103))
        c192 = [(i * 101) % 513 for i in range(192)]
        c192[0] = 0
        c192[1] = 512
        cases.append((192, c192, 3104))

        for T, counts, seed in cases:
            h_cpu, d_cpu, c_cpu = _make_swap_case(T, topk, counts, seed, host_rows)
            h_gpu = h_cpu.to(device)
            d_gpu = d_cpu.to(device)
            c_gpu = c_cpu.to(device)
            local_slab.fill_(0xA5)
            ref_cpu = _build_ref_slab(host_np, h_cpu, d_cpu, c_cpu, topk, slab_slots)
            ref_gpu = ref_cpu.to(device)
            dist.barrier()
            torch.cuda.synchronize(device)
            rc = lib.decode(
                host_cpu.data_ptr(),
                host_rows,
                local_slab.data_ptr(),
                peer_slab,
                slab_slots,
                h_gpu.data_ptr(),
                d_gpu.data_ptr(),
                c_gpu.data_ptr(),
                T,
                topk,
                sync_decode.data_ptr(),
                peer_sync_decode,
                local_idx,
                int(torch.cuda.current_stream(device).cuda_stream),
                spin_cycles=0,
            )
            require(rc == 0, f"decode T={T} rc={rc}")
            torch.cuda.synchronize(device)
            expected_seq_decode += 1
            _read_sync(sync_decode, expected_seq_decode, f"decode T={T}")
            require(torch.equal(local_slab, ref_gpu), f"decode T={T}: slab bit mismatch")
            report(f"decode gather T={T} topk={topk} swap_c=0..512 bit-exact")

        # ------------------------------------------------------------------
        # Decode zero-miss early-exit: zero barriers and unchanged sync seq
        # ------------------------------------------------------------------
        for T_zero in (1, 6, 48, 192):
            hz, dz, cz = _make_swap_case(
                T_zero, topk, [0] * T_zero, 3200 + T_zero, host_rows
            )
            hz_gpu = hz.to(device)
            dz_gpu = dz.to(device)
            cz_gpu = cz.to(device)
            torch.cuda.synchronize(device)
            before_slab = local_slab[:4096].clone()
            dist.barrier()
            torch.cuda.synchronize(device)
            rc = lib.decode(
                host_cpu.data_ptr(),
                host_rows,
                local_slab.data_ptr(),
                peer_slab,
                slab_slots,
                hz_gpu.data_ptr(),
                dz_gpu.data_ptr(),
                cz_gpu.data_ptr(),
                T_zero,
                topk,
                sync_decode.data_ptr(),
                peer_sync_decode,
                local_idx,
                int(torch.cuda.current_stream(device).cuda_stream),
                spin_cycles=0,
            )
            require(rc == 0, f"zero-miss decode T={T_zero} rc={rc}")
            torch.cuda.synchronize(device)
            _read_sync(sync_decode, expected_seq_decode, f"zero-miss decode T={T_zero}")
            require(
                torch.equal(local_slab[:4096], before_slab),
                f"zero-miss decode T={T_zero}: slab modified",
            )
            dist.barrier()
            report(
                f"decode zero-miss early-exit T={T_zero}: seq unchanged, err=0, slab untouched"
            )

        # Microbenchmark zero-miss vs active-miss decode latency.
        zero_us: dict[int, float] = {}
        for T_mb in (1, 6, 48, 192):
            hz, dz, cz = _make_swap_case(
                T_mb, topk, [0] * T_mb, 3300 + T_mb, host_rows
            )
            hz_gpu = hz.to(device)
            dz_gpu = dz.to(device)
            cz_gpu = cz.to(device)
            for _ in range(3):
                require(
                    lib.decode(
                        host_cpu.data_ptr(),
                        host_rows,
                        local_slab.data_ptr(),
                        peer_slab,
                        slab_slots,
                        hz_gpu.data_ptr(),
                        dz_gpu.data_ptr(),
                        cz_gpu.data_ptr(),
                        T_mb,
                        topk,
                        sync_decode.data_ptr(),
                        peer_sync_decode,
                        local_idx,
                        int(torch.cuda.current_stream(device).cuda_stream),
                        spin_cycles=0,
                    )
                    == 0,
                    "zero-miss bench warmup failed",
                )
            torch.cuda.synchronize(device)
            dist.barrier()
            z_iters = 100
            t0 = time.perf_counter()
            for _ in range(z_iters):
                require(
                    lib.decode(
                        host_cpu.data_ptr(),
                        host_rows,
                        local_slab.data_ptr(),
                        peer_slab,
                        slab_slots,
                        hz_gpu.data_ptr(),
                        dz_gpu.data_ptr(),
                        cz_gpu.data_ptr(),
                        T_mb,
                        topk,
                        sync_decode.data_ptr(),
                        peer_sync_decode,
                        local_idx,
                        int(torch.cuda.current_stream(device).cuda_stream),
                        spin_cycles=0,
                    )
                    == 0,
                    "zero-miss bench launch failed",
                )
            torch.cuda.synchronize(device)
            z_elapsed = time.perf_counter() - t0
            zero_us[T_mb] = z_elapsed / z_iters * 1e6
            _read_sync(sync_decode, expected_seq_decode, f"zero-miss bench T={T_mb}")
            dist.barrier()

        active_us: dict[int, float] = {}
        for T_mb in (1, 6, 48, 192):
            counts_mb = [64] * T_mb
            ha, da, ca = _make_swap_case(
                T_mb, topk, counts_mb, 3400 + T_mb, host_rows
            )
            ha_gpu = ha.to(device)
            da_gpu = da.to(device)
            ca_gpu = ca.to(device)
            dist.barrier()
            torch.cuda.synchronize(device)
            for _ in range(3):
                require(
                    lib.decode(
                        host_cpu.data_ptr(),
                        host_rows,
                        local_slab.data_ptr(),
                        peer_slab,
                        slab_slots,
                        ha_gpu.data_ptr(),
                        da_gpu.data_ptr(),
                        ca_gpu.data_ptr(),
                        T_mb,
                        topk,
                        sync_decode.data_ptr(),
                        peer_sync_decode,
                        local_idx,
                        int(torch.cuda.current_stream(device).cuda_stream),
                        spin_cycles=0,
                    )
                    == 0,
                    "active bench warmup failed",
                )
            torch.cuda.synchronize(device)
            dist.barrier()
            a_iters = 20
            t0 = time.perf_counter()
            for _ in range(a_iters):
                require(
                    lib.decode(
                        host_cpu.data_ptr(),
                        host_rows,
                        local_slab.data_ptr(),
                        peer_slab,
                        slab_slots,
                        ha_gpu.data_ptr(),
                        da_gpu.data_ptr(),
                        ca_gpu.data_ptr(),
                        T_mb,
                        topk,
                        sync_decode.data_ptr(),
                        peer_sync_decode,
                        local_idx,
                        int(torch.cuda.current_stream(device).cuda_stream),
                        spin_cycles=0,
                    )
                    == 0,
                    "active bench launch failed",
                )
            torch.cuda.synchronize(device)
            a_elapsed = time.perf_counter() - t0
            active_us[T_mb] = a_elapsed / a_iters * 1e6
            expected_seq_decode += 3 + a_iters
            _read_sync(sync_decode, expected_seq_decode, f"active bench T={T_mb}")
            dist.barrier()
        if rank == 0:
            for T_mb in (1, 6, 48, 192):
                print(
                    f"[PASS] bench decode T={T_mb}: zero-miss {zero_us[T_mb]:.1f} us "
                    f"vs active-miss {active_us[T_mb]:.1f} us",
                    flush=True,
                )
        passed += 1

        # ------------------------------------------------------------------
        # Decode gather CUDA Graph capture + 50x replay with changing arrays
        # ------------------------------------------------------------------
        T_graph = 8
        graph_slots = T_graph * topk  # 4096 unique d_slots
        h0, d0, c0 = _make_swap_case(T_graph, topk, [(i * 61) % 513 for i in range(T_graph)],
                                     7100, host_rows)
        c0[0] = 0
        c0[-1] = 512
        g_h = h0.to(device)
        g_d = d0.to(device)
        g_c = c0.to(device)
        local_slab[:graph_slots].fill_(0xA5)
        torch.cuda.synchronize(device)
        ref_accum = _build_ref_slab(host_np, h0, d0, c0, topk, graph_slots, init_val=0xA5)
        torch.cuda.synchronize(device)
        dist.barrier()
        rc = lib.decode(
            host_cpu.data_ptr(),
            host_rows,
            local_slab.data_ptr(),
            peer_slab,
            slab_slots,
            g_h.data_ptr(),
            g_d.data_ptr(),
            g_c.data_ptr(),
            T_graph,
            topk,
            sync_decode.data_ptr(),
            peer_sync_decode,
            local_idx,
            int(torch.cuda.current_stream(device).cuda_stream),
            spin_cycles=0,
        )
        require(rc == 0, "graph warmup decode rc")
        torch.cuda.synchronize(device)
        expected_seq_decode += 1
        _read_sync(sync_decode, expected_seq_decode, "graph warmup")
        ref_gpu = ref_accum.to(device)
        require(torch.equal(local_slab[:graph_slots], ref_gpu), "graph warmup slab mismatch")
        torch.cuda.synchronize(device)
        dist.barrier()
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            rc = lib.decode(
                host_cpu.data_ptr(),
                host_rows,
                local_slab.data_ptr(),
                peer_slab,
                slab_slots,
                g_h.data_ptr(),
                g_d.data_ptr(),
                g_c.data_ptr(),
                T_graph,
                topk,
                sync_decode.data_ptr(),
                peer_sync_decode,
                local_idx,
                int(torch.cuda.current_stream(device).cuda_stream),
                spin_cycles=0,
            )
            require(rc == 0, "graph capture decode rc")
        torch.cuda.synchronize(device)

        graph_replays = 50
        for it in range(graph_replays):
            new_c = [((it * 13 + i * 29 + 3) % 513) for i in range(T_graph)]
            new_c[0] = 0
            new_c[-1] = 512
            nh, nd, nc = _make_swap_case(T_graph, topk, new_c, 8000 + it, host_rows)
            g_h.copy_(nh)
            g_d.copy_(nd)
            g_c.copy_(nc)
            torch.cuda.synchronize(device)
            ref_accum = _build_ref_slab(
                host_np, nh, nd, nc, topk, graph_slots, ref=ref_accum
            )
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize(device)
            expected_seq_decode += 1
            _read_sync(sync_decode, expected_seq_decode, f"graph replay {it}")
            ref_gpu = ref_accum.to(device)
            require(torch.equal(local_slab[:graph_slots], ref_gpu),
                    f"graph replay {it}: slab bit mismatch")
        del graph
        torch.cuda.synchronize(device)
        dist.barrier()
        report(f"decode gather CUDA Graph capture + {graph_replays}x replay (changing h/d/c) bit-exact")

        # ------------------------------------------------------------------
        # CUDA Graph replay alternating active-miss / all-zero early-exit
        # ------------------------------------------------------------------
        T_alt = T_graph
        alt_slots = graph_slots
        alt_h = torch.empty_like(g_h)
        alt_d = torch.empty_like(g_d)
        alt_c = torch.empty_like(g_c)
        local_slab[:alt_slots].fill_(0xA5)
        h0a, d0a, c0a = _make_swap_case(
            T_alt, topk, [(i * 37 + 11) % 513 for i in range(T_alt)], 7400, host_rows
        )
        c0a[0] = 0
        c0a[-1] = 512
        alt_h.copy_(h0a)
        alt_d.copy_(d0a)
        alt_c.copy_(c0a)
        torch.cuda.synchronize(device)
        ref_alt = _build_ref_slab(
            host_np, h0a, d0a, c0a, topk, alt_slots, init_val=0xA5
        )
        dist.barrier()
        torch.cuda.synchronize(device)
        rc = lib.decode(
            host_cpu.data_ptr(),
            host_rows,
            local_slab.data_ptr(),
            peer_slab,
            slab_slots,
            alt_h.data_ptr(),
            alt_d.data_ptr(),
            alt_c.data_ptr(),
            T_alt,
            topk,
            sync_decode.data_ptr(),
            peer_sync_decode,
            local_idx,
            int(torch.cuda.current_stream(device).cuda_stream),
            spin_cycles=0,
        )
        require(rc == 0, "alt graph warmup decode rc")
        torch.cuda.synchronize(device)
        expected_seq_decode += 1
        _read_sync(sync_decode, expected_seq_decode, "alt graph warmup")
        require(
            torch.equal(local_slab[:alt_slots], ref_alt.to(device)),
            "alt graph warmup slab mismatch",
        )
        torch.cuda.synchronize(device)
        dist.barrier()
        torch.cuda.synchronize(device)

        alt_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(alt_graph):
            rc = lib.decode(
                host_cpu.data_ptr(),
                host_rows,
                local_slab.data_ptr(),
                peer_slab,
                slab_slots,
                alt_h.data_ptr(),
                alt_d.data_ptr(),
                alt_c.data_ptr(),
                T_alt,
                topk,
                sync_decode.data_ptr(),
                peer_sync_decode,
                local_idx,
                int(torch.cuda.current_stream(device).cuda_stream),
                spin_cycles=0,
            )
            require(rc == 0, "alt graph capture decode rc")
        torch.cuda.synchronize(device)
        alt_replays = 50
        alt_zero_replays = 0
        for it in range(alt_replays):
            if it % 2 == 0:
                new_c = [((it * 17 + i * 23 + 5) % 513) for i in range(T_alt)]
                new_c[0] = 0
                new_c[-1] = 512
                nh, nd, nc = _make_swap_case(
                    T_alt, topk, new_c, 7500 + it, host_rows
                )
                alt_h.copy_(nh)
                alt_d.copy_(nd)
                alt_c.copy_(nc)
                torch.cuda.synchronize(device)
                ref_alt = _build_ref_slab(
                    host_np, nh, nd, nc, topk, alt_slots, ref=ref_alt
                )
                dist.barrier()
                alt_graph.replay()
                torch.cuda.synchronize(device)
                expected_seq_decode += 1
                _read_sync(
                    sync_decode, expected_seq_decode, f"alt graph active replay {it}"
                )
                require(
                    torch.equal(local_slab[:alt_slots], ref_alt.to(device)),
                    f"alt graph active replay {it}: slab bit mismatch",
                )
            else:
                alt_c.zero_()
                torch.cuda.synchronize(device)
                dist.barrier()
                alt_graph.replay()
                torch.cuda.synchronize(device)
                alt_zero_replays += 1
                _read_sync(
                    sync_decode, expected_seq_decode, f"alt graph zero replay {it}"
                )
                require(
                    torch.equal(local_slab[:alt_slots], ref_alt.to(device)),
                    f"alt graph zero replay {it}: slab modified on early exit",
                )
            dist.barrier()
        del alt_graph
        torch.cuda.synchronize(device)
        dist.barrier()
        report(
            f"decode graph alternating active/all-zero {alt_replays}x replay "
            f"({alt_zero_replays} zero-miss no-seq) bit-exact"
        )

        # ------------------------------------------------------------------
        # Prefill gather: num_unique = 1, 768, 16384, 65536
        # ------------------------------------------------------------------
        expected_seq_prefill = 0
        unique_gpu = torch.empty((staging_cap,), dtype=torch.int32, device=device)
        for num_unique in (1, 768, 16384, 65536):
            g = torch.Generator(device="cpu").manual_seed(5100 + num_unique)
            rows_cpu = torch.randint(0, host_rows, (num_unique,), dtype=torch.int32, generator=g)
            unique_gpu[:num_unique].copy_(rows_cpu)
            local_staging.fill_(0x5A)
            ref_cpu = torch.full((staging_cap, NVFP4_RECORD_BYTES), 0x5A, dtype=torch.uint8)
            idx = rows_cpu.to(torch.int64)
            valid = (idx >= 0) & (idx < host_rows)
            if bool(valid.any().item()):
                positions = torch.arange(num_unique)[valid]
                ref_cpu[positions] = host_np[idx[valid]]
            ref_gpu = ref_cpu.to(device)
            dist.barrier()
            torch.cuda.synchronize(device)
            rc = lib.prefill(
                host_cpu.data_ptr(),
                host_rows,
                local_staging.data_ptr(),
                peer_staging,
                staging_cap,
                unique_gpu.data_ptr(),
                num_unique,
                sync_prefill.data_ptr(),
                peer_sync_prefill,
                local_idx,
                int(torch.cuda.current_stream(device).cuda_stream),
                spin_cycles=0,
            )
            require(rc == 0, f"prefill {num_unique} rc={rc}")
            torch.cuda.synchronize(device)
            expected_seq_prefill += 1
            _read_sync(sync_prefill, expected_seq_prefill, f"prefill {num_unique}")
            require(torch.equal(local_staging, ref_gpu),
                    f"prefill {num_unique}: staging bit mismatch")
            report(f"prefill gather num_unique={num_unique} bit-exact")

        # ------------------------------------------------------------------
        # Chained dedup_nv12_split -> gather_nv12_split_dev (zero host sync)
        # ------------------------------------------------------------------
        dedup_row_to_slot = torch.full(
            (host_rows,), -1, dtype=torch.int32, device=device
        )
        unique_buf = torch.empty((staging_cap,), dtype=torch.int32, device=device)
        dedup_counters = torch.zeros((2,), dtype=torch.int32, device=device)

        def run_prefill_chain(
            flat_cpu: "torch.Tensor",
            max_unique: int,
            *,
            label: str,
            expect_ov: int,
            expect_nu: int | None,
            expect_seq_delta: int,
        ):
            nonlocal expected_seq_prefill
            flat_gpu = flat_cpu.to(device)
            remapped_gpu = torch.empty(
                (int(flat_cpu.numel()),), dtype=torch.int32, device=device
            )
            local_staging.fill_(0x5A)
            dedup_row_to_slot.fill_(-1)
            torch.cuda.synchronize(device)
            dist.barrier()
            torch.cuda.synchronize(device)
            stream = int(torch.cuda.current_stream(device).cuda_stream)
            rc1 = lib.dedup_nv12_split(
                flat_gpu.data_ptr(),
                int(flat_cpu.numel()),
                dedup_row_to_slot.data_ptr(),
                host_rows,
                unique_buf.data_ptr(),
                remapped_gpu.data_ptr(),
                dedup_counters.data_ptr(),
                dedup_counters.data_ptr() + 4,
                int(max_unique),
                local_staging.data_ptr(),
                peer_staging,
                staging_cap * NVFP4_RECORD_BYTES,
                sync_prefill.data_ptr(),
                peer_sync_prefill,
                local_idx,
                stream,
                spin_cycles=0,
            )
            require(rc1 == 0, f"{label}: dedup_nv12_split rc={rc1}")
            rc2 = lib.prefill_dev(
                host_cpu.data_ptr(),
                host_rows,
                local_staging.data_ptr(),
                peer_staging,
                staging_cap,
                unique_buf.data_ptr(),
                dedup_counters.data_ptr(),
                dedup_counters.data_ptr() + 4,
                int(max_unique),
                sync_prefill.data_ptr(),
                peer_sync_prefill,
                local_idx,
                stream,
                spin_cycles=0,
            )
            require(rc2 == 0, f"{label}: gather_dev rc={rc2}")
            torch.cuda.synchronize(device)
            expected_seq_prefill += int(expect_seq_delta)
            _read_sync(sync_prefill, expected_seq_prefill, label)
            cnts = dedup_counters.cpu().tolist()
            require(
                int(cnts[1]) == int(expect_ov),
                f"{label}: overflow={cnts[1]} expected {expect_ov}",
            )
            if expect_nu is not None:
                require(
                    int(cnts[0]) == int(expect_nu),
                    f"{label}: num_unique={cnts[0]} expected {expect_nu}",
                )
            require(
                bool(torch.all(dedup_row_to_slot == -1).item()),
                f"{label}: row_to_slot not restored",
            )
            return flat_cpu, flat_gpu, remapped_gpu, cnts

        # (a) all -1 -> num_unique=0, gather_dev early-exits with zero barrier.
        all_neg = torch.full((4 * topk,), -1, dtype=torch.int32)
        _, _, rem_a, cnts_a = run_prefill_chain(
            all_neg,
            staging_cap,
            label="chain all-invalid",
            expect_ov=0,
            expect_nu=0,
            expect_seq_delta=1,
        )
        require(bool(torch.all(rem_a.cpu() == -1).item()), "all-invalid remap != -1")
        require(
            bool(torch.all(local_staging == 0x5A).item()),
            "all-invalid: staging modified",
        )
        report("prefill chain: all-invalid dedup -> gather_dev early exit seq+1")

        # (b) normal T=64 -> dedup + gather_dev bit-exact, seq +2.
        T_chain = 64
        g_chain = torch.Generator(device="cpu").manual_seed(7311)
        flat_n = torch.randint(
            0, 5000, (T_chain * topk,), dtype=torch.int32, generator=g_chain
        )
        flat_n[torch.rand((T_chain * topk,), generator=g_chain) < 0.1] = -1
        nu_ref = int(torch.unique(flat_n[flat_n >= 0]).numel())
        _, _, rem_n, cnts_n = run_prefill_chain(
            flat_n,
            staging_cap,
            label="chain normal T=64",
            expect_ov=0,
            expect_nu=nu_ref,
            expect_seq_delta=2,
        )
        rem_cpu = rem_n.cpu().reshape(-1)
        valid_n = flat_n >= 0
        require(
            bool(torch.all(rem_cpu[~valid_n] == -1).item()),
            "normal chain: invalid positions remapped != -1",
        )
        uniq_cpu = unique_buf[:nu_ref].cpu()
        require(
            torch.equal(uniq_cpu[rem_cpu[valid_n].to(torch.long)], flat_n[valid_n]),
            "normal chain: remap does not point to unique row",
        )
        expected_staging = host_np[uniq_cpu.to(torch.long)].to(device)
        require(
            torch.equal(local_staging[:nu_ref], expected_staging),
            "normal chain: staging rows bit mismatch",
        )
        require(
            bool(torch.all(local_staging[nu_ref:] == 0x5A).item()),
            "normal chain: staging tail overwritten",
        )
        report(f"prefill chain: normal T={T_chain} bit-exact (unique={nu_ref}) seq+2")

        # (c) forced overflow max_unique < actual_unique -> gather_dev early exit.
        flat_ov = (torch.arange(4 * topk, dtype=torch.int32) % 200).contiguous()
        flat_ov[::7] = -1
        _, _, rem_ov, cnts_ov = run_prefill_chain(
            flat_ov,
            50,
            label="chain overflow",
            expect_ov=1,
            expect_nu=None,
            expect_seq_delta=1,
        )
        require(int(cnts_ov[0]) == 0, "overflow chain: num_unique not zero")
        require(
            bool(torch.all(local_staging == 0x5A).item()),
            "overflow chain: gather_dev touched staging on overflow",
        )
        # Overflow remapped_out must be all -1 and bit-identical on all ranks
        # (including island partners 0<->1, 2<->3) for zero Rank-0/1 divergence.
        require(
            bool(torch.all(rem_ov == -1).item()),
            "overflow chain: remapped_out not all -1 on local rank",
        )
        rem_ov_all = [torch.empty_like(rem_ov) for _ in range(world)]
        dist.all_gather(rem_ov_all, rem_ov)
        for r in range(world):
            require(
                bool(torch.all(rem_ov_all[r] == -1).item()),
                f"overflow chain: rank {r} remapped_out not all -1",
            )
        report(
            "prefill chain: overflow fail-closed gather_dev early exit seq+1 "
            "(all-ranks remapped=-1)"
        )

        # (d) OOB row indices (r >= host_num_rows) must be skipped by claim
        #     without overflow and mapped to -1 in dedup_remap on every rank.
        flat_oob = (torch.arange(4 * topk, dtype=torch.int32) % 4000).contiguous()
        flat_oob[1::11] = host_rows
        flat_oob[3::17] = host_rows + 12345
        flat_oob[5::19] = -1
        valid_oob = (flat_oob >= 0) & (flat_oob < host_rows)
        nu_oob_expected = int(torch.unique(flat_oob[valid_oob]).numel())
        _, _, rem_oob, cnts_oob = run_prefill_chain(
            flat_oob,
            staging_cap,
            label="chain oob skipped",
            expect_ov=0,
            expect_nu=nu_oob_expected,
            expect_seq_delta=2,
        )
        require(int(cnts_oob[1]) == 0, "oob chain: unexpected overflow")
        rem_oob_cpu = rem_oob.cpu()
        oob_pos = flat_oob >= host_rows
        require(
            bool(torch.all(rem_oob_cpu[oob_pos] == -1).item()),
            "oob chain: OOB remapped positions not -1",
        )
        require(
            bool(torch.all(rem_oob_cpu[~valid_oob] == -1).item()),
            "oob chain: negative positions not -1",
        )
        uniq_oob = unique_buf[:nu_oob_expected].cpu()
        rem_valid_oob = rem_oob_cpu[valid_oob]
        require(
            bool(torch.all(rem_valid_oob >= 0).item())
            and torch.equal(uniq_oob[rem_valid_oob.long()], flat_oob[valid_oob]),
            "oob chain: valid remap/unique mismatch",
        )
        require(
            torch.equal(
                local_staging[:nu_oob_expected].cpu(),
                host_np[uniq_oob.long()],
            ),
            "oob chain: staging rows mismatch",
        )
        report(
            f"prefill chain: OOB rows skipped no-overflow, remapped=-1, "
            f"valid gather bit-exact (unique={nu_oob_expected})"
        )

        # (e) 2-rank intra-island NV12 barrier: correctness over back-to-back
        #     generations + latency.
        dist.barrier()
        torch.cuda.synchronize(device)
        island_iters = 10
        for it in range(island_iters):
            rc = lib.island_barrier(
                sync_prefill.data_ptr(),
                peer_sync_prefill,
                0,
                int(torch.cuda.current_stream(device).cuda_stream),
            )
            require(rc == 0, f"island barrier iter {it} rc={rc}")
            torch.cuda.synchronize(device)
            expected_seq_prefill += 1
            _read_sync(
                sync_prefill, expected_seq_prefill, f"island barrier {it}"
            )
            dist.barrier()
        report(
            f"nv12_island_barrier: {island_iters} generations synchronized "
            f"bit-exact on rank {rank}"
        )

        dist.barrier()
        torch.cuda.synchronize(device)
        island_bench_iters = 100
        t0 = time.perf_counter()
        for _ in range(island_bench_iters):
            rc = lib.island_barrier(
                sync_prefill.data_ptr(),
                peer_sync_prefill,
                0,
                int(torch.cuda.current_stream(device).cuda_stream),
            )
            require(rc == 0, "island barrier bench rc != 0")
        torch.cuda.synchronize(device)
        island_elapsed_us = (time.perf_counter() - t0) * 1e6
        expected_seq_prefill += island_bench_iters
        _read_sync(sync_prefill, expected_seq_prefill, "island barrier bench")
        dist.barrier()
        if rank == 0:
            print(
                f"[PASS] bench nv12_island_barrier: {island_bench_iters} calls in "
                f"{island_elapsed_us:.1f} us "
                f"({island_elapsed_us / island_bench_iters:.2f} us/call)",
                flush=True,
            )
        passed += 1

        # ------------------------------------------------------------------
        # Bandwidth benchmark (both ranks loop together; kernel barrier pairs)
        # ------------------------------------------------------------------
        # Prefill: 65536 rows -> island traffic = 3 * rows * 288 B per call.
        def prefill_call() -> int:
            return lib.prefill(
                host_cpu.data_ptr(),
                host_rows,
                local_staging.data_ptr(),
                peer_staging,
                staging_cap,
                unique_gpu.data_ptr(),
                65536,
                sync_prefill.data_ptr(),
                peer_sync_prefill,
                local_idx,
                int(torch.cuda.current_stream(device).cuda_stream),
                spin_cycles=0,
            )

        dist.barrier()
        torch.cuda.synchronize(device)
        for _ in range(3):
            require(prefill_call() == 0, "prefill bench warmup failed")
        torch.cuda.synchronize(device)
        dist.barrier()
        prefill_iters = 30
        t0 = time.perf_counter()
        for _ in range(prefill_iters):
            require(prefill_call() == 0, "prefill bench launch failed")
        torch.cuda.synchronize(device)
        prefill_elapsed = time.perf_counter() - t0
        dist.barrier()
        expected_seq_prefill += 3 + prefill_iters
        _read_sync(sync_prefill, expected_seq_prefill, "prefill bench")
        prefill_bytes = 65536 * NVFP4_RECORD_BYTES * 3
        if rank == 0:
            print(
                f"[PASS] bench prefill 65536 rows: {prefill_iters} iters in "
                f"{prefill_elapsed * 1e3:.2f} ms, {prefill_bytes / 1e6:.1f} MB/call, "
                f"{prefill_bytes / max(prefill_elapsed, 1e-12) / 1e9:.1f} GB/s island traffic",
                flush=True,
            )
        passed += 1

        # Decode benchmark: T=192 topk=512 all cnt=512 (98304 rows).
        T_bench = 192
        hb, db, cb = _make_swap_case(
            T_bench, topk, [512] * T_bench, 9901, host_rows
        )
        hb_gpu = hb.to(device)
        db_gpu = db.to(device)
        cb_gpu = cb.to(device)

        def decode_call() -> int:
            return lib.decode(
                host_cpu.data_ptr(),
                host_rows,
                local_slab.data_ptr(),
                peer_slab,
                slab_slots,
                hb_gpu.data_ptr(),
                db_gpu.data_ptr(),
                cb_gpu.data_ptr(),
                T_bench,
                topk,
                sync_decode.data_ptr(),
                peer_sync_decode,
                local_idx,
                int(torch.cuda.current_stream(device).cuda_stream),
                spin_cycles=0,
            )

        dist.barrier()
        torch.cuda.synchronize(device)
        for _ in range(2):
            require(decode_call() == 0, "decode bench warmup failed")
        torch.cuda.synchronize(device)
        dist.barrier()
        decode_iters = 20
        t0 = time.perf_counter()
        for _ in range(decode_iters):
            require(decode_call() == 0, "decode bench launch failed")
        torch.cuda.synchronize(device)
        decode_elapsed = time.perf_counter() - t0
        dist.barrier()
        expected_seq_decode += 2 + decode_iters
        _read_sync(sync_decode, expected_seq_decode, "decode bench")
        decode_rows = T_bench * topk
        decode_bytes = decode_rows * NVFP4_RECORD_BYTES * 3
        if rank == 0:
            print(
                f"[PASS] bench decode T=192 cnt=512 ({decode_rows} rows): {decode_iters} iters "
                f"in {decode_elapsed * 1e3:.2f} ms, {decode_bytes / 1e6:.1f} MB/call, "
                f"{decode_bytes / max(decode_elapsed, 1e-12) / 1e9:.1f} GB/s island traffic",
                flush=True,
            )
        passed += 1

    finally:
        torch.cuda.synchronize(device)
        dist.barrier()
        for ptr in opened_ptrs:
            rc = lib.ipc_close_handle(ptr)
            require(rc == 0, f"ipc_close_handle(0x{ptr:x}) rc={rc}")
        dist.barrier()

    return passed


def run_gpu_test(lib_path: Path) -> int:
    try:
        import torch
        import torch.distributed as dist
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] torch import failed: {exc}")
        return 1
    if not torch.cuda.is_available():
        print("[FAIL] --gpu-test requires CUDA")
        return 1
    if not lib_path.is_file():
        print(f"library missing at {lib_path}; building from {CU_PATH}", flush=True)
        compile_lib(CU_PATH, lib_path)
    lib = HostKVLib(lib_path)

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world > 1:
        require(world % 2 == 0, f"WORLD_SIZE={world} must be even for island pairs")
        dist.init_process_group(backend="nccl")
        # Ensure all ranks are ready before touching IPC buffers/tests.
        dist.barrier()

    total_passed = 0
    try:
        total_passed += run_dedup_gpu_tests(lib, device, rank)
        if world > 1:
            total_passed += run_multi_gpu_tests(
                lib, device, local_rank, rank, local_rank, world, dist
            )
        elif rank == 0:
            print("[PASS] single-GPU dedup tests done (multi-GPU IPC tests skipped: WORLD_SIZE=1)")
            total_passed += 1
    finally:
        if world > 1 and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()

    if rank == 0:
        print(f"\n[PASS] --gpu-test completed: {total_passed} check groups passed")
    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu-selftest", action="store_true", help="run CPU source/ABI/reference selftest")
    ap.add_argument("--gpu-test", action="store_true", help="run GPU dedup/IPC/gather/graph tests")
    ap.add_argument("--lib", default=None, help="path to libhostkv_sm80.so")
    args = ap.parse_args(argv)

    if not args.cpu_selftest and not args.gpu_test:
        args.cpu_selftest = True

    lib_path = Path(args.lib) if args.lib else DEFAULT_LIB
    rc = 0
    if args.cpu_selftest:
        rc |= run_cpu_selftest(args.lib)
    if args.gpu_test:
        rc |= run_gpu_test(lib_path)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
