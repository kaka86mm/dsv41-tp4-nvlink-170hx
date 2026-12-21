#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU selftest and 4-GPU verifier for V080_ENGRAM_NV12.

CPU selftest (default):
  * patcher lifecycle on temporary copies of overlays-1214/{model,engram}.py
    (apply, --check, 2nd-run 0-edit idempotency, stale-marker upgrade,
    malformed-marker errors, --only, --revert exact restore, mode bits,
    py_compile, --dry-run on untouched copies);
  * pure PyTorch CPU embed parity: 3-D [M,6,256] dim=1 AG vs flatten->2-D
    side-by-side AG + unflatten, bit-exact across M in {1,6,48,192,4096};
  * pure PyTorch CPU `_post_wkv_sharded` reference math parity vs full
    `_post_wkv` across M in {48,96,192,512}, mask=None/mixed,
    inplace=True/False (cos >= 0.999999, BF16 max_abs <= 1e-2, FP32 exact);
  * dispatch routing unit tests executing the real patched marker blocks for
    all VLLM_DSV41_ENGRAM_V_BCAST_MODE values, SHARDED_MIN_M and exact-BF16
    switches.

GPU test (torchrun --nproc_per_node=4):
  * loads the real patched overlays-1214/host_shm_all_reduce.py (HierNv12)
    and overlays-1214/cuda_communicator.py chunked AllGather;
  * verifies bit-exactness (max_abs == 0.0) + 4-GPU latency A/B at
    M in {48,96,192,4096} by default (override with `--bench-ms`, e.g.
    `--bench-ms 8,16,24,32,40,48,96,192,4096` for the SHARDED_MIN_M sweep):
      1. embed 3-D [M,6,256] NCCL AG vs 2-D [M,1536] HierNv12 AG/chunked AG;
      2. wkv full [M,6400] -> [M,25600] AG vs sharded stats [M,8] AR + V
         [M,5120] (NCCL broadcast vs HierNv12 H1/H2 exact BF16 vs H2_INT6);
      3. CUDA Graph capture + 10x replay of stats AR + exact-BF16 V at
         M=48,192.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PATCH_SCRIPT = HERE / "patch_v080_engram_nv12.py"
DEFAULT_OVERLAYS = (
    REPO / "overlays-1214"
    if (REPO / "overlays-1214").is_dir()
    else REPO / "overlays"
)
MODEL_NAME = "model.py"
ENGRAM_NAME = "engram.py"
HOST_NAME = "host_shm_all_reduce.py"
CUDA_COMM_NAME = "cuda_communicator.py"


def resolve_overlays(overlays_dir: str | None) -> Path:
    base = Path(overlays_dir) if overlays_dir else DEFAULT_OVERLAYS
    if base.is_file():
        base = base.parent
    if not base.is_dir():
        raise FileNotFoundError(f"overlays directory not found: {base}")
    return base


def _import_patcher():
    sys.path.insert(0, str(HERE))
    import patch_v080_engram_nv12 as pmod  # type: ignore

    return pmod


class Checker:
    def __init__(self) -> None:
        self.count = 0
        self.sections: list[tuple[str, int]] = []
        self._section_name: str | None = None
        self._section_start = 0

    def begin(self, name: str) -> None:
        self._section_name = name
        self._section_start = self.count

    def end(self) -> None:
        if self._section_name is not None:
            self.sections.append(
                (self._section_name, self.count - self._section_start)
            )
            self._section_name = None

    def check(self, cond: bool, msg: str) -> None:
        self.count += 1
        if not cond:
            raise AssertionError(msg)

    def summary(self) -> str:
        parts = ", ".join(f"{name}={n}" for name, n in self.sections)
        return f"{self.count} checks ({parts})"


@contextlib.contextmanager
def _patched_env(updates: dict[str, str | None]):
    saved = {}
    for key, value in updates.items():
        saved[key] = os.environ.get(key)
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    try:
        yield
    finally:
        for key, old in saved.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


# ---------------------------------------------------------------------------
# Patcher lifecycle checks (temporary copies only)
# ---------------------------------------------------------------------------
def _extract_block(pmod, text: str, kind: str, name: str) -> str:
    regions = pmod.MODEL_REGIONS if kind == "model" else pmod.ENGRAM_REGIONS
    markers = pmod._find_markers(text, regions)
    if name not in markers:
        raise AssertionError(f"marker region missing: {kind}:{name}")
    _b = markers[name][0]
    e = markers[name][1]
    block = text[_b[1] : e[0]]
    if block.startswith("\n"):
        block = block[1:]
    if block.endswith("\n"):
        block = block[:-1]
    return textwrap.dedent(block)


def _run_cmd(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=90)


def patcher_lifecycle_checks(
    ck: Checker, pmod, base_model: str, base_engram: str
) -> tuple[str, str]:
    patched_model = pmod.patch_model_text(base_model)
    patched_engram = pmod.patch_engram_text(base_engram)
    ck.check(
        pmod.patch_model_text(base_model) == patched_model
        and pmod.patch_engram_text(base_engram) == patched_engram,
        "patch_text is not deterministic/idempotent",
    )
    compile(patched_model, MODEL_NAME, "exec")
    compile(patched_engram, ENGRAM_NAME, "exec")
    ck.check(True, "patched sources compile")

    with tempfile.TemporaryDirectory(prefix="v080_engram_verify_") as td:
        td_path = Path(td)
        model_path = td_path / MODEL_NAME
        engram_path = td_path / ENGRAM_NAME
        model_path.write_text(base_model, encoding="utf-8")
        engram_path.write_text(base_engram, encoding="utf-8")
        os.chmod(model_path, 0o640)
        os.chmod(engram_path, 0o640)
        mode_model = model_path.stat().st_mode & 0o777
        mode_engram = engram_path.stat().st_mode & 0o777

        def run(*extra: str):
            return _run_cmd(
                [
                    sys.executable,
                    str(PATCH_SCRIPT),
                    "--overlays-dir",
                    str(td_path),
                    *extra,
                ]
            )

        r = run("--dry-run")
        ck.check(r.returncode == 0, f"dry-run failed: {r.stderr or r.stdout}")
        ck.check(
            model_path.read_text(encoding="utf-8") == base_model
            and engram_path.read_text(encoding="utf-8") == base_engram,
            "dry-run modified copies",
        )
        ck.check(
            (model_path.stat().st_mode & 0o777) == mode_model
            and (engram_path.stat().st_mode & 0o777) == mode_engram,
            "dry-run changed mode",
        )
        ck.check(
            sorted(p.name for p in td_path.iterdir())
            == sorted([MODEL_NAME, ENGRAM_NAME]),
            "dry-run left extra files",
        )

        r = run("--check")
        ck.check(r.returncode != 0, "--check passed on unpatched copies")

        r = run("--only", "model")
        ck.check(
            r.returncode == 0
            and model_path.read_text(encoding="utf-8") == patched_model
            and engram_path.read_text(encoding="utf-8") == base_engram,
            "--only model failed",
        )
        r = run("--only", "engram")
        ck.check(
            r.returncode == 0
            and engram_path.read_text(encoding="utf-8") == patched_engram
            and model_path.read_text(encoding="utf-8") == patched_model,
            "--only engram failed",
        )
        ck.check(
            (model_path.stat().st_mode & 0o777) == mode_model
            and (engram_path.stat().st_mode & 0o777) == mode_engram,
            "apply changed mode",
        )
        ck.check(
            sorted(p.name for p in td_path.iterdir())
            == sorted([MODEL_NAME, ENGRAM_NAME]),
            "apply left extra files",
        )

        r = run()
        ck.check(
            r.returncode == 0
            and model_path.read_text(encoding="utf-8") == patched_model
            and engram_path.read_text(encoding="utf-8") == patched_engram,
            "second apply was not byte-idempotent",
        )
        r = run("--check")
        ck.check(r.returncode == 0, f"--check failed after apply: {r.stderr}")

        # Stale-marker upgrade (old version token and drifted content).
        stale_model = patched_model.replace(
            f"# >>> {pmod.TAG}:init_call {pmod.MARKER_VERSION} BEGIN",
            f"# >>> {pmod.TAG}:init_call v0 BEGIN\n        # stale drift\n        pass",
            1,
        ).replace(
            'os.environ.get("VLLM_DSV41_ENGRAM_HIER_SHARDED", "0")',
            'os.environ.get("STALE_FLAG", "0")',
            1,
        )
        stale_engram = patched_engram.replace(
            f"        # >>> {pmod.TAG}:post_wkv_sharded {pmod.MARKER_VERSION} BEGIN",
            f"        # >>> {pmod.TAG}:post_wkv_sharded v0 BEGIN\n        # stale drift",
            1,
        )
        ck.check(
            stale_model != patched_model and stale_engram != patched_engram,
            "could not construct stale blocks",
        )
        model_path.write_text(stale_model, encoding="utf-8")
        engram_path.write_text(stale_engram, encoding="utf-8")
        r = run()
        ck.check(r.returncode == 0, f"stale upgrade failed: {r.stderr}")
        ck.check(
            model_path.read_text(encoding="utf-8") == patched_model
            and engram_path.read_text(encoding="utf-8") == patched_engram,
            "stale upgrade did not restore exact patched bytes",
        )

        begin_init = f"# >>> {pmod.TAG}:init_call {pmod.MARKER_VERSION} BEGIN"
        end_init = f"# <<< {pmod.TAG}:init_call {pmod.MARKER_VERSION} END"
        reversed_model = (
            patched_model.replace(begin_init, "# __V080_REVERSED_TMP__", 1)
            .replace(end_init, begin_init, 1)
            .replace("# __V080_REVERSED_TMP__", end_init, 1)
        )
        malformed = [
            (
                "half-present",
                "model",
                patched_model.replace(
                    f"# <<< {pmod.TAG}:init_call {pmod.MARKER_VERSION} END\n",
                    "",
                    1,
                ),
            ),
            (
                "duplicate",
                "engram",
                patched_engram.replace(
                    f"        # >>> {pmod.TAG}:post_wkv_sharded {pmod.MARKER_VERSION} BEGIN\n",
                    f"        # >>> {pmod.TAG}:post_wkv_sharded {pmod.MARKER_VERSION} BEGIN\n"
                    f"        # >>> {pmod.TAG}:post_wkv_sharded {pmod.MARKER_VERSION} BEGIN\n",
                    1,
                ),
            ),
            (
                "unknown-region",
                "model",
                patched_model.replace(
                    f":init_call {pmod.MARKER_VERSION}",
                    ":unknown_region v1",
                    1,
                ),
            ),
            (
                "reversed",
                "model",
                reversed_model,
            ),
            (
                "malformed-line",
                "engram",
                patched_engram.replace(
                    f"        # >>> {pmod.TAG}:forward_min_m {pmod.MARKER_VERSION} BEGIN",
                    f"        # >>> {pmod.TAG}:forward_min_m {pmod.MARKER_VERSION} BOGUS",
                    1,
                ),
            ),
        ]
        for label, kind, bad in malformed:
            try:
                if kind == "model":
                    pmod.patch_model_text(bad)
                else:
                    pmod.patch_engram_text(bad)
            except pmod.PatchError:
                ck.check(True, f"malformed {label} rejected")
            else:
                ck.check(False, f"malformed {label} did not raise PatchError")

        r = run("--revert")
        ck.check(r.returncode == 0, f"revert failed: {r.stderr}")
        ck.check(
            model_path.read_text(encoding="utf-8") == base_model
            and engram_path.read_text(encoding="utf-8") == base_engram,
            "--revert did not restore exact original bytes",
        )
        ck.check(
            (model_path.stat().st_mode & 0o777) == mode_model
            and (engram_path.stat().st_mode & 0o777) == mode_engram,
            "--revert changed mode",
        )
        r = run("--check")
        ck.check(r.returncode != 0, "--check passed after revert on baseline")
    return patched_model, patched_engram


# ---------------------------------------------------------------------------
# Structural checks
# ---------------------------------------------------------------------------
def structural_checks(ck: Checker, pmod, patched_model: str, patched_engram: str) -> None:
    ck.check(
        patched_model.count("_init_engram_hier_sharded") >= 2
        and 'os.environ.get("VLLM_DSV41_ENGRAM_HIER_SHARDED", "0") == "1"'
        in patched_model
        and "elif (" in _extract_block(pmod, patched_model, "model", "init_call"),
        "model init_call block incomplete",
    )
    method = _extract_block(pmod, patched_model, "model", "init_method")
    ck.check(
        "def _init_engram_hier_sharded(self, vllm_config: VllmConfig) -> None:"
        in method
        and "tensor_model_parallel_all_gather(x, dim=-1)" in method
        and "engram.set_column_gather(_hier_column_gather)" in method
        and "logger.info(" in method
        and "min_m=" in method
        and "v_bcast_mode=" in method,
        "model init_method block incomplete",
    )
    ck.check(
        "num_kv_tokens >= 48" not in patched_engram
        and "VLLM_DSV41_ENGRAM_SHARDED_MIN_M" in patched_engram
        and "_sharded_enabled" in patched_engram,
        "engram forward threshold block incomplete",
    )
    post = _extract_block(pmod, patched_engram, "engram", "post_wkv_sharded")
    ck.check(
        "tensor_model_parallel_all_reduce(stats)" in post
        and "dist.all_reduce(stats" not in patched_engram,
        "engram stats all-reduce routing incomplete",
    )
    ck.check(
        '"auto", "nccl_bcast", "hier_bf16", "hier_ar"' in post
        and 'os.environ.get("VLLM_DSV41_ENGRAM_V_BCAST_MODE", "auto")'
        in post,
        "engram V_BCAST_MODE parsing incomplete",
    )
    ck.check(
        "hostshm_comm = getattr(" in post
        and 'getattr(tp_group, "device_communicator", None)' in post
        and "hostshm_comm.should_host_ar(v_buf)" in post
        and 'use_int8=(False if _v_mode in ("hier_bf16", "nccl_bcast") else None)' in post,
        "engram Case B HierNv12 routing incomplete",
    )
    ck.check(
        "VLLM_DSV41_ENGRAM_V_EXACT_BF16" in post
        and "host_all_reduce(v_buf, use_int8=False)" in post
        and 'getattr(_ampere_ar, "is_hier_v9", False)' in post
        and 'getattr(_ampere_ar, "_comm", None)' in post,
        "engram Case A exact-BF16 routing incomplete",
    )
    ck.check(
        'getattr(_ampere_ar, "ring_broadcast_kernel", None) is not None'
        in post
        and "_ampere_ar.broadcast(v_buf, tp_size - 1)" in post
        and "dist.broadcast(" in post
        and "tp_group.ranks[tp_size - 1]" in post,
        "engram V broadcast fallbacks incomplete",
    )


# ---------------------------------------------------------------------------
# Pure PyTorch CPU math parity tests
# ---------------------------------------------------------------------------
def _ag_flat_side_by_side(rows_list: list, dim: int) -> object:
    import torch

    m = rows_list[0].shape[0]
    flat_list = [r.flatten(1).contiguous() for r in rows_list]
    stacked = torch.stack(flat_list, dim=0)  # [W, M, C]
    gathered = stacked.movedim(0, 1).reshape(m, -1)
    return gathered.unflatten(1, (-1, dim))


def embed_parity_checks(ck: Checker) -> None:
    import torch

    world = 4
    for m in (1, 6, 48, 192, 4096):
        g = torch.Generator().manual_seed(1234 + m)
        rows = [
            torch.randn(m, 6, 256, generator=g, dtype=torch.float32).to(
                torch.bfloat16
            )
            for _ in range(world)
        ]
        direct = torch.cat(rows, dim=1)  # 3-D dim=1 AG, side-by-side heads
        flat = _ag_flat_side_by_side(rows, 256)
        ck.check(
            flat.shape == (m, world * 6, 256) and direct.shape == flat.shape,
            f"embed M={m}: unexpected gathered shape {tuple(flat.shape)}",
        )
        max_abs = float((flat.float() - direct.float()).abs().max().item())
        ck.check(
            max_abs == 0.0 and torch.equal(flat, direct),
            f"embed M={m}: flatten/unflatten AG not bit-exact (max_abs={max_abs})",
        )


def _reference_post_wkv(
    hidden, kv_full, q_weight, k_weight, token_mask, eps=1e-6, clamp_value=1e-6
):
    import math

    import torch

    m, hc, dim = hidden.shape
    h = hidden.float()
    key = kv_full[:, : hc * dim].reshape(m, hc, dim).float()
    q = q_weight.float()
    k = k_weight.float()
    value = kv_full[:, hc * dim :].float()
    hidden_rms = torch.rsqrt(torch.sum(h * h, dim=-1) / dim + eps)
    key_rms = torch.rsqrt(torch.sum(key * key, dim=-1) / dim + eps)
    dot = torch.sum(h * q.unsqueeze(0) * k.unsqueeze(0) * key, dim=-1)
    dot = dot * hidden_rms * key_rms / math.sqrt(dim)
    gate_input = torch.sqrt(torch.clamp(dot.abs(), min=clamp_value))
    gate_input = torch.where(dot < 0.0, -gate_input, gate_input)
    gate = torch.sigmoid(gate_input)
    if token_mask is not None:
        gate = gate * token_mask.float().unsqueeze(-1)
    out = h + gate.unsqueeze(-1) * value.unsqueeze(1)
    return out.to(hidden.dtype)


def _sharded_post_wkv_reference(
    hidden,
    kv_full,
    q_weight,
    k_weight,
    token_mask,
    *,
    tp_size=4,
    inplace=False,
    eps=1e-6,
    clamp_value=1e-6,
):
    import math

    import torch

    m, hc, dim = hidden.shape
    c_total = (hc + 1) * dim
    assert c_total % tp_size == 0
    c_part = c_total // tp_size
    h_in = hidden if inplace else hidden.clone()
    h = h_in.float()
    partials = []
    for r in range(tp_size):
        g_lo = r * c_part
        g_hi = g_lo + c_part
        stats = torch.zeros((m, hc * 2), dtype=torch.float32)
        for hc_idx in range(hc):
            k_lo = hc_idx * dim
            k_hi = k_lo + dim
            ov_lo = max(g_lo, k_lo)
            ov_hi = min(g_hi, k_hi)
            if ov_hi > ov_lo:
                d_lo = ov_lo - k_lo
                d_hi = d_lo + (ov_hi - ov_lo)
                key = kv_full[:, ov_lo:ov_hi].float()
                hs = h[:, hc_idx, d_lo:d_hi]
                q = q_weight[hc_idx, d_lo:d_hi].float()
                k = k_weight[hc_idx, d_lo:d_hi].float()
                stats[:, hc_idx * 2] = torch.sum(key * key, dim=-1)
                stats[:, hc_idx * 2 + 1] = torch.sum(
                    hs * q.unsqueeze(0) * k.unsqueeze(0) * key, dim=-1
                )
        partials.append(stats)
    stats_sum = torch.stack(partials, dim=0).sum(dim=0)
    v_buf = kv_full[:, c_total - dim : c_total].float().clone()
    ksq = stats_sum[:, 0::2]
    dot = stats_sum[:, 1::2]
    hidden_rms = torch.rsqrt(torch.sum(h * h, dim=-1) / dim + eps)
    key_rms = torch.rsqrt(ksq / dim + eps)
    dot = dot * hidden_rms * key_rms / math.sqrt(dim)
    gate_input = torch.sqrt(torch.clamp(dot.abs(), min=clamp_value))
    gate_input = torch.where(dot < 0.0, -gate_input, gate_input)
    gate = torch.sigmoid(gate_input)
    if token_mask is not None:
        gate = gate * token_mask.float().unsqueeze(-1)
    out = (h + gate.unsqueeze(-1) * v_buf.unsqueeze(1)).to(hidden.dtype)
    if inplace:
        hidden.copy_(out)
        return hidden
    return out


def post_wkv_parity_checks(ck: Checker) -> None:
    import torch

    hc, dim = 4, 5120
    c_total = (hc + 1) * dim
    for m in (48, 96, 192, 512):
        for mask_mode in ("none", "mixed"):
            if mask_mode == "none":
                token_mask = None
            else:
                token_mask = torch.ones(m, dtype=torch.bool)
                token_mask[::2] = False
                token_mask[3] = True
            for inplace in (False, True):
                # Realistic BF16 parity.
                g = torch.Generator().manual_seed(
                    7000 + m * 13 + (1 if mask_mode == "mixed" else 0) * 3 + int(inplace)
                )
                hidden = (
                    torch.randn(m, hc, dim, generator=g, dtype=torch.float32) * 0.25
                ).to(torch.bfloat16)
                kv_full = (
                    torch.randn(m, c_total, generator=g, dtype=torch.float32) * 0.25
                ).to(torch.bfloat16)
                q_weight = (
                    torch.randn(hc, dim, generator=g, dtype=torch.float32) * 0.5
                ).to(torch.bfloat16)
                k_weight = (
                    torch.randn(hc, dim, generator=g, dtype=torch.float32) * 0.5
                ).to(torch.bfloat16)
                hidden_in = hidden.clone()
                hidden_ref = hidden.clone()
                ref = _reference_post_wkv(
                    hidden_ref, kv_full, q_weight, k_weight, token_mask
                )
                out = _sharded_post_wkv_reference(
                    hidden_in,
                    kv_full,
                    q_weight,
                    k_weight,
                    token_mask,
                    inplace=inplace,
                )
                cos = float(
                    torch.nn.functional.cosine_similarity(
                        out.float().flatten().double(),
                        ref.float().flatten().double(),
                        dim=0,
                    )
                )
                max_abs = float((out.float() - ref.float()).abs().max().item())
                tag = f"M={m} mask={mask_mode} inplace={inplace}"
                ck.check(cos >= 0.999999, f"BF16 {tag}: cos={cos:.8f}")
                ck.check(max_abs <= 1e-2, f"BF16 {tag}: max_abs={max_abs}")
                if inplace:
                    ck.check(out is hidden_in, f"BF16 {tag}: not in-place")
                else:
                    ck.check(
                        torch.equal(hidden_in, hidden),
                        f"BF16 {tag}: inplace=False mutated input",
                    )

                # Integer-valued FP32 values -> every partial sum is exact.
                g2 = torch.Generator().manual_seed(9100 + m + int(inplace))
                hidden32 = torch.randint(
                    -2, 3, (m, hc, dim), generator=g2, dtype=torch.int32
                ).float()
                kv32 = torch.randint(
                    -2, 3, (m, c_total), generator=g2, dtype=torch.int32
                ).float()
                q32 = torch.randint(
                    -1, 2, (hc, dim), generator=g2, dtype=torch.int32
                ).float()
                k32 = torch.randint(
                    -1, 2, (hc, dim), generator=g2, dtype=torch.int32
                ).float()
                hidden32_in = hidden32.clone()
                hidden32_ref = hidden32.clone()
                ref32 = _reference_post_wkv(
                    hidden32_ref, kv32, q32, k32, token_mask
                )
                out32 = _sharded_post_wkv_reference(
                    hidden32_in,
                    kv32,
                    q32,
                    k32,
                    token_mask,
                    inplace=inplace,
                )
                max_abs32 = float((out32 - ref32).abs().max().item())
                ck.check(
                    max_abs32 == 0.0 and torch.equal(out32, ref32),
                    f"FP32 {tag}: expected exact, max_abs={max_abs32}",
                )


# ---------------------------------------------------------------------------
# Dispatch routing unit tests (execute the real patched marker blocks)
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def _install_fake_vllm(ampere_ar, all_reduce_fn):
    names = [
        "vllm",
        "vllm.models",
        "vllm.models.deepseek_v41",
        "vllm.models.deepseek_v41.nvidia",
        "vllm.models.deepseek_v41.nvidia.specialized_decode",
        "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere",
        "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.columns",
        "vllm.models.deepseek_v41.nvidia.ops",
        "vllm.models.deepseek_v41.nvidia.ops.mhc",
        "vllm.distributed",
    ]
    mods: dict[str, types.ModuleType] = {}
    for name in names:
        mod = types.ModuleType(name)
        mod.__path__ = []  # type: ignore[attr-defined]
        mods[name] = mod
    mods["vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.columns"]._gathers = {}
    mods["vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.columns"].all_gather_columns = (
        lambda x: x
    )
    mods["vllm.models.deepseek_v41.nvidia.ops.mhc"]._ampere_all_reduce = ampere_ar
    mods["vllm.distributed"].tensor_model_parallel_all_reduce = all_reduce_fn
    # Link child attributes so normal import semantics are faithful.
    for name in names:
        parent, _, child = name.rpartition(".")
        if parent in mods:
            setattr(mods[parent], child, mods[name])
    old = {name: sys.modules.get(name) for name in names}
    sys.modules.update(mods)
    try:
        yield mods
    finally:
        for name, old_mod in old.items():
            if old_mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old_mod


class _FakeDist:
    def __init__(self) -> None:
        self.broadcast_calls: list[tuple] = []

    def broadcast(self, tensor, src=None, group=None):
        self.broadcast_calls.append((tuple(tensor.shape), src, group))
        return None


class _FakeHostShm:
    def __init__(self, disabled=False, should=True) -> None:
        self.disabled = disabled
        self.should = should
        self.should_calls = 0
        self.calls: list[tuple] = []

    def should_host_ar(self, inp):
        self.should_calls += 1
        return self.should

    def host_all_reduce(self, inp, use_int8=None):
        max_abs = float(inp.float().abs().max().item()) if inp.numel() else 0.0
        self.calls.append((tuple(inp.shape), use_int8, max_abs))
        return inp


class _FakeComm:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def host_all_reduce(self, inp, use_int8=None):
        max_abs = float(inp.float().abs().max().item()) if inp.numel() else 0.0
        self.calls.append((tuple(inp.shape), use_int8, max_abs))
        return inp


class _FakeAmpere:
    def __init__(
        self,
        supports_result=True,
        *,
        is_hier=False,
        comm=None,
        ring=False,
    ) -> None:
        self.supports_result = supports_result
        self.is_hier_v9 = is_hier
        self._comm = comm
        if ring:
            self.ring_broadcast_kernel = object()
        self.called: list[tuple] = []
        self.broadcast_calls: list[tuple] = []

    def supports(self, x):
        return bool(self.supports_result)

    def __call__(self, x):
        max_abs = float(x.float().abs().max().item()) if x.numel() else 0.0
        self.called.append((tuple(x.shape), max_abs))
        return x

    def broadcast(self, x, src):
        max_abs = float(x.float().abs().max().item()) if x.numel() else 0.0
        self.broadcast_calls.append((tuple(x.shape), src, max_abs))
        return x


def _build_forward_route(pmod, patched_engram: str):
    body = _extract_block(pmod, patched_engram, "engram", "forward_min_m")
    func_src = "def _route(self, num_kv_tokens, os):\n"
    func_src += textwrap.indent(body, "    ") + "\n"
    func_src += "        return True\n"
    func_src += "    return False\n"
    ns = {"os": os}
    exec(func_src, ns)
    return ns["_route"]


def _run_post_wkv_dispatch(
    pmod,
    patched_engram: str,
    env_updates: dict[str, str | None],
    *,
    tp_rank: int = 0,
    m: int = 32,
    ampere_ar=None,
    hostshm=...,
    device_communicator_present: bool = True,
    simulate_capture: bool = False,
):
    import torch

    body = _extract_block(pmod, patched_engram, "engram", "post_wkv_sharded")
    fake_dist = _FakeDist()
    ar_calls: list[tuple] = []

    def all_reduce_fn(x):
        ar_calls.append((tuple(x.shape), tuple(x.stride())))
        return x

    if hostshm is ...:
        hostshm = _FakeHostShm()
    if device_communicator_present:
        dev_comm = types.SimpleNamespace(hostshm_comm=hostshm)  # type: ignore[arg-type]
    else:
        dev_comm = None
    tp_group = types.SimpleNamespace(
        world_size=4,
        rank_in_group=tp_rank,
        ranks=[0, 1, 2, 3],
        device_group=object(),
        device_communicator=dev_comm,
    )
    torch_obj = torch
    if simulate_capture:
        class _FakeCudaTensor:
            is_cuda = True

            def __init__(self, t):
                self._t = t

            def zero_(self):
                self._t.zero_()
                return self

            def __getitem__(self, key):
                return _FakeCudaTensor(self._t[key])

            def contiguous(self):
                return _FakeCudaTensor(self._t.contiguous())

            def __getattr__(self, name):
                return getattr(self._t, name)

        torch_obj = types.SimpleNamespace(
            empty=lambda *a, **kw: _FakeCudaTensor(torch.empty(*a, **kw)),
            cuda=types.SimpleNamespace(is_current_stream_capturing=lambda: True),
        )

    if tp_rank == 3:
        kv_shard = torch.full((m, 6400), 2.0, dtype=torch.bfloat16)
    else:
        kv_shard = torch.full((m, 6400), 7.0, dtype=torch.bfloat16)
    if simulate_capture:
        kv_shard = _FakeCudaTensor(kv_shard)
    stats = torch.zeros((m, 8), dtype=torch.float32)
    env = {
        "VLLM_DSV41_ENGRAM_V_BCAST_MODE": None,
        "VLLM_DSV41_ENGRAM_V_EXACT_BF16": None,
    }
    env.update(env_updates)
    with _patched_env(env):
        with _install_fake_vllm(ampere_ar, all_reduce_fn):
            globs = {
                "os": os,
                "torch": torch_obj,
                "dist": fake_dist,
                "num_tokens": m,
                "num_kv_tokens": m,
                "hc_mult": 4,
                "dim": 5120,
                "c_part": 6400,
                "tp_size": 4,
                "tp_rank": tp_rank,
                "tp_group": tp_group,
                "kv_shard": kv_shard,
                "stats": stats,
            }
            exec(body, globs)
    return {
        "globals": globs,
        "dist": fake_dist,
        "ar_calls": ar_calls,
        "hostshm": hostshm,
        "v_buf": globs["v_buf"],
        "stats": globs["stats"],
    }


def dispatch_checks(ck: Checker, pmod, patched_engram: str) -> None:
    route = _build_forward_route(pmod, patched_engram)

    class FakeSelf:
        def __init__(self, gather=True, sp=False):
            self._gather_columns = object() if gather else None
            self.use_sequence_parallel = sp

    self_ok = FakeSelf()
    # SHARDED_MIN_M: default/unset -> 48; explicit 192; 0/negative disables;
    # invalid falls back to 48; LOCAL_DOT=0 / no gather / SP gate.
    with _patched_env(
        {
            "VLLM_DSV41_ENGRAM_SHARDED_MIN_M": None,
            "VLLM_DSV41_ENGRAM_LOCAL_DOT": "1",
        }
    ):
        ck.check(
            not route(self_ok, 47, os) and route(self_ok, 48, os),
            "SHARDED_MIN_M default 48 routing wrong",
        )
    with _patched_env(
        {
            "VLLM_DSV41_ENGRAM_SHARDED_MIN_M": "192",
            "VLLM_DSV41_ENGRAM_LOCAL_DOT": "1",
        }
    ):
        ck.check(
            not route(self_ok, 191, os) and route(self_ok, 192, os),
            "SHARDED_MIN_M=192 routing wrong",
        )
    for bad in ("0", "-5"):
        with _patched_env(
            {
                "VLLM_DSV41_ENGRAM_SHARDED_MIN_M": bad,
                "VLLM_DSV41_ENGRAM_LOCAL_DOT": "1",
            }
        ):
            ck.check(
                not route(self_ok, 48, os) and not route(self_ok, 4096, os),
                f"SHARDED_MIN_M={bad} did not disable sharded path",
            )
    with _patched_env(
        {
            "VLLM_DSV41_ENGRAM_SHARDED_MIN_M": "not-an-int",
            "VLLM_DSV41_ENGRAM_LOCAL_DOT": "1",
        }
    ):
        ck.check(
            not route(self_ok, 47, os) and route(self_ok, 48, os),
            "SHARDED_MIN_M invalid did not fall back to 48",
        )
    with _patched_env(
        {
            "VLLM_DSV41_ENGRAM_SHARDED_MIN_M": "1",
            "VLLM_DSV41_ENGRAM_LOCAL_DOT": "1",
        }
    ):
        ck.check(route(self_ok, 1, os), "SHARDED_MIN_M=1 did not accept M=1")
    with _patched_env(
        {
            "VLLM_DSV41_ENGRAM_SHARDED_MIN_M": "48",
            "VLLM_DSV41_ENGRAM_LOCAL_DOT": "0",
        }
    ):
        ck.check(not route(self_ok, 48, os), "LOCAL_DOT=0 did not disable path")
    with _patched_env(
        {
            "VLLM_DSV41_ENGRAM_SHARDED_MIN_M": "48",
            "VLLM_DSV41_ENGRAM_LOCAL_DOT": "1",
        }
    ):
        ck.check(
            not route(FakeSelf(gather=False), 48, os),
            "missing _gather_columns did not disable path",
        )
        ck.check(
            not route(FakeSelf(sp=True), 48, os),
            "use_sequence_parallel=True did not disable path",
        )

    # Case B: _ampere_ar unavailable/unsupported; V_BCAST_MODE matrix.
    mode_expect = {
        "auto": "bcast",
        "nccl_bcast": "bcast",
        "  HIER_BF16  ": "host_false",
        "hier_ar": "host_none",
        "invalid_mode": "bcast",
    }
    for mode, expect in mode_expect.items():
        hostshm = _FakeHostShm(should=True)
        result = _run_post_wkv_dispatch(
            pmod,
            patched_engram,
            {"VLLM_DSV41_ENGRAM_V_BCAST_MODE": mode},
            tp_rank=0,
            m=32,
            ampere_ar=None,
            hostshm=hostshm,
        )
        ck.check(
            len(result["ar_calls"]) == 1
            and result["ar_calls"][0][0] == (32, 8),
            f"V_BCAST_MODE={mode!r}: stats AR not routed via TP all-reduce",
        )
        if expect == "bcast":
            ck.check(
                len(result["dist"].broadcast_calls) == 1
                and result["dist"].broadcast_calls[0][1] == 3
                and len(hostshm.calls) == 0,
                f"V_BCAST_MODE={mode!r}: expected NCCL broadcast",
            )
        else:
            use_int8 = False if expect == "host_false" else None
            ck.check(
                len(result["dist"].broadcast_calls) == 0
                and hostshm.should_calls == 1
                and len(hostshm.calls) == 1
                and hostshm.calls[0][1] is use_int8
                and hostshm.calls[0][2] == 0.0,
                f"V_BCAST_MODE={mode!r}: expected HierNv12 host_all_reduce {use_int8}",
            )
    # HierNv12 fallback when disabled / should_host_ar false / missing.
    for label, kwargs in [
        ("disabled", {"hostshm": _FakeHostShm(disabled=True, should=True)}),
        ("should=False", {"hostshm": _FakeHostShm(disabled=False, should=False)}),
        ("hostshm=None", {"hostshm": None}),
        ("no-device-comm", {"hostshm": None, "device_communicator_present": False}),
    ]:
        mode = "hier_bf16" if label != "should=False" else "hier_ar"
        result = _run_post_wkv_dispatch(
            pmod,
            patched_engram,
            {"VLLM_DSV41_ENGRAM_V_BCAST_MODE": mode},
            tp_rank=0,
            m=32,
            ampere_ar=None,
            **kwargs,
        )
        ck.check(
            len(result["dist"].broadcast_calls) == 1
            and len(result["hostshm"].calls if result["hostshm"] is not None else []) == 0,
            f"HierNv12 fallback ({label}) did not use NCCL broadcast",
        )

    # Case A: _ampere_ar supports(v_buf) true.
    amp_ring = _FakeAmpere(True, ring=True)
    res = _run_post_wkv_dispatch(
        pmod,
        patched_engram,
        {"VLLM_DSV41_ENGRAM_V_BCAST_MODE": "auto"},
        tp_rank=0,
        m=48,
        ampere_ar=amp_ring,
        hostshm=_FakeHostShm(),
    )
    ck.check(
        len(amp_ring.broadcast_calls) == 1
        and amp_ring.broadcast_calls[0][1] == 3
        and len(res["dist"].broadcast_calls) == 0
        and len(res["hostshm"].calls) == 0,
        "Case A ring_broadcast M=48 not routed to _ampere_ar.broadcast",
    )

    amp_ring_small = _FakeAmpere(True, ring=True)
    res = _run_post_wkv_dispatch(
        pmod,
        patched_engram,
        {"VLLM_DSV41_ENGRAM_V_BCAST_MODE": "auto"},
        tp_rank=0,
        m=8,
        ampere_ar=amp_ring_small,
        hostshm=_FakeHostShm(),
    )
    ck.check(
        len(amp_ring_small.broadcast_calls) == 0
        and len(amp_ring_small.called) == 1
        and amp_ring_small.called[0][1] == 0.0
        and len(res["dist"].broadcast_calls) == 0,
        "Case A M<16 ring fallback did not zero+call _ampere_ar",
    )

    amp_plain = _FakeAmpere(True)
    res = _run_post_wkv_dispatch(
        pmod,
        patched_engram,
        {"VLLM_DSV41_ENGRAM_V_BCAST_MODE": "hier_bf16"},
        tp_rank=0,
        m=32,
        ampere_ar=amp_plain,
        hostshm=_FakeHostShm(),
    )
    ck.check(
        len(amp_plain.called) == 1
        and amp_plain.called[0][1] == 0.0
        and len(res["dist"].broadcast_calls) == 0
        and len(res["hostshm"].calls) == 0,
        "Case A plain adapter did not zero+call",
    )

    # Explicit nccl_bcast forces dist.broadcast even when _ampere_ar supports v_buf.
    comm_skip = _FakeComm()
    amp_skip = _FakeAmpere(True, is_hier=True, comm=comm_skip)
    res = _run_post_wkv_dispatch(
        pmod,
        patched_engram,
        {"VLLM_DSV41_ENGRAM_V_BCAST_MODE": "nccl_bcast"},
        tp_rank=0,
        m=48,
        ampere_ar=amp_skip,
        hostshm=_FakeHostShm(),
    )
    ck.check(
        len(res["dist"].broadcast_calls) == 1
        and res["dist"].broadcast_calls[0][1] == 3
        and len(comm_skip.calls) == 0
        and len(amp_skip.called) == 0,
        "Case A explicit nccl_bcast did not bypass _ampere_ar",
    )

    # Capture guard: nccl_bcast during CUDA Graph capture must NOT call dist.broadcast
    # (routes via _ampere_ar when supported, else hostshm_comm exact BF16).
    comm_cap = _FakeComm()
    amp_cap = _FakeAmpere(True, is_hier=True, comm=comm_cap)
    res_cap_a = _run_post_wkv_dispatch(
        pmod,
        patched_engram,
        {"VLLM_DSV41_ENGRAM_V_BCAST_MODE": "nccl_bcast"},
        tp_rank=0,
        m=48,
        ampere_ar=amp_cap,
        hostshm=_FakeHostShm(),
        simulate_capture=True,
    )
    ck.check(
        len(res_cap_a["dist"].broadcast_calls) == 0
        and len(comm_cap.calls) == 1
        and comm_cap.calls[0][1] is False,
        "Capture guard failed: nccl_bcast with _ampere_ar did not route to exact BF16",
    )
    hs_cap = _FakeHostShm()
    res_cap_b = _run_post_wkv_dispatch(
        pmod,
        patched_engram,
        {"VLLM_DSV41_ENGRAM_V_BCAST_MODE": "nccl_bcast"},
        tp_rank=0,
        m=48,
        ampere_ar=None,
        hostshm=hs_cap,
        simulate_capture=True,
    )
    ck.check(
        len(res_cap_b["dist"].broadcast_calls) == 0
        and len(hs_cap.calls) == 1
        and hs_cap.calls[0][1] is False,
        "Capture guard failed: nccl_bcast without _ampere_ar did not fall back to hostshm exact BF16",
    )

    # Capture guard tp_rank=3 (effective V shard): nccl_bcast + V_EXACT_BF16=0
    # must still avoid dist.broadcast and force exact BF16 use_int8=False.
    comm_cap3 = _FakeComm()
    amp_cap3 = _FakeAmpere(True, is_hier=True, comm=comm_cap3)
    res_cap3_a = _run_post_wkv_dispatch(
        pmod,
        patched_engram,
        {
            "VLLM_DSV41_ENGRAM_V_BCAST_MODE": "nccl_bcast",
            "VLLM_DSV41_ENGRAM_V_EXACT_BF16": "0",
        },
        tp_rank=3,
        m=48,
        ampere_ar=amp_cap3,
        hostshm=_FakeHostShm(),
        simulate_capture=True,
    )
    ck.check(
        len(res_cap3_a["dist"].broadcast_calls) == 0
        and len(comm_cap3.calls) == 1
        and comm_cap3.calls[0][0] == (48, 5120)
        and comm_cap3.calls[0][1] is False,
        "Capture guard tp_rank=3 failed: nccl_bcast with _ampere_ar did not route to exact BF16",
    )
    hs_cap3 = _FakeHostShm()
    res_cap3_b = _run_post_wkv_dispatch(
        pmod,
        patched_engram,
        {
            "VLLM_DSV41_ENGRAM_V_BCAST_MODE": "nccl_bcast",
            "VLLM_DSV41_ENGRAM_V_EXACT_BF16": "0",
        },
        tp_rank=3,
        m=48,
        ampere_ar=None,
        hostshm=hs_cap3,
        simulate_capture=True,
    )
    ck.check(
        len(res_cap3_b["dist"].broadcast_calls) == 0
        and len(hs_cap3.calls) == 1
        and hs_cap3.calls[0][0] == (48, 5120)
        and hs_cap3.calls[0][1] is False,
        "Capture guard tp_rank=3 failed: nccl_bcast without _ampere_ar did not fall back to hostshm exact BF16",
    )

    # Mode authority: hier_bf16 forces exact BF16 even if V_EXACT_BF16=0;
    # hier_ar forces legacy _ampere_ar even if V_EXACT_BF16=1.
    comm_bf = _FakeComm()
    amp_bf = _FakeAmpere(True, is_hier=True, comm=comm_bf)
    _run_post_wkv_dispatch(
        pmod,
        patched_engram,
        {
            "VLLM_DSV41_ENGRAM_V_BCAST_MODE": "hier_bf16",
            "VLLM_DSV41_ENGRAM_V_EXACT_BF16": "0",
        },
        tp_rank=0,
        m=48,
        ampere_ar=amp_bf,
        hostshm=_FakeHostShm(),
    )
    ck.check(
        len(comm_bf.calls) == 1
        and comm_bf.calls[0][1] is False
        and len(amp_bf.called) == 0,
        "Case A hier_bf16 must force exact BF16 even when V_EXACT_BF16=0",
    )
    comm_ar = _FakeComm()
    amp_ar = _FakeAmpere(True, is_hier=True, comm=comm_ar)
    _run_post_wkv_dispatch(
        pmod,
        patched_engram,
        {
            "VLLM_DSV41_ENGRAM_V_BCAST_MODE": "hier_ar",
            "VLLM_DSV41_ENGRAM_V_EXACT_BF16": "1",
        },
        tp_rank=0,
        m=48,
        ampere_ar=amp_ar,
        hostshm=_FakeHostShm(),
    )
    ck.check(
        len(amp_ar.called) == 1 and len(comm_ar.calls) == 0,
        "Case A hier_ar must route via _ampere_ar even when V_EXACT_BF16=1",
    )

    comm = _FakeComm()
    amp_hier = _FakeAmpere(True, is_hier=True, comm=comm)
    res = _run_post_wkv_dispatch(
        pmod,
        patched_engram,
        {},
        tp_rank=0,
        m=48,
        ampere_ar=amp_hier,
        hostshm=_FakeHostShm(),
    )
    ck.check(
        len(comm.calls) == 1
        and comm.calls[0][1] is False
        and comm.calls[0][2] == 0.0
        and len(amp_hier.called) == 0
        and len(res["dist"].broadcast_calls) == 0,
        "Case A HierNv12 exact BF16 default not routed to comm.host_all_reduce",
    )
    ck.check(
        comm.calls[0][0] == (48, 5120),
        "Case A HierNv12 exact BF16 wrong V shape",
    )

    comm2 = _FakeComm()
    amp_hier2 = _FakeAmpere(True, is_hier=True, comm=comm2)
    res = _run_post_wkv_dispatch(
        pmod,
        patched_engram,
        {
            "VLLM_DSV41_ENGRAM_V_EXACT_BF16": "0",
            "VLLM_DSV41_ENGRAM_V_BCAST_MODE": "hier_ar",
        },
        tp_rank=0,
        m=48,
        ampere_ar=amp_hier2,
        hostshm=_FakeHostShm(),
    )
    ck.check(
        len(comm2.calls) == 0
        and len(amp_hier2.called) == 1
        and amp_hier2.called[0][1] == 0.0
        and len(res["dist"].broadcast_calls) == 0,
        "Case A V_EXACT_BF16=0 did not use legacy _ampere_ar(v_buf)",
    )

    amp_nocomm = _FakeAmpere(True, is_hier=True, comm=None)
    res = _run_post_wkv_dispatch(
        pmod,
        patched_engram,
        {},
        tp_rank=3,
        m=48,
        ampere_ar=amp_nocomm,
        hostshm=_FakeHostShm(),
    )
    ck.check(
        len(amp_nocomm.called) == 1
        and amp_nocomm.called[0][1] == 2.0
        and len(res["dist"].broadcast_calls) == 0,
        "Case A HierNv12 without _comm did not fall back to _ampere_ar",
    )


# ---------------------------------------------------------------------------
# CPU selftest entry
# ---------------------------------------------------------------------------
def cpu_selftest(overlays_dir: str | None) -> int:
    import torch  # noqa: F401  (ensure CPU torch available before checks)

    base = resolve_overlays(overlays_dir)
    pmod = _import_patcher()
    model_path = base / MODEL_NAME
    engram_path = base / ENGRAM_NAME
    for path in (model_path, engram_path):
        if not path.is_file():
            raise FileNotFoundError(f"missing overlay file: {path}")
    raw_model = model_path.read_text(encoding="utf-8")
    raw_engram = engram_path.read_text(encoding="utf-8")
    base_model = pmod.revert_model_text(raw_model)
    base_engram = pmod.revert_engram_text(raw_engram)

    ck = Checker()
    ck.begin("patcher")
    patched_model, patched_engram = patcher_lifecycle_checks(
        ck, pmod, base_model, base_engram
    )
    ck.end()
    ck.begin("structural")
    structural_checks(ck, pmod, patched_model, patched_engram)
    ck.end()
    ck.begin("embed_parity")
    embed_parity_checks(ck)
    ck.end()
    ck.begin("post_wkv_parity")
    post_wkv_parity_checks(ck)
    ck.end()
    ck.begin("dispatch")
    dispatch_checks(ck, pmod, patched_engram)
    ck.end()
    print(f"[PASS] V080_ENGRAM_NV12 CPU selftest complete: {ck.summary()}")
    return 0


# ---------------------------------------------------------------------------
# GPU test (torchrun --nproc_per_node=4)
# ---------------------------------------------------------------------------
def _load_overlay_cuda_communicator(path: Path):
    src = path.read_text(encoding="utf-8")
    if "OPT20PCT_TRACK_E_HIER_AG_CHUNKED" not in src:
        raise RuntimeError(
            f"{path} does not contain the patched chunked AllGather block"
        )
    try:
        import vllm.distributed.device_communicators as pkg  # type: ignore

        pkg_name = pkg.__name__
    except Exception:
        pkg_name = "vllm.distributed.device_communicators"
    mod_name = f"{pkg_name}._v080_overlay_cuda_communicator"
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot create spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = pkg_name
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    if "OPT20PCT_TRACK_E_HIER_AG_CHUNKED" not in Path(mod.__file__).read_text(
        encoding="utf-8"
    ):
        raise RuntimeError("loaded cuda_communicator lacks chunked AG block")
    return mod


def gpu_test(overlays_dir: str | None, bench_ms: list[int] | None = None) -> int:
    base = resolve_overlays(overlays_dir)
    host_path = base / HOST_NAME
    comm_path = base / CUDA_COMM_NAME
    for path in (host_path, comm_path):
        if not path.is_file():
            raise SystemExit(f"missing overlay file: {path}")
    sys.path.insert(0, str(base))

    os.environ.setdefault("VLLM_HOST_ALLREDUCE", "1")
    os.environ["VLLM_HOST_ALLREDUCE_MAX_SIZE"] = str(40 * 1024 * 1024)
    os.environ.setdefault("VLLM_HIER_AR_H2_BLOCKS", "24")
    os.environ.setdefault("VLLM_HIER_AR_H2_CHUNKS", "6")
    os.environ["VLLM_HIER_AR_H2_INT8"] = "0"
    os.environ["VLLM_HIER_AR_H2_INT6"] = "1"
    os.environ.setdefault("VLLM_HIER_AR_H1_INT8_MIN", str(240 * 1024))
    os.environ.setdefault("VLLM_HIER_AR_H1_INT8_FD_MIN", str(1536 * 1024))
    os.environ["VLLM_HIER_AG_MAX_SIZE"] = str(4 * 1024 * 1024)
    os.environ["VLLM_HIER_AG_CHUNKED"] = "1"
    os.environ.setdefault(
        "VLLM_HIER_AG_CHUNKED_MAX_BYTES", str(64 * 1024 * 1024)
    )

    import torch
    import torch.distributed as dist

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world != 4:
        raise SystemExit(f"gpu-test requires world=4, got {world}")
    if not torch.cuda.is_available():
        raise SystemExit("gpu-test requires CUDA")
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", rank=rank, world_size=world)
    cpu_group = dist.new_group(ranks=list(range(world)), backend="gloo")

    import host_shm_all_reduce as hs  # type: ignore
    from host_shm_all_reduce import HostShmAllreduce  # type: ignore

    if rank == 0:
        hs._load_hier_module()
    dist.barrier()

    ar = HostShmAllreduce(
        cpu_group,
        device=device,
        max_size=40 * 1024 * 1024,
        spin_timeout_s=30.0,
    )
    if getattr(ar, "disabled", True) or not getattr(ar, "_hier_mode", False):
        raise RuntimeError(
            f"rank {rank}: HierNv12 not enabled: "
            f"{getattr(ar, '_local_error', None)} "
            f"flags={getattr(ar, 'error_flags', lambda: [])()}"
        )
    if getattr(ar, "hier_h2_int6", 0) != 1:
        raise AssertionError("VLLM_HIER_AR_H2_INT6 was not parsed into hier_h2_int6")
    # Avoid _check_error_flags host reads during CUDA graph capture; check at end.
    ar.check_every = 1_000_000

    cc_mod = _load_overlay_cuda_communicator(comm_path)
    cc_all_gather = cc_mod.CudaCommunicator.all_gather

    class CommShim:
        def __init__(self):
            self.hostshm_comm = ar
            self.world_size = world
            self.device = device
            self.device_group = dist.group.WORLD

    shim = CommShim()
    print(
        f"[gpu rank {rank}] V080_ENGRAM_NV12 GPU test ready "
        f"(HierNv12={getattr(ar, '_hier_mode', False)}, "
        f"h2_int6={getattr(ar, 'hier_h2_int6', 0)})"
    )

    def max_abs(a, b):
        return float((a.float() - b.float()).abs().max().item())

    def bd_hash(t):
        u = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        h = hashlib.sha256(u).hexdigest()
        hs_list = [None] * world
        dist.all_gather_object(hs_list, h)
        return 0 if len(set(hs_list)) == 1 else 1

    def nccl_ag_dim1(x, buf=None):
        if buf is None:
            buf = torch.empty(
                (world * x.shape[0],) + tuple(x.shape[1:]),
                dtype=x.dtype,
                device=x.device,
            )
        dist.all_gather_into_tensor(buf, x.contiguous())
        return (
            buf.view((world,) + tuple(x.shape))
            .movedim(0, 1)
            .reshape((x.shape[0], world * x.shape[1]) + tuple(x.shape[2:]))
        )

    def bench(fn, warmup=10, iters=50):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        dist.barrier()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        dist.barrier()
        return start.elapsed_time(end) * 1000.0 / iters

    # 1) embed: 3-D [M,6,256] NCCL AG vs 2-D [M,1536] HierNv12 AG/chunked AG.
    EMBED_M_LIST = tuple(bench_ms) if bench_ms else (48, 96, 192, 4096)
    for m in EMBED_M_LIST:
        torch.manual_seed(1000 + m + rank * 17)
        rows = (
            torch.randn(m, 6, 256, device=device, dtype=torch.float32) * 0.25
        ).to(torch.bfloat16)
        base_out = nccl_ag_dim1(rows)
        flat = rows.flatten(1).contiguous()
        calls_before = ar.calls
        gathered = cc_all_gather(shim, flat, dim=-1)
        calls_delta = ar.calls - calls_before
        new_out = gathered.unflatten(1, (-1, 256))
        assert new_out.shape == base_out.shape, (
            f"embed M={m}: shape {tuple(new_out.shape)} != {tuple(base_out.shape)}"
        )
        d = max_abs(new_out, base_out)
        assert d == 0.0, f"embed M={m}: max_abs={d} != 0.0"
        assert bd_hash(new_out) == 0, f"embed M={m}: cross-rank byte mismatch"
        if m <= 192:
            assert calls_delta == 1, (
                f"embed M={m}: expected direct host_all_gather, calls={calls_delta}"
            )
        else:
            assert calls_delta >= 2, (
                f"embed M={m}: expected chunked HierNv12 AG, calls={calls_delta}"
            )

        buf3 = torch.empty(
            (world * m, 6, 256), dtype=torch.bfloat16, device=device
        )
        t_nccl = bench(lambda: nccl_ag_dim1(rows, buf3))
        t_hier = bench(
            lambda: cc_all_gather(shim, flat, dim=-1),
            warmup=5 if m == 4096 else 10,
            iters=20 if m == 4096 else 50,
        )
        if rank == 0:
            why = "chunked" if m == 4096 else "direct"
            print(
                f"[gpu] embed M={m:4d}: NCCL_3D={t_nccl:8.2f} us  "
                f"HIER_2D[{why}]={t_hier:8.2f} us  "
                f"speedup={t_nccl / t_hier if t_hier > 0 else 0:.2f}x  "
                f"max_abs=0.0"
            )

    # 2) wkv: full [M,6400] -> [M,25600] AG vs sharded stats [M,8] AR + V [M,5120].
    WKV_M_LIST = tuple(bench_ms) if bench_ms else (48, 96, 192, 4096)
    last = world - 1
    for m in WKV_M_LIST:
        torch.manual_seed(2000 + m + rank * 19)
        kv_shard = (
            torch.randn(m, 6400, device=device, dtype=torch.float32) * 0.25
        ).to(torch.bfloat16)
        v_src = kv_shard[:, 6400 - 5120 :].contiguous().clone()
        v_expected = (
            v_src.clone() if rank == last else torch.empty_like(v_src)
        )
        torch.cuda.synchronize()
        dist.broadcast(v_expected, src=last)

        # Stats [M, 8] FP32 integer inputs: exact sum across 4 ranks.
        base_stats = (
            torch.arange(m * 8, device=device, dtype=torch.float32).reshape(m, 8)
            % 7
        ) - 3.0
        stats_in = base_stats + float(rank)
        stats_expected = 4.0 * base_stats + 6.0
        stats_out = torch.empty_like(stats_in)
        ar.host_all_reduce(stats_in, out=stats_out)
        torch.cuda.synchronize()
        d_stats = max_abs(stats_out, stats_expected)
        assert d_stats == 0.0, f"stats AR M={m}: max_abs={d_stats} != 0.0"
        assert bd_hash(stats_out) == 0, f"stats AR M={m}: cross-rank mismatch"

        # Full AllGather baseline.
        full_buf = torch.empty(
            (world * m, 6400), dtype=torch.bfloat16, device=device
        )
        full_fn = lambda: nccl_ag_dim1(kv_shard, buf=full_buf)  # noqa: E731

        # V broadcast modes.
        v_bcast_buf = (
            v_src.clone() if rank == last else torch.full_like(v_expected, 99.0)
        )
        dist.broadcast(v_bcast_buf, src=last)
        torch.cuda.synchronize()
        d_bcast = max_abs(v_bcast_buf, v_expected)
        assert d_bcast == 0.0, f"V NCCL bcast M={m}: max_abs={d_bcast}"

        v_in_exact = (
            v_src.clone()
            if rank == last
            else torch.zeros((m, 5120), dtype=torch.bfloat16, device=device)
        )
        v_out_exact = torch.empty_like(v_in_exact)
        ar.host_all_reduce(v_in_exact, out=v_out_exact, use_int8=False)
        torch.cuda.synchronize()
        d_exact = max_abs(v_out_exact, v_expected)
        assert d_exact == 0.0, f"V Hier exact BF16 M={m}: max_abs={d_exact}"
        assert bd_hash(v_out_exact) == 0, f"V Hier exact BF16 M={m}: rank hash"

        is_h2 = (m * 5120 * 2) > ar.hier_h1_max
        if is_h2:
            v_in_i6 = (
                v_src.clone()
                if rank == last
                else torch.zeros(
                    (m, 5120), dtype=torch.bfloat16, device=device
                )
            )
            v_out_i6 = torch.empty_like(v_in_i6)
            ar.host_all_reduce(v_in_i6, out=v_out_i6, use_int8=2)
            torch.cuda.synchronize()
            assert torch.isfinite(v_out_i6.float()).all(), (
                f"V H2_INT6 M={m}: non-finite"
            )
            cos_i6 = float(
                torch.nn.functional.cosine_similarity(
                    v_out_i6.float().flatten().double(),
                    v_expected.float().flatten().double(),
                    dim=0,
                )
            )
            assert cos_i6 >= 0.999, f"V H2_INT6 M={m}: cos={cos_i6}"
            assert bd_hash(v_out_i6) == 0, f"V H2_INT6 M={m}: rank hash"

        stats_fn = lambda: ar.host_all_reduce(stats_in, out=stats_out)  # noqa: E731
        v_nccl_fn = lambda: dist.broadcast(v_bcast_buf, src=last)  # noqa: E731
        v_hier_fn = lambda: ar.host_all_reduce(  # noqa: E731
            v_in_exact, out=v_out_exact, use_int8=False
        )
        if is_h2:
            v_i6_fn = lambda: ar.host_all_reduce(  # noqa: E731
                v_in_i6, out=v_out_i6, use_int8=2
            )

        warm = 5 if m == 4096 else 10
        iters = 20 if m == 4096 else 50
        t_full = bench(full_fn, warmup=warm, iters=iters)
        t_stats = bench(stats_fn, warmup=warm, iters=iters)
        t_v_nccl = bench(v_nccl_fn, warmup=warm, iters=iters)
        t_v_hier = bench(v_hier_fn, warmup=warm, iters=iters)
        t_sharded_nccl = bench(
            lambda: (stats_fn(), v_nccl_fn()), warmup=warm, iters=iters
        )
        t_sharded_hier = bench(
            lambda: (stats_fn(), v_hier_fn()), warmup=warm, iters=iters
        )
        if is_h2:
            t_v_i6 = bench(v_i6_fn, warmup=warm, iters=iters)
            t_sharded_i6 = bench(
                lambda: (stats_fn(), v_i6_fn()), warmup=warm, iters=iters
            )
        assert not any(ar.error_flags()), (
            f"wkv M={m}: HierNv12 error flags={ar.error_flags()}"
        )
        if rank == 0:
            print(
                f"[gpu] wkv M={m:4d}: FULL_AG={t_full:8.2f} us  "
                f"stats_AR={t_stats:7.2f} us  "
                f"V_bcast[nccl]={t_v_nccl:7.2f} us  "
                f"V_exact[{'H2' if is_h2 else 'H1'}_BF16]={t_v_hier:7.2f} us"
            )
            print(
                f"[gpu] wkv M={m:4d}: sharded[nccl_bcast]={t_sharded_nccl:8.2f} us "
                f"({t_full / t_sharded_nccl if t_sharded_nccl > 0 else 0:.2f}x)  "
                f"sharded[hier_exact]={t_sharded_hier:8.2f} us "
                f"({t_full / t_sharded_hier if t_sharded_hier > 0 else 0:.2f}x)"
            )
            if is_h2:
                print(
                    f"[gpu] wkv M={m:4d}: V_H2_INT6={t_v_i6:7.2f} us  "
                    f"sharded[h2_int6]={t_sharded_i6:8.2f} us "
                    f"({t_full / t_sharded_i6 if t_sharded_i6 > 0 else 0:.2f}x)  "
                    f"cos={cos_i6:.6f}"
                )

    # 3) CUDA Graph capture + 10x replay at M=48, 192 (embed AG + stats AR + exact V).
    for m in (48, 192):
        torch.manual_seed(9000 + m + rank * 3)
        emb_rows_g = (
            torch.randn(m, 6, 256, device=device, dtype=torch.float32) * 0.25
        ).to(torch.bfloat16)
        emb_flat_g = emb_rows_g.flatten(1).contiguous()
        emb_exp_g = nccl_ag_dim1(emb_rows_g).flatten(1).contiguous()
        kv_g = (
            torch.randn(m, 6400, device=device, dtype=torch.float32) * 0.25
        ).to(torch.bfloat16)
        v_src_g = kv_g[:, 1280:].contiguous().clone()
        v_exp_g = (
            v_src_g.clone() if rank == last else torch.empty_like(v_src_g)
        )
        dist.broadcast(v_exp_g, src=last)
        base_stats_g = (
            torch.arange(m * 8, device=device, dtype=torch.float32).reshape(m, 8)
            % 7
        ) - 3.0
        stats_in_g = base_stats_g + float(rank)
        stats_exp_g = 4.0 * base_stats_g + 6.0

        def step():
            emb_out = cc_all_gather(shim, emb_flat_g, dim=-1)
            st = torch.empty((m, 8), dtype=torch.float32, device=device)
            st.copy_(stats_in_g)
            st_sum = ar.host_all_reduce(st, use_int8=None)
            if rank == last:
                v_buf = v_src_g.clone()
            else:
                v_buf = torch.zeros(
                    (m, 5120), dtype=torch.bfloat16, device=device
                )
            v_sum = ar.host_all_reduce(v_buf, use_int8=False)
            return emb_out, st_sum, v_sum

        for _ in range(3):
            step()
        torch.cuda.synchronize()
        dist.barrier()
        g = torch.cuda.CUDAGraph()
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(capture_stream)
        with torch.cuda.graph(g):
            g_emb, g_stats, g_v = step()
        torch.cuda.synchronize()
        dist.barrier()
        for it in range(10):
            g.replay()
            torch.cuda.synchronize()
            dist.barrier()
            d_emb = max_abs(g_emb, emb_exp_g)
            d_v = max_abs(g_v, v_exp_g)
            d_st = max_abs(g_stats, stats_exp_g)
            assert d_emb == 0.0, (
                f"CUDA graph replay M={m} it={it}: embed AG max_abs={d_emb} != 0.0"
            )
            assert d_v == 0.0, (
                f"CUDA graph replay M={m} it={it}: V max_abs={d_v} != 0.0"
            )
            assert d_st == 0.0, (
                f"CUDA graph replay M={m} it={it}: stats max_abs={d_st} != 0.0"
            )
        assert (
            bd_hash(g_emb) == 0 and bd_hash(g_v) == 0 and bd_hash(g_stats) == 0
        ), f"CUDA graph replay M={m}: cross-rank byte mismatch"
        if rank == 0:
            print(
                f"[gpu] CUDA graph embed_AG+stats+V_exact M={m}: capture OK, "
                f"10x replay max_abs=0.0"
            )
        del g

    assert not any(ar.error_flags()), f"final error flags={ar.error_flags()}"
    ar.close()
    dist.barrier()
    if rank == 0:
        print("[PASS] V080_ENGRAM_NV12 GPU test complete")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify V080_ENGRAM_NV12 patch"
    )
    parser.add_argument(
        "--cpu-selftest", action="store_true", help="run CPU selftests"
    )
    parser.add_argument(
        "--gpu-test", action="store_true", help="run 4-GPU torchrun test"
    )
    parser.add_argument(
        "--overlays-dir",
        default=None,
        help="directory containing overlays-1214 files",
    )
    parser.add_argument(
        "--bench-ms",
        default=None,
        help=(
            "comma-separated M values for GPU latency A/B sweep "
            "(default: 48,96,192,4096)"
        ),
    )
    args = parser.parse_args(argv)
    bench_ms = None
    if args.bench_ms is not None:
        try:
            bench_ms = [
                int(part.strip())
                for part in args.bench_ms.split(",")
                if part.strip()
            ]
        except ValueError:
            parser.error("--bench-ms must be comma-separated integers")
        if not bench_ms or any(m <= 0 for m in bench_ms):
            parser.error("--bench-ms must contain positive integers")
    if args.gpu_test:
        return gpu_test(args.overlays_dir, bench_ms)
    return cpu_selftest(args.overlays_dir)


if __name__ == "__main__":
    raise SystemExit(main())
