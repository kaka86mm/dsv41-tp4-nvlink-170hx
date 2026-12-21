#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent, marker-delimited patcher for DeepSeek-V4.1 Engram NV12 TP4.

Enables the lossless 5x-bandwidth-reduced Engram `_post_wkv_sharded` path on
Dual-NV12 TP=4 (where full-mesh Lamport column gathers are unavailable):

  * model.py:
      - opt-in `VLLM_DSV41_ENGRAM_HIER_SHARDED=1` branch initializing a
        hierarchical 2-D column gather on Engram layers;
      - `_init_engram_hier_sharded(vllm_config)` which wires the layers to
        `tensor_model_parallel_all_gather(x.contiguous(), dim=-1)` (so 2-D
        Engram rows / `wkv` shards use HierNv12 host_all_gather or the chunked
        `VLLM_HIER_AG_CHUNKED=1` path instead of 3-D NCCL AllGather).
  * engram.py:
      - forward() threshold `VLLM_DSV41_ENGRAM_SHARDED_MIN_M` (default 48,
        invalid -> 48, <= 0 disables the sharded path cleanly);
      - `_post_wkv_sharded()` stats all-reduce via
        `tensor_model_parallel_all_reduce` (HierNv12 flat/H1 when applicable)
        and `V` distribution controlled by `VLLM_DSV41_ENGRAM_V_BCAST_MODE`
        (`auto`, `nccl_bcast`, `hier_bf16`, `hier_ar`; unknown -> `auto`) and
        `VLLM_DSV41_ENGRAM_V_EXACT_BF16` (default 1 -> exact BF16 host
        all-reduce on HierNv12 v9; 0 -> legacy call).

All injected/replaced blocks are delimited by `V080_ENGRAM_NV12:<region> v1
BEGIN/END` comments, so rerunning upgrades stale blocks in place. Writes are
atomic (temp dir + py_compile + copymode + os.replace), fail closed on
malformed/duplicated markers or missing anchors, and --cpu-selftest only ever
patches temporary copies of the overlay files.

Usage:
    python3 opt20pct/patch_v080_engram_nv12.py --overlays-dir overlays-1214
    python3 opt20pct/patch_v080_engram_nv12.py --overlays-dir overlays-1214 --only model
    python3 opt20pct/patch_v080_engram_nv12.py --overlays-dir overlays-1214 --dry-run
    python3 opt20pct/patch_v080_engram_nv12.py --overlays-dir overlays-1214 --check
    python3 opt20pct/patch_v080_engram_nv12.py --overlays-dir overlays-1214 --revert
    python3 opt20pct/patch_v080_engram_nv12.py --cpu-selftest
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

TAG = "V080_ENGRAM_NV12"
MARKER_VERSION = "v1"
_REPO = Path(__file__).resolve().parent.parent
DEFAULT_OVERLAYS = (
    _REPO / "overlays-1214"
    if (_REPO / "overlays-1214").is_dir()
    else _REPO / "overlays"
)

MODEL_REGIONS = ("init_call", "init_method")
ENGRAM_REGIONS = ("forward_min_m", "post_wkv_sharded")

MODEL_NAME = "model.py"
ENGRAM_NAME = "engram.py"

_MARKER_LINE_RE = re.compile(
    r"^(?P<indent>[ \t]*)#[ \t]*(?P<direction>>>>|<<<)[ \t]*"
    r"V080_ENGRAM_NV12:(?P<name>[A-Za-z0-9_]+)"
    r"(?:[ \t]+(?P<version>v[0-9]+))?[ \t]+(?P<kind>BEGIN|END)[ \t]*$"
)


class PatchError(RuntimeError):
    """Fail-closed patching error."""


def _marker(prefix: str, name: str, kind: str, indent: str = "") -> str:
    arrow = ">>>" if kind == "BEGIN" else "<<<"
    return f"{indent}{prefix} {arrow} {TAG}:{name} {MARKER_VERSION} {kind}"


def _block(name: str, prefix: str, body: str, indent: str = "") -> str:
    lines = []
    for line in body.split("\n"):
        lines.append(indent + line if line else "")
    return "\n".join(
        [
            _marker(prefix, name, "BEGIN", indent),
            *lines,
            _marker(prefix, name, "END", indent),
        ]
    )


def _scan_markers(text: str):
    """Return absolute marker records; reject any malformed TAG line."""
    records = []
    pos = 0
    for line_no, raw in enumerate(text.splitlines(keepends=True), 1):
        line = raw.rstrip("\r\n")
        if TAG in line:
            m = _MARKER_LINE_RE.match(line)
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
            start = pos
            end = pos + len(line)
            records.append(
                (
                    m.group("name"),
                    m.group("version") or "",
                    m.group("kind"),
                    start,
                    end,
                    m.group("indent"),
                )
            )
        pos += len(raw)
    return records


def _find_markers(text: str, allowed: tuple[str, ...]):
    records = _scan_markers(text)
    found: dict[str, dict[str, list]] = {}
    for name, version, kind, start, end, indent in records:
        found.setdefault(name, {})
        found[name].setdefault(kind, [])
        found[name][kind].append((start, end, indent, version))
    unknown = set(found) - set(allowed)
    if unknown:
        raise PatchError(f"unknown {TAG} marker region(s): {sorted(unknown)}")
    result = {}
    for name in allowed:
        info = found.get(name)
        if not info:
            continue
        begins = info.get("BEGIN", [])
        ends = info.get("END", [])
        if len(begins) > 1 or len(ends) > 1:
            raise PatchError(
                f"duplicate {TAG} markers for {name}: "
                f"{len(begins)} BEGIN / {len(ends)} END"
            )
        if len(begins) != 1 or len(ends) != 1:
            raise PatchError(
                f"half-present {TAG} markers for {name}: "
                f"{len(begins)} BEGIN / {len(ends)} END"
            )
        b = begins[0]
        e = ends[0]
        if b[0] > e[0]:
            raise PatchError(f"reversed {TAG} markers for {name}")
        result[name] = (
            (b[0], b[1], b[2]),
            (e[0], e[1], e[2]),
        )
    return result


def _replace_marked(text: str, block: str, span) -> str:
    (b_start, _b_end, _b_indent), (_e_start, e_end, _e_indent) = span
    old = text[b_start:e_end]
    if old == block:
        return text
    return text[:b_start] + block + text[e_end:]


def _unique_anchor(text: str, anchor: str, what: str) -> int:
    count = text.count(anchor)
    if count == 0:
        raise PatchError(f"anchor for {what} not found")
    if count > 1:
        raise PatchError(f"anchor for {what} is not unique ({count}x)")
    return text.index(anchor)


def _insert_block(
    text: str,
    markers,
    name: str,
    prefix: str,
    anchor: str,
    body: str,
    indent: str,
    *,
    before: bool,
    gap_after: str,
) -> str:
    block = _block(name, prefix, body, indent)
    if name in markers:
        return _replace_marked(text, block, markers[name])
    idx = _unique_anchor(text, anchor, name)
    if before:
        return text[:idx] + block + gap_after + text[idx:]
    if not anchor.endswith("\n"):
        raise PatchError(f"after-anchor for {name} must end with a newline")
    insert_at = idx + len(anchor)
    return text[:insert_at] + block + gap_after + text[insert_at:]


def _replace_anchor_with_block(
    text: str,
    markers,
    name: str,
    prefix: str,
    anchor: str,
    body: str,
    indent: str,
) -> str:
    block = _block(name, prefix, body, indent)
    if name in markers:
        return _replace_marked(text, block, markers[name])
    idx = _unique_anchor(text, anchor, name)
    return text[:idx] + block + text[idx + len(anchor) :]


# ---------------------------------------------------------------------------
# Source blocks
# ---------------------------------------------------------------------------
MODEL_INIT_CALL_BODY = """\
elif (
    os.environ.get("VLLM_DSV41_ENGRAM_HIER_SHARDED", "0") == "1"
    and not self.use_sequence_parallel
):
    self._init_engram_hier_sharded(vllm_config)"""

MODEL_INIT_METHOD_BODY = '''\
def _init_engram_hier_sharded(self, vllm_config: VllmConfig) -> None:
    """All-gather TP-sharded Engram heads and wkv output through the
    2-D hierarchical host path (HierNv12 host_all_gather or chunked AG)."""
    from vllm.distributed import tensor_model_parallel_all_gather

    engrams = [
        layer.engram
        for layer in islice(self.layers, self.start_layer, self.end_layer)
        if getattr(layer, "engram", None) is not None
        and layer.engram.embed_tokens.tp_size > 1
        and layer.engram.embed_tokens.dp_size == 1
        and layer.engram._batch is None
        and not layer.engram.use_sequence_parallel
    ]

    def _hier_column_gather(x: torch.Tensor) -> torch.Tensor:
        # set_column_gather contract: 2-D [M, C_part] -> [M, tp_size*C_part]
        x = x.contiguous()
        return tensor_model_parallel_all_gather(x, dim=-1)

    for engram in engrams:
        engram.set_column_gather(_hier_column_gather)
    logger.info(
        "DSV4.1 Engram hierarchical column gather enabled on %d layer(s) "
        "(min_m=%s, v_bcast_mode=%s).",
        len(engrams),
        os.environ.get("VLLM_DSV41_ENGRAM_SHARDED_MIN_M", "48"),
        os.environ.get("VLLM_DSV41_ENGRAM_V_BCAST_MODE", "auto"),
    )'''

ENGRAM_FORWARD_MIN_M_BODY = '''\
_sharded_min_m_env = os.environ.get(
    "VLLM_DSV41_ENGRAM_SHARDED_MIN_M", "48"
)
try:
    _sharded_min_m = int(str(_sharded_min_m_env).strip())
except (TypeError, ValueError):
    _sharded_min_m = 48
_sharded_enabled = _sharded_min_m > 0
if not _sharded_enabled:
    _sharded_min_m = 48
if (
    self._gather_columns is not None
    and not self.use_sequence_parallel
    and _sharded_enabled
    and num_kv_tokens >= _sharded_min_m
    and os.environ.get("VLLM_DSV41_ENGRAM_LOCAL_DOT", "1") == "1"
):'''

ENGRAM_POST_WKV_SHARDED_BODY = '''\
# P2P Lamport all-gather of tiny [M, 8] FP32 stats (32B/row) -> local sum
from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.columns import (
    _gathers as _ampere_col_gathers,
    all_gather_columns as _ampere_ag_cols,
)
if stats.shape[1] * stats.element_size() in _ampere_col_gathers:
    stats = (
        _ampere_ag_cols(stats)
        .view(num_tokens, tp_size, hc_mult * 2)
        .sum(dim=1)
    )
else:
    from vllm.distributed import tensor_model_parallel_all_reduce

    stats = tensor_model_parallel_all_reduce(stats)

_v_mode = (
    os.environ.get("VLLM_DSV41_ENGRAM_V_BCAST_MODE", "auto").strip().lower()
)
if _v_mode not in ("auto", "nccl_bcast", "hier_bf16", "hier_ar"):
    _v_mode = "auto"

from vllm.models.deepseek_v41.nvidia.ops.mhc import (
    _ampere_all_reduce as _ampere_ar,
)
if tp_rank == tp_size - 1:
    v_buf = kv_shard[:, c_part - dim : c_part].contiguous()
else:
    v_buf = torch.empty(
        (num_kv_tokens, dim), dtype=kv_shard.dtype, device=kv_shard.device
    )
_allow_nccl_bcast = (
    _v_mode == "nccl_bcast"
    and not (v_buf.is_cuda and torch.cuda.is_current_stream_capturing())
)
if (
    not _allow_nccl_bcast
    and _ampere_ar is not None
    and _ampere_ar.supports(v_buf)
):
    if (
        v_buf.shape[0] >= 16
        and getattr(_ampere_ar, "ring_broadcast_kernel", None) is not None
    ):
        v_buf = _ampere_ar.broadcast(v_buf, tp_size - 1)
    elif (
        getattr(_ampere_ar, "is_hier_v9", False)
        and getattr(_ampere_ar, "_comm", None) is not None
    ):
        if tp_rank != tp_size - 1:
            v_buf.zero_()
        _exact_v = (
            True
            if _v_mode in ("hier_bf16", "nccl_bcast")
            else False
            if _v_mode == "hier_ar"
            else (
                os.environ.get("VLLM_DSV41_ENGRAM_V_EXACT_BF16", "1").strip()
                != "0"
            )
        )
        if _exact_v:
            v_buf = _ampere_ar._comm.host_all_reduce(v_buf, use_int8=False)
        else:
            v_buf = _ampere_ar(v_buf)
    else:
        if tp_rank != tp_size - 1:
            v_buf.zero_()
        v_buf = _ampere_ar(v_buf)
else:
    hostshm_comm = None
    if _v_mode in ("hier_bf16", "hier_ar") or (
        _v_mode == "nccl_bcast" and not _allow_nccl_bcast
    ):
        hostshm_comm = getattr(
            getattr(tp_group, "device_communicator", None),
            "hostshm_comm",
            None,
        )
    if (
        hostshm_comm is not None
        and not hostshm_comm.disabled
        and hostshm_comm.should_host_ar(v_buf)
    ):
        if tp_rank != tp_size - 1:
            v_buf.zero_()
        v_buf = hostshm_comm.host_all_reduce(
            v_buf,
            use_int8=(False if _v_mode in ("hier_bf16", "nccl_bcast") else None),
        )
    else:
        dist.broadcast(
            v_buf, src=tp_group.ranks[tp_size - 1], group=tp_group.device_group
        )'''

# Exact original source snippets for --revert (from overlays-1214).
ORIG_MODEL_INIT_CALL_ANCHOR = (
    "        if self.column_gathers:\n"
    "            self._init_engram_column_gathers(vllm_config)\n"
)
ORIG_MODEL_INIT_METHOD_ANCHOR = (
    "    def _decoder_replay_supported(self, vllm_config: VllmConfig, cut: int) -> bool:\n"
)
ORIG_ENGRAM_FORWARD_MIN_M = (
    "        if (\n"
    "            self._gather_columns is not None\n"
    "            and not self.use_sequence_parallel\n"
    "            and num_kv_tokens >= 48\n"
    '            and os.environ.get("VLLM_DSV41_ENGRAM_LOCAL_DOT", "1") == "1"\n'
    "        ):"
)
ORIG_ENGRAM_POST_WKV_SHARDED = "\n".join(
    [
        "        # P2P Lamport all-gather of tiny [M, 8] FP32 stats (32B/row) -> local sum",
        "        from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.columns import (",
        "            _gathers as _ampere_col_gathers,",
        "            all_gather_columns as _ampere_ag_cols,",
        "        )",
        "        if stats.shape[1] * stats.element_size() in _ampere_col_gathers:",
        "            stats = (",
        "                _ampere_ag_cols(stats)",
        "                .view(num_tokens, tp_size, hc_mult * 2)",
        "                .sum(dim=1)",
        "            )",
        "        else:",
        "            dist.all_reduce(stats, group=tp_group.device_group)",
        "",
        "        from vllm.models.deepseek_v41.nvidia.ops.mhc import (",
        "            _ampere_all_reduce as _ampere_ar,",
        "        )",
        "        if tp_rank == tp_size - 1:",
        "            v_buf = kv_shard[:, c_part - dim : c_part].contiguous()",
        "        else:",
        "            v_buf = torch.empty(",
        "                (num_kv_tokens, dim), dtype=kv_shard.dtype, device=kv_shard.device",
        "            )",
        "        if _ampere_ar is not None and _ampere_ar.supports(v_buf):",
        '            if v_buf.shape[0] >= 16 and getattr(_ampere_ar, "ring_broadcast_kernel", None) is not None:',
        "                v_buf = _ampere_ar.broadcast(v_buf, tp_size - 1)",
        "            else:",
        "                if tp_rank != tp_size - 1:",
        "                    v_buf.zero_()",
        "                v_buf = _ampere_ar(v_buf)",
        "        else:",
        "            dist.broadcast(",
        "                v_buf, src=tp_group.ranks[tp_size - 1], group=tp_group.device_group",
        "            )",
    ]
)


def patch_model_text(text: str) -> str:
    markers = _find_markers(text, MODEL_REGIONS)
    text = _insert_block(
        text,
        markers,
        "init_call",
        "#",
        ORIG_MODEL_INIT_CALL_ANCHOR,
        MODEL_INIT_CALL_BODY,
        "        ",
        before=False,
        gap_after="\n",
    )
    markers = _find_markers(text, MODEL_REGIONS)
    text = _insert_block(
        text,
        markers,
        "init_method",
        "#",
        ORIG_MODEL_INIT_METHOD_ANCHOR,
        MODEL_INIT_METHOD_BODY,
        "    ",
        before=True,
        gap_after="\n\n",
    )
    return text


def patch_engram_text(text: str) -> str:
    markers = _find_markers(text, ENGRAM_REGIONS)
    text = _replace_anchor_with_block(
        text,
        markers,
        "forward_min_m",
        "#",
        ORIG_ENGRAM_FORWARD_MIN_M,
        ENGRAM_FORWARD_MIN_M_BODY,
        "        ",
    )
    markers = _find_markers(text, ENGRAM_REGIONS)
    text = _replace_anchor_with_block(
        text,
        markers,
        "post_wkv_sharded",
        "#",
        ORIG_ENGRAM_POST_WKV_SHARDED,
        ENGRAM_POST_WKV_SHARDED_BODY,
        "        ",
    )
    return text


def _revert_inserted(text: str, regions, name: str, gap: str) -> str:
    markers = _find_markers(text, regions)
    if name not in markers:
        return text
    span = markers[name]
    b_start = span[0][0]
    e_end = span[1][1]
    if text[e_end : e_end + len(gap)] != gap:
        raise PatchError(f"unexpected trailing bytes after {TAG}:{name}")
    return text[:b_start] + text[e_end + len(gap) :]


def revert_model_text(text: str) -> str:
    text = _revert_inserted(text, MODEL_REGIONS, "init_method", "\n\n")
    text = _revert_inserted(text, MODEL_REGIONS, "init_call", "\n")
    return text


def revert_engram_text(text: str) -> str:
    markers = _find_markers(text, ENGRAM_REGIONS)
    if "forward_min_m" in markers:
        span = markers["forward_min_m"]
        text = (
            text[: span[0][0]]
            + ORIG_ENGRAM_FORWARD_MIN_M
            + text[span[1][1] :]
        )
    markers = _find_markers(text, ENGRAM_REGIONS)
    if "post_wkv_sharded" in markers:
        span = markers["post_wkv_sharded"]
        text = (
            text[: span[0][0]]
            + ORIG_ENGRAM_POST_WKV_SHARDED
            + text[span[1][1] :]
        )
    return text


def patch_text(kind: str, text: str) -> str:
    if kind == "model":
        return patch_model_text(text)
    if kind == "engram":
        return patch_engram_text(text)
    raise PatchError(f"unknown target kind: {kind}")


def revert_text(kind: str, text: str) -> str:
    if kind == "model":
        return revert_model_text(text)
    if kind == "engram":
        return revert_engram_text(text)
    raise PatchError(f"unknown target kind: {kind}")


def _compile_check_text(text: str, path_name: str) -> None:
    with tempfile.TemporaryDirectory(prefix=".v080_engram_chk_") as td:
        py_path = Path(td) / path_name
        py_path.write_text(text, encoding="utf-8")
        py_compile.compile(
            str(py_path), cfile=str(Path(td) / "candidate.pyc"), doraise=True
        )


def _write_atomic(path: Path, text: str) -> None:
    # Keep the temp directory next to the target so os.replace is same-fs
    # atomic; compile before replace so a syntax error never touches the file.
    with tempfile.TemporaryDirectory(
        prefix=".v080_engram_", dir=str(path.parent)
    ) as td:
        tmp = Path(td) / path.name
        tmp.write_text(text, encoding="utf-8")
        py_compile.compile(
            str(tmp), cfile=str(Path(td) / (path.name + "c")), doraise=True
        )
        shutil.copymode(path, tmp)
        os.replace(tmp, path)


def process_file(
    path: Path,
    kind: str,
    *,
    check: bool = False,
    dry_run: bool = False,
    revert: bool = False,
) -> bool:
    if not path.is_file():
        raise PatchError(f"missing overlay file: {path}")
    original = path.read_text(encoding="utf-8")
    if revert:
        patched = revert_text(kind, original)
    else:
        patched = patch_text(kind, original)
    if check:
        if patched != original:
            raise PatchError(f"{path} is not up to date with {TAG}")
        return False
    if patched == original:
        return False
    if dry_run:
        _compile_check_text(patched, path.name)
        return False
    _write_atomic(path, patched)
    return True


def resolve_overlays(overlays_dir: str | None) -> Path:
    base = Path(overlays_dir) if overlays_dir else DEFAULT_OVERLAYS
    return base


def _parse_only(value: str) -> tuple[str, ...]:
    if value == "all":
        return ("model", "engram")
    if value in ("model", "engram"):
        return (value,)
    raise argparse.ArgumentTypeError("expected one of: all, model, engram")


def run_cli(args: argparse.Namespace) -> int:
    base = resolve_overlays(args.overlays_dir)
    targets = []
    for kind in args.kinds:
        name = MODEL_NAME if kind == "model" else ENGRAM_NAME
        targets.append((kind, base / name))
    changed = 0
    for kind, path in targets:
        if process_file(
            path,
            kind,
            check=args.check,
            dry_run=args.dry_run,
            revert=args.revert,
        ):
            changed += 1
    action = "reverted" if args.revert else "patched"
    if args.check:
        print(f"{TAG}: check passed ({len(targets)} file(s) up to date)")
    elif args.dry_run:
        print(f"{TAG}: dry-run compile passed ({len(targets)} file(s))")
    else:
        print(f"{TAG}: {action} {changed}/{len(targets)} file(s) (idempotent)")
    return 0


# ---------------------------------------------------------------------------
# Patcher self-test (temporary copies only; never touches overlays-1214)
# ---------------------------------------------------------------------------
def _selftest(overlays_dir: str | None) -> int:
    base = resolve_overlays(overlays_dir)
    src_model = base / MODEL_NAME
    src_engram = base / ENGRAM_NAME
    if not src_model.is_file() or not src_engram.is_file():
        raise PatchError(f"overlay files not found under {base}")
    raw_model = src_model.read_text(encoding="utf-8")
    raw_engram = src_engram.read_text(encoding="utf-8")
    # Work from the unpatched baseline even if the overlay already has markers.
    base_model = revert_text("model", raw_model)
    base_engram = revert_text("engram", raw_engram)
    patched_model = patch_text("model", base_model)
    patched_engram = patch_text("engram", base_engram)

    script = str(Path(__file__).resolve())
    checks = 0

    def check(cond: bool, msg: str) -> None:
        nonlocal checks
        checks += 1
        if not cond:
            raise AssertionError(msg)

    with tempfile.TemporaryDirectory(prefix="v080_engram_patch_selftest_") as td:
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
            return subprocess.run(
                [sys.executable, script, "--overlays-dir", str(td_path), *extra],
                capture_output=True,
                text=True,
            )

        r = run("--dry-run")
        check(r.returncode == 0, f"dry-run failed: {r.stderr or r.stdout}")
        check(
            model_path.read_text(encoding="utf-8") == base_model
            and engram_path.read_text(encoding="utf-8") == base_engram,
            "dry-run modified overlay copies",
        )
        check(
            (model_path.stat().st_mode & 0o777) == mode_model
            and (engram_path.stat().st_mode & 0o777) == mode_engram,
            "dry-run changed file mode",
        )
        check(
            sorted(p.name for p in td_path.iterdir())
            == sorted([MODEL_NAME, ENGRAM_NAME]),
            "dry-run left extra files",
        )

        r = run("--check")
        check(r.returncode != 0, "--check passed on unpatched copies")

        r = run()
        check(r.returncode == 0, f"apply failed: {r.stderr or r.stdout}")
        check(
            model_path.read_text(encoding="utf-8") == patched_model
            and engram_path.read_text(encoding="utf-8") == patched_engram,
            "applied output differs from patch_text()",
        )
        check(
            (model_path.stat().st_mode & 0o777) == mode_model
            and (engram_path.stat().st_mode & 0o777) == mode_engram,
            "apply changed file mode",
        )
        check(
            sorted(p.name for p in td_path.iterdir())
            == sorted([MODEL_NAME, ENGRAM_NAME]),
            "apply left extra files",
        )

        r = run()
        check(r.returncode == 0, f"second apply failed: {r.stderr or r.stdout}")
        check(
            model_path.read_text(encoding="utf-8") == patched_model
            and engram_path.read_text(encoding="utf-8") == patched_engram,
            "second apply not byte-idempotent",
        )
        r = run("--check")
        check(r.returncode == 0, f"--check failed after apply: {r.stderr or r.stdout}")

        # Stale marker upgrade (old version token + stale content) restores bytes.
        stale_model = patched_model.replace(
            f"# >>> {TAG}:init_call {MARKER_VERSION} BEGIN",
            f"# >>> {TAG}:init_call v0 BEGIN\n        # stale drift",
            1,
        ).replace(
            'os.environ.get("VLLM_DSV41_ENGRAM_HIER_SHARDED", "0")',
            'os.environ.get("STALE_FLAG", "0")',
            1,
        )
        stale_engram = patched_engram.replace(
            f"        # >>> {TAG}:forward_min_m {MARKER_VERSION} BEGIN",
            f"        # >>> {TAG}:forward_min_m v0 BEGIN\n        # stale drift",
            1,
        )
        check(
            stale_model != patched_model and stale_engram != patched_engram,
            "failed to construct stale blocks",
        )
        model_path.write_text(stale_model, encoding="utf-8")
        engram_path.write_text(stale_engram, encoding="utf-8")
        r = run()
        check(r.returncode == 0, f"stale upgrade failed: {r.stderr or r.stdout}")
        check(
            model_path.read_text(encoding="utf-8") == patched_model
            and engram_path.read_text(encoding="utf-8") == patched_engram,
            "stale upgrade did not restore exact bytes",
        )

        # Malformed markers / unknown regions / duplicate markers fail closed.
        bad_cases = [
            patched_model.replace(
                f"# <<< {TAG}:init_call {MARKER_VERSION} END\n", "", 1
            ),
            patched_engram.replace(
                f"        # >>> {TAG}:post_wkv_sharded {MARKER_VERSION} BEGIN\n",
                f"        # >>> {TAG}:post_wkv_sharded {MARKER_VERSION} BEGIN\n"
                f"        # >>> {TAG}:post_wkv_sharded {MARKER_VERSION} BEGIN\n",
                1,
            ),
            patched_model.replace(
                f"# >>> {TAG}:init_call {MARKER_VERSION} BEGIN",
                f"# >>> {TAG}:init_call {MARKER_VERSION} BOGUS",
                1,
            ),
            patched_model.replace(
                f":init_call {MARKER_VERSION}", ":unknown_region v1", 1
            ),
        ]
        for bad in bad_cases:
            try:
                if ":unknown_region" in bad:
                    patch_model_text(bad)
                elif "post_wkv_sharded" in bad:
                    patch_engram_text(bad)
                else:
                    patch_model_text(bad)
            except PatchError:
                check(True, "malformed marker accepted")
            else:
                check(False, "malformed marker did not raise PatchError")

        # --revert restores exact original bytes and preserves file mode.
        r = run("--revert")
        check(r.returncode == 0, f"revert failed: {r.stderr or r.stdout}")
        check(
            model_path.read_text(encoding="utf-8") == base_model
            and engram_path.read_text(encoding="utf-8") == base_engram,
            "--revert did not restore exact original bytes",
        )
        check(
            (model_path.stat().st_mode & 0o777) == mode_model
            and (engram_path.stat().st_mode & 0o777) == mode_engram,
            "--revert changed file mode",
        )
        _compile_check_text(model_path.read_text(encoding="utf-8"), MODEL_NAME)
        _compile_check_text(engram_path.read_text(encoding="utf-8"), ENGRAM_NAME)
        check(True, "reverted files compile")

        # --only selection: fresh copies, patch model only, then engram only.
        model_path.write_text(base_model, encoding="utf-8")
        engram_path.write_text(base_engram, encoding="utf-8")
        r = run("--only", "model")
        check(
            r.returncode == 0
            and model_path.read_text(encoding="utf-8") == patched_model
            and engram_path.read_text(encoding="utf-8") == base_engram,
            "--only model did not isolate model.py",
        )
        r = run("--only", "engram")
        check(
            r.returncode == 0
            and engram_path.read_text(encoding="utf-8") == patched_engram,
            "--only engram did not patch engram.py",
        )

    print(f"{TAG}: patcher selftest passed ({checks}/{checks} checks)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Apply {TAG} overlay patch")
    parser.add_argument("--overlays-dir", default=None)
    parser.add_argument(
        "--only",
        choices=("all", "model", "engram"),
        default="all",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--revert", action="store_true")
    parser.add_argument("--cpu-selftest", action="store_true")
    args = parser.parse_args(argv)
    args.kinds = _parse_only(args.only)
    try:
        if args.cpu_selftest:
            return _selftest(args.overlays_dir)
        return run_cli(args)
    except (PatchError, py_compile.PyCompileError, AssertionError) as exc:
        print(f"{TAG}: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
