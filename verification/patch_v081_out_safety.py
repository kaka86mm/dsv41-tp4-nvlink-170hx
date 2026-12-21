#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent, fail-closed `out=` safety patcher for the v0.8.1 overlays.

Fixes three `out=` buffer-contract hazards:

  * `marlin_utils_fp8.py::hdlab_bf16_mm_lt_nt` (region `hdlab_lt_out_copy`):
    when `use_out` is false (e.g. a non-16B-aligned `out` buffer) and
    `_m_pad == m`, copy the temporary kernel result back into the caller's
    `out` tensor instead of returning an unrelated temporary.
  * `marlin_utils_fp8.py::apply_mxfp8_marlin_linear`
    (region `marlin_fallback_out_copy`): copy the Marlin fallback result into
    `out` when the returned tensor does not alias `out`.
  * `attention.py::DeepseekV4Attention._wo_b_proj` (region
    `wob_proj_out_copy`): copy the `apply_mxfp8_marlin_linear` result into
    `out` when it does not alias `out`.

All regions are delimited by `V081_OUT_SAFETY_PATCH:<name> BEGIN/END` marker
comments, so reruns upgrade stale blocks in place. Writes are atomic
(`py_compile` in a sibling temp dir + `shutil.copymode` + `os.replace`) and
malformed markers fail closed. `--cpu-selftest` only touches temporary copies.

Usage:
    python3 opt20pct/patch_v081_out_safety.py --overlays-dir overlays-1214
    python3 opt20pct/patch_v081_out_safety.py --overlays-dir overlays-1214 --only marlin
    python3 opt20pct/patch_v081_out_safety.py --overlays-dir overlays-1214 --dry-run
    python3 opt20pct/patch_v081_out_safety.py --overlays-dir overlays-1214 --check
    python3 opt20pct/patch_v081_out_safety.py --overlays-dir overlays-1214 --revert
    python3 opt20pct/patch_v081_out_safety.py --cpu-selftest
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
from typing import NamedTuple

sys.dont_write_bytecode = True

TAG = "V081_OUT_SAFETY_PATCH"
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_OVERLAYS = (
    REPO / "overlays-1214"
    if (REPO / "overlays-1214").is_dir()
    else REPO / "overlays"
)

MARLIN_FILE = "marlin_utils_fp8.py"
ATTENTION_FILE = "attention.py"

HDL_ANCHOR = "                    return out_pad\n"

HDL_BODY = '''                    # >>> V081_OUT_SAFETY_PATCH:hdlab_lt_out_copy BEGIN
                    if (
                        not use_out
                        and out is not None
                        and out.dtype == torch.bfloat16
                        and out.is_contiguous()
                        and out.numel() == m * n
                    ):
                        out.view(m, n).copy_(out_pad)
                        return out.view(m, n)
                    return out_pad
                    # <<< V081_OUT_SAFETY_PATCH:hdlab_lt_out_copy END'''

MARLIN_FALLBACK_ANCHOR = (
    "    output = marlin_unpad_output(output, size_n, padded_n)\n"
    "    return output.reshape(out_shape)\n"
)

MARLIN_FALLBACK_BODY = '''    # >>> V081_OUT_SAFETY_PATCH:marlin_fallback_out_copy BEGIN
    output = marlin_unpad_output(output, size_n, padded_n).reshape(out_shape)
    if out is not None and output.data_ptr() != out.data_ptr():
        out.copy_(output)
        return out
    return output
    # <<< V081_OUT_SAFETY_PATCH:marlin_fallback_out_copy END'''

WOB_ANCHOR = '''                return apply_mxfp8_marlin_linear(
                    input=z,
                    weight=self.wo_b.weight,
                    weight_scale=self.wo_b.weight_scale,
                    workspace=getattr(self.wo_b, "workspace", None),
                    size_n=self.wo_b.output_size_per_partition,
                    size_k=self.wo_b.input_size_per_partition,
                    bias=None,
                    out=out,
                )
'''

WOB_BODY = '''                # >>> V081_OUT_SAFETY_PATCH:wob_proj_out_copy BEGIN
                res = apply_mxfp8_marlin_linear(
                    input=z,
                    weight=self.wo_b.weight,
                    weight_scale=self.wo_b.weight_scale,
                    workspace=getattr(self.wo_b, "workspace", None),
                    size_n=self.wo_b.output_size_per_partition,
                    size_k=self.wo_b.input_size_per_partition,
                    bias=None,
                    out=out,
                )
                if res.data_ptr() != out.data_ptr():
                    out.copy_(res)
                    return out
                return res
                # <<< V081_OUT_SAFETY_PATCH:wob_proj_out_copy END'''


class Region(NamedTuple):
    name: str
    anchor: str
    body: str
    scope: str | None = None


TARGETS = {
    "marlin": (
        MARLIN_FILE,
        (
            Region("hdlab_lt_out_copy", HDL_ANCHOR, HDL_BODY),
            Region(
                "marlin_fallback_out_copy",
                MARLIN_FALLBACK_ANCHOR,
                MARLIN_FALLBACK_BODY,
                scope="def apply_mxfp8_marlin_linear(",
            ),
        ),
    ),
    "attention": (
        ATTENTION_FILE,
        (
            Region("wob_proj_out_copy", WOB_ANCHOR, WOB_BODY),
        ),
    ),
}

_MARKER_RE = re.compile(
    r"^(?P<indent>[ \t]*)#[ \t]*(?P<direction>>>>|<<<)[ \t]*"
    + re.escape(TAG)
    + r":(?P<name>[A-Za-z0-9_]+)[ \t]+(?P<kind>BEGIN|END)[ \t]*$"
)


class PatchError(RuntimeError):
    """Fail-closed patching error."""


def resolve_overlays(overlays_dir: str | None) -> Path:
    base = Path(overlays_dir) if overlays_dir else DEFAULT_OVERLAYS
    if not base.is_dir():
        raise PatchError(f"overlays directory not found: {base}")
    return base


def _find_markers(text: str, allowed: tuple[str, ...]):
    records: dict[str, dict[str, list[tuple[int, int]]]] = {}
    offset = 0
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
            records.setdefault(name, {"BEGIN": [], "END": []})[kind].append(
                (offset, offset + len(line))
            )
        offset += len(raw)

    unknown = set(records) - set(allowed)
    if unknown:
        raise PatchError(f"unknown {TAG} marker region(s): {sorted(unknown)}")

    spans: dict[str, tuple[int, int]] = {}
    for name, info in records.items():
        begins = info["BEGIN"]
        ends = info["END"]
        if len(begins) != 1 or len(ends) != 1:
            raise PatchError(
                f"malformed {TAG} markers for {name}: "
                f"{len(begins)} BEGIN, {len(ends)} END"
            )
        b_start, _ = begins[0]
        _, e_end = ends[0]
        if b_start >= e_end:
            raise PatchError(f"reversed {TAG} markers for {name}")
        spans[name] = (b_start, e_end)
    return spans


def _scope_bounds(text: str, scope: str | None) -> tuple[int, int]:
    if scope is None:
        return 0, len(text)
    start = text.find(scope)
    if start < 0:
        raise PatchError(f"scope {scope!r} not found")
    if text.find(scope, start + 1) != -1:
        raise PatchError(f"scope {scope!r} is not unique")
    candidates = []
    idx_def = text.find("\ndef ", start + len(scope))
    idx_cls = text.find("\nclass ", start + len(scope))
    if idx_def != -1:
        candidates.append(idx_def + 1)
    if idx_cls != -1:
        candidates.append(idx_cls + 1)
    end = min(candidates) if candidates else len(text)
    return start, end


def patch_text(target_key: str, text: str) -> str:
    _, regions = TARGETS[target_key]
    allowed = tuple(r.name for r in regions)
    for region in regions:
        spans = _find_markers(text, allowed)
        if region.name in spans:
            start, end = spans[region.name]
            text = text[:start] + region.body + text[end:]
            continue
        scope_start, scope_end = _scope_bounds(text, region.scope)
        count = text.count(region.anchor, scope_start, scope_end)
        if count != 1:
            raise PatchError(
                f"{TAG}: anchor for {region.name} matched {count}x "
                f"(expected 1)"
            )
        idx = text.find(region.anchor, scope_start, scope_end)
        text = (
            text[:idx]
            + region.body
            + "\n"
            + text[idx + len(region.anchor) :]
        )
    _find_markers(text, allowed)
    return text


def revert_text(target_key: str, text: str) -> str:
    _, regions = TARGETS[target_key]
    allowed = tuple(r.name for r in regions)
    for region in regions:
        spans = _find_markers(text, allowed)
        if region.name not in spans:
            continue
        start, end = spans[region.name]
        anchor = region.anchor[:-1] if region.anchor.endswith("\n") else region.anchor
        text = text[:start] + anchor + text[end:]
    _find_markers(text, allowed)
    return text


def _compile_text(text: str, path_name: str) -> None:
    with tempfile.TemporaryDirectory(prefix=".v081_out_chk_") as td:
        py_path = Path(td) / path_name
        py_path.write_text(text, encoding="utf-8")
        py_compile.compile(
            str(py_path),
            cfile=str(Path(td) / "candidate.pyc"),
            doraise=True,
        )


def _write_atomic(path: Path, text: str) -> None:
    with tempfile.TemporaryDirectory(
        prefix=".v081_out_", dir=str(path.parent)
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
    target_key: str,
    *,
    check: bool = False,
    dry_run: bool = False,
    revert: bool = False,
) -> bool:
    if not path.is_file():
        raise PatchError(f"missing overlay file: {path}")
    original = path.read_text(encoding="utf-8")
    updated = (
        revert_text(target_key, original)
        if revert
        else patch_text(target_key, original)
    )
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
    keys = (
        ("marlin", "attention")
        if args.only == "all"
        else (args.only,)
    )
    targets = [(key, base / TARGETS[key][0]) for key in keys]
    changed = 0
    for key, path in targets:
        if process_file(
            path,
            key,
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


def run_cpu_selftest(overlays_dir: str | None = None) -> int:
    base = resolve_overlays(overlays_dir)
    src_files = [base / MARLIN_FILE, base / ATTENTION_FILE]
    for path in src_files:
        if not path.is_file():
            raise PatchError(f"missing overlay file: {path}")
    raw_originals = {p.name: p.read_text(encoding="utf-8") for p in src_files}
    key_by_name = {MARLIN_FILE: "marlin", ATTENTION_FILE: "attention"}
    originals = {
        name: revert_text(key_by_name[name], text)
        for name, text in raw_originals.items()
    }
    script = str(Path(__file__).resolve())
    checks = 0

    def check(cond: bool, msg: str) -> None:
        nonlocal checks
        checks += 1
        if not cond:
            raise AssertionError(msg)

    for name, raw_text in raw_originals.items():
        if raw_text != originals[name]:
            check(
                patch_text(key_by_name[name], raw_text)
                == patch_text(key_by_name[name], originals[name]),
                f"already-patched {name} upgrade mismatch",
            )

    with tempfile.TemporaryDirectory(prefix="v081_out_selftest_") as tds:
        td = Path(tds)
        for name, text in originals.items():
            p = td / name
            p.write_text(text, encoding="utf-8")
            os.chmod(p, 0o751 if name == MARLIN_FILE else 0o640)

        def run(*extra: str):
            return subprocess.run(
                [sys.executable, script, "--overlays-dir", str(td), *extra],
                capture_output=True,
                text=True,
                timeout=60,
            )

        r = run("--dry-run")
        check(r.returncode == 0, f"dry-run failed: {r.stderr or r.stdout}")
        check(
            all((td / name).read_text(encoding="utf-8") == originals[name]
                for name in originals),
            "dry-run modified copies",
        )
        check(
            sorted(p.name for p in td.iterdir()) == sorted(originals),
            "dry-run left extra files",
        )
        r = run("--check")
        check(r.returncode != 0, "--check passed on unpatched copies")

        r = run("--only", "marlin")
        check(r.returncode == 0, f"--only marlin failed: {r.stderr}")
        marlin_patched = (td / MARLIN_FILE).read_text(encoding="utf-8")
        check(marlin_patched != originals[MARLIN_FILE],
              "--only marlin did not change marlin file")
        check((td / ATTENTION_FILE).read_text(encoding="utf-8")
              == originals[ATTENTION_FILE], "--only marlin changed attention")

        r = run("--only", "attention")
        check(r.returncode == 0, f"--only attention failed: {r.stderr}")
        attention_patched = (td / ATTENTION_FILE).read_text(encoding="utf-8")
        check(attention_patched != originals[ATTENTION_FILE],
              "--only attention did not change attention file")

        check(stat_mode(td / MARLIN_FILE) == 0o751, "marlin mode changed")
        check(stat_mode(td / ATTENTION_FILE) == 0o640, "attention mode changed")
        _compile_text(marlin_patched, MARLIN_FILE)
        _compile_text(attention_patched, ATTENTION_FILE)

        r = run()
        check(r.returncode == 0, f"second apply failed: {r.stderr}")
        check((td / MARLIN_FILE).read_text(encoding="utf-8") == marlin_patched
              and (td / ATTENTION_FILE).read_text(encoding="utf-8")
              == attention_patched, "second apply not byte-idempotent")
        r = run("--check")
        check(r.returncode == 0, f"--check failed after apply: {r.stderr}")

        stale_marlin = marlin_patched.replace(
            "not use_out", "STALE use_out", 1
        )
        check(stale_marlin != marlin_patched, "failed to build stale marlin")
        (td / MARLIN_FILE).write_text(stale_marlin, encoding="utf-8")
        r = run("--check")
        check(r.returncode != 0, "stale marlin passed --check")
        r = run()
        check(r.returncode == 0, f"stale marlin upgrade failed: {r.stderr}")
        check((td / MARLIN_FILE).read_text(encoding="utf-8") == marlin_patched,
              "stale marlin upgrade did not restore bytes")

        stale_attention = attention_patched.replace(
            "if res.data_ptr() != out.data_ptr():", "if True:", 1
        )
        check(stale_attention != attention_patched,
              "failed to build stale attention")
        (td / ATTENTION_FILE).write_text(stale_attention, encoding="utf-8")
        r = run()
        check(r.returncode == 0, f"stale attention upgrade failed: {r.stderr}")
        check(
            (td / ATTENTION_FILE).read_text(encoding="utf-8")
            == attention_patched,
            "stale attention upgrade did not restore bytes",
        )

        malformed = {
            "missing_end": marlin_patched.replace(
                "                    # <<< V081_OUT_SAFETY_PATCH:"
                "hdlab_lt_out_copy END\n",
                "",
                1,
            ),
            "duplicate_begin": marlin_patched.replace(
                "                    # >>> V081_OUT_SAFETY_PATCH:"
                "hdlab_lt_out_copy BEGIN\n",
                "                    # >>> V081_OUT_SAFETY_PATCH:"
                "hdlab_lt_out_copy BEGIN\n"
                "                    # >>> V081_OUT_SAFETY_PATCH:"
                "hdlab_lt_out_copy BEGIN\n",
                1,
            ),
            "unknown": marlin_patched.replace(
                "V081_OUT_SAFETY_PATCH:hdlab_lt_out_copy BEGIN",
                "V081_OUT_SAFETY_PATCH:unknown_region BEGIN",
                1,
            ),
        }
        for name, bad_text in malformed.items():
            try:
                patch_text("marlin", bad_text)
            except PatchError:
                check(True, f"malformed {name} rejected")
            else:
                check(False, f"malformed {name} accepted")

        r = run("--revert")
        check(r.returncode == 0, f"revert failed: {r.stderr}")
        check(
            all((td / name).read_text(encoding="utf-8") == originals[name]
                for name in originals),
            "--revert did not restore exact original bytes",
        )
        check(stat_mode(td / MARLIN_FILE) == 0o751
              and stat_mode(td / ATTENTION_FILE) == 0o640,
              "--revert changed file mode")
        r = run("--revert", "--check")
        check(r.returncode == 0, "--revert --check failed after revert")

    # Ensure real overlay files were never modified.
    for path in src_files:
        check(path.read_text(encoding="utf-8") == raw_originals[path.name],
              f"real overlay changed: {path}")
    print(f"{TAG}: patcher selftest passed ({checks}/{checks} checks)")
    return 0


def stat_mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Apply {TAG} overlay patch")
    parser.add_argument("--overlays-dir", default=None)
    parser.add_argument(
        "--only",
        choices=("all", "marlin", "attention"),
        default="all",
    )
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
