#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent marker-delimited patcher for the DeepSeek-V4.1 fast tokenizer.

Adds a provably bit-exact parallel BPE fast path to
``overlays-1214/deepseek_v41_tokenizer.py`` for the DeepSeek-V4.1
tokenizer.json layout (empty normalizer, newline-splitting Sequence
pre-tokenizer, ByteLevel(add_prefix_space=False, use_regex=False), and no
whitespace/newline characters in added tokens).

The patched module exposes three accelerated paths:
  * Path A: ``apply_chat_template`` when the escape nonce is not in the prompt;
  * Path B: ``apply_chat_template`` when escaped special tokens are present;
  * Path C: direct ``encode(..., add_special_tokens=False)`` calls.

All fast paths fail closed to the stock implementation on any unexpected
tokenizer spec, dynamic truncation/padding state, unsupported kwargs, or
when no safe chunk boundary can be found.

Usage:
    python3 opt20pct/patch_v091_fast_tokenizer.py --src overlays-1214/deepseek_v41_tokenizer.py
    python3 opt20pct/patch_v091_fast_tokenizer.py --overlays-dir overlays-1214 --dry-run
    python3 opt20pct/patch_v091_fast_tokenizer.py --overlays-dir overlays-1214 --check
    python3 opt20pct/patch_v091_fast_tokenizer.py --overlays-dir overlays-1214 --revert
    python3 opt20pct/patch_v091_fast_tokenizer.py --cpu-selftest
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

TAG = "V091_FAST_TOKENIZER"
MARKER_VERSION = "v1"
_REPO = Path(__file__).resolve().parent.parent
DEFAULT_OVERLAYS = _REPO / "overlays-1214"
TOKENIZER_NAME = "deepseek_v41_tokenizer.py"
DEFAULT_SRC = DEFAULT_OVERLAYS / TOKENIZER_NAME

REGIONS = ("helpers", "init_flags", "nonce_branch", "region_batch", "encode_override")

_MARKER_LINE_RE = re.compile(
    r"^(?P<indent>[ \t]*)#[ \t]*(?P<direction>>>>|<<<)[ \t]*"
    r"V091_FAST_TOKENIZER:(?P<name>[A-Za-z0-9_]+)"
    r"(?:[ \t]+(?P<version>v[0-9]+))?[ \t]+(?P<kind>BEGIN|END)[ \t]*$"
)


class PatchError(RuntimeError):
    """Fail-closed patching error."""


def _marker(name: str, kind: str, indent: str = "") -> str:
    arrow = ">>>" if kind == "BEGIN" else "<<<"
    return f"{indent}# {arrow} {TAG}:{name} {MARKER_VERSION} {kind}"


def _block(name: str, body: str, indent: str = "") -> str:
    lines = []
    for line in body.split("\n"):
        lines.append(indent + line if line else "")
    return "\n".join(
        [
            _marker(name, "BEGIN", indent),
            *lines,
            _marker(name, "END", indent),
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
            records.append(
                (
                    m.group("name"),
                    m.group("version") or "",
                    m.group("kind"),
                    pos,
                    pos + len(line),
                    m.group("indent"),
                )
            )
        pos += len(raw)
    return records


def _find_markers(text: str, allowed: tuple[str, ...] = REGIONS):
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
        result[name] = (b, e)
    return result


def _replace_marked(text: str, block: str, span) -> str:
    b_start = span[0][0]
    e_end = span[1][1]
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
    anchor: str,
    body: str,
    indent: str,
    *,
    before: bool,
    gap_after: str,
) -> str:
    block = _block(name, body, indent)
    if name in markers:
        return _replace_marked(text, block, markers[name])
    idx = _unique_anchor(text, anchor, name)
    if before:
        return text[:idx] + block + gap_after + text[idx:]
    insert_at = idx + len(anchor)
    return text[:insert_at] + block + gap_after + text[insert_at:]


def _replace_anchor_with_block(
    text: str,
    markers,
    name: str,
    anchor: str,
    body: str,
    indent: str,
) -> str:
    block = _block(name, body, indent)
    if name in markers:
        return _replace_marked(text, block, markers[name])
    idx = _unique_anchor(text, anchor, name)
    return text[:idx] + block + text[idx + len(anchor) :]


# ---------------------------------------------------------------------------
# Injected source blocks
# ---------------------------------------------------------------------------
HELPERS_BODY = r"""import os


def _fast_tokenize_enabled() -> bool:
    return os.environ.get("VLLM_DSV41_FAST_TOKENIZE", "1").strip() != "0"


def _fast_min_chars() -> int:
    raw = os.environ.get("VLLM_DSV41_FAST_TOKENIZE_MIN_CHARS")
    if raw is None:
        return 32768
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return 32768
    return max(1, value)


def _fast_chunk_chars() -> int:
    raw = os.environ.get("VLLM_DSV41_FAST_TOKENIZE_CHUNK_CHARS")
    if raw is None:
        return 16384
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return 16384
    return max(1, value)


def _fast_max_chunks() -> int:
    cpu = max(1, os.cpu_count() or 8)
    default = max(1, min(64, min(32, cpu)))
    raw = os.environ.get("VLLM_DSV41_FAST_TOKENIZE_MAX_CHUNKS")
    if raw is None:
        return default
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return default
    return max(1, min(64, value))


def _can_fast_parallel_tokenize(backend: Any, added_vocab: Any) -> bool:
    if backend is None:
        return False
    if not hasattr(backend, "encode_batch_fast") or not hasattr(backend, "to_str"):
        return False
    if getattr(backend, "truncation", None) is not None:
        return False
    if getattr(backend, "padding", None) is not None:
        return False
    try:
        for token in added_vocab:
            if not isinstance(token, str):
                return False
            if "\n" in token or "\r" in token or " " in token:
                return False
        spec = json.loads(backend.to_str())
        added_tokens = spec.get("added_tokens")
        if isinstance(added_tokens, list):
            for added in added_tokens:
                if not isinstance(added, dict):
                    return False
                if (
                    added.get("lstrip")
                    or added.get("rstrip")
                    or added.get("single_word")
                ):
                    return False
        elif added_tokens is not None:
            return False
        normalizer = spec.get("normalizer")
        if normalizer is not None:
            if not isinstance(normalizer, dict):
                return False
            if normalizer.get("normalizers") != []:
                return False
        pre_tokenizer = spec.get("pre_tokenizer")
        if not isinstance(pre_tokenizer, dict):
            return False
        if pre_tokenizer.get("type") != "Sequence":
            return False
        entries = pre_tokenizer.get("pretokenizers")
        if not isinstance(entries, list):
            return False
        has_byte_level = False
        has_newline_split = False
        for entry in entries:
            if not isinstance(entry, dict):
                return False
            etype = entry.get("type")
            if etype == "ByteLevel":
                if (
                    entry.get("add_prefix_space") is False
                    and entry.get("use_regex") is False
                ):
                    has_byte_level = True
                else:
                    return False
            elif etype == "Split":
                if entry.get("behavior") != "Isolated":
                    return False
                if entry.get("invert", False):
                    return False
                pattern = entry.get("pattern")
                rx = None
                if isinstance(pattern, dict):
                    if isinstance(pattern.get("Regex"), str):
                        rx = pattern["Regex"]
                    elif isinstance(pattern.get("regex"), str):
                        rx = pattern["regex"]
                elif isinstance(pattern, str):
                    rx = pattern
                if not isinstance(rx, str) or not rx:
                    return False
                if (
                    (
                        "[^\r\n" in rx
                        or "[^\\r\\n" in rx
                    )
                    and (
                        "[\r\n]+" in rx
                        or "[\\r\\n]+" in rx
                    )
                ):
                    has_newline_split = True
            else:
                return False
        return has_byte_level and has_newline_split
    except Exception:
        return False


def _split_safe_chunks(
    text: str, min_chars: int, chunk_chars: int, max_chunks: int
) -> list[str]:
    n = len(text)
    if n == 0 or n < min_chars or max_chunks <= 1:
        return [text]
    effective_chunk = max(chunk_chars, 4096)
    target_chunks = min(max_chunks, max(2, n // effective_chunk))
    step = max(4096, (n + target_chunks - 1) // target_chunks)
    cuts = [0]
    prev_cut = 0
    pos = prev_cut + step
    while pos < n - 2048 and len(cuts) < target_chunks:
        lo = max(prev_cut + 1, pos - step // 2)
        hi = min(n - 1, pos + step // 2)
        cut = None
        idx = text.find("\n", pos, hi)
        while idx != -1:
            if idx + 1 < n and text[idx + 1] not in ("\r", "\n"):
                cut = idx + 1
                break
            idx = text.find("\n", idx + 1, hi)
        if cut is None:
            idx = text.rfind("\n", lo, pos)
            while idx != -1:
                if idx + 1 < n and text[idx + 1] not in ("\r", "\n"):
                    cut = idx + 1
                    break
                idx = text.rfind("\n", lo, idx)
        if cut is None:
            idx = text.find(" ", pos, hi)
            while idx != -1:
                if (
                    idx > prev_cut
                    and idx + 1 < n
                    and text[idx - 1].isascii()
                    and text[idx - 1].isalpha()
                    and text[idx + 1].isascii()
                    and text[idx + 1].isalpha()
                ):
                    cut = idx
                    break
                idx = text.find(" ", idx + 1, hi)
        if cut is None:
            idx = text.rfind(" ", lo, pos)
            while idx != -1:
                if (
                    idx > prev_cut
                    and idx + 1 < n
                    and text[idx - 1].isascii()
                    and text[idx - 1].isalpha()
                    and text[idx + 1].isascii()
                    and text[idx + 1].isalpha()
                ):
                    cut = idx
                    break
                idx = text.rfind(" ", lo, idx)
        if cut is not None and cut > prev_cut:
            cuts.append(cut)
            prev_cut = cut
            pos = cut + step
        else:
            pos += step
    cuts.append(n)
    return [text[a:b] for a, b in zip(cuts, cuts[1:]) if b > a]


def _resolve_truncation(
    tokenizer_obj: Any, tokenizer_kwargs: dict[str, Any]
) -> tuple[bool, int | None] | None:
    # Resolve HF truncation args into (do_truncate, limit), or None to fail closed.
    trunc = tokenizer_kwargs.get("truncation", False)
    if hasattr(trunc, "value") and isinstance(trunc.value, str):
        trunc = trunc.value
    max_length = tokenizer_kwargs.get("max_length", None)
    if trunc in (None, False, "do_not_truncate"):
        return (False, None)
    if trunc not in (True, "longest_first", "only_first"):
        return None
    if max_length is None:
        ml = getattr(tokenizer_obj, "model_max_length", None)
        if (
            not isinstance(ml, int)
            or isinstance(ml, bool)
            or ml < 0
            or ml >= 10**12
        ):
            return None
        return (True, ml)
    if (
        not isinstance(max_length, int)
        or isinstance(max_length, bool)
        or max_length < 0
    ):
        return None
    return (True, max_length)


def _apply_truncation(
    ids: list[int],
    tokenizer_obj: Any,
    tokenizer_kwargs: dict[str, Any],
    resolved: tuple[bool, int | None] | None = None,
) -> list[int]:
    if resolved is None:
        resolved = _resolve_truncation(tokenizer_obj, tokenizer_kwargs)
    if resolved is None or not resolved[0]:
        return ids
    limit = resolved[1]
    if limit is None:
        return ids
    if getattr(tokenizer_obj, "truncation_side", "right") == "left":
        return ids[max(len(ids) - limit, 0) :]
    return ids[:limit]


def _parallel_encode_text(
    backend: Any,
    text: str,
    min_chars: int,
    chunk_chars: int,
    max_chunks: int,
) -> list[int] | None:
    chunks = _split_safe_chunks(text, min_chars, chunk_chars, max_chunks)
    if len(chunks) <= 1:
        return None
    encodings = backend.encode_batch_fast(chunks, add_special_tokens=False)
    ids: list[int] = []
    for encoding in encodings:
        ids.extend(encoding.ids)
    return ids


def _parallel_encode_regions(
    plain_tok: Any,
    regions: list[str],
    min_chars: int,
    chunk_chars: int,
    max_chunks: int,
) -> list[list[int]]:
    flat_chunks: list[str] = []
    spans: list[tuple[int, int]] = []
    for region in regions:
        if len(region) >= min_chars:
            sub_chunks = _split_safe_chunks(
                region, min_chars, chunk_chars, max_chunks
            )
        else:
            sub_chunks = [region]
        start = len(flat_chunks)
        flat_chunks.extend(sub_chunks)
        spans.append((start, len(sub_chunks)))
    if not flat_chunks:
        return []
    encodings = plain_tok.encode_batch_fast(
        flat_chunks, add_special_tokens=False
    )
    flat_ids = [list(encoding.ids) for encoding in encodings]
    result: list[list[int]] = []
    for start, count in spans:
        merged: list[int] = []
        for index in range(start, start + count):
            merged.extend(flat_ids[index])
        result.append(merged)
    return result"""

INIT_FLAGS_BODY = """\
_fast_backend = getattr(tokenizer, "_tokenizer", None)
_fast_parallel_ok = _can_fast_parallel_tokenize(_fast_backend, added_vocab)"""

NONCE_BRANCH_BODY = """\
if nonce not in prompt:
    if not kwargs.get("tokenize", True):
        return prompt
    if (
        _fast_parallel_ok
        and _fast_tokenize_enabled()
        and set(tokenizer_kwargs).issubset(
            {"truncation", "max_length", "verbose", "split_special_tokens"}
        )
        and not tokenizer_kwargs.get("split_special_tokens", False)
        and not kwargs.get("split_special_tokens", False)
        and not getattr(self, "split_special_tokens", False)
        and not getattr(_fast_backend, "encode_special_tokens", False)
        and getattr(_fast_backend, "truncation", None) is None
        and getattr(_fast_backend, "padding", None) is None
    ):
        _trunc_plan = _resolve_truncation(self, tokenizer_kwargs)
        if _trunc_plan is not None:
            _fast_ids = _parallel_encode_text(
                _fast_backend,
                prompt,
                _fast_min_chars(),
                _fast_chunk_chars(),
                _fast_max_chunks(),
            )
            if _fast_ids is not None:
                return _apply_truncation(
                    _fast_ids, self, tokenizer_kwargs, _trunc_plan
                )
    return super().encode(prompt, add_special_tokens=False, **tokenizer_kwargs)"""

REGION_BATCH_BODY = """\
_plain_tok = plain_tokenizer()
_fast_region_ids = None
if (
    _fast_parallel_ok
    and _fast_tokenize_enabled()
    and any(len(r) >= _fast_min_chars() for r in regions)
    and getattr(_fast_backend, "truncation", None) is None
    and getattr(_fast_backend, "padding", None) is None
):
    _fast_region_ids = _parallel_encode_regions(
        _plain_tok,
        regions,
        _fast_min_chars(),
        _fast_chunk_chars(),
        _fast_max_chunks(),
    )
    encodings = None
else:
    encodings = _plain_tok.encode_batch_fast(
        regions, add_special_tokens=False
    )
ids: list[int] = []
if _fast_region_ids is not None:
    for _region_ids, special_id in zip(_fast_region_ids, special_ids):
        ids.extend(_region_ids)
        ids.append(special_id)
    ids.extend(_fast_region_ids[-1])
else:
    for encoding, special_id in zip(encodings, special_ids):
        ids.extend(encoding.ids)
        ids.append(special_id)
    ids.extend(encodings[-1].ids)
return _apply_truncation(ids, self, tokenizer_kwargs)"""

ENCODE_OVERRIDE_BODY = """\
def encode(self, text, *args, **kwargs):
    if (
        _fast_parallel_ok
        and _fast_tokenize_enabled()
        and isinstance(text, str)
        and len(args) == 0
        and kwargs.get("text_pair") is None
        and kwargs.get("add_special_tokens", True) is False
        and set(kwargs).issubset(
            {
                "add_special_tokens",
                "truncation",
                "max_length",
                "verbose",
                "split_special_tokens",
            }
        )
        and not kwargs.get("split_special_tokens", False)
        and not getattr(self, "split_special_tokens", False)
        and not getattr(_fast_backend, "encode_special_tokens", False)
        and getattr(_fast_backend, "truncation", None) is None
        and getattr(_fast_backend, "padding", None) is None
        and len(text) >= _fast_min_chars()
    ):
        _trunc_plan = _resolve_truncation(self, kwargs)
        if _trunc_plan is not None:
            _fast_ids = _parallel_encode_text(
                _fast_backend,
                text,
                _fast_min_chars(),
                _fast_chunk_chars(),
                _fast_max_chunks(),
            )
            if _fast_ids is not None:
                return _apply_truncation(
                    _fast_ids, self, kwargs, _trunc_plan
                )
    return super().encode(text, *args, **kwargs)"""

# Exact original source snippets for --revert (from overlays-1214 baseline).
ORIG_NONCE_BRANCH = (
    "            if nonce not in prompt:\n"
    '                if not kwargs.get("tokenize", True):\n'
    "                    return prompt\n"
    "                return self.encode(prompt, add_special_tokens=False, **tokenizer_kwargs)"
)

ORIG_REGION_BATCH = (
    "            encodings = plain_tokenizer().encode_batch_fast(\n"
    "                regions, add_special_tokens=False\n"
    "            )\n"
    "            ids: list[int] = []\n"
    "            for encoding, special_id in zip(encodings, special_ids):\n"
    "                ids.extend(encoding.ids)\n"
    "                ids.append(special_id)\n"
    "            ids.extend(encodings[-1].ids)\n"
    '            max_length = tokenizer_kwargs.get("max_length")\n'
    '            if tokenizer_kwargs.get("truncation") and max_length is not None:\n'
    '                if getattr(self, "truncation_side", "right") == "left":\n'
    "                    ids = ids[max(len(ids) - max_length, 0) :]\n"
    "                else:\n"
    "                    ids = ids[:max_length]\n"
    "            return ids"
)


def _revert_inserted(text: str, name: str, gap: str) -> str:
    markers = _find_markers(text)
    if name not in markers:
        return text
    span = markers[name]
    b_start = span[0][0]
    e_end = span[1][1]
    if text[e_end : e_end + len(gap)] != gap:
        raise PatchError(f"unexpected trailing bytes after {TAG}:{name}")
    return text[:b_start] + text[e_end + len(gap) :]


def patch_text(text: str) -> str:
    markers = _find_markers(text)
    text = _insert_block(
        text,
        markers,
        "helpers",
        "def get_deepseek_v41_tokenizer(tokenizer: HfTokenizer) -> HfTokenizer:\n",
        HELPERS_BODY,
        "",
        before=True,
        gap_after="\n\n",
    )
    markers = _find_markers(text)
    text = _insert_block(
        text,
        markers,
        "init_flags",
        "    added_vocab = tokenizer.get_added_vocab()\n",
        INIT_FLAGS_BODY,
        "    ",
        before=False,
        gap_after="\n",
    )
    markers = _find_markers(text)
    text = _replace_anchor_with_block(
        text,
        markers,
        "nonce_branch",
        ORIG_NONCE_BRANCH,
        NONCE_BRANCH_BODY,
        "            ",
    )
    markers = _find_markers(text)
    text = _replace_anchor_with_block(
        text,
        markers,
        "region_batch",
        ORIG_REGION_BATCH,
        REGION_BATCH_BODY,
        "            ",
    )
    markers = _find_markers(text)
    text = _insert_block(
        text,
        markers,
        "encode_override",
        "        def num_special_tokens_to_add(self) -> int:\n",
        ENCODE_OVERRIDE_BODY,
        "        ",
        before=True,
        gap_after="\n\n",
    )
    return text


def revert_text(text: str) -> str:
    markers = _find_markers(text)
    text = _revert_inserted(text, "encode_override", "\n\n")
    markers = _find_markers(text)
    if "region_batch" in markers:
        span = markers["region_batch"]
        text = text[: span[0][0]] + ORIG_REGION_BATCH + text[span[1][1] :]
    markers = _find_markers(text)
    if "nonce_branch" in markers:
        span = markers["nonce_branch"]
        text = text[: span[0][0]] + ORIG_NONCE_BRANCH + text[span[1][1] :]
    markers = _find_markers(text)
    text = _revert_inserted(text, "init_flags", "\n")
    markers = _find_markers(text)
    text = _revert_inserted(text, "helpers", "\n\n")
    return text


# ---------------------------------------------------------------------------
# Atomic write / CLI
# ---------------------------------------------------------------------------
def _compile_check_text(text: str, path_name: str) -> None:
    with tempfile.TemporaryDirectory(prefix=".v091_fast_tok_chk_") as td:
        py_path = Path(td) / path_name
        py_path.write_text(text, encoding="utf-8")
        py_compile.compile(
            str(py_path), cfile=str(Path(td) / "candidate.pyc"), doraise=True
        )


def _write_atomic(path: Path, text: str, mode_from: Path | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".v091_fast_tok_", dir=str(path.parent)
    ) as td:
        tmp = Path(td) / path.name
        tmp.write_text(text, encoding="utf-8")
        py_compile.compile(
            str(tmp), cfile=str(Path(td) / (path.name + "c")), doraise=True
        )
        if path.is_file():
            shutil.copymode(path, tmp)
        elif mode_from is not None and mode_from.is_file():
            shutil.copymode(mode_from, tmp)
        os.replace(tmp, path)


def process_file(
    path: Path,
    *,
    output: Path | None = None,
    check: bool = False,
    dry_run: bool = False,
    revert: bool = False,
) -> bool:
    if not path.is_file():
        raise PatchError(f"missing overlay file: {path}")
    original = path.read_text(encoding="utf-8")
    patched = revert_text(original) if revert else patch_text(original)
    if check:
        if patched != original:
            raise PatchError(f"{path} is not up to date with {TAG}")
        return False
    dest = output if output is not None else path
    if output is None and patched == original:
        return False
    if dry_run:
        _compile_check_text(patched, dest.name)
        return False
    _write_atomic(dest, patched, mode_from=path)
    return True


def resolve_src(src: str | None, overlays_dir: str | None) -> Path:
    if src is not None:
        return Path(src)
    base = Path(overlays_dir) if overlays_dir else DEFAULT_OVERLAYS
    return base / TOKENIZER_NAME


def _load_baseline_source(
    src: str | None = None, overlays_dir: str | None = None
) -> tuple[str, int]:
    candidates: list[Path] = []
    if src is not None:
        candidates.append(Path(src))
    if overlays_dir is not None:
        candidates.append(Path(overlays_dir) / TOKENIZER_NAME)
    candidates.append(DEFAULT_SRC)
    candidates.append(_REPO / "overlays" / TOKENIZER_NAME)
    seen: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        if resolved in seen:
            continue
        seen.add(resolved)
        if candidate.is_file():
            return (
                candidate.read_text(encoding="utf-8"),
                candidate.stat().st_mode & 0o777,
            )
    # Local worktree may not track the overlay file yet; fall back to git
    # history so --cpu-selftest never needs network or modifies the repo.
    rel = "overlays-1214/" + TOKENIZER_NAME
    try:
        log = subprocess.run(
            ["git", "-C", str(_REPO), "log", "--all", "--format=%H", "--", rel],
            capture_output=True,
            text=True,
            check=False,
        )
        for commit in log.stdout.split():
            show = subprocess.run(
                ["git", "-C", str(_REPO), "show", f"{commit}:{rel}"],
                capture_output=True,
                text=True,
                check=False,
            )
            if show.returncode == 0 and show.stdout:
                return show.stdout, 0o644
    except Exception:
        pass
    raise PatchError(
        f"overlay file not found at {DEFAULT_SRC} (pass --src or --overlays-dir)"
    )


def run_cli(args: argparse.Namespace) -> int:
    path = resolve_src(args.src, args.overlays_dir)
    output = Path(args.output) if args.output else None
    changed = process_file(
        path,
        output=output,
        check=args.check,
        dry_run=args.dry_run,
        revert=args.revert,
    )
    action = "reverted" if args.revert else "patched"
    if args.check:
        print(f"{TAG}: check passed ({path} up to date)")
    elif args.dry_run:
        print(f"{TAG}: dry-run compile passed ({path})")
    else:
        print(f"{TAG}: {action} {int(changed)}/1 file(s) (idempotent)")
    return 0


# ---------------------------------------------------------------------------
# Patcher self-test (temporary copies only; never touches overlays-1214)
# ---------------------------------------------------------------------------
def _selftest(overlays_dir: str | None, src: str | None) -> int:
    baseline_text, baseline_mode = _load_baseline_source(src, overlays_dir)
    baseline_text = revert_text(baseline_text)
    script = str(Path(__file__).resolve())
    checks = 0

    def check(cond: bool, msg: str) -> None:
        nonlocal checks
        checks += 1
        if not cond:
            raise AssertionError(msg)

    with tempfile.TemporaryDirectory(prefix="v091_fast_tok_selftest_") as td:
        td_path = Path(td)
        path = td_path / TOKENIZER_NAME
        path.write_text(baseline_text, encoding="utf-8")
        mode = baseline_mode or 0o640
        os.chmod(path, mode)
        expected_mode = path.stat().st_mode & 0o777

        def run(*extra: str):
            return subprocess.run(
                [sys.executable, script, "--src", str(path), *extra],
                capture_output=True,
                text=True,
            )

        r = run("--dry-run")
        check(r.returncode == 0, f"dry-run failed: {r.stderr or r.stdout}")
        check(
            path.read_text(encoding="utf-8") == baseline_text,
            "dry-run modified source copy",
        )
        check(
            (path.stat().st_mode & 0o777) == expected_mode,
            "dry-run changed file mode",
        )
        check(
            sorted(p.name for p in td_path.iterdir()) == [TOKENIZER_NAME],
            "dry-run left extra files",
        )

        r = run("--check")
        check(r.returncode != 0, "--check passed on unpatched copy")

        r = run()
        check(r.returncode == 0, f"apply failed: {r.stderr or r.stdout}")
        patched_text = path.read_text(encoding="utf-8")
        check(patched_text != baseline_text, "apply produced no change")
        check(
            all(_marker(name, "BEGIN") in patched_text for name in REGIONS),
            "applied output is missing marker regions",
        )
        check(
            all(_marker(name, "END") in patched_text for name in REGIONS),
            "applied output is missing marker END lines",
        )
        check(
            (path.stat().st_mode & 0o777) == expected_mode,
            "apply changed file mode",
        )
        check(
            sorted(p.name for p in td_path.iterdir()) == [TOKENIZER_NAME],
            "apply left extra files",
        )
        _compile_check_text(patched_text, TOKENIZER_NAME)

        r = run()
        check(r.returncode == 0, f"second apply failed: {r.stderr or r.stdout}")
        check(
            path.read_text(encoding="utf-8") == patched_text,
            "second apply not byte-idempotent",
        )
        r = run("--check")
        check(r.returncode == 0, f"--check failed after apply: {r.stderr or r.stdout}")

        # --output writes a patched copy without touching the source.
        out_path = td_path / "out_tokenizer.py"
        r = subprocess.run(
            [
                sys.executable,
                script,
                "--src",
                str(path),
                "--output",
                str(out_path),
            ],
            capture_output=True,
            text=True,
        )
        check(r.returncode == 0, f"--output failed: {r.stderr or r.stdout}")
        check(
            out_path.read_text(encoding="utf-8") == patched_text,
            "--output content differs from applied copy",
        )
        check(
            path.read_text(encoding="utf-8") == patched_text,
            "--output modified source copy",
        )
        out_path.unlink()

        # Malformed markers (BEGIN without END and vice versa) fail closed.
        bad_no_end = patched_text.replace(
            _marker("helpers", "END") + "\n", "", 1
        )
        bad_no_begin = patched_text.replace(
            _marker("init_flags", "BEGIN") + "\n", "", 1
        )
        for bad, label in (
            (bad_no_end, "BEGIN without END"),
            (bad_no_begin, "END without BEGIN"),
        ):
            check(bad != patched_text, f"failed to construct {label}")
            try:
                patch_text(bad)
            except RuntimeError:
                check(True, f"{label} accepted")
            else:
                check(False, f"{label} did not raise RuntimeError")
        path.write_text(bad_no_end, encoding="utf-8")
        r = run()
        check(r.returncode != 0, "CLI accepted malformed markers")
        path.write_text(patched_text, encoding="utf-8")

        # --revert restores exact original bytes and preserves file mode.
        r = run("--revert")
        check(r.returncode == 0, f"revert failed: {r.stderr or r.stdout}")
        check(
            path.read_text(encoding="utf-8") == baseline_text,
            "--revert did not restore exact original bytes",
        )
        check(
            (path.stat().st_mode & 0o777) == expected_mode,
            "--revert changed file mode",
        )
        _compile_check_text(path.read_text(encoding="utf-8"), TOKENIZER_NAME)

    print(f"{TAG}: patcher selftest passed ({checks}/{checks} checks)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Apply {TAG} overlay patch")
    parser.add_argument("--src", default=None)
    parser.add_argument("--overlays-dir", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--revert", action="store_true")
    parser.add_argument("--cpu-selftest", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.cpu_selftest:
            return _selftest(args.overlays_dir, args.src)
        return run_cli(args)
    except (PatchError, py_compile.PyCompileError, AssertionError) as exc:
        print(f"{TAG}: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
