#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent, fail-closed overlay patcher for `lmcache_mp_connector.py`.

Track #1a: when vLLM's local GPU+HostKV prefix cache already covers every full
LMCache chunk of the prompt, skip the redundant LMCache LOOKUP/PREFETCH/LOCK
round trip in `get_num_new_matched_tokens`.

The short-circuit is gated by `VLLM_LMCACHE_SKIP_LOCAL_COVERED_LOOKUP`
(default `1`) and only fires when all of the following hold:

  * `not self._eager_prefetch` (never abandon an already-submitted prefetch),
  * `num_computed_tokens > 0`,
  * the LMCache chunk size is positive,
  * `prompt_len = len(request.all_token_ids) > 0`,
  * `num_computed_tokens >= ((prompt_len - 1) // chunk_sz) * chunk_sz`, which
    is the exact maximum hit after the existing `< prompt_len` chunk trim.

Optionally, `VLLM_LMCACHE_SKIP_LOCAL_MAX_GAP_TOKENS` (default `0`) allows
skipping a straddling tail gap of at most that many tokens.  The value is
clamped to `chunk_sz - 1`, requires `num_computed_tokens >= chunk_sz`, and
still reports only complete chunks (`(num_computed_tokens // chunk_sz) *
chunk_sz`) as stored so the straddling chunk is stored asynchronously after
prefill.

Usage:
  python3 opt20pct/patch_lmcache_shortcircuit.py --src <src> [--output <dst>]
  python3 opt20pct/patch_lmcache_shortcircuit.py --overlays-dir <dir>
  ... [--dry-run] [--check]
"""

from __future__ import annotations

import argparse
import os
import py_compile
import re
import sys
import tempfile

TAG = "LMCACHE_LOCAL_SHORT_CIRCUIT_PATCH"
REGIONS = ("import_os", "local_covered_guard", "skip_end_session")
TARGET_NAME = "lmcache_mp_connector.py"

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DEFAULT_OVERLAYS = (
    os.path.join(REPO, "overlays-1214")
    if os.path.isdir(os.path.join(REPO, "overlays-1214"))
    else os.path.join(REPO, "overlays")
)
DEFAULT_SRC = os.path.join(DEFAULT_OVERLAYS, "lmcache_mp_connector.py")

_MARKER_RE = re.compile(
    r"^(?P<indent>[ \t]*)#[ \t]*(?P<direction>>>>|<<<)[ \t]*"
    + re.escape(TAG)
    + r":(?P<name>[A-Za-z0-9_]+)(?:[ \t]+v[0-9]+)?[ \t]+(?P<kind>BEGIN|END)[ \t]*$",
    re.MULTILINE,
)


class PatchError(RuntimeError):
    """Raised when the target source or markers are malformed."""


def _block(name: str, body: str, indent: str = "") -> str:
    lines = [line for line in body.strip("\n").split("\n")]
    if indent:
        lines = [indent + line if line else line for line in lines]
    begin = f"{indent}# >>> {TAG}:{name} BEGIN"
    end = f"{indent}# <<< {TAG}:{name} END"
    return "\n".join([begin, *lines, end])


IMPORT_OS_BODY = "import os"
IMPORT_OS_ANCHOR = "import math\n"

LOCAL_COVERED_BODY = '''# Track #1a: local GPU+HostKV prefix cache already covers every chunk.
# Skip the redundant LMCache LOOKUP/PREFETCH/LOCK round trip (and avoid
# re-storing an already-computed local prefix).
if (
    os.environ.get("VLLM_LMCACHE_SKIP_LOCAL_COVERED_LOOKUP", "1") == "1"
    and not self._eager_prefetch
    and num_computed_tokens > 0
):
    chunk_sz = int(
        getattr(self.scheduler_adapter, "lmcache_tokens_per_chunk", 0) or 0
    )
    prompt_len = len(request.all_token_ids)
    if chunk_sz > 0 and prompt_len > 0:
        _max_gap = 0
        _max_gap_raw = os.environ.get(
            "VLLM_LMCACHE_SKIP_LOCAL_MAX_GAP_TOKENS", "0"
        ).strip()
        if _max_gap_raw:
            try:
                _max_gap = int(_max_gap_raw)
            except ValueError:
                _max_gap = 0
        if _max_gap < 0:
            _max_gap = 0
        elif _max_gap >= chunk_sz:
            _max_gap = chunk_sz - 1
        max_possible_ret = ((prompt_len - 1) // chunk_sz) * chunk_sz
        _gap = max_possible_ret - num_computed_tokens
        _local_tail_ok = (
            _max_gap > 0
            and _gap <= _max_gap
            and num_computed_tokens >= chunk_sz
        )
        if _gap <= 0 or _local_tail_ok:
            _stored_tok = (
                max_possible_ret
                if _gap <= 0
                else (num_computed_tokens // chunk_sz) * chunk_sz
            )
            tracker.increase_num_stored_tokens(_stored_tok)
            tracker.num_vllm_hit_tokens = (
                num_computed_tokens
                // self._hit_alignment_tokens
                * self._hit_alignment_tokens
            )
            tracker.num_lmcache_hit_tokens = 0
            tracker.state = LMCacheMPRequestState.READY
            _sc_reqs = getattr(self, "_local_short_circuit_reqs", None)
            if _sc_reqs is None:
                _sc_reqs = set()
                self._local_short_circuit_reqs = _sc_reqs
            _sc_reqs.add(request.request_id)
            return 0, False
_sc_reqs = getattr(self, "_local_short_circuit_reqs", None)
if _sc_reqs is not None:
    _sc_reqs.discard(request.request_id)'''

SKIP_END_SESSION_BODY = '''# Track #1a: short-circuited requests never created a lookup session on the
# LMCache server; skip end_session to avoid redundant ZMQ RPCs and warnings.
_sc_reqs = getattr(self, "_local_short_circuit_reqs", None)
if _sc_reqs is not None and request.request_id in _sc_reqs:
    _sc_reqs.discard(request.request_id)
else:
    self.scheduler_adapter.end_session(request.request_id)'''

END_SESSION_ANCHOR = "        self.scheduler_adapter.end_session(request.request_id)\n"

GUARD_ANCHOR = """        self.scheduler_adapter.maybe_submit_lookup_request(
            request.request_id,
            token_ids=tracker.get_token_ids(),
            cache_salt=tracker.cache_salt,
            request_configs=tracker.request_configs,
        )

        ret = self.scheduler_adapter.check_lookup_result(request.request_id)
"""


def _find_markers(text: str) -> dict[str, tuple[int, int, str]]:
    matches = list(_MARKER_RE.finditer(text))
    found: dict[str, dict[str, list[re.Match[str]]]] = {}
    for m in matches:
        found.setdefault(m.group("name"), {"BEGIN": [], "END": []})[
            m.group("kind")
        ].append(m)
    unknown = set(found) - set(REGIONS)
    if unknown:
        raise PatchError(f"unknown {TAG} marker(s): {sorted(unknown)}")
    spans: dict[str, tuple[int, int, str]] = {}
    for name, info in found.items():
        n_begin, n_end = len(info["BEGIN"]), len(info["END"])
        if n_begin != 1 or n_end != 1:
            raise PatchError(
                f"malformed {TAG} markers for {name}: "
                f"{n_begin} BEGIN, {n_end} END"
            )
        begin, end = info["BEGIN"][0], info["END"][0]
        if begin.start() >= end.start():
            raise PatchError(f"reversed {TAG} markers for {name}")
        spans[name] = (begin.start(), end.end(), begin.group("indent"))
    return spans


def _replace_region(text: str, name: str, spans: dict[str, tuple[int, int, str]],
                    new_block: str) -> str:
    if name not in spans:
        return text
    start, end, _ = spans[name]
    return text[:start] + new_block + text[end:]


def patch_text(text: str) -> str:
    spans = _find_markers(text)

    import_block = _block("import_os", IMPORT_OS_BODY)
    if "import_os" in spans:
        text = _replace_region(text, "import_os", spans, import_block)
    else:
        if "import os\n" in text:
            # An existing `import os` satisfies the requirement without a marker.
            pass
        else:
            if text.count(IMPORT_OS_ANCHOR) != 1:
                raise PatchError(
                    "import anchor 'import math\\n' not found exactly once"
                )
            idx = text.index(IMPORT_OS_ANCHOR)
            insert = import_block + "\n"
            text = text[: idx + len(IMPORT_OS_ANCHOR)] + insert + text[
                idx + len(IMPORT_OS_ANCHOR) :
            ]
    spans = _find_markers(text)

    guard_block = _block("local_covered_guard", LOCAL_COVERED_BODY, "        ")
    if "local_covered_guard" in spans:
        text = _replace_region(
            text, "local_covered_guard", spans, guard_block
        )
    else:
        if text.count(GUARD_ANCHOR) != 1:
            raise PatchError(
                "maybe_submit_lookup_request anchor in "
                "get_num_new_matched_tokens not found exactly once"
            )
        idx = text.index(GUARD_ANCHOR)
        text = text[:idx] + guard_block + "\n" + text[idx:]
    spans = _find_markers(text)

    end_session_block = _block("skip_end_session", SKIP_END_SESSION_BODY, "        ")
    if "skip_end_session" in spans:
        text = _replace_region(
            text, "skip_end_session", spans, end_session_block
        )
    else:
        if text.count(END_SESSION_ANCHOR) != 1:
            raise PatchError(
                "end_session anchor in request_finished not found exactly once"
            )
        idx = text.index(END_SESSION_ANCHOR)
        text = (
            text[:idx]
            + end_session_block
            + "\n"
            + text[idx + len(END_SESSION_ANCHOR) :]
        )

    _find_markers(text)
    return text


def _compile_text(text: str, filename: str) -> None:
    with tempfile.TemporaryDirectory(prefix="lmcache_patch_pyc_") as td:
        path = os.path.join(td, os.path.basename(filename) or "candidate.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        py_compile.compile(path, cfile=path + "c", doraise=True)


def _atomic_write(src: str, dst: str, text: str) -> None:
    parent = os.path.dirname(os.path.abspath(dst)) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".lmcache_patch_", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        _compile_text(text, dst)
        try:
            import shutil as _shutil
            _shutil.copymode(src, tmp)
        except OSError:
            pass
        os.replace(tmp, dst)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def apply_patch(target: str, output: str | None = None, *,
                dry_run: bool = False) -> bool:
    if not os.path.isfile(target):
        raise PatchError(f"target not found: {target}")
    with open(target, "r", encoding="utf-8") as f:
        original = f.read()
    patched = patch_text(original)
    changed = patched != original
    if dry_run:
        _compile_text(patched, target)
        return changed
    dst = output or target
    if changed or os.path.abspath(dst) != os.path.abspath(target):
        _atomic_write(target, dst, patched)
    return changed


def check_patched(target: str) -> tuple[bool, str]:
    if not os.path.isfile(target):
        return False, f"target not found: {target}"
    with open(target, "r", encoding="utf-8") as f:
        original = f.read()
    try:
        patched = patch_text(original)
    except PatchError as exc:
        return False, str(exc)
    if patched != original:
        return False, "patch not applied or markers are stale"
    return True, "already patched"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Patch lmcache_mp_connector.py with the local-covered lookup short-circuit"
    )
    ap.add_argument("--src", default=None, help="source lmcache_mp_connector.py")
    ap.add_argument("--output", default=None, help="output path (default: in-place)")
    ap.add_argument("--overlays-dir", default=None,
                    help="directory containing lmcache_mp_connector.py")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)

    target = args.src
    if target is None and args.overlays_dir is not None:
        target = os.path.join(args.overlays_dir, "lmcache_mp_connector.py")
    if target is None:
        target = DEFAULT_SRC
    output = args.output
    if output is None and args.src is not None and args.overlays_dir is not None:
        output = os.path.join(args.overlays_dir, "lmcache_mp_connector.py")
    try:
        if args.check:
            ok, reason = check_patched(target)
            if not ok:
                print(f"[CHECK FAIL] {target}: {reason}")
                return 1
            print(f"[CHECK OK] {target}: {reason}")
            return 0
        changed = apply_patch(target, output, dry_run=args.dry_run)
        if args.dry_run:
            print(
                "[DRY RUN] "
                + ("would update " if changed else "already up to date: ")
                + target
            )
        else:
            print(
                ("[PATCHED] " if changed else "[UNCHANGED] ")
                + (output or target)
            )
        return 0
    except (PatchError, OSError, py_compile.PyCompileError) as exc:
        print(f"[FAIL] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
