#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verifier for the DeepSeek-V4.1 v0.9.1 parallel BPE tokenizer patcher.

Provides two independent entry points:

  * ``--cpu-selftest``: zero third-party-dependency local verification of the
    patcher lifecycle, static injected-path checks, fail-closed backend guard
    unit tests, safe chunk splitter invariants (20+ adversarial corpora), and
    an end-to-end mocked ``_DeepseekV41Tokenizer`` test for all three fast
    paths (Path A, Path B, Path C).
  * ``--real-tokenizer-test <model_dir>``: run inside the model container
    against the real DeepSeek-V4.1-Flash-1214 tokenizer, comparing stock vs
    patched wrappers on 15+ adversarial corpora, truncation/direct-encode
    cases, and 128K/512K/1M-token benchmarks.
"""

from __future__ import annotations

import argparse
import json
import os
import py_compile
import re
import string
import subprocess
import sys
import tempfile
import time
import types
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import patch_v091_fast_tokenizer as patcher  # noqa: E402

TAG = patcher.TAG
_MISSING = object()


class _StrTruncation(str, Enum):
    ONLY_FIRST = "only_first"
    ONLY_SECOND = "only_second"
    LONGEST_FIRST = "longest_first"
    DO_NOT_TRUNCATE = "do_not_truncate"


class _Checks:
    def __init__(self, label: str):
        self.label = label
        self.count = 0

    def __call__(self, cond: bool, msg: str) -> None:
        self.count += 1
        if not cond:
            raise AssertionError(f"{self.label}: {msg}")


@contextmanager
def _temp_env(**updates: str | None):
    saved = {key: os.environ.get(key) for key in updates}
    try:
        for key, value in updates.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = str(value)
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


# ---------------------------------------------------------------------------
# Helper extraction from the patched source
# ---------------------------------------------------------------------------
def _helper_namespace(patched_text: str) -> dict[str, Any]:
    markers = patcher._find_markers(patched_text)
    span = markers["helpers"]
    block = patched_text[span[0][0] : span[1][1]]
    ns: dict[str, Any] = {
        "__name__": "_v091_helpers",
        "json": json,
        "os": os,
        "Any": Any,
    }
    exec(compile(block, "<v091_helpers>", "exec"), ns)
    return ns


def _valid_tokenizer_spec(
    *,
    normalizer: Any = None,
    bytelevel_extra: dict[str, Any] | None = None,
    split_regex: str | None = None,
    include_split: bool = True,
    pretokenizer_type: str = "Sequence",
) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    if include_split:
        if split_regex is not None:
            split_regexes = [split_regex]
        else:
            # Exact pre_tokenizer Split sequence in real
            # DeepSeek-V4.1-Flash-1214/tokenizer.json: digits, CJK, then the
            # newline-splitting punctuation/letter regex, followed by ByteLevel.
            split_regexes = [
                r"\p{N}{1,3}",
                r"[一-龥぀-ゟ゠-ヿ]+",
                r'''[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+''',
            ]
        for rx in split_regexes:
            entries.append(
                {
                    "type": "Split",
                    "pattern": {"Regex": rx},
                    "behavior": "Isolated",
                    "invert": False,
                }
            )
    bytelevel = {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "use_regex": False,
        "trim_offsets": True,
    }
    if bytelevel_extra:
        bytelevel.update(bytelevel_extra)
    entries.append(bytelevel)
    return {
        "normalizer": normalizer,
        "pre_tokenizer": {
            "type": pretokenizer_type,
            "pretokenizers": entries,
        },
    }


class _SpecBackend:
    def __init__(
        self,
        spec: dict[str, Any] | None = None,
        *,
        raw: str | None = None,
        truncation: Any = None,
        padding: Any = None,
    ):
        self._raw = raw if raw is not None else json.dumps(spec)
        self.truncation = truncation
        self.padding = padding

    def to_str(self) -> str:
        return self._raw

    def encode_batch_fast(self, texts, add_special_tokens=False):
        return []


# ---------------------------------------------------------------------------
# CPU selftest
# ---------------------------------------------------------------------------
def _cpu_selftest(src: str | None, overlays_dir: str | None) -> int:
    check = _Checks("cpu-selftest")
    baseline_text, baseline_mode = patcher._load_baseline_source(src, overlays_dir)
    baseline_text = patcher.revert_text(baseline_text)
    patched_text = patcher.patch_text(baseline_text)
    check(
        patcher.revert_text(patched_text) == baseline_text,
        "in-process revert is not byte-identical",
    )
    check(
        patcher.patch_text(patched_text) == patched_text,
        "in-process re-apply is not idempotent",
    )

    # ---- Patcher lifecycle on temporary copies ----------------------------
    script = str(Path(__file__).resolve().parent / "patch_v091_fast_tokenizer.py")
    with tempfile.TemporaryDirectory(prefix="v091_fast_tok_verify_") as td:
        td_path = Path(td)
        path = td_path / patcher.TOKENIZER_NAME
        path.write_text(baseline_text, encoding="utf-8")
        os.chmod(path, baseline_mode or 0o640)
        mode = path.stat().st_mode & 0o777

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
            "dry-run modified temporary source",
        )
        check((path.stat().st_mode & 0o777) == mode, "dry-run changed file mode")

        r = run("--check")
        check(r.returncode != 0, "--check passed before apply")

        r = run()
        check(r.returncode == 0, f"apply failed: {r.stderr or r.stdout}")
        patched_copy = path.read_text(encoding="utf-8")
        check(patched_copy == patched_text, "CLI apply differs from patch_text")
        check((path.stat().st_mode & 0o777) == mode, "apply changed file mode")
        py_compile.compile(str(path), doraise=True)

        r = run()
        check(r.returncode == 0, f"second apply failed: {r.stderr or r.stdout}")
        check(
            path.read_text(encoding="utf-8") == patched_copy,
            "second apply not byte-identical",
        )
        r = run("--check")
        check(r.returncode == 0, f"--check failed after apply: {r.stderr or r.stdout}")

        bad = patched_copy.replace(
            patcher._marker("helpers", "END") + "\n", "", 1
        )
        path.write_text(bad, encoding="utf-8")
        r = run()
        check(r.returncode != 0, "CLI accepted malformed BEGIN-without-END markers")
        path.write_text(patched_copy, encoding="utf-8")

        r = run("--revert")
        check(r.returncode == 0, f"revert failed: {r.stderr or r.stdout}")
        check(
            path.read_text(encoding="utf-8") == baseline_text,
            "--revert is not byte-identical to baseline",
        )
        check((path.stat().st_mode & 0o777) == mode, "--revert changed file mode")
        py_compile.compile(str(path), doraise=True)

    # ---- Static checks for paths, knobs, fail-closed guards ---------------
    check(patched_text.count("import os") >= 1, "missing os import")
    for knob in (
        "VLLM_DSV41_FAST_TOKENIZE",
        "VLLM_DSV41_FAST_TOKENIZE_MIN_CHARS",
        "VLLM_DSV41_FAST_TOKENIZE_CHUNK_CHARS",
        "VLLM_DSV41_FAST_TOKENIZE_MAX_CHUNKS",
    ):
        check(knob in patched_text, f"missing env knob {knob}")
    for helper in (
        "_can_fast_parallel_tokenize",
        "_split_safe_chunks",
        "_resolve_truncation",
        "_parallel_encode_text",
        "_parallel_encode_regions",
        "_apply_truncation",
    ):
        check(f"def {helper}(" in patched_text, f"missing helper {helper}")
    check(
        "if nonce not in prompt:" in patched_text
        and "set(tokenizer_kwargs).issubset(" in patched_text
        and "_FAST_APPLY_CHAT_TEMPLATE_KWARGS" not in patched_text
        and "set(kwargs).issubset(_FAST_APPLY" not in patched_text
        and "_resolve_truncation(self, tokenizer_kwargs)" in patched_text
        and "return super().encode(prompt, add_special_tokens=False, **tokenizer_kwargs)"
        in patched_text
        and "return self.encode(prompt" not in patched_text,
        "Path A nonce-free fast branch / fail-closed fallback missing",
    )
    check(
        "_parallel_encode_regions(" in patched_text
        and "encodings = _plain_tok.encode_batch_fast(" in patched_text
        and "_fast_region_ids" in patched_text,
        "Path B region batch fast branch missing",
    )
    check(
        "def encode(self, text, *args, **kwargs):" in patched_text
        and "set(kwargs).issubset(" in patched_text
        and "split_special_tokens" in patched_text
        and "encode_special_tokens" in patched_text
        and 'kwargs.get("text_pair") is None' in patched_text
        and "_resolve_truncation(self, kwargs)" in patched_text
        and "return super().encode(text, *args, **kwargs)" in patched_text,
        "Path C direct encode override / fail-closed guards missing",
    )
    check(
        'getattr(_fast_backend, "truncation", None) is None' in patched_text
        and 'getattr(_fast_backend, "padding", None) is None' in patched_text,
        "dynamic truncation/padding fail-closed guards missing",
    )
    check(
        "add_prefix_space" in patched_text
        and "use_regex" in patched_text
        and "normalizers" in patched_text
        and "encode_batch_fast" in patched_text
        and "to_str" in patched_text,
        "tokenizer.json capability guards missing",
    )
    check(
        "return False" in patched_text and "except Exception:" in patched_text,
        "fail-closed False returns / exception guard missing",
    )

    # ---- Helper unit tests: _can_fast_parallel_tokenize -------------------
    ns = _helper_namespace(patched_text)
    can_fast = ns["_can_fast_parallel_tokenize"]
    added_ok = {"<｜User｜>": 100, "<｜Assistant｜>": 101}
    valid_spec = _valid_tokenizer_spec()
    real_entries = valid_spec["pre_tokenizer"]["pretokenizers"]
    check(
        [entry.get("type") for entry in real_entries]
        == ["Split", "Split", "Split", "ByteLevel"],
        "real DeepSeek-V4.1 pre_tokenizer fixture layout mismatch",
    )
    check(
        all(
            entry.get("behavior") == "Isolated"
            and entry.get("invert") is False
            for entry in real_entries[:3]
        ),
        "real DeepSeek-V4.1 Split fixture metadata mismatch",
    )
    check(
        can_fast(_SpecBackend(valid_spec), added_ok) is True,
        "real 3-Split + ByteLevel sequence rejected",
    )
    check(can_fast(_SpecBackend(valid_spec), added_ok) is True, "valid spec rejected")
    control_regex = (
        "[^" + "\r\n" + r"\p{L}]+" + r"|\s*[" + "\r\n" + "]+|[A-Za-z]+"
    )
    escaped_regex = r"[^\r\n\p{L}]+|\s*[\r\n]+|[A-Za-z]+"
    check(
        can_fast(
            _SpecBackend(_valid_tokenizer_spec(split_regex=control_regex)),
            added_ok,
        )
        is True,
        "real-JSON actual CR/LF Split regex rejected",
    )
    check(
        can_fast(
            _SpecBackend(_valid_tokenizer_spec(split_regex=escaped_regex)),
            added_ok,
        )
        is True,
        "escaped backslash-r/n Split regex rejected",
    )
    check(
        can_fast(
            _SpecBackend(
                _valid_tokenizer_spec(
                    normalizer={"type": "Sequence", "normalizers": []}
                )
            ),
            added_ok,
        )
        is True,
        "empty Sequence normalizer rejected",
    )
    check(
        can_fast(
            _SpecBackend(
                _valid_tokenizer_spec(
                    normalizer={
                        "type": "Sequence",
                        "normalizers": [{"type": "NFKC"}],
                    }
                )
            ),
            added_ok,
        )
        is False,
        "non-empty normalizer accepted",
    )
    for bad_token in ("a\nb", "a\rb", "a b"):
        check(
            can_fast(_SpecBackend(valid_spec), {bad_token: 1}) is False,
            f"added token with whitespace accepted: {bad_token!r}",
        )
    check(
        can_fast(
            _SpecBackend(
                _valid_tokenizer_spec(bytelevel_extra={"add_prefix_space": True})
            ),
            added_ok,
        )
        is False,
        "ByteLevel add_prefix_space=True accepted",
    )
    check(
        can_fast(
            _SpecBackend(_valid_tokenizer_spec(bytelevel_extra={"use_regex": True})),
            added_ok,
        )
        is False,
        "ByteLevel use_regex=True accepted",
    )
    check(
        can_fast(_SpecBackend(valid_spec, truncation="longest_first"), added_ok)
        is False,
        "active backend truncation accepted",
    )
    check(
        can_fast(_SpecBackend(valid_spec, padding="max_length"), added_ok) is False,
        "active backend padding accepted",
    )
    check(
        can_fast(
            _SpecBackend(_valid_tokenizer_spec(split_regex=r"[A-Za-z]+")), added_ok
        )
        is False,
        "Split regex missing [^\\r\\n guard accepted",
    )
    check(
        can_fast(
            _SpecBackend(
                _valid_tokenizer_spec(split_regex=r"[^\r\n\p{L}]+|[A-Za-z]+")
            ),
            added_ok,
        )
        is False,
        "Split regex missing [\\r\\n]+ guard accepted",
    )
    check(
        can_fast(
            _SpecBackend(_valid_tokenizer_spec(include_split=False)), added_ok
        )
        is False,
        "pre_tokenizer without Split accepted",
    )
    check(
        can_fast(
            _SpecBackend(_valid_tokenizer_spec(pretokenizer_type="ByteLevel")),
            added_ok,
        )
        is False,
        "non-Sequence pre_tokenizer accepted",
    )
    check(
        can_fast(_SpecBackend(raw="not-json"), added_ok) is False,
        "invalid backend JSON accepted",
    )
    check(can_fast(None, added_ok) is False, "None backend accepted")
    check(can_fast(object(), added_ok) is False, "backend without API accepted")

    # P2-2 hardening: added_tokens lstrip/rstrip/single_word, Split behavior /
    # invert, and unknown pre-tokenizer entry types must fail closed.
    good_added_spec = json.loads(json.dumps(valid_spec))
    good_added_spec["added_tokens"] = [
        {
            "id": 100001,
            "content": "<｜User｜>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
    ]
    check(
        can_fast(_SpecBackend(good_added_spec), added_ok) is True,
        "added_tokens with false lstrip/rstrip/single_word rejected",
    )
    for flag in ("lstrip", "rstrip", "single_word"):
        flagged_spec = json.loads(json.dumps(valid_spec))
        flagged_spec["added_tokens"] = [
            {
                "id": 100001,
                "content": "<｜User｜>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
                flag: True,
            }
        ]
        check(
            can_fast(_SpecBackend(flagged_spec), added_ok) is False,
            f"added_tokens with {flag}=True accepted",
        )
    removed_split_spec = json.loads(json.dumps(valid_spec))
    removed_split_spec["pre_tokenizer"]["pretokenizers"][0]["behavior"] = "Removed"
    check(
        can_fast(_SpecBackend(removed_split_spec), added_ok) is False,
        "Split behavior=Removed accepted",
    )
    inverted_split_spec = json.loads(json.dumps(valid_spec))
    inverted_split_spec["pre_tokenizer"]["pretokenizers"][0]["invert"] = True
    check(
        can_fast(_SpecBackend(inverted_split_spec), added_ok) is False,
        "Split invert=True accepted",
    )
    missing_behavior_spec = json.loads(json.dumps(valid_spec))
    del missing_behavior_spec["pre_tokenizer"]["pretokenizers"][0]["behavior"]
    check(
        can_fast(_SpecBackend(missing_behavior_spec), added_ok) is False,
        "Split without behavior accepted",
    )
    unknown_pretok_spec = json.loads(json.dumps(valid_spec))
    unknown_pretok_spec["pre_tokenizer"]["pretokenizers"].append(
        {"type": "Whitespace"}
    )
    check(
        can_fast(_SpecBackend(unknown_pretok_spec), added_ok) is False,
        "unknown pre-tokenizer type Whitespace accepted",
    )
    non_dict_pretok_spec = json.loads(json.dumps(valid_spec))
    non_dict_pretok_spec["pre_tokenizer"]["pretokenizers"].append("ByteLevel")
    check(
        can_fast(_SpecBackend(non_dict_pretok_spec), added_ok) is False,
        "non-dict pre-tokenizer entry accepted",
    )

    # ---- Helper unit tests: _split_safe_chunks ----------------------------
    split_chunks = ns["_split_safe_chunks"]

    def repeat_to(unit: str, target_len: int) -> str:
        reps = max(1, (target_len + len(unit) - 1) // len(unit))
        return unit * reps

    json_obj = {
        "id": 1234567890,
        "name": "deepseek_v41_flash",
        "items": [
            {"index": i, "value": i * 17, "flag": True, "text": "alphabeta"}
            for i in range(8)
        ],
    }
    compact_obj = json.dumps(json_obj, separators=(",", ":"), ensure_ascii=False)
    json_minified = "[" + ",".join([compact_obj] * 80) + "]"
    json_pretty = repeat_to(
        json.dumps(json_obj, indent=2, ensure_ascii=False) + "\n", 48000
    )
    two_token = "<｜end▁of▁sentence｜>"
    backward_only_chars = list("a" * 48000)
    for newline_idx in (10000, 19000, 29000, 39000):
        backward_only_chars[newline_idx] = "\n"
    backward_only_text = "".join(backward_only_chars)
    cases: list[tuple[str, str, int, int, int, bool, bool]] = [
        (
            "indented_python",
            repeat_to(
                "def compute(alpha, beta):\n"
                "    # comment line with punctuation !@#\n"
                "    if alpha > beta:\n"
                "        return alpha * 2\n\n",
                48000,
            ),
            8000,
            4096,
            16,
            False,
            True,
        ),
        (
            "crlf",
            repeat_to(
                "line one alpha\r\n    indented beta gamma\r\n\r\n", 48000
            )
            .replace("\r\n", "\r\n"),
            8000,
            4096,
            16,
            False,
            True,
        ),
        (
            "blank_indented_lines",
            repeat_to("alpha line\n   \nbeta line\n\t\n", 48000),
            8000,
            4096,
            16,
            False,
            True,
        ),
        (
            "triple_newlines",
            repeat_to(
                "paragraph one alpha beta\n\n\nparagraph two gamma delta\n\n\n",
                48000,
            ),
            8000,
            4096,
            16,
            False,
            True,
        ),
        (
            "single_line_prose",
            "lorem ipsum dolor sit amet consectetur adipiscing elit " * 1000,
            8000,
            4096,
            16,
            False,
            True,
        ),
        (
            "single_line_minified_json",
            json_minified,
            8000,
            4096,
            16,
            True,
            False,
        ),
        ("pure_alpha_100k", "a" * 100000, 8000, 4096, 16, True, False),
        ("pure_digits_120k", "123456" * 20000, 8000, 4096, 16, True, False),
        (
            "cjk_no_whitespace",
            repeat_to("深度学习模型长文本分词必须保持逐位完全一致的结果。", 48000),
            8000,
            4096,
            16,
            True,
            False,
        ),
        (
            "cjk_with_newlines",
            repeat_to("深度学习模型\n需要保持分词一致\n", 48000),
            8000,
            4096,
            16,
            False,
            True,
        ),
        (
            "emoji_combining",
            repeat_to(
                "👨‍👩‍👧‍👦 e\u0301 café 🏳️‍🌈\u200d 👍🏽 中文组合\n",
                48000,
            ),
            8000,
            4096,
            16,
            False,
            True,
        ),
        (
            "mixed_scripts",
            repeat_to(
                "English text 中文内容 e\u0301 emoji 👩‍💻 and 1234567890 next\n",
                48000,
            ),
            8000,
            4096,
            16,
            False,
            True,
        ),
        (
            "json_pretty",
            json_pretty,
            8000,
            4096,
            16,
            False,
            True,
        ),
        (
            "tabs_trailing_spaces",
            repeat_to("alpha\tbeta   \n    gamma delta   \n", 48000),
            8000,
            4096,
            16,
            False,
            True,
        ),
        (
            "punct_runs",
            repeat_to("!!!???...---___*** /\\|[]{}()<> \n", 48000),
            8000,
            4096,
            16,
            False,
            True,
        ),
        (
            "numeric_runs",
            repeat_to("abc1234567890def 9876543210 xyz\n12345678901234567890\n", 48000),
            8000,
            4096,
            16,
            False,
            True,
        ),
        (
            "mock_added_token",
            repeat_to(
                f"before {two_token} middle {two_token} after {two_token}\n"
                "    indented alpha beta\n",
                48000,
            ),
            8000,
            4096,
            16,
            False,
            True,
        ),
        (
            "crlf_blank_indented",
            repeat_to("alpha\r\n   \r\nbeta gamma\r\n", 48000),
            8000,
            4096,
            16,
            False,
            True,
        ),
        (
            "multi_spaces",
            repeat_to("word  word   next alpha beta  gamma\n", 48000),
            8000,
            4096,
            16,
            False,
            True,
        ),
        (
            "short_below_min",
            "alpha beta\n" * 20,
            8000,
            4096,
            16,
            True,
            False,
        ),
        (
            "max_chunks_one",
            repeat_to("alpha beta\ngamma delta\n", 48000),
            8000,
            4096,
            1,
            True,
            False,
        ),
        (
            "max_chunks_two",
            repeat_to("alpha beta\ngamma delta\n", 48000),
            8000,
            4096,
            2,
            False,
            True,
        ),
        (
            "backward_only_newlines_capped",
            backward_only_text,
            8000,
            4096,
            4,
            False,
            True,
        ),
        (
            "chunk_chars_floor",
            repeat_to("alpha beta gamma delta epsilon\n", 48000),
            8000,
            1,
            8,
            False,
            True,
        ),
        (
            "single_line_space_alpha",
            "alpha beta gamma delta epsilon zeta eta theta " * 1000,
            8000,
            4096,
            8,
            False,
            True,
        ),
        (
            "no_space_no_newline_punct",
            "!!!???...---___***" * 3000,
            8000,
            4096,
            16,
            True,
            False,
        ),
        (
            "random_mixed_long",
            repeat_to(
                "Café naïve e\u0301 中文 1234567890 ABCdef\n"
                "    tab\tseparated   trailing   \n\n\n",
                48000,
            ),
            8000,
            4096,
            16,
            False,
            True,
        ),
        (
            "crlf_only",
            repeat_to("alpha beta gamma\r\ndelta epsilon zeta\r\n", 48000),
            8000,
            4096,
            16,
            False,
            True,
        ),
        (
            "zero_width_and_marks",
            repeat_to(
                "a\u0308\u0301 👩\u200d💻 🇨🇳 中文\u0301 combined\n", 48000
            ),
            8000,
            4096,
            16,
            False,
            True,
        ),
    ]
    check(len(cases) >= 20, "fewer than 20 splitter cases")
    for name, text, min_chars, chunk_chars, max_chunks, unsplit, multi in cases:
        chunks = split_chunks(text, min_chars, chunk_chars, max_chunks)
        check("".join(chunks) == text, f"{name}: concat invariant broken")
        check(all(len(c) > 0 for c in chunks), f"{name}: empty chunk emitted")
        check(
            len(chunks) <= max(1, max_chunks),
            f"{name}: chunk count {len(chunks)} exceeds max_chunks={max_chunks}",
        )
        if name == "backward_only_newlines_capped":
            check(
                len(chunks) == 4,
                f"{name}: expected 4 chunks, got {len(chunks)}",
            )
        if unsplit:
            check(chunks == [text], f"{name}: expected single unsplit chunk")
        if multi:
            check(len(chunks) > 1, f"{name}: expected multiple chunks")
        offsets: list[int] = []
        cum = 0
        for chunk in chunks[:-1]:
            cum += len(chunk)
            offsets.append(cum)
        for pos in offsets:
            check(0 < pos < len(text), f"{name}: invalid cut offset {pos}")
            check(
                not (text[pos - 1] == "\r" and text[pos] == "\n"),
                f"{name}: cut between \\r and \\n at {pos}",
            )
            check(
                not (text[pos - 1] == "\n" and text[pos] == "\n"),
                f"{name}: cut between \\n and \\n at {pos}",
            )
            primary = text[pos - 1] == "\n" and text[pos] not in ("\r", "\n")
            secondary = (
                text[pos] == " "
                and pos + 1 < len(text)
                and text[pos - 1].isascii()
                and text[pos - 1].isalpha()
                and text[pos + 1].isascii()
                and text[pos + 1].isalpha()
            )
            check(primary or secondary, f"{name}: unsafe cut at {pos}")
            check(
                not (text[pos - 1].isdigit() and text[pos].isdigit()),
                f"{name}: cut inside digit run at {pos}",
            )
            check(
                not (
                    text[pos - 1] in string.punctuation
                    and text[pos] in string.punctuation
                ),
                f"{name}: cut inside punctuation run at {pos}",
            )
        if two_token in text:
            start = 0
            while True:
                idx = text.find(two_token, start)
                if idx == -1:
                    break
                end = idx + len(two_token)
                for pos in offsets:
                    check(
                        not (idx < pos < end),
                        f"{name}: cut inside added token at {pos}",
                    )
                start = idx + 1

    # ---- Helper unit tests: parallel encode wrappers ----------------------
    class _FlatBackend:
        def __init__(self):
            self.calls = []

        def encode_batch_fast(self, texts, add_special_tokens=False):
            self.calls.append(list(texts))
            return [
                types.SimpleNamespace(ids=[ord(c) + 1 for c in text])
                for text in texts
            ]

    long_text = repeat_to("alpha beta gamma\n", 24000)
    fb = _FlatBackend()
    parallel_ids = ns["_parallel_encode_text"](fb, long_text, 8000, 4096, 8)
    check(parallel_ids is not None, "_parallel_encode_text returned None")
    check(
        parallel_ids == [ord(c) + 1 for c in long_text],
        "_parallel_encode_text flattened ids mismatch",
    )
    check(len(fb.calls) == 1, "_parallel_encode_text did not batch once")
    check(len(fb.calls[0]) > 1, "_parallel_encode_text did not send multiple chunks")
    fb_short = _FlatBackend()
    check(
        ns["_parallel_encode_text"](fb_short, "short", 8000, 4096, 8) is None,
        "_parallel_encode_text did not skip short text",
    )
    check(not fb_short.calls, "_parallel_encode_text called backend for short text")

    plain = _FlatBackend()
    regions = ["short", long_text, "tail"]
    region_ids = ns["_parallel_encode_regions"](plain, regions, 8000, 4096, 8)
    check(len(region_ids) == 3, "_parallel_encode_regions wrong region count")
    check(
        region_ids
        == [[ord(c) + 1 for c in region] for region in regions],
        "_parallel_encode_regions reassembly mismatch",
    )
    check(len(plain.calls) == 1, "_parallel_encode_regions did not batch once")
    check(
        len(plain.calls[0]) > len(regions),
        "_parallel_encode_regions did not expand large region into chunks",
    )

    class _TruncObj:
        truncation_side = "left"

    ids = [1, 2, 3, 4, 5]
    check(
        ns["_apply_truncation"](
            ids, _TruncObj(), {"truncation": True, "max_length": 2}
        )
        == [4, 5],
        "_apply_truncation left mismatch",
    )

    class _TruncRight:
        truncation_side = "right"

    check(
        ns["_apply_truncation"](
            ids, _TruncRight(), {"truncation": True, "max_length": 2}
        )
        == [1, 2],
        "_apply_truncation right mismatch",
    )
    check(
        ns["_apply_truncation"](ids, _TruncRight(), {}) == ids,
        "_apply_truncation changed ids without truncation",
    )
    resolve_trunc = ns["_resolve_truncation"]
    for trunc_val in (
        None,
        False,
        "do_not_truncate",
        _StrTruncation.DO_NOT_TRUNCATE,
    ):
        check(
            resolve_trunc(_TruncRight(), {"truncation": trunc_val, "max_length": 2})
            == (False, None),
            f"do-not-truncate value not normalized: {trunc_val!r}",
        )
        check(
            ns["_apply_truncation"](
                ids,
                _TruncRight(),
                {"truncation": trunc_val, "max_length": 2},
            )
            == ids,
            f"do-not-truncate value truncated ids: {trunc_val!r}",
        )
    for trunc_val in (True, "longest_first", "only_first", _StrTruncation.LONGEST_FIRST):
        check(
            resolve_trunc(_TruncRight(), {"truncation": trunc_val, "max_length": 2})
            == (True, 2),
            f"valid truncation value rejected: {trunc_val!r}",
        )
    check(
        resolve_trunc(
            types.SimpleNamespace(model_max_length=64),
            {"truncation": True, "max_length": None},
        )
        == (True, 64),
        "max_length=None did not resolve model_max_length",
    )
    check(
        resolve_trunc(
            types.SimpleNamespace(model_max_length=10**12),
            {"truncation": True},
        )
        is None,
        "insane model_max_length accepted",
    )
    check(
        resolve_trunc(_TruncRight(), {"truncation": True, "max_length": 0})
        == (True, 0),
        "max_length=0 rejected",
    )
    for bad_kwargs in (
        {"truncation": True, "max_length": -1},
        {"truncation": True, "max_length": True},
        {"truncation": True, "max_length": "16"},
        {"truncation": "only_second", "max_length": 16},
        {"truncation": "bogus", "max_length": 16},
    ):
        check(
            resolve_trunc(_TruncRight(), bad_kwargs) is None,
            f"invalid truncation args did not fail closed: {bad_kwargs!r}",
        )
        check(
            ns["_apply_truncation"](ids, _TruncRight(), bad_kwargs) == ids,
            f"_apply_truncation silently truncated invalid args: {bad_kwargs!r}",
        )
    check(
        ns["_apply_truncation"](
            ids,
            types.SimpleNamespace(truncation_side="right", model_max_length=3),
            {"truncation": True, "max_length": None},
        )
        == [1, 2, 3],
        "_apply_truncation model_max_length right mismatch",
    )
    check(
        ns["_apply_truncation"](
            ids,
            types.SimpleNamespace(truncation_side="left", model_max_length=3),
            {"truncation": True, "max_length": None},
        )
        == [3, 4, 5],
        "_apply_truncation model_max_length left mismatch",
    )
    check(
        ns["_apply_truncation"](
            ids, _TruncRight(), {"truncation": True, "max_length": 0}
        )
        == [],
        "_apply_truncation max_length=0 right not empty",
    )
    check(
        ns["_apply_truncation"](
            ids, _TruncObj(), {"truncation": True, "max_length": 0}
        )
        == [],
        "_apply_truncation max_length=0 left not empty",
    )

    # ---- End-to-end mocked _DeepseekV41Tokenizer --------------------------
    mod, wrapped, backend, base, stub_plain_cls = _load_mocked_wrapped(patched_text)
    check(
        hasattr(wrapped, "apply_chat_template") and hasattr(wrapped, "encode"),
        "mock wrapper unavailable",
    )
    e2e_env = {
        "VLLM_DSV41_FAST_TOKENIZE": "1",
        "VLLM_DSV41_FAST_TOKENIZE_MIN_CHARS": "8000",
        "VLLM_DSV41_FAST_TOKENIZE_CHUNK_CHARS": "4096",
        "VLLM_DSV41_FAST_TOKENIZE_MAX_CHUNKS": "8",
    }
    with _temp_env(**e2e_env):
        # Path A: nonce not in prompt, no truncation, left/right truncation.
        path_a_content = repeat_to(
            "Path A user content line alpha beta gamma\n    indented continuation\n",
            24000,
        )
        path_a_messages = [{"role": "user", "content": path_a_content}]
        with _temp_env(VLLM_DSV41_FAST_TOKENIZE="0"):
            stock_a = wrapped.apply_chat_template(
                path_a_messages, tokenize=True
            )
        before_batches = len(backend.batch_calls)
        before_super = len(base.super_encode_calls)
        fast_a = wrapped.apply_chat_template(path_a_messages, tokenize=True)
        check(fast_a == stock_a, "Path A ids differ from stock")
        check(
            len(backend.batch_calls) > before_batches,
            "Path A did not call encode_batch_fast",
        )
        check(
            len(backend.batch_calls[-1]) > 1,
            "Path A did not pass multiple chunks",
        )
        check(
            len(base.super_encode_calls) == before_super,
            "Path A unexpectedly called stock super().encode",
        )

        for side in ("right", "left"):
            wrapped.truncation_side = side
            extra = {"truncation": True, "max_length": 4000}
            with _temp_env(VLLM_DSV41_FAST_TOKENIZE="0"):
                stock_t = wrapped.apply_chat_template(
                    path_a_messages, tokenize=True, **extra
                )
            before_batches = len(backend.batch_calls)
            fast_t = wrapped.apply_chat_template(
                path_a_messages, tokenize=True, **extra
            )
            check(
                fast_t == stock_t,
                f"Path A {side} truncation ids differ from stock",
            )
            check(
                len(fast_t) == 4000,
                f"Path A {side} truncation length mismatch",
            )
            check(
                len(backend.batch_calls) > before_batches
                and len(backend.batch_calls[-1]) > 1,
                f"Path A {side} truncation did not batch fast",
            )
        wrapped.truncation_side = "right"

        # Path B: nonce in prompt (escaped special tokens) with large region.
        path_b_content = (
            "Before escaped tokens. "
            + ("user text segment " * 900)
            + " <｜end▁of▁sentence｜> <｜User｜> <｜DSML｜> "
            + ("更多用户内容 " * 900)
            + "\n"
        )
        path_b_messages = [{"role": "user", "content": path_b_content}]
        with _temp_env(VLLM_DSV41_FAST_TOKENIZE="0"):
            stock_b = wrapped.apply_chat_template(
                path_b_messages, tokenize=True
            )
        plain_instances = stub_plain_cls.instances
        check(bool(plain_instances), "plain_tokenizer() was not constructed")
        plain_tok = plain_instances[-1]
        stock_plain_call = list(plain_tok.batch_calls[-1])
        fast_b = wrapped.apply_chat_template(path_b_messages, tokenize=True)
        check(fast_b == stock_b, "Path B ids differ from stock")
        fast_plain_call = list(plain_tok.batch_calls[-1])
        check(
            len(fast_plain_call) > len(stock_plain_call),
            "Path B did not flatten large region into more chunks",
        )
        # Path B left/right truncation also matches stock.
        for side in ("right", "left"):
            wrapped.truncation_side = side
            extra = {"truncation": True, "max_length": 3500}
            with _temp_env(VLLM_DSV41_FAST_TOKENIZE="0"):
                stock_bt = wrapped.apply_chat_template(
                    path_b_messages, tokenize=True, **extra
                )
            fast_bt = wrapped.apply_chat_template(
                path_b_messages, tokenize=True, **extra
            )
            check(
                fast_bt == stock_bt,
                f"Path B {side} truncation ids differ from stock",
            )
        wrapped.truncation_side = "right"

        # Path C: direct encode(add_special_tokens=False).
        long_direct = repeat_to(
            "Direct encode alpha beta gamma\n    indented delta epsilon\n",
            30000,
        )
        with _temp_env(VLLM_DSV41_FAST_TOKENIZE="0"):
            stock_c = wrapped.encode(long_direct, add_special_tokens=False)
        before_batches = len(backend.batch_calls)
        fast_c = wrapped.encode(long_direct, add_special_tokens=False)
        check(fast_c == stock_c, "Path C direct encode ids differ from stock")
        check(
            len(backend.batch_calls) > before_batches,
            "Path C did not call encode_batch_fast",
        )
        check(
            len(backend.batch_calls[-1]) > 1,
            "Path C did not pass multiple chunks",
        )

        # Path C fail-closed cases.
        before_batches = len(backend.batch_calls)
        before_super = len(base.super_encode_calls)
        wrapped.encode(long_direct, add_special_tokens=True)
        check(
            len(backend.batch_calls) == before_batches,
            "Path C accelerated add_special_tokens=True",
        )
        check(
            len(base.super_encode_calls) > before_super,
            "Path C add_special_tokens=True did not fall back to stock",
        )
        before_batches = len(backend.batch_calls)
        before_super = len(base.super_encode_calls)
        wrapped.encode(
            long_direct, add_special_tokens=False, return_tensors="pt"
        )
        check(
            len(backend.batch_calls) == before_batches,
            "Path C accelerated unsupported return_tensors kwarg",
        )
        check(
            len(base.super_encode_calls) > before_super,
            "Path C unsupported kwarg did not fall back to stock",
        )
        before_batches = len(backend.batch_calls)
        before_super = len(base.super_encode_calls)
        with _temp_env(VLLM_DSV41_FAST_TOKENIZE="0"):
            stock_c2 = wrapped.encode(long_direct, add_special_tokens=False)
        check(stock_c2 == stock_c, "Path C disabled output differs from stock")
        check(
            len(backend.batch_calls) == before_batches,
            "Path C fast backend called while VLLM_DSV41_FAST_TOKENIZE=0",
        )
        check(
            len(base.super_encode_calls) > before_super,
            "Path C disabled did not fall back to stock",
        )
        before_batches = len(backend.batch_calls)
        before_super = len(base.super_encode_calls)
        wrapped.encode("short text", add_special_tokens=False)
        check(
            len(backend.batch_calls) == before_batches,
            "Path C accelerated text shorter than MIN_CHARS",
        )
        check(
            len(base.super_encode_calls) > before_super,
            "Path C short text did not fall back to stock",
        )

        # ---- v0.9.2 P0-2/P1-5/P2-2 regressions -------------------------
        # do_not_truncate (plain string and str-enum) must never truncate.
        for trunc_val, label in (
            ("do_not_truncate", "str"),
            (_StrTruncation.DO_NOT_TRUNCATE, "enum"),
        ):
            extra = {"truncation": trunc_val, "max_length": 16}
            with _temp_env(VLLM_DSV41_FAST_TOKENIZE="0"):
                stock_a_dn = wrapped.apply_chat_template(
                    path_a_messages, tokenize=True, **extra
                )
            before_batches = len(backend.batch_calls)
            before_super = len(base.super_encode_calls)
            fast_a_dn = wrapped.apply_chat_template(
                path_a_messages, tokenize=True, **extra
            )
            check(
                fast_a_dn == stock_a_dn,
                f"Path A {label} do_not_truncate ids differ from stock",
            )
            check(
                len(fast_a_dn) > 16,
                f"Path A {label} do_not_truncate truncated ids",
            )
            check(
                len(backend.batch_calls) > before_batches,
                f"Path A {label} do_not_truncate did not batch fast",
            )
            check(
                len(base.super_encode_calls) == before_super,
                f"Path A {label} do_not_truncate fell back to stock",
            )

            with _temp_env(VLLM_DSV41_FAST_TOKENIZE="0"):
                stock_c_dn = wrapped.encode(
                    long_direct, add_special_tokens=False, **extra
                )
            before_batches = len(backend.batch_calls)
            before_super = len(base.super_encode_calls)
            fast_c_dn = wrapped.encode(
                long_direct, add_special_tokens=False, **extra
            )
            check(
                fast_c_dn == stock_c_dn,
                f"Path C {label} do_not_truncate ids differ from stock",
            )
            check(
                len(fast_c_dn) > 16,
                f"Path C {label} do_not_truncate truncated ids",
            )
            check(
                len(backend.batch_calls) > before_batches,
                f"Path C {label} do_not_truncate did not batch fast",
            )
            check(
                len(base.super_encode_calls) == before_super,
                f"Path C {label} do_not_truncate fell back to stock",
            )

        # Path B do_not_truncate must match untruncated Path B output.
        path_b_full = wrapped.apply_chat_template(path_b_messages, tokenize=True)
        path_b_dn = wrapped.apply_chat_template(
            path_b_messages,
            tokenize=True,
            truncation="do_not_truncate",
            max_length=16,
        )
        check(
            path_b_dn == path_b_full,
            "Path B do_not_truncate truncated ids",
        )
        check(len(path_b_dn) > 16, "Path B do_not_truncate truncated length")

        # truncation=True with max_length=None uses model_max_length.
        saved_mml = getattr(wrapped, "model_max_length", _MISSING)
        wrapped.model_max_length = 64
        try:
            for side in ("right", "left"):
                wrapped.truncation_side = side
                extra = {"truncation": True}
                with _temp_env(VLLM_DSV41_FAST_TOKENIZE="0"):
                    stock_a_mml = wrapped.apply_chat_template(
                        path_a_messages, tokenize=True, **extra
                    )
                before_batches = len(backend.batch_calls)
                before_super = len(base.super_encode_calls)
                fast_a_mml = wrapped.apply_chat_template(
                    path_a_messages, tokenize=True, **extra
                )
                check(
                    fast_a_mml == stock_a_mml,
                    f"Path A {side} model_max_length ids differ from stock",
                )
                check(
                    len(fast_a_mml) == 64,
                    f"Path A {side} model_max_length length mismatch",
                )
                check(
                    len(backend.batch_calls) > before_batches
                    and len(backend.batch_calls[-1]) > 1,
                    f"Path A {side} model_max_length did not batch fast",
                )
                check(
                    len(base.super_encode_calls) == before_super,
                    f"Path A {side} model_max_length fell back to stock",
                )

                with _temp_env(VLLM_DSV41_FAST_TOKENIZE="0"):
                    stock_c_mml = wrapped.encode(
                        long_direct, add_special_tokens=False, **extra
                    )
                before_batches = len(backend.batch_calls)
                before_super = len(base.super_encode_calls)
                fast_c_mml = wrapped.encode(
                    long_direct, add_special_tokens=False, **extra
                )
                check(
                    fast_c_mml == stock_c_mml,
                    f"Path C {side} model_max_length ids differ from stock",
                )
                check(
                    len(fast_c_mml) == 64,
                    f"Path C {side} model_max_length length mismatch",
                )
                check(
                    len(backend.batch_calls) > before_batches,
                    f"Path C {side} model_max_length did not batch fast",
                )
                check(
                    len(base.super_encode_calls) == before_super,
                    f"Path C {side} model_max_length fell back to stock",
                )

            wrapped.truncation_side = "right"
            path_b_mml = wrapped.apply_chat_template(
                path_b_messages, tokenize=True, truncation=True
            )
            check(
                path_b_mml == path_b_full[:64],
                "Path B model_max_length right truncation mismatch",
            )
            wrapped.truncation_side = "left"
            path_b_mml_left = wrapped.apply_chat_template(
                path_b_messages, tokenize=True, truncation=True
            )
            check(
                path_b_mml_left == path_b_full[-64:],
                "Path B model_max_length left truncation mismatch",
            )
            wrapped.truncation_side = "right"
        finally:
            wrapped.truncation_side = "right"
            if saved_mml is _MISSING:
                try:
                    delattr(wrapped, "model_max_length")
                except Exception:
                    pass
            else:
                wrapped.model_max_length = saved_mml

        # max_length=0 must produce an empty token list on all paths.
        zero_extra = {"truncation": True, "max_length": 0}
        with _temp_env(VLLM_DSV41_FAST_TOKENIZE="0"):
            stock_a_zero = wrapped.apply_chat_template(
                path_a_messages, tokenize=True, **zero_extra
            )
        before_batches = len(backend.batch_calls)
        before_super = len(base.super_encode_calls)
        fast_a_zero = wrapped.apply_chat_template(
            path_a_messages, tokenize=True, **zero_extra
        )
        check(fast_a_zero == [], "Path A max_length=0 not empty")
        check(fast_a_zero == stock_a_zero, "Path A max_length=0 differs from stock")
        check(
            len(backend.batch_calls) > before_batches,
            "Path A max_length=0 did not batch fast",
        )
        check(
            len(base.super_encode_calls) == before_super,
            "Path A max_length=0 fell back to stock",
        )

        with _temp_env(VLLM_DSV41_FAST_TOKENIZE="0"):
            stock_c_zero = wrapped.encode(
                long_direct, add_special_tokens=False, **zero_extra
            )
        before_batches = len(backend.batch_calls)
        before_super = len(base.super_encode_calls)
        fast_c_zero = wrapped.encode(
            long_direct, add_special_tokens=False, **zero_extra
        )
        check(fast_c_zero == [], "Path C max_length=0 not empty")
        check(fast_c_zero == stock_c_zero, "Path C max_length=0 differs from stock")
        check(
            len(backend.batch_calls) > before_batches,
            "Path C max_length=0 did not batch fast",
        )
        check(
            len(base.super_encode_calls) == before_super,
            "Path C max_length=0 fell back to stock",
        )

        path_b_zero = wrapped.apply_chat_template(
            path_b_messages, tokenize=True, **zero_extra
        )
        check(path_b_zero == [], "Path B max_length=0 not empty")

        # Invalid truncation args must fail closed to super().encode.
        bad_trunc_cases = (
            {"truncation": True, "max_length": -1},
            {"truncation": True, "max_length": True},
            {"truncation": True, "max_length": "16"},
            {"truncation": "only_second", "max_length": 16},
            {"truncation": "bogus", "max_length": 16},
        )
        for bad in bad_trunc_cases:
            before_batches = len(backend.batch_calls)
            before_super = len(base.super_encode_calls)
            raised = False
            try:
                wrapped.encode(long_direct, add_special_tokens=False, **bad)
            except ValueError:
                raised = True
            check(
                raised,
                f"Path C invalid truncation did not raise via stock: {bad!r}",
            )
            check(
                len(backend.batch_calls) == before_batches,
                f"Path C accelerated invalid truncation: {bad!r}",
            )
            check(
                len(base.super_encode_calls) == before_super + 1,
                f"Path C invalid truncation did not call super().encode: {bad!r}",
            )

            before_batches = len(backend.batch_calls)
            before_super = len(base.super_encode_calls)
            raised = False
            try:
                wrapped.apply_chat_template(path_a_messages, tokenize=True, **bad)
            except ValueError:
                raised = True
            check(
                raised,
                f"Path A invalid truncation did not raise via stock: {bad!r}",
            )
            check(
                len(backend.batch_calls) == before_batches,
                f"Path A accelerated invalid truncation: {bad!r}",
            )
            check(
                len(base.super_encode_calls) == before_super + 1,
                f"Path A invalid truncation did not call super().encode: {bad!r}",
            )

        # Extra unused template kwargs (filtered out before tokenizer_kwargs)
        # must NOT disable the Path A fast path.
        for extra in (
            {"padding": True},
            {"return_tensors": "pt"},
            {"return_offsets_mapping": True},
            {"return_dict": False},
            {"chat_template": "custom"},
        ):
            with _temp_env(VLLM_DSV41_FAST_TOKENIZE="0"):
                stock_a_extra = wrapped.apply_chat_template(
                    path_a_messages, tokenize=True, **extra
                )
            before_batches = len(backend.batch_calls)
            before_super = len(base.super_encode_calls)
            fast_a_extra = wrapped.apply_chat_template(
                path_a_messages, tokenize=True, **extra
            )
            check(
                fast_a_extra == stock_a_extra,
                f"Path A extra template kwargs {extra!r} ids differ from stock",
            )
            check(
                len(backend.batch_calls) > before_batches,
                f"Path A did not accelerate extra template kwargs {extra!r}",
            )
            check(
                len(base.super_encode_calls) == before_super,
                f"Path A extra template kwargs {extra!r} fell back to stock",
            )

        # Path A fallback scans _split_safe_chunks at most once (P2-2).
        orig_split = mod._split_safe_chunks
        split_calls: list[tuple] = []

        def counting_split(*args, **kwargs):
            split_calls.append((args, kwargs))
            return orig_split(*args, **kwargs)

        mod._split_safe_chunks = counting_split
        try:
            with _temp_env(VLLM_DSV41_FAST_TOKENIZE_MAX_CHUNKS="1"):
                before_super = len(base.super_encode_calls)
                out_a_fallback = wrapped.apply_chat_template(
                    path_a_messages, tokenize=True
                )
            check(
                out_a_fallback == stock_a,
                "Path A fallback single-scan ids differ from stock",
            )
            check(
                len(split_calls) == 1,
                "Path A fallback scanned _split_safe_chunks "
                f"{len(split_calls)} times instead of once",
            )
            check(
                len(base.super_encode_calls) == before_super + 1,
                "Path A fallback single-scan did not call super().encode",
            )
        finally:
            mod._split_safe_chunks = orig_split

        # Instance-level and backend split_special_tokens guards (P1-5).
        wrapped.split_special_tokens = True
        try:
            before_batches = len(backend.batch_calls)
            before_super = len(base.super_encode_calls)
            out_a_split = wrapped.apply_chat_template(
                path_a_messages, tokenize=True
            )
            check(
                out_a_split == stock_a,
                "Path A instance split_special_tokens output differs from stock",
            )
            check(
                len(backend.batch_calls) == before_batches,
                "Path A accelerated with instance split_special_tokens=True",
            )
            check(
                len(base.super_encode_calls) == before_super + 1,
                "Path A instance split_special_tokens did not call super().encode",
            )
            before_batches = len(backend.batch_calls)
            before_super = len(base.super_encode_calls)
            out_c_split = wrapped.encode(
                long_direct,
                add_special_tokens=False,
                split_special_tokens=False,
            )
            check(
                out_c_split == stock_c,
                "Path C instance split_special_tokens output differs from stock",
            )
            check(
                len(backend.batch_calls) == before_batches,
                "Path C accelerated with instance split_special_tokens=True",
            )
            check(
                len(base.super_encode_calls) == before_super + 1,
                "Path C instance split_special_tokens did not call super().encode",
            )
        finally:
            wrapped.split_special_tokens = False

        backend.encode_special_tokens = True
        try:
            before_batches = len(backend.batch_calls)
            before_super = len(base.super_encode_calls)
            out_a_es = wrapped.apply_chat_template(
                path_a_messages, tokenize=True
            )
            check(
                out_a_es == stock_a,
                "Path A backend encode_special_tokens output differs from stock",
            )
            check(
                len(backend.batch_calls) == before_batches,
                "Path A accelerated with backend encode_special_tokens=True",
            )
            check(
                len(base.super_encode_calls) == before_super + 1,
                "Path A backend encode_special_tokens did not call super().encode",
            )
            before_batches = len(backend.batch_calls)
            before_super = len(base.super_encode_calls)
            out_c_es = wrapped.encode(
                long_direct,
                add_special_tokens=False,
                split_special_tokens=False,
            )
            check(
                out_c_es == stock_c,
                "Path C backend encode_special_tokens output differs from stock",
            )
            check(
                len(backend.batch_calls) == before_batches,
                "Path C accelerated with backend encode_special_tokens=True",
            )
            check(
                len(base.super_encode_calls) == before_super + 1,
                "Path C backend encode_special_tokens did not call super().encode",
            )
        finally:
            backend.encode_special_tokens = False

    # Path A guard stays fail-closed if an unsupported key reaches
    # tokenizer_kwargs (probe a temporary copy with padding unfiltered).
    probe_text = patched_text.replace(
        'for key in ("truncation", "max_length")',
        'for key in ("truncation", "max_length", "padding")',
        1,
    )
    check(
        probe_text != patched_text,
        "failed to build tokenizer_kwargs guard probe",
    )
    probe_mod, probe_wrapped, probe_backend, probe_base, _ = (
        _load_mocked_wrapped(probe_text)
    )
    with _temp_env(**e2e_env):
        probe_messages = [
            {
                "role": "user",
                "content": repeat_to(
                    "probe alpha beta gamma\n    indented delta\n", 24000
                ),
            }
        ]
        before_batches = len(probe_backend.batch_calls)
        before_super = len(probe_base.super_encode_calls)
        probe_wrapped.apply_chat_template(
            probe_messages, tokenize=True, padding=True
        )
        check(
            len(probe_backend.batch_calls) == before_batches,
            "Path A accelerated unsupported tokenizer_kwargs key",
        )
        check(
            len(probe_base.super_encode_calls) == before_super + 1,
            "Path A unsupported tokenizer_kwargs key did not fail closed",
        )

    print(f"{TAG}: cpu-selftest passed ({check.count}/{check.count} checks)")
    return 0


# ---------------------------------------------------------------------------
# Synthetic module loader for the mocked end-to-end test
# ---------------------------------------------------------------------------
class _FakeEncoding:
    def __init__(self, ids: list[int]):
        self.ids = ids


class _FakeBackend:
    def __init__(self, added_vocab: dict[str, int], spec: dict[str, Any]):
        self.added_vocab = dict(added_vocab)
        self._spec_text = json.dumps(spec)
        self.truncation = None
        self.padding = None
        self.encode_special_tokens = False
        self.batch_calls: list[list[str]] = []

    def to_str(self) -> str:
        return self._spec_text

    def _encode(self, text: str) -> list[int]:
        tokens = sorted(self.added_vocab, key=len, reverse=True)
        ids: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            hit = None
            for token in tokens:
                if token and text.startswith(token, i):
                    hit = token
                    break
            if hit is not None:
                ids.append(self.added_vocab[hit])
                i += len(hit)
            else:
                ids.append(ord(text[i]) + 1)
                i += 1
        return ids

    def encode_batch_fast(self, texts, add_special_tokens=False):
        self.batch_calls.append(list(texts))
        return [_FakeEncoding(self._encode(text)) for text in texts]


class _FakeBaseTokenizer:
    def __init__(self, backend: _FakeBackend, added_vocab: dict[str, int]):
        self._tokenizer = backend
        self._added_vocab = dict(added_vocab)
        self.truncation_side = "right"
        self.model_max_length = 131072
        self.split_special_tokens = False
        self.super_encode_calls: list[tuple[str, tuple, dict]] = []

    def get_added_vocab(self) -> dict[str, int]:
        return dict(self._added_vocab)

    def encode(self, text="", *args, **kwargs):
        self.super_encode_calls.append((text, args, dict(kwargs)))
        trunc = kwargs.get("truncation", False)
        if hasattr(trunc, "value") and isinstance(trunc.value, str):
            trunc = trunc.value
        max_length = kwargs.get("max_length")
        if trunc in (None, False, "do_not_truncate"):
            pass
        else:
            if trunc not in (True, "longest_first", "only_first"):
                raise ValueError(f"unsupported truncation strategy: {trunc!r}")
            if max_length is None:
                ml = getattr(self, "model_max_length", None)
                if (
                    isinstance(ml, int)
                    and not isinstance(ml, bool)
                    and 0 <= ml < 10**12
                ):
                    max_length = ml
            elif (
                not isinstance(max_length, int)
                or isinstance(max_length, bool)
                or max_length < 0
            ):
                raise ValueError(f"invalid max_length: {max_length!r}")
        ids = self._tokenizer._encode(text)
        if (
            trunc not in (None, False, "do_not_truncate")
            and max_length is not None
        ):
            if getattr(self, "truncation_side", "right") == "left":
                ids = ids[max(len(ids) - max_length, 0) :]
            else:
                ids = ids[:max_length]
        return ids


def _load_mocked_wrapped(patched_text: str):
    saved: dict[str, Any] = {}

    def put(name: str, module: types.ModuleType) -> None:
        if name not in saved:
            saved[name] = sys.modules.get(name, _MISSING)
        sys.modules[name] = module

    class StubPlainTokenizer:
        instances: list = []

        def __init__(self, spec: dict[str, Any]):
            self.spec = spec
            self.truncation = spec.get("truncation")
            self.padding = spec.get("padding")
            self.batch_calls: list[list[str]] = []

        def encode_batch_fast(self, texts, add_special_tokens=False):
            self.batch_calls.append(list(texts))
            return [_FakeEncoding([ord(c) + 1 for c in t]) for t in texts]

    class StubTokenizerFactory:
        @staticmethod
        def from_str(spec_str: str):
            instance = StubPlainTokenizer(json.loads(spec_str))
            StubPlainTokenizer.instances.append(instance)
            return instance

    def stub_encode_messages(
        conversation,
        thinking_mode="thinking",
        drop_thinking=True,
        reasoning_effort="high",
        image_order=None,
        add_generation_prompt=True,
        continue_final_message=False,
    ):
        parts: list[str] = []
        for message in conversation:
            content = message.get("content")
            if content is None:
                content = ""
            if message.get("role") == "assistant" and message.get("reasoning_content"):
                content = str(message["reasoning_content"]) + " " + str(content)
            parts.append("<｜User｜>")
            parts.append(str(content))
            for key in ("tool_calls", "tools", "updated_tools", "response_format"):
                if key in message:
                    parts.append(
                        json.dumps(message[key], ensure_ascii=False, sort_keys=True)
                    )
            parts.append("<｜Assistant｜>")
        return "\n".join(parts)

    def stub_parse_tool_call_arguments(arguments):
        return arguments

    try:
        regex_mod = types.ModuleType("regex")
        regex_mod.__dict__.update(re.__dict__)
        put("regex", regex_mod)

        tokenizers_mod = types.ModuleType("tokenizers")
        tokenizers_mod.Tokenizer = StubTokenizerFactory
        put("tokenizers", tokenizers_mod)

        transformers_mod = types.ModuleType("transformers")
        transformers_mod.TokenizersBackend = object
        put("transformers", transformers_mod)

        vllm_mod = types.ModuleType("vllm")
        vllm_mod.__path__ = []
        put("vllm", vllm_mod)
        renderers_mod = types.ModuleType("vllm.renderers")
        renderers_mod.__path__ = []
        put("vllm.renderers", renderers_mod)
        chat_utils_mod = types.ModuleType("vllm.renderers.chat_utils")
        chat_utils_mod.ChatCompletionMessageParam = dict
        put("vllm.renderers.chat_utils", chat_utils_mod)

        pkg = types.ModuleType("_v091_synthetic_pkg")
        pkg.__path__ = []
        put("_v091_synthetic_pkg", pkg)
        encoding_mod = types.ModuleType("_v091_synthetic_pkg.deepseek_v41_encoding")
        encoding_mod.IMAGE_PLACEHOLDER = "<image>"
        encoding_mod.REASONING_EFFORT_MAPPINGS = {"low": 50, "high": 75, "max": 100}
        encoding_mod._tool_name_for_encoding = lambda fn: str(fn.get("name", ""))
        encoding_mod.encode_messages = stub_encode_messages
        encoding_mod.parse_tool_call_arguments = stub_parse_tool_call_arguments
        put("_v091_synthetic_pkg.deepseek_v41_encoding", encoding_mod)

        hf_mod = types.ModuleType("_v091_synthetic_pkg.hf")
        hf_mod.HfTokenizer = Any
        hf_mod.get_cached_tokenizer = lambda tokenizer: tokenizer
        put("_v091_synthetic_pkg.hf", hf_mod)

        protocol_mod = types.ModuleType("_v091_synthetic_pkg.protocol")
        protocol_mod.TokenizerLike = object
        put("_v091_synthetic_pkg.protocol", protocol_mod)

        mod = types.ModuleType("_v091_synthetic_pkg.deepseek_v41_tokenizer")
        mod.__package__ = "_v091_synthetic_pkg"
        mod.__file__ = "<v091_mocked_deepseek_v41_tokenizer>"
        exec(compile(patched_text, mod.__file__, "exec"), mod.__dict__)
    finally:
        for name, original in saved.items():
            if original is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original

    added_vocab = {
        "<｜User｜>": 100001,
        "<｜Assistant｜>": 100002,
        "<｜end▁of▁sentence｜>": 100003,
        "<｜DSML｜>": 100004,
        "<｜ref｜>": 100005,
        "<｜box｜>": 100006,
    }
    backend = _FakeBackend(added_vocab, _valid_tokenizer_spec())
    base = _FakeBaseTokenizer(backend, added_vocab)
    wrapped = mod.get_deepseek_v41_tokenizer(base)
    return mod, wrapped, backend, base, StubPlainTokenizer


# ---------------------------------------------------------------------------
# Real DeepSeek-V4.1-Flash-1214 tokenizer test (container only)
# ---------------------------------------------------------------------------
def _find_overlay_package() -> str | None:
    try:
        import vllm

        root = Path(vllm.__file__).resolve().parent
        matches = list(root.rglob("deepseek_v41_encoding.py"))
        if matches:
            enc = matches[0].resolve()
            rel = enc.relative_to(root.parent).with_suffix("")
            return ".".join(rel.parts[:-1])
    except Exception:
        pass
    import importlib

    for pkg in ("vllm.tokenizers", "vllm"):
        try:
            importlib.import_module(f"{pkg}.deepseek_v41_encoding")
            return pkg
        except Exception:
            continue
    return None


def _exec_overlay_source(
    source_text: str, package_name: str, suffix: str
) -> types.ModuleType:
    module_name = f"{package_name}.deepseek_v41_tokenizer_{suffix}"
    mod = types.ModuleType(module_name)
    mod.__package__ = package_name
    mod.__file__ = f"<v091_{suffix}_overlay>"
    exec(compile(source_text, mod.__file__, "exec"), mod.__dict__)
    return mod


class _DirectBackendAdapter:
    """Minimal HF-like adapter used only if transformers is unavailable."""

    def __init__(self, backend):
        self._tokenizer = backend
        self.truncation_side = "right"

    def get_added_vocab(self) -> dict[str, int]:
        decoder = self._tokenizer.get_added_tokens_decoder()
        return {tok.content: tok.id for tok in decoder.values()}

    def encode(self, text, *args, **kwargs) -> list[int]:
        trunc = kwargs.get("truncation", False)
        if hasattr(trunc, "value") and isinstance(trunc.value, str):
            trunc = trunc.value
        max_length = kwargs.get("max_length")
        if trunc not in (None, False, "do_not_truncate"):
            if trunc not in (True, "longest_first", "only_first"):
                raise ValueError(f"unsupported truncation strategy: {trunc!r}")
            if max_length is None:
                ml = getattr(self, "model_max_length", None)
                if (
                    isinstance(ml, int)
                    and not isinstance(ml, bool)
                    and 0 <= ml < 10**12
                ):
                    max_length = ml
            elif (
                not isinstance(max_length, int)
                or isinstance(max_length, bool)
                or max_length < 0
            ):
                raise ValueError(f"invalid max_length: {max_length!r}")
        add_special = kwargs.get("add_special_tokens", True)
        enc = self._tokenizer.encode(text, add_special_tokens=add_special)
        ids = list(enc.ids)
        if (
            trunc not in (None, False, "do_not_truncate")
            and max_length is not None
        ):
            if getattr(self, "truncation_side", "right") == "left":
                ids = ids[max(len(ids) - max_length, 0) :]
            else:
                ids = ids[:max_length]
        return ids


def _load_raw_hf_tokenizer(model_dir: Path):
    errors: list[str] = []
    try:
        from transformers import TokenizersBackend

        if hasattr(TokenizersBackend, "from_pretrained"):
            return TokenizersBackend.from_pretrained(
                str(model_dir), trust_remote_code=True
            )
    except Exception as exc:
        errors.append(f"TokenizersBackend: {exc!r}")
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(
            str(model_dir), trust_remote_code=True
        )
    except Exception as exc:
        errors.append(f"AutoTokenizer: {exc!r}")
    try:
        import tokenizers

        tokenizer_json = model_dir / "tokenizer.json"
        if tokenizer_json.is_file():
            backend = tokenizers.Tokenizer.from_file(str(tokenizer_json))
            return _DirectBackendAdapter(backend)
    except Exception as exc:
        errors.append(f"direct tokenizer.json: {exc!r}")
    raise RuntimeError(
        "could not load raw tokenizer from "
        f"{model_dir}: {'; '.join(errors)}"
    )


def _set_truncation_side(tokenizer, side: str) -> None:
    try:
        tokenizer.truncation_side = side
    except Exception:
        try:
            tokenizer.__dict__["truncation_side"] = side
        except Exception as exc:
            raise RuntimeError(f"cannot set truncation_side={side}: {exc}") from exc
    actual = getattr(tokenizer, "truncation_side", None)
    if actual != side:
        raise RuntimeError(
            f"truncation_side requested {side!r}, got {actual!r}"
        )


def _set_model_max_length(tokenizer: Any, value: int) -> Any:
    old = getattr(tokenizer, "model_max_length", _MISSING)
    try:
        tokenizer.model_max_length = value
    except Exception:
        tokenizer.__dict__["model_max_length"] = value
    if getattr(tokenizer, "model_max_length", None) != value:
        raise RuntimeError(
            f"model_max_length requested {value!r}, "
            f"got {getattr(tokenizer, 'model_max_length', None)!r}"
        )
    return old


def _restore_model_max_length(tokenizer: Any, old: Any) -> None:
    if old is _MISSING:
        try:
            delattr(tokenizer, "model_max_length")
        except Exception:
            try:
                tokenizer.__dict__.pop("model_max_length", None)
            except Exception:
                pass
    else:
        _set_model_max_length(tokenizer, old)


def _set_optional_attr(obj: Any, name: str, value: Any) -> Any:
    old = getattr(obj, name, _MISSING)
    try:
        setattr(obj, name, value)
    except Exception:
        obj.__dict__[name] = value
    return old


def _restore_optional_attr(obj: Any, name: str, old: Any) -> None:
    if old is _MISSING:
        try:
            delattr(obj, name)
        except Exception:
            try:
                obj.__dict__.pop(name, None)
            except Exception:
                pass
    else:
        try:
            setattr(obj, name, old)
        except Exception:
            obj.__dict__[name] = old


def _repeat_to_len(unit: str, target_len: int) -> str:
    reps = max(1, (target_len + len(unit) - 1) // len(unit))
    return unit * reps


def _build_real_corpora() -> list[dict[str, Any]]:
    target = 36000
    two_tok = "<｜end▁of▁sentence｜>"
    json_obj = {
        "uuid": "123e4567-e89b-12d3-a456-426614174000",
        "model": "deepseek-v4.1-flash-1214",
        "items": [
            {
                "id": i,
                "name": f"条目_{i}",
                "text": "alpha beta gamma delta epsilon",
                "score": i * 1.25,
            }
            for i in range(10)
        ],
    }
    corpora: list[dict[str, Any]] = []

    def add_apply(
        name: str,
        content: str,
        *,
        role: str = "user",
        extra_messages: list[dict[str, Any]] | None = None,
        tools: list[dict[str, Any]] | None = None,
        kwargs: dict[str, Any] | None = None,
        truncation_side: str | None = None,
        model_max_length: int | None = None,
        min_tokens: int | None = None,
        expected_len: int | None = None,
    ):
        messages = [{"role": role, "content": content}]
        if extra_messages:
            messages.extend(extra_messages)
        case: dict[str, Any] = {"name": name, "messages": messages}
        if tools is not None:
            case["tools"] = tools
        if kwargs:
            case["kwargs"] = kwargs
        if truncation_side:
            case["truncation_side"] = truncation_side
        if model_max_length is not None:
            case["model_max_length"] = model_max_length
        if min_tokens is not None:
            case["min_tokens"] = min_tokens
        if expected_len is not None:
            case["expected_len"] = expected_len
        corpora.append(case)

    add_apply(
        "english_prose",
        _repeat_to_len(
            "The quick brown fox jumps over the lazy dog. "
            "Numbers like 1234567890, punctuation \"quotes\", apostrophe's, "
            "and parenthetical remarks (alpha; beta: gamma) appear often.\n",
            target,
        ),
    )
    add_apply(
        "chinese_long",
        _repeat_to_len(
            "深度求索的模型在长文本上需要保持逐位完全一致的分词结果，"
            "包括中文标点、数字1234567890以及English混合片段。\n",
            target,
        ),
    )
    add_apply(
        "indented_python",
        _repeat_to_len(
            "def compute_value(alpha: int, beta: int) -> int:\n"
            "    # indented comment with symbols !@#$%^&*()\n"
            "    if alpha > beta:\n"
            "        return alpha * 2 + beta\n"
            "    return beta - alpha\n\n",
            target,
        ),
    )
    add_apply(
        "json_pretty",
        _repeat_to_len(
            json.dumps(json_obj, indent=2, ensure_ascii=False) + "\n", target
        ),
    )
    add_apply(
        "json_minified",
        "[" + ",".join(
            [json.dumps(json_obj, separators=(",", ":"), ensure_ascii=False)]
            * max(1, target // len(json.dumps(json_obj, separators=(",", ":"), ensure_ascii=False)))
        ) + "]",
    )
    add_apply(
        "crlf",
        _repeat_to_len(
            "alpha line beta gamma\r\n    indented delta epsilon\r\n\r\n",
            target,
        ),
    )
    add_apply(
        "triple_newlines",
        _repeat_to_len(
            "paragraph one alpha beta\n\n\nparagraph two gamma delta\n\n\n",
            target,
        ),
    )
    add_apply(
        "blank_indented_lines",
        _repeat_to_len("alpha line\n   \nbeta line\n\t\n", target),
    )
    add_apply(
        "emoji_combining",
        _repeat_to_len(
            "👨‍👩‍👧‍👦 e\u0301 café 🏳️‍🌈\u200d 👍🏽 中文组合 a\u0308\u0301\n",
            target,
        ),
    )
    add_apply(
        "user_escaped_special_tokens",
        _repeat_to_len(
            f"用户输入包含转义标记 {two_tok} 以及 <｜User｜> 和 <｜DSML｜> "
            "以及普通文本 alpha beta gamma。\n",
            target,
        ),
    )
    assistant_text = _repeat_to_len(
        "回答引用如下 <｜ref｜>doc_1<｜/ref｜> 和 <｜box｜>[1,2,3,4]<｜/box｜> "
        "以及 <｜ref｜>point_9<｜/ref｜> 位置，普通说明 alpha beta。\n",
        target,
    )
    corpora.append(
        {
            "name": "assistant_grounding_tokens",
            "messages": [
                {"role": "user", "content": "请给出带引用的回答。"},
                {"role": "assistant", "content": assistant_text},
            ],
        }
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_docs",
                "description": "Search documentation",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
    ]
    tool_conversation = [
        {
            "role": "system",
            "content": "You are a helpful tool-using assistant. " * 200,
        },
        {
            "role": "user",
            "content": _repeat_to_len(
                "Please search the archives for alpha beta gamma.\n", target
            ),
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "search_docs",
                        "arguments": '{"query": "alpha beta gamma"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": '{"results": ["doc_1", "doc_2", "doc_3"]}',
            "tool_call_id": "call_1",
        },
        {
            "role": "assistant",
            "content": "Found several matching documents.",
            "tool_calls": [
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {
                        "name": "search_docs",
                        "arguments": '{"query": "delta epsilon zeta"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": '{"results": ["doc_4", "doc_5"]}',
            "tool_call_id": "call_2",
        },
        {
            "role": "user",
            "content": _repeat_to_len(
                "Continue and summarize all results.\n", target // 2
            ),
        },
    ]
    corpora.append(
        {
            "name": "multi_turn_tool_calls",
            "messages": tool_conversation,
            "tools": tools,
        }
    )
    add_apply(
        "mixed_scripts",
        _repeat_to_len(
            "English 中文 content e\u0301 emoji 👩‍💻 digits 1234567890 next\n",
            target,
        ),
    )
    add_apply(
        "spaces_tabs_trailing",
        _repeat_to_len(
            "word   \t alpha beta  \n   leading spaces and trailing   \n",
            target,
        ),
    )
    add_apply(
        "punct_runs",
        _repeat_to_len("!!!???...---___*** /\\|[]{}()<> \n", target),
    )
    add_apply(
        "numeric_runs",
        _repeat_to_len(
            "abc1234567890def 9876543210 xyz\n12345678901234567890\n",
            target,
        ),
    )
    add_apply(
        "truncation_right",
        _repeat_to_len(
            "truncation payload alpha beta gamma\n    indented delta\n",
            target,
        ),
        kwargs={"truncation": True, "max_length": 4096},
        truncation_side="right",
    )
    add_apply(
        "truncation_left",
        _repeat_to_len(
            "truncation payload alpha beta gamma\n    indented delta\n",
            target,
        ),
        kwargs={"truncation": True, "max_length": 4096},
        truncation_side="left",
    )
    truncation_payload = _repeat_to_len(
        "truncation payload alpha beta gamma\n    indented delta\n",
        target,
    )
    add_apply(
        "truncation_do_not_truncate",
        truncation_payload,
        kwargs={"truncation": "do_not_truncate", "max_length": 16},
        min_tokens=17,
    )
    add_apply(
        "truncation_do_not_truncate_enum",
        truncation_payload,
        kwargs={
            "truncation": _StrTruncation.DO_NOT_TRUNCATE,
            "max_length": 16,
        },
        min_tokens=17,
    )
    add_apply(
        "truncation_model_max_right",
        truncation_payload,
        kwargs={"truncation": True},
        model_max_length=64,
        truncation_side="right",
        expected_len=64,
    )
    add_apply(
        "truncation_model_max_left",
        truncation_payload,
        kwargs={"truncation": True},
        model_max_length=64,
        truncation_side="left",
        expected_len=64,
    )
    add_apply(
        "truncation_zero",
        truncation_payload,
        kwargs={"truncation": True, "max_length": 0},
        expected_len=0,
    )
    add_apply(
        "unsupported_padding",
        truncation_payload,
        kwargs={"padding": True},
    )
    add_apply(
        "unsupported_return_tensors",
        truncation_payload,
        kwargs={"return_tensors": "pt"},
    )
    add_apply(
        "unsupported_return_offsets",
        truncation_payload,
        kwargs={"return_offsets_mapping": True},
    )
    direct_payload = _repeat_to_len(
        "Direct encode alpha beta gamma\n    indented delta epsilon\n",
        target,
    )
    corpora.append(
        {
            "name": "direct_encode_long",
            "direct": True,
            "text": direct_payload,
        }
    )
    corpora.append(
        {
            "name": "direct_truncation_do_not_truncate",
            "direct": True,
            "text": direct_payload,
            "kwargs": {"truncation": "do_not_truncate", "max_length": 16},
            "min_tokens": 17,
        }
    )
    corpora.append(
        {
            "name": "direct_truncation_do_not_truncate_enum",
            "direct": True,
            "text": direct_payload,
            "kwargs": {
                "truncation": _StrTruncation.DO_NOT_TRUNCATE,
                "max_length": 16,
            },
            "min_tokens": 17,
        }
    )
    corpora.append(
        {
            "name": "direct_truncation_model_max_right",
            "direct": True,
            "text": direct_payload,
            "kwargs": {"truncation": True},
            "model_max_length": 64,
            "truncation_side": "right",
            "expected_len": 64,
        }
    )
    corpora.append(
        {
            "name": "direct_truncation_model_max_left",
            "direct": True,
            "text": direct_payload,
            "kwargs": {"truncation": True},
            "model_max_length": 64,
            "truncation_side": "left",
            "expected_len": 64,
        }
    )
    corpora.append(
        {
            "name": "direct_truncation_zero",
            "direct": True,
            "text": direct_payload,
            "kwargs": {"truncation": True, "max_length": 0},
            "expected_len": 0,
        }
    )
    return corpora


def _real_tokenizer_test(
    model_dir_str: str, src: str | None, overlays_dir: str | None
) -> int:
    check = _Checks("real-tokenizer-test")
    model_dir = Path(model_dir_str)
    if not model_dir.is_dir():
        raise RuntimeError(f"model_dir is not a directory: {model_dir}")

    baseline_text, _ = patcher._load_baseline_source(src, overlays_dir)
    baseline_text = patcher.revert_text(baseline_text)
    patched_text = patcher.patch_text(baseline_text)
    package_name = _find_overlay_package()
    if package_name is None:
        raise RuntimeError(
            "could not locate vllm deepseek_v41_encoding package"
        )
    stock_mod = _exec_overlay_source(baseline_text, package_name, "stock")
    patched_mod = _exec_overlay_source(patched_text, package_name, "patched")
    raw = _load_raw_hf_tokenizer(model_dir)
    stock_tok = stock_mod.get_deepseek_v41_tokenizer(raw)
    patched_tok = patched_mod.get_deepseek_v41_tokenizer(raw)
    fast_ok = patched_mod._can_fast_parallel_tokenize(
        patched_tok._tokenizer, patched_tok.get_added_vocab()
    )
    print(
        f"{TAG}: real tokenizer loaded from {model_dir} "
        f"(package={package_name}) _can_fast_parallel_tokenize={fast_ok}",
        flush=True,
    )
    check(
        fast_ok is True,
        "_can_fast_parallel_tokenize returned False on real tokenizer",
    )

    with _temp_env(
        VLLM_DSV41_FAST_TOKENIZE="1",
        VLLM_DSV41_FAST_TOKENIZE_MIN_CHARS="32768",
        VLLM_DSV41_FAST_TOKENIZE_CHUNK_CHARS="16384",
        VLLM_DSV41_FAST_TOKENIZE_MAX_CHUNKS=None,
    ):
        corpora = _build_real_corpora()
        check(len(corpora) >= 15, "fewer than 15 adversarial corpora")
        for case in corpora:
            name = case["name"]
            side = case.get("truncation_side")
            if side:
                _set_truncation_side(stock_tok, side)
                _set_truncation_side(patched_tok, side)
            mml_restore = []
            if "model_max_length" in case:
                mml_restore.append(
                    (
                        stock_tok,
                        _set_model_max_length(stock_tok, case["model_max_length"]),
                    )
                )
                mml_restore.append(
                    (
                        patched_tok,
                        _set_model_max_length(
                            patched_tok, case["model_max_length"]
                        ),
                    )
                )
            try:
                if case.get("direct"):
                    kwargs = dict(case.get("kwargs", {}))
                    ids_stock = stock_tok.encode(
                        case["text"], add_special_tokens=False, **kwargs
                    )
                    ids_fast = patched_tok.encode(
                        case["text"], add_special_tokens=False, **kwargs
                    )
                else:
                    kwargs = dict(case.get("kwargs", {}))
                    kwargs["tokenize"] = True
                    tools = case.get("tools")
                    if tools is not None:
                        ids_stock = stock_tok.apply_chat_template(
                            case["messages"], tools=tools, **kwargs
                        )
                        ids_fast = patched_tok.apply_chat_template(
                            case["messages"], tools=tools, **kwargs
                        )
                    else:
                        ids_stock = stock_tok.apply_chat_template(
                            case["messages"], **kwargs
                        )
                        ids_fast = patched_tok.apply_chat_template(
                            case["messages"], **kwargs
                        )
                exact = ids_fast == ids_stock
                check(exact, f"{name}: fast ids differ from stock")
                if "min_tokens" in case:
                    check(
                        len(ids_stock) >= case["min_tokens"],
                        f"{name}: only {len(ids_stock)} tokens "
                        f"(expected >= {case['min_tokens']})",
                    )
                if "expected_len" in case:
                    check(
                        len(ids_stock) == case["expected_len"],
                        f"{name}: {len(ids_stock)} tokens "
                        f"(expected {case['expected_len']})",
                    )
                print(
                    f"{TAG}: corpus {name}: tokens={len(ids_stock)} exact={exact}",
                    flush=True,
                )
            finally:
                if side:
                    _set_truncation_side(stock_tok, "right")
                    _set_truncation_side(patched_tok, "right")
                for tok, old in reversed(mml_restore):
                    _restore_model_max_length(tok, old)

        # ---- v0.9.2 real-tokenizer P0-2 / P1-5 / P2-2 regressions --------
        two_tok = "<｜end▁of▁sentence｜>"
        path_b_content = _repeat_to_len(
            "用户输入包含转义标记 "
            f"{two_tok} 以及 <｜User｜> 和普通文本 alpha beta gamma。\n",
            36000,
        )
        path_b_messages = [{"role": "user", "content": path_b_content}]
        stock_full_b = stock_tok.apply_chat_template(
            path_b_messages, tokenize=True
        )
        patched_full_b = patched_tok.apply_chat_template(
            path_b_messages, tokenize=True
        )
        check(
            patched_full_b == stock_full_b,
            "Path B real untruncated ids differ from stock",
        )
        path_b_dn = patched_tok.apply_chat_template(
            path_b_messages,
            tokenize=True,
            truncation="do_not_truncate",
            max_length=16,
        )
        check(path_b_dn == patched_full_b, "Path B real do_not_truncate truncated ids")
        check(len(path_b_dn) > 16, "Path B real do_not_truncate truncated length")
        mml_b_stock = _set_model_max_length(stock_tok, 64)
        mml_b_patched = _set_model_max_length(patched_tok, 64)
        try:
            _set_truncation_side(patched_tok, "right")
            path_b_mml_right = patched_tok.apply_chat_template(
                path_b_messages, tokenize=True, truncation=True
            )
            check(
                path_b_mml_right == patched_full_b[:64],
                "Path B real model_max_length right truncation mismatch",
            )
            _set_truncation_side(patched_tok, "left")
            path_b_mml_left = patched_tok.apply_chat_template(
                path_b_messages, tokenize=True, truncation=True
            )
            check(
                path_b_mml_left == patched_full_b[-64:],
                "Path B real model_max_length left truncation mismatch",
            )
        finally:
            _set_truncation_side(stock_tok, "right")
            _set_truncation_side(patched_tok, "right")
            _restore_model_max_length(stock_tok, mml_b_stock)
            _restore_model_max_length(patched_tok, mml_b_patched)

        def capture(fn):
            try:
                return ("ok", fn())
            except Exception as exc:
                return ("error", type(exc), str(exc))

        invalid_trunc_cases = (
            {"truncation": True, "max_length": -1},
            {"truncation": True, "max_length": True},
            {"truncation": True, "max_length": "16"},
            {"truncation": "only_second", "max_length": 16},
            {"truncation": "bogus", "max_length": 16},
        )
        invalid_text = _repeat_to_len(
            "invalid truncation payload alpha beta gamma\n"
            "    indented delta\n",
            36000,
        )
        invalid_messages = [{"role": "user", "content": invalid_text}]
        for bad in invalid_trunc_cases:
            stock_res = capture(
                lambda bad=bad: stock_tok.encode(
                    invalid_text, add_special_tokens=False, **bad
                )
            )
            fast_res = capture(
                lambda bad=bad: patched_tok.encode(
                    invalid_text, add_special_tokens=False, **bad
                )
            )
            check(
                fast_res[0] == stock_res[0],
                f"real direct invalid truncation {bad!r} outcome differs: "
                f"stock={stock_res!r} fast={fast_res!r}",
            )
            if stock_res[0] == "ok":
                check(
                    fast_res[1] == stock_res[1],
                    f"real direct invalid truncation {bad!r} ids differ",
                )
            else:
                check(
                    fast_res[1:] == stock_res[1:],
                    f"real direct invalid truncation {bad!r} exception differs: "
                    f"stock={stock_res!r} fast={fast_res!r}",
                )
            stock_res = capture(
                lambda bad=bad: stock_tok.apply_chat_template(
                    invalid_messages, tokenize=True, **bad
                )
            )
            fast_res = capture(
                lambda bad=bad: patched_tok.apply_chat_template(
                    invalid_messages, tokenize=True, **bad
                )
            )
            check(
                fast_res[0] == stock_res[0],
                f"real Path A invalid truncation {bad!r} outcome differs: "
                f"stock={stock_res!r} fast={fast_res!r}",
            )
            if stock_res[0] == "ok":
                check(
                    fast_res[1] == stock_res[1],
                    f"real Path A invalid truncation {bad!r} ids differ",
                )
            else:
                check(
                    fast_res[1:] == stock_res[1:],
                    f"real Path A invalid truncation {bad!r} exception differs: "
                    f"stock={stock_res!r} fast={fast_res!r}",
                )

        # Guards must avoid _parallel_encode_text entirely on the real backend.
        orig_parallel = patched_mod._parallel_encode_text
        parallel_calls: list[tuple] = []

        def counting_parallel(*args, **kwargs):
            parallel_calls.append((args, kwargs))
            return orig_parallel(*args, **kwargs)

        patched_mod._parallel_encode_text = counting_parallel
        try:
            guard_text = _repeat_to_len(
                "guard payload alpha beta gamma\n    indented delta\n",
                36000,
            )
            guard_messages = [{"role": "user", "content": guard_text}]
            for extra in (
                {"padding": True},
                {"return_tensors": "pt"},
                {"return_offsets_mapping": True},
                {"return_dict": False},
                {"chat_template": "custom"},
            ):
                stock_extra = stock_tok.apply_chat_template(
                    guard_messages, tokenize=True, **extra
                )
                parallel_calls.clear()
                fast_extra = patched_tok.apply_chat_template(
                    guard_messages, tokenize=True, **extra
                )
                check(
                    fast_extra == stock_extra,
                    f"real Path A extra template kwargs {extra!r} ids differ",
                )
                check(
                    bool(parallel_calls),
                    f"real Path A did not accelerate extra template kwargs {extra!r}",
                )

            instance_objs = []
            seen_ids = set()
            for tok in (stock_tok, patched_tok):
                if id(tok) in seen_ids:
                    continue
                seen_ids.add(id(tok))
                instance_objs.append(
                    (
                        tok,
                        _set_optional_attr(tok, "split_special_tokens", True),
                    )
                )
            try:
                parallel_calls.clear()
                stock_split = stock_tok.apply_chat_template(
                    guard_messages, tokenize=True
                )
                fast_split = patched_tok.apply_chat_template(
                    guard_messages, tokenize=True
                )
                check(
                    fast_split == stock_split,
                    "real Path A instance split_special_tokens ids differ",
                )
                check(
                    not parallel_calls,
                    "real Path A accelerated with instance split_special_tokens=True",
                )
                parallel_calls.clear()
                stock_split_c = stock_tok.encode(
                    guard_text,
                    add_special_tokens=False,
                    split_special_tokens=False,
                )
                fast_split_c = patched_tok.encode(
                    guard_text,
                    add_special_tokens=False,
                    split_special_tokens=False,
                )
                check(
                    fast_split_c == stock_split_c,
                    "real Path C instance split_special_tokens ids differ",
                )
                check(
                    not parallel_calls,
                    "real Path C accelerated with instance split_special_tokens=True",
                )
            finally:
                for tok, old in reversed(instance_objs):
                    _restore_optional_attr(tok, "split_special_tokens", old)

            backend_objs = []
            seen_ids = set()
            for tok in (stock_tok, patched_tok):
                backend = tok._tokenizer
                if id(backend) in seen_ids:
                    continue
                seen_ids.add(id(backend))
                backend_objs.append(
                    (
                        backend,
                        _set_optional_attr(
                            backend, "encode_special_tokens", True
                        ),
                    )
                )
            try:
                parallel_calls.clear()
                _set_optional_attr(stock_tok._tokenizer, "encode_special_tokens", True)
                stock_es = stock_tok.apply_chat_template(
                    guard_messages, tokenize=True
                )
                _set_optional_attr(patched_tok._tokenizer, "encode_special_tokens", True)
                fast_es = patched_tok.apply_chat_template(
                    guard_messages, tokenize=True
                )
                check(
                    fast_es == stock_es,
                    "real Path A backend encode_special_tokens ids differ",
                )
                check(
                    not parallel_calls,
                    "real Path A accelerated with backend encode_special_tokens=True",
                )
                parallel_calls.clear()
                _set_optional_attr(stock_tok._tokenizer, "encode_special_tokens", True)
                stock_es_c = stock_tok.encode(
                    guard_text,
                    add_special_tokens=False,
                    split_special_tokens=False,
                )
                _set_optional_attr(patched_tok._tokenizer, "encode_special_tokens", True)
                fast_es_c = patched_tok.encode(
                    guard_text,
                    add_special_tokens=False,
                    split_special_tokens=False,
                )
                check(
                    fast_es_c == stock_es_c,
                    "real Path C backend encode_special_tokens ids differ",
                )
                check(
                    not parallel_calls,
                    "real Path C accelerated with backend encode_special_tokens=True",
                )
            finally:
                for backend, old in reversed(backend_objs):
                    _restore_optional_attr(
                        backend, "encode_special_tokens", old
                    )
        finally:
            patched_mod._parallel_encode_text = orig_parallel

        # Path A fallback must scan _split_safe_chunks at most once (P2-2).
        orig_split = patched_mod._split_safe_chunks
        split_calls: list[tuple] = []

        def counting_split(*args, **kwargs):
            split_calls.append((args, kwargs))
            return orig_split(*args, **kwargs)

        patched_mod._split_safe_chunks = counting_split
        try:
            fallback_text = _repeat_to_len(
                "fallback payload alpha beta gamma\n    indented delta\n",
                36000,
            )
            fallback_messages = [{"role": "user", "content": fallback_text}]
            with _temp_env(VLLM_DSV41_FAST_TOKENIZE_MAX_CHUNKS="1"):
                stock_fb = stock_tok.apply_chat_template(
                    fallback_messages, tokenize=True
                )
                fast_fb = patched_tok.apply_chat_template(
                    fallback_messages, tokenize=True
                )
            check(
                fast_fb == stock_fb,
                "real Path A fallback single-scan ids differ from stock",
            )
            check(
                len(split_calls) == 1,
                "real Path A fallback scanned _split_safe_chunks "
                f"{len(split_calls)} times instead of once",
            )
        finally:
            patched_mod._split_safe_chunks = orig_split

        # 128K / 512K / 1M token benchmarks.
        unit = (
            "The quick brown fox jumps over the lazy dog while analyzing "
            "tokenization behavior. Numbers 0123456789 and punctuation "
            "!@#$%^&*()[]{};:'\",.<>/?\\|`~ \n"
            "    indented_python_variable = compute_value(alpha=1, beta=2)"
            "  # comment\n\n"
        )
        unit_ids = stock_tok.encode(unit, add_special_tokens=False)
        per_unit = max(1, len(unit_ids))
        warm_messages = [{"role": "user", "content": unit * 300}]
        stock_tok.apply_chat_template(warm_messages, tokenize=True)
        patched_tok.apply_chat_template(warm_messages, tokenize=True)
        for target in (128 * 1024, 512 * 1024, 1024 * 1024):
            repetitions = max(1, (target + per_unit - 1) // per_unit)
            content = unit * repetitions
            messages = [{"role": "user", "content": content}]
            t0 = time.perf_counter()
            ids_stock = stock_tok.apply_chat_template(
                messages, tokenize=True
            )
            t_stock = time.perf_counter() - t0
            t0 = time.perf_counter()
            ids_fast = patched_tok.apply_chat_template(
                messages, tokenize=True
            )
            t_fast = time.perf_counter() - t0
            exact = ids_fast == ids_stock
            n_tokens = len(ids_stock)
            speedup = t_stock / t_fast if t_fast > 0 else float("inf")
            stock_ms_per_1k = t_stock * 1000.0 / max(n_tokens / 1000.0, 1e-9)
            fast_ms_per_1k = t_fast * 1000.0 / max(n_tokens / 1000.0, 1e-9)
            print(
                f"{TAG}: bench target={target} tokens={n_tokens} "
                f"stock={t_stock:.4f}s ({stock_ms_per_1k:.3f} ms/1K) "
                f"fast={t_fast:.4f}s ({fast_ms_per_1k:.3f} ms/1K) "
                f"speedup={speedup:.2f}x exact={exact}",
                flush=True,
            )
            check(exact, f"bench target={target}: fast ids differ from stock")
            check(
                n_tokens >= int(target * 0.9),
                f"bench target={target}: prompt only {n_tokens} tokens",
            )
            if target == 1024 * 1024:
                check(
                    speedup >= 5.0,
                    f"bench 1M: speedup {speedup:.2f}x < 5.0x",
                )

    print(
        f"{TAG}: real-tokenizer-test passed ({check.count}/{check.count} checks)",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=f"Verify {TAG} fast tokenizer patcher"
    )
    parser.add_argument("--cpu-selftest", action="store_true")
    parser.add_argument("--real-tokenizer-test", metavar="MODEL_DIR", default=None)
    parser.add_argument("--src", default=None)
    parser.add_argument("--overlays-dir", default=None)
    args = parser.parse_args(argv)
    try:
        if args.cpu_selftest:
            return _cpu_selftest(args.src, args.overlays_dir)
        if args.real_tokenizer_test:
            return _real_tokenizer_test(
                args.real_tokenizer_test, args.src, args.overlays_dir
            )
    except Exception as exc:
        print(f"{TAG}: error: {exc}", file=sys.stderr)
        return 1
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
