# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import functools
import json
import uuid
from collections.abc import Callable, Iterator
from typing import Any

import regex as re
import tokenizers
from transformers import TokenizersBackend

from vllm.renderers.chat_utils import ChatCompletionMessageParam

from .deepseek_v41_encoding import (
    IMAGE_PLACEHOLDER,
    REASONING_EFFORT_MAPPINGS,
    _tool_name_for_encoding,
    encode_messages,
    parse_tool_call_arguments,
)
from .hf import HfTokenizer, get_cached_tokenizer
from .protocol import TokenizerLike

# As in deepseek-recipe, every added token in client text is plain text; images
# come from image parts. Escaped text is wrapped in per-call sentinels.
_ESCAPE_OPEN = "\ue000"
_ESCAPE_CLOSE = "\ue001"
# Message keys the encoder reads that no client may set.
_ENCODER_KEYS = ("content_blocks", "updated_tools", "wo_eos", "_tool_references")

# As in deepseek-recipe, the only special tokens that assistant content and
# reasoning content can contain are the grounding tokens; every other added
# token there is plain text.
_ASSISTANT_SPECIAL_TOKENS = frozenset(
    {
        "<｜ref｜>",
        "<｜/ref｜>",
        "<｜box｜>",
        "<｜/box｜>",
        "<｜point｜>",
        "<｜/point｜>",
        "<｜polygon｜>",
        "<｜/polygon｜>",
    }
)


def _make_escape(
    added_tokens_re: re.Pattern[str] | None, nonce: str
) -> Callable[[Any], Any]:
    prefix = f"{_ESCAPE_OPEN}{nonce}:"

    def escape(text: Any) -> Any:
        if text is not None and not isinstance(text, str):
            raise ValueError(f"DeepSeek V4.1 expects text, got {type(text).__name__}")
        if added_tokens_re is None or text is None:
            return text
        return added_tokens_re.sub(
            lambda m: f"{prefix}{m.group(0)}{_ESCAPE_CLOSE}", text
        )

    return escape


def _escape_deep(value: Any, escape: Callable[[Any], Any]) -> Any:
    """Escape every key and string of a JSON-like value."""
    if isinstance(value, dict):
        return {
            _escape_deep(k, escape): _escape_deep(v, escape) for k, v in value.items()
        }
    if isinstance(value, list):
        return [_escape_deep(v, escape) for v in value]
    return escape(value) if isinstance(value, str) else value


def _normalize_messages(
    messages: list[ChatCompletionMessageParam],
    escape: Callable[[Any], Any],
    escape_assistant: Callable[[Any], Any],
) -> list[dict[str, Any]]:
    # vLLM additions to the reference: Responses API part types, image_pil,
    # tool_reference, and ValueError (400) instead of the reference's asserts.
    # A tool_reference renders as the tool name; `_add_updated_tool_schemas`
    # lists the referenced tools after the user turn.
    result: list[dict[str, Any]] = []
    for original_message in messages:
        content = original_message.get("content")
        if isinstance(content, Iterator):
            original_message["content"] = list(content)
        result.append(dict(copy.deepcopy(original_message)))
    image_idx = 0
    for message in result:
        for key in _ENCODER_KEYS:
            message.pop(key, None)
        image_indices = message["_image_indices"] = []
        role = message.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise ValueError(f"Invalid role: {role}")
        if "reasoning" in message:
            message["reasoning_content"] = message["reasoning"]

        # Assistant text keeps the grounding tokens, as in deepseek-recipe.
        text_escape = escape_assistant if role == "assistant" else escape
        if "reasoning_content" in message:
            message["reasoning_content"] = text_escape(message["reasoning_content"])
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            tool_references = []
            for block in content:
                part_type = block.get("type")
                if part_type in ("text", "input_text", "output_text"):
                    parts.append(text_escape(block.get("text", "")))
                elif part_type in (
                    "image_url",
                    "input_image",
                    "image_pil",
                    "image_embeds",
                ):
                    parts.append(IMAGE_PLACEHOLDER)
                    image_indices.append(image_idx)
                    image_idx += 1
                elif part_type == "tool_reference":
                    parts.append(escape(block.get("name", "")))
                    tool_references.append(block.get("name", ""))
                else:
                    raise ValueError(
                        "DeepSeek V4.1 supports text and image content only; "
                        f"got {part_type!r}"
                    )
            message["content"] = "\n\n".join(parts)
            if tool_references:
                message["_tool_references"] = tool_references
        elif content is not None:
            message["content"] = text_escape(content)
        # Tool call names, namespaces, and arguments are plain text for every token.
        for tool_call in message.get("tool_calls") or []:
            if tool_call.get("namespace") is not None:
                tool_call["namespace"] = _escape_deep(tool_call["namespace"], escape)
            function = tool_call["function"]
            if function.get("namespace") is not None:
                function["namespace"] = _escape_deep(function["namespace"], escape)
            function["name"] = escape(function.get("name"))
            # The same parsing as the encoder, so what it renders is escaped.
            function["arguments"] = _escape_deep(
                parse_tool_call_arguments(function.get("arguments")), escape
            )

    return result


def _is_deferred(tool: dict[str, Any]) -> bool:
    return bool(
        tool.get("defer_loading") or tool.get("function", {}).get("defer_loading")
    )


def _tool_schema(tool: dict[str, Any]) -> dict[str, Any]:
    function = {
        k: v
        for k, v in tool["function"].items()
        if k != "defer_loading" and v is not None
    }
    res: dict[str, Any] = {"type": "function", "function": function}
    if tool.get("namespace") is not None:
        res["namespace"] = tool["namespace"]
    return res


def _add_updated_tool_schemas(
    conversation: list[dict[str, Any]], tools: list[dict[str, Any]] | None
) -> list[dict[str, Any]]:
    """Like deepseek-recipe, follow each user turn whose tool results reference
    tools with a system turn listing those tools' schemas, in reference order."""
    tools_by_name: dict[str, dict[str, Any]] = {}
    for tool in tools or []:
        tools_by_name[tool["function"]["name"]] = tool
        fn = dict(tool["function"])
        if tool.get("namespace") is not None:
            fn["namespace"] = tool["namespace"]
        tools_by_name[_tool_name_for_encoding(fn)] = tool
    result: list[dict[str, Any]] = []
    referenced: list[dict[str, Any]] = []
    for message, next_message in zip(conversation, [*conversation[1:], {}]):
        result.append(message)
        names = message.pop("_tool_references", [])
        # Without tools (e.g. tool_choice "none"), references stay unlisted.
        for name in names if tools else []:
            if name not in tools_by_name:
                raise ValueError(f"tool_reference {name!r} not found in tools")
            referenced.append(_tool_schema(tools_by_name[name]))
        if referenced and next_message.get("role") not in ("user", "tool"):
            result.append(
                {"role": "system", "content": "", "updated_tools": referenced}
            )
            referenced = []
    return result


def _compile_added_tokens_pattern(tokens: list[str]) -> re.Pattern[str] | None:
    """Match the longest added token at each position using shared prefixes."""
    if not tokens:
        return None

    trie: dict[str, Any] = {}
    for token in tokens:
        node = trie
        for char in token:
            node = node.setdefault(char, {})
        node[""] = {}  # End of a token, even if the node has children.

    def build(node: dict[str, Any]) -> str:
        branches = [
            re.escape(char) + build(child) for char, child in node.items() if char
        ]
        if not branches:
            return ""
        if "" in node:
            # Prefer a longer token before falling back to this prefix.
            return f"(?:{'|'.join(branches)})?"
        return branches[0] if len(branches) == 1 else f"(?:{'|'.join(branches)})"

    return re.compile(build(trie))


# >>> V091_FAST_TOKENIZER:helpers v1 BEGIN
import os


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
    return result
# <<< V091_FAST_TOKENIZER:helpers v1 END

def get_deepseek_v41_tokenizer(tokenizer: HfTokenizer) -> HfTokenizer:
    """Wrap an HF tokenizer with the V4.1 prompt encoder."""
    wrapped = copy.copy(tokenizer)
    added_vocab = tokenizer.get_added_vocab()
    # >>> V091_FAST_TOKENIZER:init_flags v1 BEGIN
    _fast_backend = getattr(tokenizer, "_tokenizer", None)
    _fast_parallel_ok = _can_fast_parallel_tokenize(_fast_backend, added_vocab)
    # <<< V091_FAST_TOKENIZER:init_flags v1 END

    added_tokens_re = _compile_added_tokens_pattern(list(added_vocab))
    assistant_tokens_re = _compile_added_tokens_pattern(
        [t for t in added_vocab if t not in _ASSISTANT_SPECIAL_TOKENS]
    )

    @functools.cache
    def plain_tokenizer() -> tokenizers.Tokenizer:
        # A copy of the backend without the added vocabulary, so reserved
        # tokens in a text are encoded as the ordinary text they spell, as in
        # deepseek-recipe.
        backend = getattr(tokenizer, "_tokenizer", None)
        if backend is None:
            raise RuntimeError(
                "DeepSeek V4.1 needs a tokenizers-backed tokenizer to encode "
                "reserved tokens in text as plain text"
            )
        spec = json.loads(backend.to_str())
        spec["added_tokens"] = []
        spec["truncation"] = None
        spec["padding"] = None
        return tokenizers.Tokenizer.from_str(json.dumps(spec))

    class _DeepseekV41Tokenizer(tokenizer.__class__):  # type: ignore
        def apply_chat_template(
            self,
            messages: list[ChatCompletionMessageParam],
            tools: list[dict[str, Any]] | None = None,
            image_order: list[int] | None = None,
            **kwargs,
        ) -> str | list[int]:
            # The generic renderer's conversation has already flattened text
            # parts with '\n'. V4.1 encodes the original messages with '\n\n'.
            nonce = uuid.uuid4().hex
            escape = _make_escape(added_tokens_re, nonce)
            conversation = _normalize_messages(
                messages, escape, _make_escape(assistant_tokens_re, nonce)
            )
            conversation = _add_updated_tool_schemas(conversation, tools)
            # As in deepseek-recipe, deferred tools load through tool search.
            listed = [_tool_schema(t) for t in tools or [] if not _is_deferred(t)]
            if tools and not listed:
                raise ValueError(
                    "At least one tool must have defer_loading=false; "
                    "all tools cannot be deferred."
                )
            if listed:
                system = next(
                    (
                        m
                        for m in conversation
                        if m["role"] == "system" and "updated_tools" not in m
                    ),
                    None,
                )
                if system is None:
                    system = {"role": "system", "content": ""}
                    conversation.insert(0, system)
                system["tools"] = listed
            # Tool definitions and the response format schema are plain text.
            for message in conversation:
                for key in ("tools", "updated_tools", "response_format"):
                    if key in message:
                        message[key] = _escape_deep(message[key], escape)

            thinking = bool(kwargs.get("thinking") or kwargs.get("enable_thinking"))
            if "thinking" not in kwargs and "enable_thinking" not in kwargs:
                thinking = True
            effort = kwargs.get("reasoning_effort")
            if effort == "none":
                thinking = False
                effort = None
            if effort is None:
                effort = "high"
            # The 1017 checkpoint dropped "xhigh" (low/high/max = 50/75/100).
            # Keep accepting it from existing clients as the next level above
            # the default instead of rejecting the request.
            if effort == "xhigh":
                effort = "max"
            if not (
                (type(effort) is int and 1 <= effort <= 100)
                or (isinstance(effort, str) and effort in REASONING_EFFORT_MAPPINGS)
            ):
                raise ValueError(
                    "DeepSeek V4.1 reasoning_effort must be low, high, max, "
                    "or an integer within [1, 100] in chat_template_kwargs"
                )

            prompt = encode_messages(
                conversation,
                thinking_mode="thinking" if thinking else "chat",
                drop_thinking=kwargs.get("drop_thinking", True),
                reasoning_effort=effort,
                image_order=image_order,
                add_generation_prompt=kwargs.get("add_generation_prompt", True),
                continue_final_message=kwargs.get("continue_final_message", False),
            )
            tokenizer_kwargs = {
                key: kwargs[key]
                for key in ("truncation", "max_length")
                if key in kwargs
            }
            # >>> V091_FAST_TOKENIZER:nonce_branch v1 BEGIN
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
                return super().encode(prompt, add_special_tokens=False, **tokenizer_kwargs)
            # <<< V091_FAST_TOKENIZER:nonce_branch v1 END

            sentinel_re = re.compile(
                f"{_ESCAPE_OPEN}{nonce}:(.*?){_ESCAPE_CLOSE}", re.DOTALL
            )
            # Tokenizing this text again would make the escaped tokens special.
            if not kwargs.get("tokenize", True):
                return sentinel_re.sub(lambda m: m.group(1), prompt)

            # Added tokens outside the sentinels (even split parts) are special;
            # the text between two of them is encoded whole, as in deepseek-recipe.
            assert added_tokens_re is not None
            regions: list[str] = []
            special_ids: list[int] = []
            run: list[str] = []
            for index, part in enumerate(sentinel_re.split(prompt)):
                if index % 2:
                    run.append(part)
                    continue
                pos = 0
                for m in added_tokens_re.finditer(part):
                    run.append(part[pos : m.start()])
                    regions.append("".join(run))
                    run.clear()
                    special_ids.append(added_vocab[m.group(0)])
                    pos = m.end()
                run.append(part[pos:])
            regions.append("".join(run))
            # >>> V091_FAST_TOKENIZER:region_batch v1 BEGIN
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
            return _apply_truncation(ids, self, tokenizer_kwargs)
            # <<< V091_FAST_TOKENIZER:region_batch v1 END

        # >>> V091_FAST_TOKENIZER:encode_override v1 BEGIN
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
            return super().encode(text, *args, **kwargs)
        # <<< V091_FAST_TOKENIZER:encode_override v1 END

        def num_special_tokens_to_add(self) -> int:
            return len(self.encode(""))

        def get_added_vocab(self) -> dict[str, int]:
            return added_vocab.copy()

        def __reduce__(self):
            return get_deepseek_v41_tokenizer, (tokenizer,)

    _DeepseekV41Tokenizer.__name__ = f"DSV41{tokenizer.__class__.__name__}"
    wrapped.__class__ = _DeepseekV41Tokenizer
    return wrapped


class DeepseekV41Tokenizer(TokenizerLike):
    @classmethod
    def from_pretrained(cls, *args, **kwargs) -> HfTokenizer:  # type: ignore[override]
        tokenizer = TokenizersBackend.from_pretrained(*args, **kwargs)
        return get_cached_tokenizer(get_deepseek_v41_tokenizer(tokenizer))
