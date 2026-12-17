#!/usr/bin/env python3
"""32-way concurrent long-context zero-queue stress benchmark.

Pure-stdlib async benchmark for OpenAI-compatible vLLM
`/v1/chat/completions` endpoints. It creates C completely independent long
prompts (unique first-token headers, deterministic per-request filler, unique
passkeys at varied depths), calibrates prompt length with one tiny request,
streams all C requests concurrently, and samples Prometheus `/metrics` for
running/waiting-by-reason, KV-cache utilization, and preemptions.

Config is resolved at call time (never at import time) from CLI flags and/or
environment variables.  Importing this module does not require `VLLM_API_KEY`;
live runs without a key still try the endpoint (for empty-auth deployments) and
only surface a clear key hint if the endpoint answers HTTP 401.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import io
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Optional

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"

VOCAB = tuple(
    """
    adaptive alignment allocation aperture archive artifact baseline batch
    bridge buffer cache calibration capacity checksum cipher cluster coalesce
    cohort commit compress concurrency confirm consensus context converge
    coordinate cursor cycle decode deferred delta density dispatch distributed
    drain efficient element encode engine epoch evidence execution fence
    fiber filter fleet flush frontier gateway gradient granular header
    heuristic horizon index inference inflight ingress invariant kernel
    latency ledger linkage locality lock loop manifest margin matrix
    membrane memory metrics migration model module monitor monotonic mosaic
    neighbor network neutral node nominal normalization observe offset operator
    optimize ordering overlap packet parity partition path pipeline plane
    policy pool preempt prefix pressure priority probe process profile
    projection prompt protocol queue quorum radix rebalance record recovery
    region register relay replica request reserve residue resource response
    resume retention ring rotate route runtime sample scheduler schema scope
    segment sequence serial shard signal slab snapshot socket span sparse
    stable staging state station steady stream stripe structure summary
    surface switch symbol sync table target tensor terminal throughput tier
    timeline token topology trace track traffic transaction transfer transit
    transport tree trust tuple turbine update upgrade utility vacuum
    validation vector velocity verify version vertex virtual volume wait
    wave window worker workload xor zone
    """.split()
)

_PASSKEY_RE = re.compile(r"PASSKEY-\d+-[0-9a-f]+")


# ---------------------------------------------------------------------------
# CLI / call-time configuration
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="32-way concurrent long-context zero-queue stress benchmark",
    )
    p.add_argument("--host", default=None, help="vLLM host (env VLLM_HOST; default 127.0.0.1)")
    p.add_argument("--port", type=int, default=None, help="vLLM port (env VLLM_PORT; default 8000)")
    p.add_argument(
        "--model",
        default=None,
        help="model name (env VLLM_MODEL; default deepseek-ai/DeepSeek-V4.1-Flash)",
    )
    p.add_argument(
        "--api-key",
        default=None,
        help="bearer token (env VLLM_API_KEY; optional for empty-auth endpoints)",
    )
    p.add_argument("--concurrency", type=int, default=32, help="concurrent requests (default 32)")
    p.add_argument(
        "--target-prompt-tokens",
        type=int,
        default=155000,
        help="target prompt tokens per request (default 155000)",
    )
    p.add_argument("--max-tokens", type=int, default=256, help="max decode tokens (default 256)")
    p.add_argument(
        "--prompt-style",
        choices=("needle-hold", "needle-short"),
        default="needle-hold",
        help="prompt/response style (default needle-hold)",
    )
    p.add_argument("--temperature", type=float, default=0.0, help="sampling temperature (default 0.0)")
    p.add_argument(
        "--no-thinking",
        action="store_true",
        help="send chat_template_kwargs={'thinking': False} to disable CoT reasoning preamble",
    )
    p.add_argument(
        "--stagger-ms",
        type=float,
        default=0.0,
        help="optional launch stagger between requests in milliseconds (default 0)",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=900.0,
        help="timeout in seconds per request/socket operation (default 900)",
    )
    p.add_argument(
        "--metrics-interval",
        type=float,
        default=2.0,
        help="seconds between /metrics scrapes (default 2.0)",
    )
    p.add_argument("--out", default=None, help="optional JSON summary output path")
    qg = p.add_mutually_exclusive_group()
    qg.add_argument(
        "--require-zero-capacity-queue",
        dest="require_zero_capacity_queue",
        action="store_true",
        default=True,
        help="require peak capacity-waiting == 0 (default)",
    )
    qg.add_argument(
        "--no-require-zero-capacity-queue",
        dest="require_zero_capacity_queue",
        action="store_false",
        help="do not gate on capacity-waiting queue",
    )
    p.add_argument(
        "--selftest",
        action="store_true",
        help="run self-contained local mock-server end-to-end tests and exit",
    )
    return p.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve config at call time from explicit args -> env -> defaults."""
    api_key = args.api_key if args.api_key is not None else os.environ.get("VLLM_API_KEY")
    if api_key == "":
        api_key = None
    host = args.host if args.host is not None else (os.environ.get("VLLM_HOST") or DEFAULT_HOST)
    port = args.port if args.port is not None else int(os.environ.get("VLLM_PORT") or DEFAULT_PORT)
    model = args.model if args.model is not None else (os.environ.get("VLLM_MODEL") or DEFAULT_MODEL)
    return {
        "host": str(host),
        "port": int(port),
        "model": str(model),
        "api_key": api_key,
        "concurrency": int(args.concurrency),
        "target_prompt_tokens": int(args.target_prompt_tokens),
        "max_tokens": int(args.max_tokens),
        "prompt_style": str(args.prompt_style),
        "temperature": float(args.temperature),
        "no_thinking": bool(getattr(args, "no_thinking", False)),
        "stagger_ms": float(args.stagger_ms),
        "timeout": float(args.timeout),
        "metrics_interval": float(args.metrics_interval),
        "out": args.out,
        "require_zero_capacity_queue": bool(args.require_zero_capacity_queue),
    }


def resolve_api_key(api_key: Optional[str] = None) -> Optional[str]:
    """Return configured key (if any) without raising at import/empty-auth time."""
    key = api_key if api_key is not None else os.environ.get("VLLM_API_KEY")
    return key or None


# ---------------------------------------------------------------------------
# Prompt generation (unique headers + deterministic varied filler + passkey)
# ---------------------------------------------------------------------------
def _make_paragraph(run_id: str, para_owner: str, para_idx: int) -> str:
    seed = hashlib.sha256(f"{run_id}|{para_owner}|{para_idx}".encode()).digest()
    rng = random.Random(int.from_bytes(seed[:8], "big"))
    h = seed.hex()
    marker = f"[blk {run_id}-{para_owner}-{para_idx:06d}-{h[:8]}]"
    tpl = rng.randrange(4)
    if tpl == 0:
        status = ("OK", "WARN", "TRACE", "INFO")[rng.randrange(4)]
        ts = f"2026-12-14T{rng.randrange(24):02d}:{rng.randrange(60):02d}:{rng.randrange(60):02d}Z"
        base = (
            f"ts={ts} service=vllm-tp4 shard={rng.randrange(16):02d} seq={para_idx:06d} "
            f"latency_ms={rng.random() * 100.0:.3f} status={status} trace={h[8:20]}"
        )
    elif tpl == 1:
        adj = ("steady", "sparse", "dense", "bounded", "layered", "adaptive", "compact")[rng.randrange(7)]
        base = (
            f"During phase {rng.randrange(1000)} the pipeline observed {adj} growth across "
            f"{rng.randrange(1, 257)} lanes while operators gathered evidence and verified "
            f"checksum {h[8:24]} for sample {rng.randrange(100000)}."
        )
    elif tpl == 2:
        key = VOCAB[rng.randrange(len(VOCAB))]
        base = (
            f"def handler_{rng.randrange(10000)}(ctx, item): return ctx.get('{key}', item) "
            f"^ {rng.randrange(100000)}  # trace={h[8:20]}"
        )
    else:
        w1 = VOCAB[rng.randrange(len(VOCAB))]
        w2 = VOCAB[rng.randrange(len(VOCAB))]
        base = (
            f"record_id={rng.randrange(1000000):06d} cohort={rng.randrange(32):02d} "
            f"metric_a={rng.random() * 100.0:.2f} metric_b={rng.randrange(1000)} "
            f"flags=0x{h[8:14]} note=\"{w1} {w2}\""
        )
    words = f"{marker} {base}".split()
    while len(words) < 40:
        words.append(VOCAB[rng.randrange(len(VOCAB))])
    return " ".join(words)


def _instruction_for_style(style: str) -> str:
    if style == "needle-short":
        return (
            "The document above contains exactly one hidden passkey token matching "
            "PASSKEY-<two digits>-<six lowercase hex chars>. Output ONLY that exact "
            "PASSKEY token and nothing else."
        )
    return (
        "On line 1 output ONLY the exact PASSKEY token found in the document above. "
        'Starting on line 2, output a numbered checklist with lines "1." through "2000."; '
        "each line must start with its number and a period followed by a short unique note. "
        "Do not output any other preamble or commentary."
    )


def passkey_depth_fraction(req_idx: int) -> float:
    return 0.20 + 0.60 * ((req_idx % 7) / 6.0)


def build_prompt(
    run_id: str,
    req_idx: int,
    n_paras: int,
    style: str,
    passkey: str,
    salt: str,
    para_owner: Optional[str] = None,
    depth_frac: Optional[float] = None,
) -> tuple[str, int, list[str], float]:
    """Build one uniquely keyed prompt; returns (prompt, passkey_para_idx, paras, depth)."""
    owner = para_owner if para_owner is not None else f"r{req_idx:02d}"
    depth = passkey_depth_fraction(req_idx) if depth_frac is None else depth_frac
    passkey_idx = min(max(int(depth * n_paras), 0), max(n_paras - 1, 0))
    header = f"[SESSION run={run_id} req={req_idx:02d} salt={salt}]"
    paras: list[str] = []
    for i in range(n_paras):
        p = _make_paragraph(run_id, owner, i)
        if i == passkey_idx:
            p = p + f" IMPORTANT PASSKEY RECORD {passkey}"
        paras.append(p)
    instruction = _instruction_for_style(style)
    prompt = header + "\n" + "\n".join(paras) + "\n\n" + instruction
    return prompt, passkey_idx, paras, depth


# ---------------------------------------------------------------------------
# Stdlib asyncio HTTP/1.1 client (Content-Length + chunked) & SSE parsing
# ---------------------------------------------------------------------------
class HttpStatusError(RuntimeError):
    def __init__(
        self,
        code: int,
        status_line: str,
        snippet: str,
        host: str,
        port: int,
        api_key_configured: bool,
    ):
        self.code = code
        self.status_line = status_line
        self.snippet = snippet
        msg = f"non-200 HTTP response {status_line!r} from {host}:{port}; body preview: {snippet}"
        if code == 401 and not api_key_configured:
            msg += (
                " [no API key configured: set VLLM_API_KEY or pass --api-key "
                "for this endpoint]"
            )
        super().__init__(msg)


class HttpBodyReader:
    """Line/full reader that decodes Content-Length, chunked, and close-delimited bodies."""

    def __init__(
        self,
        reader: asyncio.StreamReader,
        headers: dict[str, str],
        timeout: float,
    ):
        self._reader = reader
        self._timeout = timeout
        te = headers.get("transfer-encoding", "").lower()
        self._chunked = "chunked" in te
        clen = headers.get("content-length")
        self._remaining: Optional[int] = None
        if not self._chunked and clen is not None:
            try:
                self._remaining = max(0, int(clen.split(",")[0].strip()))
            except ValueError:
                self._remaining = None
        self._chunk_remaining: Optional[int] = None
        self._buf = bytearray()
        self._eof = False

    async def _aw(self, coro: Any) -> Any:
        return await asyncio.wait_for(coro, timeout=self._timeout)

    async def _read_more(self) -> bool:
        if self._eof:
            return False
        if self._chunked:
            if self._chunk_remaining is None:
                size_line = await self._aw(self._reader.readline())
                if not size_line:
                    self._eof = True
                    return False
                raw_size = size_line.split(b";", 1)[0].strip()
                try:
                    size = int(raw_size, 16)
                except ValueError:
                    raise RuntimeError(f"invalid chunk size line: {size_line!r}") from None
                if size == 0:
                    while True:
                        trailer = await self._aw(self._reader.readline())
                        if not trailer or trailer in (b"\r\n", b"\n"):
                            break
                    self._eof = True
                    return False
                self._chunk_remaining = size
            to_read = min(self._chunk_remaining, 65536)
            data = await self._aw(self._reader.read(to_read))
            if not data:
                raise RuntimeError("unexpected EOF inside chunked HTTP body")
            self._buf.extend(data)
            self._chunk_remaining -= len(data)
            if self._chunk_remaining == 0:
                crlf = await self._aw(self._reader.readexactly(2))
                if crlf not in (b"\r\n", b"\n\x00"):
                    # Tolerate bare LF implementations by only validating a leading CR/LF.
                    if crlf[:1] not in (b"\r", b"\n"):
                        raise RuntimeError(f"malformed chunk terminator: {crlf!r}")
                self._chunk_remaining = None
            return True
        if self._remaining is not None:
            if self._remaining <= 0:
                self._eof = True
                return False
            data = await self._aw(self._reader.read(min(65536, self._remaining)))
            if not data:
                self._eof = True
                return False
            self._remaining -= len(data)
        else:
            data = await self._aw(self._reader.read(65536))
            if not data:
                self._eof = True
                return False
        self._buf.extend(data)
        return True

    async def readline(self) -> bytes:
        while True:
            idx = self._buf.find(b"\n")
            if idx >= 0:
                line = bytes(self._buf[: idx + 1])
                del self._buf[: idx + 1]
                return line
            if not await self._read_more():
                if self._buf:
                    line = bytes(self._buf)
                    self._buf.clear()
                    return line
                return b""

    async def read_all(self) -> bytes:
        while await self._read_more():
            pass
        data = bytes(self._buf)
        self._buf.clear()
        return data


async def _read_http_head(
    reader: asyncio.StreamReader, timeout: float
) -> tuple[str, int, dict[str, str]]:
    status_line_b = await asyncio.wait_for(reader.readline(), timeout=timeout)
    if not status_line_b:
        raise RuntimeError("empty HTTP response")
    status_line = status_line_b.decode("latin-1", "replace").strip()
    parts = status_line.split()
    if len(parts) < 2 or not parts[0].startswith("HTTP/"):
        raise RuntimeError(f"malformed HTTP status line: {status_line!r}")
    try:
        code = int(parts[1])
    except ValueError:
        raise RuntimeError(f"malformed HTTP status code: {status_line!r}") from None
    headers: dict[str, str] = {}
    while True:
        line = await asyncio.wait_for(reader.readline(), timeout=timeout)
        if not line or line in (b"\r\n", b"\n"):
            break
        s = line.decode("latin-1", "replace").strip()
        if ":" in s:
            k, v = s.split(":", 1)
            k = k.strip().lower()
            v = v.strip()
            if k in headers:
                headers[k] = headers[k] + ", " + v
            else:
                headers[k] = v
    return status_line, code, headers


async def _open_and_send(
    host: str,
    port: int,
    timeout: float,
    method: str,
    path: str,
    headers: dict[str, str],
    body: bytes,
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter, str, int, dict[str, str]]:
    req_lines = [
        f"{method} {path} HTTP/1.1",
        f"Host: {host}:{port}",
        "Connection: close",
    ]
    for k, v in headers.items():
        req_lines.append(f"{k}: {v}")
    if body:
        req_lines.append(f"Content-Length: {len(body)}")
    raw = ("\r\n".join(req_lines) + "\r\n\r\n").encode("latin-1") + body
    reader: Optional[asyncio.StreamReader] = None
    writer: Optional[asyncio.StreamWriter] = None
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=timeout)
        writer.write(raw)
        await asyncio.wait_for(writer.drain(), timeout=timeout)
        status_line, code, resp_headers = await _read_http_head(reader, timeout)
        return reader, writer, status_line, code, resp_headers
    except Exception:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
        raise


async def _close_writer(writer: Optional[asyncio.StreamWriter]) -> None:
    if writer is None:
        return
    try:
        writer.close()
    except Exception:
        pass
    try:
        await asyncio.wait_for(writer.wait_closed(), timeout=1.0)
    except Exception:
        pass


async def _error_snippet(
    reader: asyncio.StreamReader, headers: dict[str, str], timeout: float, limit: int = 512
) -> str:
    try:
        br = HttpBodyReader(reader, headers, timeout)
        data = await br.read_all()
        return data[:limit].decode("utf-8", "replace").strip()
    except Exception:
        return "<unreadable>"


async def http_request(
    cfg: dict[str, Any],
    method: str,
    path: str,
    body: Optional[bytes] = None,
    extra_headers: Optional[dict[str, str]] = None,
) -> tuple[int, dict[str, str], bytes]:
    host, port, timeout = cfg["host"], cfg["port"], cfg["timeout"]
    headers: dict[str, str] = {}
    if cfg.get("api_key"):
        headers["Authorization"] = f"Bearer {cfg['api_key']}"
    if extra_headers:
        headers.update(extra_headers)
    reader, writer, status_line, code, resp_headers = await _open_and_send(
        host, port, timeout, method, path, headers, body or b""
    )
    try:
        if code != 200:
            snippet = await _error_snippet(reader, resp_headers, timeout)
            raise HttpStatusError(
                code, status_line, snippet, host, port, bool(cfg.get("api_key"))
            )
        br = HttpBodyReader(reader, resp_headers, timeout)
        data = await br.read_all()
        return code, resp_headers, data
    finally:
        await _close_writer(writer)


async def stream_chat_completion(
    cfg: dict[str, Any],
    prompt: str,
    req_idx: int,
    expected_passkey: str,
) -> dict[str, Any]:
    """POST one streaming chat completion; returns content, reasoning, timing, usage."""
    host, port, timeout = cfg["host"], cfg["port"], cfg["timeout"]
    req_body: dict[str, Any] = {
        "model": cfg["model"],
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": cfg["max_tokens"],
        "temperature": cfg["temperature"],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if cfg.get("no_thinking"):
        req_body["chat_template_kwargs"] = {"thinking": False}
    payload = json.dumps(req_body).encode()
    headers = {"Content-Type": "application/json"}
    if cfg.get("api_key"):
        headers["Authorization"] = f"Bearer {cfg['api_key']}"

    t_send = time.perf_counter()
    reader, writer, status_line, code, resp_headers = await _open_and_send(
        host, port, timeout, "POST", "/v1/chat/completions", headers, payload
    )
    try:
        if code != 200:
            snippet = await _error_snippet(reader, resp_headers, timeout)
            raise HttpStatusError(
                code, status_line, snippet, host, port, bool(cfg.get("api_key"))
            )

        body_reader = HttpBodyReader(reader, resp_headers, timeout)
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        first_delta_ts: Optional[float] = None
        last_delta_ts: Optional[float] = None
        usage: Optional[dict[str, Any]] = None
        saw_done = False
        sse_parse_errors = 0
        nonempty_deltas = 0

        while True:
            line = await body_reader.readline()
            if not line:
                break
            s = line.decode("utf-8", "replace").rstrip("\r\n")
            if not s:
                continue
            if not s.startswith("data:"):
                continue
            data = s[5:].lstrip(" ")
            if data == "[DONE]":
                saw_done = True
                break
            if not data:
                continue
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                sse_parse_errors += 1
                continue
            if not isinstance(obj, dict):
                continue
            if isinstance(obj.get("usage"), dict):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                delta = choice.get("delta") or {}
                if not isinstance(delta, dict):
                    continue
                rc = delta.get("reasoning_content")
                if rc is None:
                    rc = delta.get("reasoning")
                content = delta.get("content")
                if isinstance(rc, str) and rc:
                    now = time.perf_counter()
                    if first_delta_ts is None:
                        first_delta_ts = now
                    last_delta_ts = now
                    reasoning_parts.append(rc)
                    nonempty_deltas += 1
                if isinstance(content, str) and content:
                    now = time.perf_counter()
                    if first_delta_ts is None:
                        first_delta_ts = now
                    last_delta_ts = now
                    content_parts.append(content)
                    nonempty_deltas += 1

        total_s = max(time.perf_counter() - t_send, 0.0)
        ttft_s = (first_delta_ts - t_send) if first_delta_ts is not None else total_s
        ttft_s = max(ttft_s, 0.0)
        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)

        if usage is not None:
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(
                usage.get("completion_tokens")
                if usage.get("completion_tokens") is not None
                else nonempty_deltas
            )
            token_source = "usage"
        else:
            prompt_tokens = 0
            completion_tokens = nonempty_deltas
            token_source = "delta_count_fallback"

        if completion_tokens > 1:
            decode_tok_s: Optional[float] = (completion_tokens - 1) / max(
                total_s - ttft_s, 1e-6
            )
        else:
            decode_tok_s = None

        passkey_in_content = expected_passkey in content
        passkey_in_reasoning = expected_passkey in reasoning
        passkey_only_reasoning = passkey_in_reasoning and not passkey_in_content
        if cfg["prompt_style"] == "needle-short":
            passkey_exact = content.strip() == expected_passkey
        else:
            nonempty_lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
            passkey_exact = bool(nonempty_lines) and nonempty_lines[0] == expected_passkey

        return {
            "ok": True,
            "http_status": 200,
            "error": None,
            "content": content,
            "reasoning_content": reasoning,
            "content_len": len(content),
            "reasoning_len": len(reasoning),
            "saw_done": saw_done,
            "sse_parse_errors": sse_parse_errors,
            "ttft_s": ttft_s,
            "total_s": total_s,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "token_source": token_source,
            "decode_tok_s": decode_tok_s,
            "passkey_in_content": passkey_in_content,
            "passkey_in_reasoning": passkey_in_reasoning,
            "passkey_only_in_reasoning": passkey_only_reasoning,
            "passkey_exact": passkey_exact,
        }
    finally:
        await _close_writer(writer)


async def calibrate_prompt_length(
    cfg: dict[str, Any], run_id: str
) -> dict[str, Any]:
    target = cfg["target_prompt_tokens"]
    n_calib = 40 if target > 2000 else 10
    nonce = uuid.uuid4().hex[:16]
    dummy_passkey = "PASSKEY-00-000000"
    prompt, passkey_idx, paras, depth = build_prompt(
        run_id,
        0,
        n_calib,
        cfg["prompt_style"],
        dummy_passkey,
        nonce,
        para_owner=f"c{nonce[:8]}",
    )
    payload = json.dumps(
        {
            "model": cfg["model"],
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": False,
        }
    ).encode()
    status, _headers, body = await http_request(
        cfg,
        "POST",
        "/v1/chat/completions",
        body=payload,
        extra_headers={"Content-Type": "application/json"},
    )
    if status != 200:
        raise RuntimeError(f"calibration failed with HTTP {status}")
    try:
        obj = json.loads(body.decode("utf-8", "replace"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"calibration returned non-JSON body: {body[:200]!r}") from exc
    usage = obj.get("usage") if isinstance(obj, dict) else None
    if not isinstance(usage, dict) or usage.get("prompt_tokens") is None:
        raise RuntimeError(f"calibration response missing usage.prompt_tokens: {body[:300]!r}")
    prompt_tokens = int(usage["prompt_tokens"])
    if prompt_tokens <= 0:
        raise RuntimeError(f"calibration returned invalid prompt_tokens={prompt_tokens}")

    body_chars = sum(len(p) for p in paras)
    total_chars = max(len(prompt), 1)
    framework_fraction = max(0.0, 1.0 - (body_chars / total_chars))
    overhead_tokens = prompt_tokens * min(framework_fraction, 0.5)
    tokens_per_para = max((prompt_tokens - overhead_tokens) / n_calib, 1e-3)
    n_paras = max(
        1,
        int(round((target - overhead_tokens) / tokens_per_para)),
    )
    predicted = overhead_tokens + n_paras * tokens_per_para
    return {
        "n_paras": n_paras,
        "calibration_n_paras": n_calib,
        "calibration_prompt_tokens": prompt_tokens,
        "fixed_overhead_tokens": overhead_tokens,
        "tokens_per_para": tokens_per_para,
        "predicted_prompt_tokens": predicted,
        "target_prompt_tokens": target,
        "calibration_passkey_para_idx": passkey_idx,
        "calibration_depth_fraction": depth,
    }


# ---------------------------------------------------------------------------
# Prometheus /metrics parsing and sampler
# ---------------------------------------------------------------------------
def parse_prometheus_metrics(text: str) -> dict[str, float]:
    running = 0.0
    waiting = 0.0
    waiting_capacity = 0.0
    waiting_deferred = 0.0
    kv_usage = 0.0
    preemptions = 0.0
    found_waiting = False
    found_by_reason = False

    label_re = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)\s*=\s*"((?:\\.|[^"\\])*)"')
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        labels: dict[str, str] = {}
        if "{" in line:
            open_idx = line.find("{")
            close_idx = line.find("}", open_idx)
            if close_idx < 0:
                continue
            name = line[:open_idx].strip()
            labels_str = line[open_idx + 1 : close_idx]
            rest = line[close_idx + 1 :].strip().split()
            if not rest:
                continue
            val_str = rest[0]
            for lk, lv in label_re.findall(labels_str):
                labels[lk] = lv
        else:
            parts = line.split()
            if len(parts) < 2:
                continue
            name = parts[0]
            val_str = parts[1]
        try:
            val = float(val_str)
        except ValueError:
            continue
        if name == "vllm:num_requests_running":
            running += val
        elif name == "vllm:num_requests_waiting":
            waiting += val
            found_waiting = True
        elif name == "vllm:num_requests_waiting_by_reason":
            found_by_reason = True
            reason = labels.get("reason", "")
            if reason == "capacity":
                waiting_capacity += val
            elif reason == "deferred":
                waiting_deferred += val
        elif name == "vllm:kv_cache_usage_perc":
            kv_usage = max(kv_usage, val)
        elif name == "vllm:num_preemptions_total":
            preemptions += val

    if not found_waiting and found_by_reason:
        waiting = waiting_capacity + waiting_deferred
    return {
        "running": running,
        "waiting": waiting,
        "waiting_capacity": waiting_capacity,
        "waiting_deferred": waiting_deferred,
        "kv_cache_usage_perc": kv_usage,
        "preemptions_total": preemptions,
    }


async def scrape_metrics(cfg: dict[str, Any], phase: str = "sample") -> dict[str, Any]:
    t_start = time.perf_counter()
    try:
        _code, _headers, body = await http_request(cfg, "GET", "/metrics")
        parsed = parse_prometheus_metrics(body.decode("utf-8", "replace"))
        parsed["ok"] = True
        parsed["error"] = None
    except Exception as exc:
        parsed = {
            "ok": False,
            "error": str(exc),
            "running": 0.0,
            "waiting": 0.0,
            "waiting_capacity": 0.0,
            "waiting_deferred": 0.0,
            "kv_cache_usage_perc": 0.0,
            "preemptions_total": 0.0,
        }
    parsed["phase"] = phase
    parsed["scrape_duration_s"] = max(time.perf_counter() - t_start, 0.0)
    parsed["wall_ts"] = time.time()
    return parsed


def _fmt_metric_num(v: float) -> str:
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:.1f}"


# ---------------------------------------------------------------------------
# Main benchmark orchestration
# ---------------------------------------------------------------------------
def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    vals = sorted(values)
    if len(vals) == 1:
        return float(vals[0])
    k = (len(vals) - 1) * (p / 100.0)
    f = int(math.floor(k))
    c = int(math.ceil(k))
    if f == c:
        return float(vals[f])
    return float(vals[f] + (vals[c] - vals[f]) * (k - f))


async def run_benchmark(cfg: dict[str, Any]) -> dict[str, Any]:
    concurrency = cfg["concurrency"]
    run_id = uuid.uuid4().hex[:10]
    t_bench_start = time.perf_counter()
    wall_time = time.time()

    calibration = await calibrate_prompt_length(cfg, run_id)
    n_paras = calibration["n_paras"]

    specs: list[dict[str, Any]] = []
    for req_idx in range(concurrency):
        salt = uuid.uuid4().hex[:16]
        passkey = f"PASSKEY-{req_idx:02d}-{uuid.uuid4().hex[:6]}"
        depth = passkey_depth_fraction(req_idx)
        prompt, passkey_idx, _paras, depth = build_prompt(
            run_id,
            req_idx,
            n_paras,
            cfg["prompt_style"],
            passkey,
            salt,
            depth_frac=depth,
        )
        header = prompt.split("\n", 1)[0]
        specs.append(
            {
                "req_idx": req_idx,
                "expected_passkey": passkey,
                "passkey_depth_fraction": depth,
                "passkey_para_idx": passkey_idx,
                "n_paras": n_paras,
                "salt": salt,
                "header": header,
                "prompt": prompt,
                "prompt_chars": len(prompt),
            }
        )

    # Baseline scrape BEFORE launching the C requests.
    baseline = await scrape_metrics(cfg, phase="baseline")

    timeline: list[dict[str, Any]] = []
    progress = {"done": 0}
    stop_event = asyncio.Event()
    t_launch = time.perf_counter()

    def scan_record(rec: dict[str, Any]) -> None:
        rec["t_s"] = max(time.perf_counter() - t_launch, 0.0)

    async def sampler() -> None:
        last_print = t_launch
        base_preempt = (
            float(baseline.get("preemptions_total", 0.0)) if baseline.get("ok") else 0.0
        )
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=cfg["metrics_interval"])
            except asyncio.TimeoutError:
                pass
            if stop_event.is_set():
                break
            rec = await scrape_metrics(cfg, phase="sample")
            scan_record(rec)
            timeline.append(rec)
            now = time.perf_counter()
            if now - last_print >= 10.0:
                kv = float(rec.get("kv_cache_usage_perc", 0.0))
                preempt_d = max(float(rec.get("preemptions_total", 0.0)) - base_preempt, 0.0)
                print(
                    f"[t={now - t_launch:.1f}s] done={progress['done']}/{concurrency} "
                    f"running={_fmt_metric_num(float(rec.get('running', 0.0)))} "
                    f"wait_cap={_fmt_metric_num(float(rec.get('waiting_capacity', 0.0)))} "
                    f"kv={kv * 100.0:.1f}% preempt_d={preempt_d:.1f}",
                    flush=True,
                )
                last_print = now

    sampler_task = asyncio.create_task(sampler())

    async def launch_all() -> list[dict[str, Any]]:
        tasks: list[asyncio.Task[dict[str, Any]]] = []

        async def one(spec: dict[str, Any]) -> dict[str, Any]:
            t_req0 = time.perf_counter()
            rec: dict[str, Any] = {
                "req_idx": spec["req_idx"],
                "expected_passkey": spec["expected_passkey"],
                "passkey_depth_fraction": spec["passkey_depth_fraction"],
                "passkey_para_idx": spec["passkey_para_idx"],
                "n_paras": spec["n_paras"],
                "salt": spec["salt"],
                "header": spec["header"],
                "prompt_chars": spec["prompt_chars"],
                "ok": False,
                "error": None,
                "http_status": None,
                "ttft_s": None,
                "total_s": None,
                "wall_s_from_launch": None,
                "request_wall_s": None,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "decode_tok_s": None,
                "passkey_in_content": False,
                "passkey_in_reasoning": False,
                "passkey_only_in_reasoning": False,
                "passkey_exact": False,
                "content": "",
                "reasoning_content": "",
                "content_len": 0,
                "reasoning_len": 0,
                "saw_done": False,
            }
            try:
                stream_res = await stream_chat_completion(
                    cfg,
                    spec["prompt"],
                    spec["req_idx"],
                    spec["expected_passkey"],
                )
                rec.update(stream_res)
            except Exception as exc:
                rec["ok"] = False
                rec["error"] = str(exc)
                if isinstance(exc, HttpStatusError):
                    rec["http_status"] = exc.code
            finally:
                rec["request_wall_s"] = max(time.perf_counter() - t_req0, 0.0)
                rec["wall_s_from_launch"] = max(time.perf_counter() - t_launch, 0.0)
                progress["done"] += 1
            return rec

        for i, spec in enumerate(specs):
            if i > 0 and cfg["stagger_ms"] > 0.0:
                await asyncio.sleep(cfg["stagger_ms"] / 1000.0)
            tasks.append(asyncio.create_task(one(spec)))
        return await asyncio.gather(*tasks)

    try:
        requests = await launch_all()
        wall_s = max(time.perf_counter() - t_launch, 0.0)
    finally:
        stop_event.set()
        await sampler_task

    final = await scrape_metrics(cfg, phase="final")
    scan_record(final)

    # Summary / derived metrics
    completed_ok = sum(1 for r in requests if r.get("ok"))
    passkey_exact = sum(1 for r in requests if r.get("passkey_exact"))
    total_prompt_tokens = sum(int(r.get("prompt_tokens") or 0) for r in requests)
    mean_prompt_tokens = (
        total_prompt_tokens / completed_ok if completed_ok > 0 else 0.0
    )
    ttfts = [
        float(r["ttft_s"])
        for r in requests
        if r.get("ok") and r.get("ttft_s") is not None
    ]
    max_ttft_s = max(ttfts) if ttfts else 0.0
    ttft_p50_s = percentile(ttfts, 50.0)
    ttft_p95_s = percentile(ttfts, 95.0)
    agg_prompt_tok_s = total_prompt_tokens / max(max_ttft_s, 1e-6)
    decode_vals = [
        float(r["decode_tok_s"])
        for r in requests
        if r.get("decode_tok_s") is not None
    ]
    median_decode_tok_s = float(statistics.median(decode_vals)) if decode_vals else 0.0

    all_scrapes = [baseline] + timeline + [final]
    good_scrapes = [s for s in all_scrapes if s.get("ok")]
    peak_running = max((float(s.get("running", 0.0)) for s in good_scrapes), default=0.0)
    peak_waiting = max((float(s.get("waiting", 0.0)) for s in good_scrapes), default=0.0)
    peak_waiting_capacity = max(
        (float(s.get("waiting_capacity", 0.0)) for s in good_scrapes), default=0.0
    )
    peak_waiting_deferred = max(
        (float(s.get("waiting_deferred", 0.0)) for s in good_scrapes), default=0.0
    )
    peak_kv_usage_perc = max(
        (float(s.get("kv_cache_usage_perc", 0.0)) for s in good_scrapes), default=0.0
    )
    baseline_preemptions = (
        float(baseline.get("preemptions_total", 0.0)) if baseline.get("ok") else 0.0
    )
    if final.get("ok"):
        end_or_max_preemptions = float(final.get("preemptions_total", 0.0))
    else:
        end_or_max_preemptions = max(
            (float(s.get("preemptions_total", 0.0)) for s in good_scrapes), default=0.0
        )
    preemptions_delta = max(end_or_max_preemptions - baseline_preemptions, 0.0)

    failed_gates: list[str] = []
    if completed_ok != concurrency:
        failed_gates.append(f"completed_ok {completed_ok}/{concurrency} != {concurrency}")
    if passkey_exact != concurrency:
        failed_gates.append(f"passkey_exact {passkey_exact}/{concurrency} != {concurrency}")
    if abs(preemptions_delta) > 1e-9:
        failed_gates.append(f"preemptions_delta {preemptions_delta:g} != 0")
    if cfg["require_zero_capacity_queue"] and abs(peak_waiting_capacity) > 1e-9:
        failed_gates.append(
            f"peak_waiting_capacity {peak_waiting_capacity:g} != 0 "
            "(zero-capacity-queue gate)"
        )

    summary = {
        "concurrency": concurrency,
        "completed_ok": completed_ok,
        "passkey_exact": passkey_exact,
        "total_prompt_tokens": total_prompt_tokens,
        "mean_prompt_tokens": mean_prompt_tokens,
        "wall_s": wall_s,
        "agg_prompt_tok_s": agg_prompt_tok_s,
        "max_ttft_s": max_ttft_s,
        "ttft_p50_s": ttft_p50_s,
        "ttft_p95_s": ttft_p95_s,
        "ttft_max_s": max_ttft_s,
        "median_decode_tok_s": median_decode_tok_s,
        "peak_running": peak_running,
        "peak_waiting": peak_waiting,
        "peak_waiting_capacity": peak_waiting_capacity,
        "peak_waiting_deferred": peak_waiting_deferred,
        "peak_kv_usage_perc": peak_kv_usage_perc,
        "preemptions_delta": preemptions_delta,
        "baseline_preemptions": baseline_preemptions,
        "end_or_max_preemptions": end_or_max_preemptions,
        "failed_gates": failed_gates,
        "gates_passed": len(failed_gates) == 0,
    }

    metrics_summary = {
        "baseline": baseline,
        "final": final,
        "peak_running": peak_running,
        "peak_waiting": peak_waiting,
        "peak_waiting_capacity": peak_waiting_capacity,
        "peak_waiting_deferred": peak_waiting_deferred,
        "peak_kv_usage_perc": peak_kv_usage_perc,
        "preemptions_delta": preemptions_delta,
        "timeline": timeline,
    }

    return {
        "metadata": {
            "wall_time": wall_time,
            "wall_time_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(wall_time)),
            "run_id": run_id,
            "host": cfg["host"],
            "port": cfg["port"],
            "model": cfg["model"],
            "concurrency": concurrency,
            "target_prompt_tokens": cfg["target_prompt_tokens"],
            "prompt_style": cfg["prompt_style"],
            "max_tokens": cfg["max_tokens"],
            "temperature": cfg["temperature"],
            "stagger_ms": cfg["stagger_ms"],
            "timeout": cfg["timeout"],
            "metrics_interval": cfg["metrics_interval"],
            "require_zero_capacity_queue": cfg["require_zero_capacity_queue"],
            "api_key_configured": bool(cfg.get("api_key")),
            "calibration": calibration,
            "total_run_s": max(time.perf_counter() - t_bench_start, 0.0),
        },
        "summary": summary,
        "metrics": metrics_summary,
        "requests": requests,
    }


def format_report(result: dict[str, Any]) -> str:
    s = result["summary"]
    m = result["metadata"]
    c = m["concurrency"]
    cal = m["calibration"]
    lines = [
        "===== 32-Way Concurrent Long-Context Stress Benchmark =====",
        f"run_id={m['run_id']} endpoint=http://{m['host']}:{m['port']} model={m['model']}",
        f"concurrency={c} prompt_style={m['prompt_style']} target_prompt_tokens={m['target_prompt_tokens']}",
        f"calibration: n_calib={cal['calibration_n_paras']} cal_tokens={cal['calibration_prompt_tokens']} "
        f"overhead_tokens={cal['fixed_overhead_tokens']:.1f} "
        f"tokens_per_para={cal['tokens_per_para']:.3f} -> n_paras={cal['n_paras']} "
        f"(predicted={cal['predicted_prompt_tokens']:.0f})",
        f"completed_ok={s['completed_ok']}/{c}",
        f"passkey_exact={s['passkey_exact']}/{c}",
        f"total_prompt_tokens={s['total_prompt_tokens']}",
        f"mean_prompt_tokens={s['mean_prompt_tokens']:.1f}",
        f"wall_s={s['wall_s']:.3f}",
        f"agg_prompt_tok_s={s['agg_prompt_tok_s']:.2f}",
        f"ttft_p50_s={s['ttft_p50_s']:.3f} ttft_p95_s={s['ttft_p95_s']:.3f} ttft_max_s={s['ttft_max_s']:.3f}",
        f"median_decode_tok_s={s['median_decode_tok_s']:.2f}",
        f"peak_running={_fmt_metric_num(s['peak_running'])} peak_waiting={_fmt_metric_num(s['peak_waiting'])} "
        f"peak_waiting_capacity={_fmt_metric_num(s['peak_waiting_capacity'])} "
        f"peak_waiting_deferred={_fmt_metric_num(s['peak_waiting_deferred'])}",
        f"peak_kv_usage_perc={s['peak_kv_usage_perc']:.4f}",
        f"preemptions_delta={s['preemptions_delta']:g}",
    ]
    if s["gates_passed"]:
        lines.append("GATES: PASS")
    else:
        lines.append("GATES: FAIL -> " + "; ".join(s["failed_gates"]))
    return "\n".join(lines)


def finalize_summary(result: dict[str, Any], cfg: dict[str, Any]) -> int:
    print(format_report(result), flush=True)
    out_path = cfg.get("out")
    if out_path:
        path = Path(str(out_path)).expanduser()
        if path.parent and str(path.parent):
            path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
        print(f"wrote JSON summary to {path}", flush=True)
    if result["summary"]["gates_passed"]:
        return 0
    print(
        "FAILED GATES: " + "; ".join(result["summary"]["failed_gates"]),
        file=sys.stderr,
        flush=True,
    )
    return 1


# ---------------------------------------------------------------------------
# Self-test mock vLLM server and selftest driver
# ---------------------------------------------------------------------------
class MockVllmServer:
    def __init__(
        self,
        *,
        waiting_capacity_injection: float = 0.0,
        mismatch_passkey: bool = False,
        preemption_base: float = 5.0,
        preemption_final: Optional[float] = None,
        first_delta_delay: float = 0.05,
        chunk_delay: float = 0.0,
    ):
        self.waiting_capacity_injection = waiting_capacity_injection
        self.mismatch_passkey = mismatch_passkey
        self.preemption_base = preemption_base
        self.preemption_final = (
            preemption_final if preemption_final is not None else preemption_base
        )
        self.first_delta_delay = first_delta_delay
        self.chunk_delay = chunk_delay
        self._server: Optional[asyncio.AbstractServer] = None
        self.port = 0
        self.scrape_count = 0
        self.chunked_scrapes = 0
        self.content_length_scrapes = 0
        self.active_streams = 0
        self.completed_streams = 0
        self.calibration_requests: list[dict[str, Any]] = []
        self.stream_requests: list[dict[str, Any]] = []

    async def start(self) -> int:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        sock = self._server.sockets[0]
        self.port = int(sock.getsockname()[1])
        return self.port

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            try:
                await asyncio.wait_for(self._server.wait_closed(), timeout=5.0)
            except Exception:
                pass
            self._server = None

    async def _read_request(
        self, reader: asyncio.StreamReader
    ) -> tuple[str, str, dict[str, str], bytes]:
        line = await reader.readline()
        if not line:
            return "", "", {}, b""
        parts = line.decode("latin-1", "replace").split()
        method = parts[0] if parts else ""
        path = parts[1] if len(parts) > 1 else ""
        headers: dict[str, str] = {}
        while True:
            hline = await reader.readline()
            if not hline or hline in (b"\r\n", b"\n"):
                break
            s = hline.decode("latin-1", "replace").strip()
            if ":" in s:
                k, v = s.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        body = b""
        clen = headers.get("content-length")
        if clen:
            try:
                n = int(clen)
            except ValueError:
                n = 0
            if n > 0:
                body = await reader.readexactly(n)
        return method, path, headers, body

    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            method, path, headers, body = await self._read_request(reader)
            if not method:
                return
            clean_path = path.split("?", 1)[0]
            if method == "GET" and clean_path == "/metrics":
                await self._handle_metrics(writer)
            elif method == "POST" and clean_path == "/v1/chat/completions":
                await self._handle_chat(reader, writer, headers, body)
            else:
                payload = b'{"error":"not found"}'
                writer.write(
                    b"HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode()
                    + payload
                )
                await writer.drain()
        except Exception:
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    def _metrics_text(self) -> bytes:
        active = float(self.active_streams)
        waiting_cap = (
            float(self.waiting_capacity_injection) if self.active_streams > 0 else 0.0
        )
        waiting = waiting_cap
        kv = min(0.95, 0.10 + 0.08 * self.active_streams) if self.active_streams > 0 else 0.10
        preemptions = (
            self.preemption_final
            if self.completed_streams >= 1
            else self.preemption_base
        )
        text = (
            "# HELP vllm:num_requests_running Number of requests currently running.\n"
            "# TYPE vllm:num_requests_running gauge\n"
            f'vllm:num_requests_running{{model_name="mock-model"}} {active}\n'
            "# HELP vllm:num_requests_waiting Number of requests waiting.\n"
            "# TYPE vllm:num_requests_waiting gauge\n"
            f'vllm:num_requests_waiting{{model_name="mock-model"}} {waiting}\n'
            "# HELP vllm:num_requests_waiting_by_reason Waiting requests by reason.\n"
            "# TYPE vllm:num_requests_waiting_by_reason gauge\n"
            f'vllm:num_requests_waiting_by_reason{{model_name="mock-model",reason="capacity"}} {waiting_cap}\n'
            f'vllm:num_requests_waiting_by_reason{{reason="deferred",model_name="mock-model"}} 0.0\n'
            "# HELP vllm:kv_cache_usage_perc KV-cache usage ratio.\n"
            "# TYPE vllm:kv_cache_usage_perc gauge\n"
            f'vllm:kv_cache_usage_perc{{model_name="mock-model"}} {kv}\n'
            "# HELP vllm:num_preemptions_total Total preemptions.\n"
            "# TYPE vllm:num_preemptions_total counter\n"
            f'vllm:num_preemptions_total{{model_name="mock-model"}} {preemptions}\n'
        )
        return text.encode()

    async def _handle_metrics(self, writer: asyncio.StreamWriter) -> None:
        self.scrape_count += 1
        body = self._metrics_text()
        if self.scrape_count % 2 == 1:
            self.chunked_scrapes += 1
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\n"
                b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
            )
            # Split into multiple chunks to exercise chunk reassembly.
            cuts = [0, len(body) // 3, (2 * len(body)) // 3, len(body)]
            for a, b in zip(cuts, cuts[1:]):
                chunk = body[a:b]
                if chunk:
                    writer.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
            writer.write(b"0\r\n\r\n")
        else:
            self.content_length_scrapes += 1
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\n"
                + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                + body
            )
        await writer.drain()

    async def _handle_chat(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        headers: dict[str, str],
        body: bytes,
    ) -> None:
        try:
            obj = json.loads(body.decode("utf-8", "replace"))
        except json.JSONDecodeError:
            payload = b'{"error":"bad json"}'
            writer.write(
                b"HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode()
                + payload
            )
            await writer.drain()
            return
        messages = obj.get("messages") or []
        prompt = ""
        if messages and isinstance(messages[0], dict):
            prompt = str(messages[0].get("content") or "")
        prompt_tokens = max(1, len(prompt.split()))
        stream = bool(obj.get("stream", False))
        max_tokens = int(obj.get("max_tokens") or 0)

        if not stream:
            self.calibration_requests.append(
                {
                    "prompt": prompt,
                    "max_tokens": max_tokens,
                    "temperature": obj.get("temperature"),
                    "prompt_tokens": prompt_tokens,
                    "header": prompt.split("\n", 1)[0],
                }
            )
            resp = {
                "id": f"chatcmpl-cal-{uuid.uuid4().hex[:8]}",
                "object": "chat.completion",
                "model": obj.get("model", "mock-model"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "OK"},
                        "finish_reason": "length",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": 1,
                    "total_tokens": prompt_tokens + 1,
                },
            }
            payload = json.dumps(resp).encode()
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode()
                + payload
            )
            await writer.drain()
            return

        m = _PASSKEY_RE.search(prompt)
        expected_passkey = m.group(0) if m else "PASSKEY-00-000000"
        self.stream_requests.append(
            {
                "header": prompt.split("\n", 1)[0],
                "prompt_prefix": prompt[:80],
                "prompt_chars": len(prompt),
                "prompt_words": len(prompt.split()),
                "passkey": expected_passkey,
                "max_tokens": max_tokens,
                "is_hold": "2000." in prompt or "numbered checklist" in prompt,
            }
        )
        self.active_streams += 1
        try:
            if self.first_delta_delay > 0:
                await asyncio.sleep(self.first_delta_delay)
            out_passkey = expected_passkey
            if self.mismatch_passkey:
                if out_passkey.endswith("000000"):
                    out_passkey = out_passkey[:-6] + "abcdef"
                else:
                    out_passkey = out_passkey[:-6] + "000000"
            is_hold = "2000." in prompt or "numbered checklist" in prompt
            if is_hold:
                chunks = [
                    out_passkey,
                    "\n1. ",
                    "unique note alpha for prefill overlap\n2. unique note beta\n3. unique note gamma\n",
                ]
            else:
                chunks = [out_passkey]
            completion_tokens = max(1, len(" ".join(chunks).split()))

            chat_id = f"chatcmpl-{uuid.uuid4().hex[:10]}"
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                b"Cache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n"
                b"Connection: close\r\n\r\n"
            )
            await writer.drain()

            async def send_event(data_obj: Any) -> None:
                data_str = data_obj if isinstance(data_obj, str) else json.dumps(data_obj)
                event = f"data: {data_str}\n\n".encode()
                writer.write(f"{len(event):x}\r\n".encode() + event + b"\r\n")
                await writer.drain()

            for idx, piece in enumerate(chunks):
                if idx > 0 and self.chunk_delay > 0:
                    await asyncio.sleep(self.chunk_delay)
                await send_event(
                    {
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "model": obj.get("model", "mock-model"),
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": piece},
                                "finish_reason": None,
                            }
                        ],
                    }
                )
            await send_event(
                {
                    "id": chat_id,
                    "object": "chat.completion.chunk",
                    "model": obj.get("model", "mock-model"),
                    "choices": [
                        {"index": 0, "delta": {}, "finish_reason": "stop"}
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                }
            )
            await send_event("[DONE]")
            writer.write(b"0\r\n\r\n")
            await writer.drain()
        finally:
            self.active_streams -= 1
            self.completed_streams += 1


def _selftest_assert(cond: bool, msg: str, captured_stdout: str = "") -> None:
    if cond:
        return
    detail = f"{msg}"
    if captured_stdout:
        detail += "\n--- captured benchmark output ---\n" + captured_stdout[-3000:]
    raise AssertionError(detail)


def _selftest_check_import_without_api_key() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env.pop("VLLM_API_KEY", None)
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(repo_root)!r}); "
        "import benchmarks.stress_32way_longctx as m; "
        "assert m.resolve_api_key() is None; "
        "print('import ok')"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=20,
    )
    if res.returncode != 0 or "import ok" not in res.stdout:
        raise AssertionError(
            f"clean import with VLLM_API_KEY unset failed: rc={res.returncode} "
            f"stdout={res.stdout!r} stderr={res.stderr!r}"
        )


async def run_selftest() -> int:
    print("Running stress_32way_longctx selftest...", flush=True)
    _selftest_check_import_without_api_key()
    print("[selftest] PASS import with VLLM_API_KEY unset", flush=True)

    saved_key = os.environ.pop("VLLM_API_KEY", None)
    script_dir = Path(__file__).resolve().parent
    try:
        with tempfile.TemporaryDirectory(
            prefix=".stress32_selftest_", dir=str(script_dir)
        ) as tmpdir:
            tmp = Path(tmpdir)

            # Case 1: happy path (C=8, target 4000, needle-hold, JSON out).
            out1 = tmp / "nested" / "case1.json"
            mock1 = MockVllmServer(first_delta_delay=0.06)
            await mock1.start()
            try:
                argv = [
                    "--host", "127.0.0.1",
                    "--port", str(mock1.port),
                    "--model", "mock-model",
                    "--concurrency", "8",
                    "--target-prompt-tokens", "4000",
                    "--prompt-style", "needle-hold",
                    "--max-tokens", "64",
                    "--temperature", "0.0",
                    "--metrics-interval", "0.02",
                    "--timeout", "10",
                    "--out", str(out1),
                ]
                cfg = config_from_args(parse_args(argv))
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    result1 = await run_benchmark(cfg)
                    rc1 = finalize_summary(result1, cfg)
                captured1 = buf.getvalue()
                s1 = result1["summary"]
                _selftest_assert(rc1 == 0, f"case1 expected rc=0, got {rc1}", captured1)
                _selftest_assert(
                    s1["completed_ok"] == 8, f"case1 completed_ok={s1['completed_ok']}", captured1
                )
                _selftest_assert(
                    s1["passkey_exact"] == 8, f"case1 passkey_exact={s1['passkey_exact']}", captured1
                )
                _selftest_assert(
                    s1["peak_waiting_capacity"] == 0,
                    f"case1 peak_waiting_capacity={s1['peak_waiting_capacity']}",
                    captured1,
                )
                _selftest_assert(
                    s1["preemptions_delta"] == 0,
                    f"case1 preemptions_delta={s1['preemptions_delta']}",
                    captured1,
                )
                _selftest_assert(
                    len(mock1.calibration_requests) == 1,
                    f"case1 calibration count={len(mock1.calibration_requests)}",
                    captured1,
                )
                cal = mock1.calibration_requests[0]
                _selftest_assert(
                    cal["max_tokens"] == 1 and cal["temperature"] == 0.0,
                    f"case1 calibration request weird: {cal}",
                    captured1,
                )
                _selftest_assert(
                    result1["metadata"]["calibration"]["calibration_n_paras"] == 40,
                    f"case1 calibration paragraphs="
                    f"{result1['metadata']['calibration']['calibration_n_paras']}",
                    captured1,
                )
                _selftest_assert(
                    len(mock1.stream_requests) == 8,
                    f"case1 stream request count={len(mock1.stream_requests)}",
                    captured1,
                )
                headers = [r["header"] for r in mock1.stream_requests]
                prefixes = [r["prompt_prefix"] for r in mock1.stream_requests]
                _selftest_assert(
                    len(set(headers)) == 8 and len(set(prefixes)) == 8,
                    f"case1 headers not unique: {headers}",
                    captured1,
                )
                _selftest_assert(
                    all(h.startswith("[SESSION run=") for h in headers),
                    f"case1 missing SESSION header: {headers[:2]}",
                    captured1,
                )
                _selftest_assert(
                    len({r["passkey"] for r in mock1.stream_requests}) == 8,
                    "case1 passkeys not unique across requests",
                    captured1,
                )
                mean_pt = s1["mean_prompt_tokens"]
                _selftest_assert(
                    abs(mean_pt - 4000.0) / 4000.0 <= 0.02,
                    f"case1 mean_prompt_tokens={mean_pt:.1f} not within 2% of 4000",
                    captured1,
                )
                _selftest_assert(
                    mock1.chunked_scrapes >= 1 and mock1.content_length_scrapes >= 1,
                    f"case1 metrics scrape transfer mixes not covered: "
                    f"chunked={mock1.chunked_scrapes} cl={mock1.content_length_scrapes}",
                    captured1,
                )
                _selftest_assert(out1.exists(), "case1 JSON --out was not written", captured1)
                parsed = json.loads(out1.read_text(encoding="utf-8"))
                _selftest_assert(
                    parsed["summary"]["completed_ok"] == 8
                    and parsed["summary"]["passkey_exact"] == 8
                    and len(parsed["requests"]) == 8
                    and len(parsed["metrics"]["timeline"]) >= 1
                    and parsed["metadata"]["run_id"],
                    "case1 JSON summary structure invalid",
                    captured1,
                )
            finally:
                await mock1.stop()
            print("[selftest] PASS case1 happy path (C=8, 4000 tok, JSON out)", flush=True)

            # Case 2: capacity queue injection -> exit 1.
            out2 = tmp / "case2.json"
            mock2 = MockVllmServer(
                waiting_capacity_injection=2.0, first_delta_delay=0.25
            )
            await mock2.start()
            try:
                argv2 = [
                    "--host", "127.0.0.1",
                    "--port", str(mock2.port),
                    "--model", "mock-model",
                    "--concurrency", "4",
                    "--target-prompt-tokens", "4000",
                    "--prompt-style", "needle-hold",
                    "--max-tokens", "64",
                    "--metrics-interval", "0.02",
                    "--timeout", "10",
                    "--out", str(out2),
                ]
                cfg2 = config_from_args(parse_args(argv2))
                buf2 = io.StringIO()
                with contextlib.redirect_stdout(buf2):
                    result2 = await run_benchmark(cfg2)
                    rc2 = finalize_summary(result2, cfg2)
                captured2 = buf2.getvalue()
                s2 = result2["summary"]
                _selftest_assert(rc2 == 1, f"case2 expected rc=1, got {rc2}", captured2)
                _selftest_assert(
                    s2["peak_waiting_capacity"] >= 2.0,
                    f"case2 peak_waiting_capacity={s2['peak_waiting_capacity']}",
                    captured2,
                )
                _selftest_assert(
                    any("peak_waiting_capacity" in g for g in s2["failed_gates"]),
                    f"case2 missing capacity gate failure: {s2['failed_gates']}",
                    captured2,
                )
            finally:
                await mock2.stop()
            print("[selftest] PASS case2 capacity-queue injection fails gate", flush=True)

            # Case 3: passkey mismatch injection -> exit 1.
            out3 = tmp / "case3.json"
            mock3 = MockVllmServer(mismatch_passkey=True, first_delta_delay=0.01)
            await mock3.start()
            try:
                argv3 = [
                    "--host", "127.0.0.1",
                    "--port", str(mock3.port),
                    "--model", "mock-model",
                    "--concurrency", "4",
                    "--target-prompt-tokens", "4000",
                    "--prompt-style", "needle-short",
                    "--max-tokens", "16",
                    "--metrics-interval", "0.02",
                    "--timeout", "10",
                    "--out", str(out3),
                ]
                cfg3 = config_from_args(parse_args(argv3))
                buf3 = io.StringIO()
                with contextlib.redirect_stdout(buf3):
                    result3 = await run_benchmark(cfg3)
                    rc3 = finalize_summary(result3, cfg3)
                captured3 = buf3.getvalue()
                s3 = result3["summary"]
                _selftest_assert(rc3 == 1, f"case3 expected rc=1, got {rc3}", captured3)
                _selftest_assert(
                    s3["passkey_exact"] == 0,
                    f"case3 passkey_exact={s3['passkey_exact']}",
                    captured3,
                )
                _selftest_assert(
                    any("passkey_exact" in g for g in s3["failed_gates"]),
                    f"case3 missing passkey gate failure: {s3['failed_gates']}",
                    captured3,
                )
            finally:
                await mock3.stop()
            print("[selftest] PASS case3 passkey-mismatch injection fails gate", flush=True)

            # Case 4: preemption delta injection (5 -> 6) -> exit 1.
            out4 = tmp / "case4.json"
            mock4 = MockVllmServer(
                preemption_base=5.0, preemption_final=6.0, first_delta_delay=0.02
            )
            await mock4.start()
            try:
                argv4 = [
                    "--host", "127.0.0.1",
                    "--port", str(mock4.port),
                    "--model", "mock-model",
                    "--concurrency", "2",
                    "--target-prompt-tokens", "4000",
                    "--prompt-style", "needle-hold",
                    "--max-tokens", "32",
                    "--metrics-interval", "0.02",
                    "--timeout", "10",
                    "--out", str(out4),
                ]
                cfg4 = config_from_args(parse_args(argv4))
                buf4 = io.StringIO()
                with contextlib.redirect_stdout(buf4):
                    result4 = await run_benchmark(cfg4)
                    rc4 = finalize_summary(result4, cfg4)
                captured4 = buf4.getvalue()
                s4 = result4["summary"]
                _selftest_assert(rc4 == 1, f"case4 expected rc=1, got {rc4}", captured4)
                _selftest_assert(
                    abs(s4["preemptions_delta"] - 1.0) < 1e-9,
                    f"case4 preemptions_delta={s4['preemptions_delta']}",
                    captured4,
                )
                _selftest_assert(
                    any("preemptions_delta" in g for g in s4["failed_gates"]),
                    f"case4 missing preemption gate failure: {s4['failed_gates']}",
                    captured4,
                )
            finally:
                await mock4.stop()
            print("[selftest] PASS case4 preemption-delta injection fails gate", flush=True)
    finally:
        if saved_key is not None:
            os.environ["VLLM_API_KEY"] = saved_key

    print("SELFTEST PASS", flush=True)
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if args.selftest:
        return asyncio.run(run_selftest())
    try:
        cfg = config_from_args(args)
    except Exception as exc:
        print(f"ERROR: invalid configuration: {exc}", file=sys.stderr)
        return 1
    try:
        result = asyncio.run(run_benchmark(cfg))
    except Exception as exc:
        print(f"ERROR: benchmark failed before summary: {exc}", file=sys.stderr)
        return 1
    return finalize_summary(result, cfg)


if __name__ == "__main__":
    sys.exit(main())
