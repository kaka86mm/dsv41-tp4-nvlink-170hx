#!/usr/bin/env python3
"""Steady-state full-batch tok/s & inter-step ms benchmark for Track E.

Measures `T=0` vs `T=1.0 top_p=1.0` (Track E Path 1, TP-local probabilistic
sampling) vs `T=1.0 top_p=0.95` (Track E Path 2, chunked `HierNv12` BF16 AG) on a
live OpenAI-compatible `/v1/chat/completions` SSE endpoint.

Config is resolved **at call time** (never at import time) from CLI flags and/or
environment variables, and a missing `VLLM_API_KEY` only fails when the
benchmark is actually invoked:

  --host        VLLM_HOST                 (default 127.0.0.1)
  --port        VLLM_PORT                 (default 8000)
  --model       VLLM_MODEL                (default deepseek-ai/DeepSeek-V4.1-Flash)
  --out         TRACK_E_OUT_JSONL         (default ./track_e_live_ab.jsonl)
  --timeout                               (default 180.0 s per socket operation)
  --max-tokens                            (default 500 decode tokens per request)
  --api-key     VLLM_API_KEY

`bench_case(workload, c, temp, top_p, max_tokens=500, ...)` is importable and
callable without any environment setup (as long as an API key is supplied).

Metric definitions (all windows are half-open intervals `(t0, t1]`, where
`t0 = max(first_delta_ts)` and `t1 = min(last_delta_ts)` over the batch):
  * `step_ms` / `med_step_ms` — mean / median of the inter-step intervals inside
    `(t0, t1]`, after clustering SSE chunks whose gap to the *previous* chunk is
    `<= 2.5 ms` (one speculative step can emit several chunks).
  * `full_batch_tok_s` — batch completion tokens inside `(t0, t1]` / window.
  * `est_acc` — `total_tokens / total_steps` over the whole request lifetime.
  * `win_est_acc` — `win_toks / win_steps` restricted to `(t0, t1]` (steady state).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
DEFAULT_OUT_JSONL = "./track_e_live_ab.jsonl"
DEFAULT_TIMEOUT = 180.0

# SSE chunks arriving within this gap of the PREVIOUS chunk belong to the same
# speculative step (a step that emits several tokens produces several chunks).
BURST_GAP_S = 0.0025
# A stream needs at least this many content deltas to count as a valid stream.
MIN_EVENTS = 5

PROMPTS = {
    "counting": "Count from 1 to 600, one number per line, no extra text or commentary.",
    "code": "Write a complete, production-quality Python implementation of a Red-Black tree with insert, delete, search, rotations, validation, and comprehensive unit tests.",
    "prose": "Write a deep, comprehensive technical essay on distributed consensus algorithms, comparing Paxos, Raft, PBFT, and HotStuff across safety, liveness, leader election, and tail latency.",
}


# ---------------------------------------------------------------------------
# Config resolution (no import-time environment access)
# ---------------------------------------------------------------------------
def resolve_api_key(api_key: str | None = None) -> str:
    """Return the bearer token, or raise when the benchmark is run without one."""
    key = api_key or os.environ.get("VLLM_API_KEY")
    if not key:
        raise RuntimeError(
            "no API key configured: set VLLM_API_KEY in the environment or pass --api-key"
        )
    return key


def resolve_settings(
    host: str | None = None,
    port: int | None = None,
    model: str | None = None,
    api_key: str | None = None,
    timeout: float | None = None,
) -> dict:
    """Resolve endpoint config from explicit args -> env -> built-in defaults."""
    return {
        "host": host or os.environ.get("VLLM_HOST") or DEFAULT_HOST,
        "port": int(port if port is not None else (os.environ.get("VLLM_PORT") or DEFAULT_PORT)),
        "model": model or os.environ.get("VLLM_MODEL") or DEFAULT_MODEL,
        "api_key": resolve_api_key(api_key),
        "timeout": float(timeout if timeout is not None else DEFAULT_TIMEOUT),
    }


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------
def parse_status_code(status_line: bytes) -> int:
    """Parse `HTTP/1.1 200 OK` -> 200, raising on anything malformed."""
    parts = status_line.decode("latin-1", "replace").split()
    if len(parts) < 2 or not parts[0].startswith("HTTP/"):
        raise RuntimeError(f"malformed HTTP status line: {status_line!r}")
    try:
        return int(parts[1])
    except ValueError:
        raise RuntimeError(f"malformed HTTP status code: {status_line!r}") from None


async def _error_preview(reader, timeout: float, limit: int = 512) -> str:
    """Best-effort read of the error body for the raised message."""
    try:
        raw = await asyncio.wait_for(reader.read(limit), timeout=timeout)
    except Exception:
        return "<unreadable>"
    return raw.decode("utf-8", "replace").strip()[:limit]


async def stream_one(
    prompt: str,
    temp: float,
    top_p: float,
    max_tokens: int,
    idx: int,
    cfg: dict,
):
    """Stream one completion, returning its delta timestamps and token usage."""
    host, port, timeout = cfg["host"], cfg["port"], cfg["timeout"]
    payload = json.dumps({
        "model": cfg["model"],
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking": False},
    }).encode()
    req = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Authorization: Bearer {cfg['api_key']}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode() + payload

    reader = writer = None
    events = []  # content-delta arrival timestamps (perf_counter)
    comp_tokens = 0
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port), timeout=timeout
        )
        t_send = time.perf_counter()
        writer.write(req)
        await asyncio.wait_for(writer.drain(), timeout=timeout)

        status_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
        if not status_line:
            raise RuntimeError(f"[req {idx}] empty HTTP response from {host}:{port}")
        code = parse_status_code(status_line)
        if code != 200:
            preview = await _error_preview(reader, timeout)
            raise RuntimeError(
                f"[req {idx}] non-200 response "
                f"{status_line.decode('latin-1', 'replace').strip()!r} "
                f"from {host}:{port}; body preview: {preview}"
            )

        # Read headers
        chunked = False
        while True:
            line = await asyncio.wait_for(reader.readline(), timeout=timeout)
            if not line or line == b"\r\n":
                break
            if line.lower().startswith(b"transfer-encoding:") and b"chunked" in line.lower():
                chunked = True

        buf = b""

        async def read_body_chunk() -> bytes:
            if not chunked:
                return await asyncio.wait_for(reader.read(65536), timeout=timeout)
            sz_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
            if not sz_line:
                return b""
            sz = int(sz_line.strip().split(b";", 1)[0], 16)
            if sz == 0:
                await asyncio.wait_for(reader.readline(), timeout=timeout)
                return b""
            data = await asyncio.wait_for(reader.readexactly(sz), timeout=timeout)
            await asyncio.wait_for(reader.readline(), timeout=timeout)
            return data

        while True:
            raw = await read_body_chunk()
            if not raw:
                break
            buf += raw
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line.startswith(b"data: ") or line == b"data: [DONE]":
                    continue
                ts = time.perf_counter()
                d = json.loads(line[6:].decode("utf-8", "ignore"))
                if d.get("usage"):
                    comp_tokens = d["usage"].get("completion_tokens", comp_tokens)
                choices = d.get("choices")
                if choices:
                    delta = choices[0].get("delta", {})
                    txt = delta.get("content") or delta.get("reasoning_content") or ""
                    if txt:
                        events.append(ts)
    finally:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
            try:
                await writer.wait_closed()
            except Exception:
                pass
    return {"idx": idx, "t_send": t_send, "events": events, "comp_tokens": comp_tokens}


# ---------------------------------------------------------------------------
# Steady-state metric aggregation
# ---------------------------------------------------------------------------
def cluster_steps(events, gap_s: float = BURST_GAP_S):
    """Group chunk timestamps into speculative steps.

    Each chunk is compared with the **previous chunk** (chained gap), not with
    the cluster start: a multi-token burst whose chunks are each `< gap_s` apart
    is one step even when the burst spans `> gap_s` end-to-end.
    """
    steps = []
    prev = None
    for ts in events:
        if prev is None or ts - prev > gap_s:
            steps.append(ts)
        prev = ts
    return steps


def aggregate_window(results) -> dict:
    """Compute the steady-state full-batch window metrics for one benchmark case.

    Raises `RuntimeError` on a degenerate window (`t1 <= t0`) and whenever a
    request reports no completion tokens (usage accounting is mandatory).
    """
    if not results:
        raise RuntimeError("no valid streams to aggregate")
    for r in results:
        if not r.get("events"):
            raise RuntimeError(f"stream {r.get('idx')} produced no content deltas")
        if not r.get("comp_tokens"):
            raise RuntimeError(
                f"stream {r.get('idx')} reported no completion_tokens "
                f"(got {r.get('comp_tokens')!r}); is stream_options.include_usage honoured?"
            )
    t0 = max(r["events"][0] for r in results)
    t1 = min(r["events"][-1] for r in results)
    if t1 <= t0:
        raise RuntimeError(
            f"degenerate full-batch window: t1 ({t1:.6f}) <= t0 ({t0:.6f}); "
            f"no steady-state overlap across {len(results)} streams"
        )

    step_dts = []      # inter-step intervals (ms) inside (t0, t1]
    win_toks = 0.0
    win_events = 0
    win_steps = 0
    tot_toks = 0
    tot_steps = 0
    for r in results:
        ev = r["events"]
        steps = cluster_steps(ev)
        tot_steps += len(steps)
        tot_toks += r["comp_tokens"]
        # Half-open interval (t0, t1]: the event exactly at t0 is excluded so the
        # N-1 post-t0 emissions match the N-1 inter-step intervals in (t0, t1].
        in_win_steps = [ts for ts in steps if t0 < ts <= t1]
        win_steps += len(in_win_steps)
        for a, b in zip(in_win_steps, in_win_steps[1:]):
            step_dts.append((b - a) * 1000.0)
        n_win_events = sum(1 for ts in ev if t0 < ts <= t1)
        win_events += n_win_events
        # Proportional token attribution. NOTE: this is an approximation when
        # vLLM batches multi-token SSE chunks unevenly inside the window; exact
        # attribution would need the per-chunk token count (the SSE delta
        # payload does not reliably carry one).
        frac = n_win_events / max(1, len(ev))
        win_toks += r["comp_tokens"] * frac

    return {
        "t0": t0,
        "t1": t1,
        "dur_s": t1 - t0,
        "step_dts": step_dts,
        "win_toks": win_toks,
        "win_events": win_events,
        "win_steps": win_steps,
        "tot_toks": tot_toks,
        "tot_steps": tot_steps,
        "est_acc": tot_toks / max(1, tot_steps),
        "win_est_acc": win_toks / max(1, win_steps),
    }


async def bench_case(
    workload: str,
    c: int,
    temp: float,
    top_p: float,
    max_tokens: int = 500,
    host: str | None = None,
    port: int | None = None,
    model: str | None = None,
    api_key: str | None = None,
    timeout: float | None = None,
):
    cfg = resolve_settings(
        host=host, port=port, model=model, api_key=api_key, timeout=timeout
    )
    prompt = PROMPTS[workload]
    res = await asyncio.gather(
        *[stream_one(prompt, temp, top_p, max_tokens, i, cfg) for i in range(c)]
    )
    valid = [r for r in res if len(r["events"]) >= MIN_EVENTS]
    if len(valid) != c:
        raise RuntimeError(
            f"only {len(valid)}/{c} streams produced >= {MIN_EVENTS} content deltas"
        )
    m = aggregate_window(valid)
    step_dts = m["step_dts"]
    full_batch_tok_s = m["win_toks"] / m["dur_s"]
    e2e_wall = max(r["events"][-1] for r in valid) - min(r["t_send"] for r in valid)
    e2e_tok_s = m["tot_toks"] / max(1e-6, e2e_wall)
    step_ms = statistics.mean(step_dts) if step_dts else 0.0
    med_step_ms = statistics.median(step_dts) if step_dts else 0.0
    rec = {
        "workload": workload,
        "concurrency": c,
        "temperature": temp,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "full_batch_tok_s": round(full_batch_tok_s, 1),
        "e2e_tok_s": round(e2e_tok_s, 1),
        "step_ms": round(step_ms, 2),
        "med_step_ms": round(med_step_ms, 2),
        "est_acc": round(m["est_acc"], 2),
        "total_tokens": m["tot_toks"],
        "window_s": round(m["dur_s"], 3),
        # 13th (additive, backward compatible) key: steady-state acceptance rate
        # restricted to the (t0, t1] window, unlike lifetime `est_acc`.
        "win_est_acc": round(m["win_est_acc"], 2),
    }
    # DeepSeek-V4.1-Flash MTP k=5 emits at most k+1 = 6.0 tokens per step.
    # Values above 6.0 indicate client-side SSE burst clustering (BURST_GAP_S
    # = 2.5 ms) merging consecutive steps after brief API/TCP pauses; aggregate
    # throughput and med_step_ms are unaffected.
    _max_spec_tok = float(os.environ.get("BENCH_MAX_SPEC_STEP_TOKENS", "6.0"))
    _burst_warn = (m["est_acc"] > _max_spec_tok) or (m["win_est_acc"] > _max_spec_tok)
    if _burst_warn:
        rec["sse_burst_merge_warning"] = True
    _warn_s = (
        f" [WARN: acc>{_max_spec_tok:.1f}; SSE 2.5ms burst-merge]"
        if _burst_warn
        else ""
    )
    print(
        f"{workload:8s} c={c:2d} T={temp:.1f} top_p={top_p:.2f} | "
        f"full_batch={full_batch_tok_s:7.1f} tok/s | step={step_ms:5.2f}ms (med {med_step_ms:5.2f}ms) | "
        f"est_acc={m['est_acc']:4.2f} (win {m['win_est_acc']:4.2f}) | e2e={e2e_tok_s:7.1f}{_warn_s}",
        flush=True,
    )
    return rec


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Steady-state full-batch tok/s & inter-step ms benchmark for Track E."
    )
    p.add_argument("--host", default=os.environ.get("VLLM_HOST") or DEFAULT_HOST)
    p.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("VLLM_PORT") or DEFAULT_PORT),
    )
    p.add_argument("--model", default=os.environ.get("VLLM_MODEL") or DEFAULT_MODEL)
    p.add_argument(
        "--out", default=os.environ.get("TRACK_E_OUT_JSONL") or DEFAULT_OUT_JSONL
    )
    p.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    p.add_argument("--max-tokens", type=int, default=500)
    p.add_argument("--api-key", default=None)
    return p.parse_args(argv)


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


async def run_matrix(cfg_kwargs: dict, out_path: str, max_tokens: int):
    # Warmup
    await bench_case("counting", 1, 0.0, 1.0, 64, **cfg_kwargs)
    recs = []
    for workload in ("counting", "code", "prose"):
        for c in (1, 8, 32):
            for temp, top_p in ((0.0, 1.0), (1.0, 1.0), (1.0, 0.95)):
                recs.append(await bench_case(workload, c, temp, top_p, max_tokens, **cfg_kwargs))
    with open(out_path, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {len(recs)} records to {out_path}", flush=True)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg_kwargs = {
        "host": args.host,
        "port": args.port,
        "model": args.model,
        "api_key": args.api_key,
        "timeout": args.timeout,
    }
    # Fail fast (clear RuntimeError) if no key was provided anywhere.
    resolve_settings(**cfg_kwargs)
    ensure_parent_dir(args.out)
    asyncio.run(run_matrix(cfg_kwargs, args.out, args.max_tokens))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
