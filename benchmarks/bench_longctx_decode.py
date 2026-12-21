#!/usr/bin/env python3
"""Pure long-context concurrent decode benchmark (C=1, 8, 32 @ ~120K unique ctx).

Phase 1 primes 32 completely unique ~120K-token prefixes (unique token-0 header,
zero cross-request prefix sharing -> ~3.84M active HostKV tokens) with
max_tokens=1 so all 32 sit warm in vLLM's 6.04M HostKV prefix cache.

Phase 2 launches C=1, C=8, C=32 simultaneous requests reusing those exact
unique 120K prefixes (so all C finish prefill in <1-2s simultaneously, entering
a 100% PURE long-context decode window with ZERO prefill interference and cold
per-request GPU Hot-Buffers!). Measures exact (t0, t1] full-batch tok/s,
step_ms, med_step_ms, est_acc, cached_tokens%, and peak KV/VRAM using the exact
same 2.5ms chained burst-clustering metric as bench_track_e_steady.py.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import statistics
import sys
import time
import urllib.request
import uuid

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

TASK_SUFFIXES = {
    "counting": (
        "\n\nIgnore the logs above. Count strictly from 1 to 1000, one integer per line, "
        "no commentary or preamble."
    ),
    "code": (
        "\n\nBased on the distributed telemetry architecture described in the logs above, "
        "write a complete, clean Python 3 asyncio implementation of a sharded ring-buffer "
        "collector with CRC verification, backpressure watermarks, metrics export, and unit tests. "
        "Output clean code and concise comments."
    ),
    "prose": (
        "\n\nSynthesize a detailed, well-structured engineering postmortem analyzing the "
        "latency spikes, shard imbalances, cache pressure, and recovery procedures reflected "
        "in the telemetry logs above. Cover root causes, timeline, mitigation, and long-term design."
    ),
}


def make_unique_body(run_id: str, req_idx: int, n_paras: int) -> str:
    header = f"[LONGCTX_DECODE_BENCH run={run_id} req={req_idx:02d}]"
    paras = []
    for p in range(n_paras):
        seed = hashlib.sha256(f"{run_id}|{req_idx}|{p}".encode()).digest()
        rng = random.Random(int.from_bytes(seed[:8], "big"))
        h = seed.hex()
        w1 = VOCAB[rng.randrange(len(VOCAB))]
        w2 = VOCAB[rng.randrange(len(VOCAB))]
        w3 = VOCAB[rng.randrange(len(VOCAB))]
        w4 = VOCAB[rng.randrange(len(VOCAB))]
        base = (
            f"[blk {run_id}-r{req_idx:02d}-{p:05d}-{h[:8]}] "
            f"ts=2026-12-16T{rng.randrange(24):02d}:{rng.randrange(60):02d}:{rng.randrange(60):02d}Z "
            f"shard={rng.randrange(32):02d} latency_ms={rng.random()*120:.2f} "
            f"note={w1}_{w2}_{w3}_{w4} trace={h[8:20]}"
        )
        words = base.split()
        while len(words) < 42:
            words.append(VOCAB[rng.randrange(len(VOCAB))])
        paras.append(" ".join(words))
    return header + "\n" + "\n".join(paras)


def get_metrics(host: str, port: int) -> dict[str, float]:
    txt = urllib.request.urlopen(f"http://{host}:{port}/metrics", timeout=5).read().decode()
    out: dict[str, float] = {}
    for l in txt.splitlines():
        if l.startswith("vllm:num_requests_running{"):
            out["running"] = float(l.split()[-1])
        elif l.startswith("vllm:num_requests_waiting{"):
            out["waiting"] = float(l.split()[-1])
        elif l.startswith("vllm:kv_cache_usage_perc{"):
            out["kv"] = float(l.split()[-1])
        elif l.startswith("vllm:num_preemptions_total{"):
            out["preempt"] = float(l.split()[-1])
    return out


async def http_post_sse(
    host: str,
    port: int,
    api_key: str,
    payload: dict,
    timeout: float = 300.0,
) -> dict:
    body = json.dumps(payload).encode()
    req = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Authorization: Bearer {api_key}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode() + body

    t_send = time.perf_counter()
    reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=timeout)
    try:
        writer.write(req)
        await asyncio.wait_for(writer.drain(), timeout=timeout)
        status_line = (await asyncio.wait_for(reader.readline(), timeout=timeout)).decode("latin-1").strip()
        if " 200 " not in status_line:
            rest = await asyncio.wait_for(reader.read(512), timeout=timeout)
            raise RuntimeError(f"HTTP {status_line}: {rest[:200]!r}")
        chunked = False
        while True:
            hdr = await asyncio.wait_for(reader.readline(), timeout=timeout)
            if not hdr or hdr in (b"\r\n", b"\n"):
                break
            hl = hdr.decode("latin-1").lower()
            if "transfer-encoding:" in hl and "chunked" in hl:
                chunked = True

        async def next_line() -> bytes:
            if not chunked:
                return await asyncio.wait_for(reader.readline(), timeout=timeout)
            return b""  # handled below

        buf = bytearray()
        eof = False

        async def read_chunked_line() -> bytes:
            nonlocal eof
            while True:
                idx = buf.find(b"\n")
                if idx >= 0:
                    ln = bytes(buf[: idx + 1])
                    del buf[: idx + 1]
                    return ln
                if eof:
                    if buf:
                        ln = bytes(buf)
                        buf.clear()
                        return ln
                    return b""
                sz_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
                if not sz_line:
                    eof = True
                    continue
                sz = int(sz_line.split(b";", 1)[0].strip(), 16)
                if sz == 0:
                    while True:
                        tr = await asyncio.wait_for(reader.readline(), timeout=timeout)
                        if not tr or tr in (b"\r\n", b"\n"):
                            break
                    eof = True
                    continue
                data = await asyncio.wait_for(reader.readexactly(sz), timeout=timeout)
                await asyncio.wait_for(reader.readexactly(2), timeout=timeout)
                buf.extend(data)

        chunk_events: list[tuple[float, int]] = []
        usage: dict = {}
        while True:
            line = await (read_chunked_line() if chunked else next_line())
            if not line:
                break
            s = line.decode("utf-8", "replace").strip()
            if not s.startswith("data:"):
                continue
            d = s[5:].lstrip()
            if d == "[DONE]":
                break
            if not d:
                continue
            obj = json.loads(d)
            if isinstance(obj.get("usage"), dict):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if txt:
                    chunk_events.append((time.perf_counter(), 1))

        t_end = time.perf_counter()
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or len(chunk_events))
        pdet = usage.get("prompt_tokens_details") or {}
        cached = int(pdet.get("cached_tokens") or 0)
        ttft = (chunk_events[0][0] - t_send) if chunk_events else (t_end - t_send)
        return {
            "t_send": t_send,
            "t_end": t_end,
            "ttft": ttft,
            "events": chunk_events,
            "prompt_tokens": pt,
            "cached_tokens": cached,
            "completion_tokens": ct,
        }
    finally:
        writer.close()
        try:
            await asyncio.wait_for(writer.wait_closed(), timeout=1.0)
        except Exception:
            pass


def cluster_steps(timestamps: list[float], gap_s: float = 0.0025) -> list[float]:
    if not timestamps:
        return []
    ts = sorted(timestamps)
    steps = [ts[0]]
    prev = ts[0]
    for t in ts[1:]:
        if t - prev > gap_s:
            steps.append(t)
        prev = t
    return steps


async def bench_case(
    host: str,
    port: int,
    api_key: str,
    model: str,
    bodies: list[str],
    workload: str,
    c: int,
    temp: float,
    top_p: float,
    max_tokens: int,
) -> dict:
    suffix = TASK_SUFFIXES[workload]
    m0 = get_metrics(host, port)

    async def one(i: int) -> dict:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": bodies[i] + suffix}],
            "max_tokens": max_tokens,
            "temperature": temp,
            "top_p": top_p,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"thinking": False},
        }
        return await http_post_sse(host, port, api_key, payload, timeout=300.0)

    t_wall0 = time.perf_counter()
    results = await asyncio.gather(*(one(i) for i in range(c)))
    t_wall1 = time.perf_counter()
    m1 = get_metrics(host, port)

    first_ts = [r["events"][0][0] for r in results if r["events"]]
    last_ts = [r["events"][-1][0] for r in results if r["events"]]
    t0 = max(first_ts)
    t1 = min(last_ts)
    if t1 <= t0:
        raise RuntimeError(f"no overlap window: t0={t0:.3f} >= t1={t1:.3f}")
    win_s = t1 - t0

    # Measure full-batch tokens & inter-step ms strictly inside (t0, t1]
    win_toks = 0.0
    step_gaps: list[float] = []
    win_steps_sum = 0
    total_toks = 0
    total_steps_sum = 0
    for r in results:
        evs = [t for t, _ in r["events"]]
        n_ev = len(evs)
        ct = r["completion_tokens"]
        total_toks += ct
        all_steps = cluster_steps(evs)
        total_steps_sum += len(all_steps)
        in_win = [t for t in evs if t0 < t <= t1]
        # Scale event count to exact completion_tokens ratio
        scale = (ct / n_ev) if n_ev > 0 else 1.0
        win_toks += len(in_win) * scale
        wsteps = cluster_steps(in_win)
        win_steps_sum += len(wsteps)
        for a, b in zip(wsteps, wsteps[1:]):
            step_gaps.append((b - a) * 1000.0)

    full_batch_tok_s = win_toks / win_s
    step_ms = statistics.mean(step_gaps) if step_gaps else 0.0
    med_step_ms = statistics.median(step_gaps) if step_gaps else 0.0
    est_acc = total_toks / max(total_steps_sum, 1)
    win_est_acc = win_toks / max(win_steps_sum, 1)
    mean_pt = statistics.mean(r["prompt_tokens"] for r in results)
    mean_cached = statistics.mean(r["cached_tokens"] for r in results)
    cache_pct = (mean_cached / max(mean_pt, 1.0)) * 100.0
    max_ttft = max(r["ttft"] for r in results)
    e2e_tok_s = total_toks / (t_wall1 - t_wall0)

    rec = {
        "workload": workload,
        "concurrency": c,
        "temperature": temp,
        "top_p": top_p,
        "mean_prompt_tokens": round(mean_pt, 1),
        "cache_hit_pct": round(cache_pct, 2),
        "max_ttft_s": round(max_ttft, 3),
        "window_s": round(win_s, 3),
        "full_batch_tok_s": round(full_batch_tok_s, 1),
        "per_req_tok_s": round(full_batch_tok_s / c, 1),
        "step_ms": round(step_ms, 2),
        "med_step_ms": round(med_step_ms, 2),
        "est_acc": round(est_acc, 2),
        "win_est_acc": round(win_est_acc, 2),
        "e2e_tok_s": round(e2e_tok_s, 1),
        "kv_before": round(m0.get("kv", 0.0), 4),
        "kv_after": round(m1.get("kv", 0.0), 4),
        "running_before": m0.get("running", 0.0),
        "preempt_delta": round(max(m1.get("preempt", 0.0) - m0.get("preempt", 0.0), 0.0), 1),
    }
    # DeepSeek-V4.1-Flash MTP k=5 emits at most k+1 = 6.0 tokens per step.
    # Values above 6.0 indicate client-side SSE burst clustering (BURST_GAP_S
    # = 2.5 ms) merging consecutive steps after brief API/TCP pauses; aggregate
    # throughput and med_step_ms are unaffected.
    _max_spec_tok = float(os.environ.get("BENCH_MAX_SPEC_STEP_TOKENS", "6.0"))
    _burst_warn = (est_acc > _max_spec_tok) or (win_est_acc > _max_spec_tok)
    if _burst_warn:
        rec["sse_burst_merge_warning"] = True
    _warn_s = (
        f" [WARN: acc>{_max_spec_tok:.1f}; SSE 2.5ms burst-merge]"
        if _burst_warn
        else ""
    )
    print(
        f"{workload:8} c={c:2d} T={temp:.1f} p={top_p:.2f} | "
        f"ctx={mean_pt/1000:5.1f}K (hit {cache_pct:5.1f}%, ttft<={max_ttft:4.2f}s) | "
        f"agg={full_batch_tok_s:6.1f} tok/s ({full_batch_tok_s/c:5.1f}/req) | "
        f"step={step_ms:5.2f}ms (med {med_step_ms:5.2f}) | acc={win_est_acc:.2f} | win={win_s:4.1f}s{_warn_s}",
        flush=True,
    )
    return rec


async def main_async(args: argparse.Namespace) -> None:
    api_key = os.environ["VLLM_API_KEY"]
    run_id = uuid.uuid4().hex[:8]
    print(f"=== Long-Context Pure Concurrent Decode Bench (run={run_id}) ===", flush=True)
    m0 = get_metrics(args.host, args.port)
    print(f"Initial metrics: {m0}", flush=True)

    # 1. Calibrate paragraph count to hit target_ctx (~120K)
    cal_body = make_unique_body(run_id, 999, 40)
    cal = await http_post_sse(
        args.host,
        args.port,
        api_key,
        {
            "model": args.model,
            "messages": [{"role": "user", "content": cal_body}],
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    tok_per_para = cal["prompt_tokens"] / 40.0
    n_paras = int(round(args.target_ctx / tok_per_para))
    print(f"Calibration: 40 paras = {cal['prompt_tokens']} tok ({tok_per_para:.2f}/para) -> n_paras={n_paras}", flush=True)

    # 2. Generate 32 completely unique 120K bodies & prime them into HostKV prefix cache
    bodies = [make_unique_body(run_id, i, n_paras) for i in range(args.max_c)]
    print(f"Priming {args.max_c} unique ~{args.target_ctx//1000}K contexts into HostKV cache (wave={args.prime_wave})...", flush=True)
    t_p0 = time.perf_counter()
    sem = asyncio.Semaphore(args.prime_wave)
    primed_toks = 0

    async def prime_one(i: int) -> int:
        async with sem:
            res = await http_post_sse(
                args.host,
                args.port,
                api_key,
                {
                    "model": args.model,
                    "messages": [{"role": "user", "content": bodies[i]}],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "chat_template_kwargs": {"thinking": False},
                },
                timeout=300.0,
            )
            return res["prompt_tokens"]

    pts = await asyncio.gather(*(prime_one(i) for i in range(args.max_c)))
    primed_toks = sum(pts)
    dt_prime = time.perf_counter() - t_p0
    mp = get_metrics(args.host, args.port)
    print(
        f"Primed {args.max_c} x {primed_toks/args.max_c:.0f} = {primed_toks:,} tokens in {dt_prime:.1f}s "
        f"({primed_toks/dt_prime:.1f} tok/s), metrics={mp}\n",
        flush=True,
    )

    # 3. Pure concurrent decode matrix at ~120K context!
    cases = [
        ("counting", 1, 1.0, 0.95, 500),
        ("code", 1, 1.0, 0.95, 500),
        ("prose", 1, 1.0, 0.95, 500),
        ("counting", 8, 1.0, 0.95, 500),
        ("code", 8, 1.0, 0.95, 500),
        ("prose", 8, 1.0, 0.95, 500),
        ("counting", 32, 0.0, 1.00, 500),
        ("counting", 32, 1.0, 0.95, 500),
        ("code", 32, 0.0, 1.00, 500),
        ("code", 32, 1.0, 0.95, 500),
        ("prose", 32, 0.0, 1.00, 500),
        ("prose", 32, 1.0, 0.95, 500),
    ]
    out_rows = []
    for wl, c, temp, top_p, max_toks in cases:
        if c > args.max_c:
            continue
        rec = await bench_case(
            args.host, args.port, api_key, args.model, bodies, wl, c, temp, top_p, max_toks
        )
        out_rows.append(rec)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for r in out_rows:
                f.write(json.dumps(r) + "\n")
        print(f"\nWrote {len(out_rows)} records to {args.out}", flush=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash")
    p.add_argument("--target-ctx", type=int, default=120000)
    p.add_argument("--max-c", type=int, default=32)
    p.add_argument("--prime-wave", type=int, default=4)
    p.add_argument("--out", default="./longctx_120k_decode_ab.jsonl")
    args = p.parse_args()
    asyncio.run(main_async(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
