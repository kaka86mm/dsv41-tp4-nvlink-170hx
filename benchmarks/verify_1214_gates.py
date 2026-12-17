#!/usr/bin/env python3
"""Live 7-gate production verification for DeepSeek-V4.1-Flash-1214."""

import base64
import json
import os
import sys
import time
import urllib.request

BASE_URL = (
    os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
    + "/v1/chat/completions"
)
MODEL = os.environ.get("VLLM_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash")
ENV_PATH = os.environ.get(
    "VLLM_ENV_FILE",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"),
)
CARROTS_IMG = os.environ.get(
    "VLLM_VISION_IMAGE",
    "/data/models/DeepSeek-V4.1-Flash-1214/inference/examples/images/carrots.jpeg",
)


def load_key() -> str:
    env_key = os.environ.get("VLLM_API_KEY", "").strip()
    if env_key:
        return env_key
    if os.path.exists(ENV_PATH):
        for line in open(ENV_PATH, encoding="utf-8"):
            if line.startswith("VLLM_API_KEY="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError("VLLM_API_KEY not found in environment or .env")


API_KEY = load_key()


def chat(payload: dict, timeout: int = 180) -> tuple[dict, float]:
    body = json.dumps({"model": MODEL, **payload}).encode("utf-8")
    req = urllib.request.Request(
        BASE_URL,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}",
        },
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    return data, dt


def main() -> int:
    results = []

    def record(name: str, ok: bool, detail: str):
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}: {detail}", flush=True)
        results.append((name, ok, detail))

    # 1. Reasoning <think> at T=1.0, top_p=1.0 (triggers Track E Path 1!)
    r, dt = chat({
        "messages": [{"role": "user", "content": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Give the exact answer in cents."}],
        "temperature": 1.0,
        "top_p": 1.0,
        "max_tokens": 512,
    })
    msg = r["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    ok = ("5" in content or "0.05" in content) and len(reasoning) > 10
    record("Gate 1: Think + Math (T=1.0 Track E)", ok, f"{dt:.2f}s, reasoning={len(reasoning)}ch, ans={content[:80]!r}")

    # 2. Parallel Tool Calling + Multi-turn Tool Result Synthesis (1214 headline + chat_template diff!)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather in a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_exchange_rate",
                "description": "Get exchange rate between two currencies",
                "parameters": {"type": "object", "properties": {"from_currency": {"type": "string"}, "to_currency": {"type": "string"}}, "required": ["from_currency", "to_currency"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_local_time",
                "description": "Get local time in a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        },
    ]
    user_q = "Please check ALL THREE simultaneously in parallel tool calls right now: (1) weather in Tokyo, (2) USD to JPY exchange rate, and (3) local time in Tokyo."
    r1, dt1 = chat({
        "messages": [{"role": "user", "content": user_q}],
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0.0,
        "max_tokens": 512,
    })
    m1 = r1["choices"][0]["message"]
    tcs = m1.get("tool_calls") or []
    tc_names = [tc["function"]["name"] for tc in tcs]
    args_ok = True
    for tc in tcs:
        try:
            json.loads(tc["function"]["arguments"])
        except Exception:
            args_ok = False
    ok_parallel = len(tcs) >= 3 and args_ok and {"get_weather", "get_exchange_rate", "get_local_time"}.issubset(set(tc_names))
    record("Gate 2a: Parallel Tool Calling (3 tools in 1 turn)", ok_parallel, f"{dt1:.2f}s, calls={len(tcs)} {tc_names}")

    # Multi-turn tool results back (tests new 1214 chat_template.jinja tool_result path)
    if tcs:
        mock_map = {
            "get_weather": json.dumps({"city": "Tokyo", "temp_c": 14, "condition": "Clear"}),
            "get_exchange_rate": json.dumps({"from": "USD", "to": "JPY", "rate": 152.5}),
            "get_local_time": json.dumps({"city": "Tokyo", "time": "21:15 JST"}),
        }
        msgs = [
            {"role": "user", "content": user_q},
            {"role": "assistant", "content": m1.get("content") or "", "tool_calls": tcs},
        ]
        for tc in tcs:
            msgs.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": mock_map.get(tc["function"]["name"], "{}"),
            })
        r2, dt2 = chat({"messages": msgs, "tools": tools, "temperature": 0.0, "max_tokens": 512})
        ans2 = (r2["choices"][0]["message"].get("content") or "").strip()
        ok_t2 = ("14" in ans2) and ("152.5" in ans2) and ("21:15" in ans2)
        record("Gate 2b: Multi-turn Parallel Tool Synthesis", ok_t2, f"{dt2:.2f}s, ans={ans2[:100]!r}")
    else:
        record("Gate 2b: Multi-turn Parallel Tool Synthesis", False, "skipped (no tool_calls in turn 1)")

    # 3. Structured JSON output (also exercises non-Track-E grammar fallback)
    r, dt = chat({
        "messages": [{"role": "user", "content": "Return a JSON object with keys 'model' (string '1214'), 'layers' (int 40), and 'ok' (boolean true)."}],
        "response_format": {"type": "json_object"},
        "temperature": 0.0,
        "max_tokens": 256,
    })
    raw_json = (r["choices"][0]["message"].get("content") or "").strip()
    try:
        parsed = json.loads(raw_json)
        ok_json = parsed.get("model") == "1214" and parsed.get("layers") == 40 and parsed.get("ok") is True
    except Exception:
        parsed = raw_json
        ok_json = False
    record("Gate 3: Structured JSON Output", ok_json, f"{dt:.2f}s, parsed={parsed!r}")

    # 4. Native Vision (offloaded ViT + official 1214 carrots.jpeg)
    with open(CARROTS_IMG, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    r, dt = chat({
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": "What vegetable is shown in this image? Reply in one short sentence."},
            ],
        }],
        "temperature": 0.0,
        "max_tokens": 128,
    })
    vis_ans = (r["choices"][0]["message"].get("content") or "").strip()
    ok_vis = "carrot" in vis_ans.lower()
    record("Gate 4: Native Vision (carrots.jpeg, ViT offload)", ok_vis, f"{dt:.2f}s, ans={vis_ans[:100]!r}")

    # 5 & 6. 120K Needle-in-a-Haystack Cold + Warm Prefix Reuse
    nonce = f"RUN-{int(time.time())}"
    needle = "EMERALD-PHOENIX-74921"
    chunk = (
        f"Log entry [{nonce}]: Distributed tensor-parallel verification record covering "
        "memory bandwidth calibration, NVLink lane integrity telemetry, and prefix cache "
        "block indexing across dual-island Ampere compute nodes. "
    )
    # ~34 tokens per chunk -> ~3500 repeats ~= 120K tokens
    before = (chunk * 1750)
    after = (chunk * 1750)
    prompt_120k = (
        before
        + f"\n\nCRITICAL ARCHIVE RECORD: The secret verification passkey for release 1214 is {needle}.\n\n"
        + after
        + "\n\nQuestion: What is the exact secret verification passkey for release 1214? Output ONLY the passkey."
    )
    r_cold, dt_cold = chat({
        "messages": [{"role": "user", "content": prompt_120k}],
        "temperature": 0.0,
        "max_tokens": 64,
        "chat_template_kwargs": {"thinking": False},
    }, timeout=240)
    u_cold = r_cold.get("usage") or {}
    pt = u_cold.get("prompt_tokens", 0)
    ct_cached = (u_cold.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    ans_cold = (r_cold["choices"][0]["message"].get("content") or "").strip()
    ok_cold = (needle in ans_cold) and pt > 100000 and ct_cached == 0
    record(
        "Gate 5: 120K Needle Cold Prefill",
        ok_cold,
        f"{dt_cold:.2f}s, prompt_tok={pt}, cached={ct_cached}, ~{pt/dt_cold:.0f} tok/s, ans={ans_cold[:60]!r}",
    )

    # Warm prefix reuse (same 120K prefix + slightly different tail question)
    prompt_warm = (
        before
        + f"\n\nCRITICAL ARCHIVE RECORD: The secret verification passkey for release 1214 is {needle}.\n\n"
        + after
        + "\n\nConfirm the exact secret verification passkey for release 1214 again in one line."
    )
    r_warm, dt_warm = chat({
        "messages": [{"role": "user", "content": prompt_warm}],
        "temperature": 0.0,
        "max_tokens": 64,
        "chat_template_kwargs": {"thinking": False},
    }, timeout=120)
    u_warm = r_warm.get("usage") or {}
    w_pt = u_warm.get("prompt_tokens", 0)
    w_cached = (u_warm.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    ans_warm = (r_warm["choices"][0]["message"].get("content") or "").strip()
    ok_warm = (needle in ans_warm) and w_cached > 100000 and dt_warm < 4.0
    record(
        "Gate 6: 120K Warm Prefix Reuse",
        ok_warm,
        f"{dt_warm:.2f}s, prompt_tok={w_pt}, cached={w_cached} ({100*w_cached/max(1,w_pt):.1f}%), ans={ans_warm[:60]!r}",
    )

    # 7. Exact Deterministic Seeded T=1.0 Track E Repeatability + Coding sanity
    code_msgs = [{"role": "user", "content": "Write a concise Python function `is_prime(n)` and nothing else."}]
    ra, dta = chat({"messages": code_msgs, "temperature": 1.0, "top_p": 1.0, "seed": 42, "max_tokens": 256, "chat_template_kwargs": {"thinking": False}})
    rb, dtb = chat({"messages": code_msgs, "temperature": 1.0, "top_p": 1.0, "seed": 42, "max_tokens": 256, "chat_template_kwargs": {"thinking": False}})
    ca = (ra["choices"][0]["message"].get("content") or "").strip()
    cb = (rb["choices"][0]["message"].get("content") or "").strip()
    ok_det = ("def is_prime" in ca) and (ca == cb)
    record("Gate 7: Seeded T=1.0 Track E Determinism + Code", ok_det, f"runA={dta:.2f}s runB={dtb:.2f}s exact_match={ca==cb} len={len(ca)}")

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\n=== SUMMARY: {passed}/{len(results)} GATES PASSED ===", flush=True)
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
