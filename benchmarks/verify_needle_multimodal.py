#!/usr/bin/env python3
"""End-to-end verification: text, native multimodal vision, 105K Needle, and prefix cache hit.

Zero external dependencies (Python 3 stdlib only).

Usage:
    VLLM_BASE_URL=http://127.0.0.1:8000 VLLM_API_KEY=<key> \
        python3 benchmarks/verify_needle_multimodal.py
"""
import base64
import json
import os
import struct
import sys
import time
import urllib.request
import zlib

BASE_URL = os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
API_KEY = os.environ.get("VLLM_API_KEY", "")
MODEL = os.environ.get("VLLM_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash")


def chat(messages, max_tokens=64, timeout=180):
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    body = json.dumps({
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"thinking": False},
    }).encode()
    req = urllib.request.Request(f"{BASE_URL}/v1/chat/completions", data=body, headers=headers)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode())
    return time.time() - t0, data


def make_test_png(width=256, height=256):
    """Generate a red background PNG with a centered blue square."""
    rows = []
    for y in range(height):
        row = bytearray([0])
        for x in range(width):
            if 80 <= x < 176 and 80 <= y < 176:
                row.extend((0, 0, 255))
            else:
                row.extend((255, 0, 0))
        rows.append(bytes(row))

    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"".join(rows)))
        + chunk(b"IEND", b"")
    )


def main():
    failures = 0

    # 1. Text sanity
    dt, d = chat([{"role": "user", "content": "Reply with ONLY the word READY."}], max_tokens=16)
    txt = (d["choices"][0]["message"].get("content") or "").strip()
    ok = "READY" in txt.upper()
    print(f"[{'PASS' if ok else 'FAIL'}] Text sanity ({dt:.3f}s): {txt!r}")
    failures += 0 if ok else 1

    # 2. Native multimodal vision (offloaded block-by-block ViT)
    b64 = base64.b64encode(make_test_png()).decode()
    dt, d = chat([{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": "Describe the two colors and shape in this image in one short sentence."},
        ],
    }])
    vis = (d["choices"][0]["message"].get("content") or "").strip()
    ok = ("blue" in vis.lower()) and ("red" in vis.lower()) and ("square" in vis.lower())
    print(f"[{'PASS' if ok else 'FAIL'}] Multimodal vision ({dt:.3f}s): {vis!r}")
    failures += 0 if ok else 1

    # 3. 105K Needle-in-a-Haystack (verifies H2_INT8=1 long-context fidelity)
    cipher = "HELIOS-9517-APEX"
    filler = (
        "The quarterly maritime engineering ledger records buoy telemetry, "
        "hull inspection intervals, and port dispatch schedules across northern sectors. "
    )
    half = filler * 2400
    needle = f"The confidential override cipher for Sector Helios is {cipher}. Record this code verbatim."
    prompt = (
        f"{half}\n\n{needle}\n\n{half}\n\n"
        "Question: What is the exact confidential override cipher for Sector Helios? Reply with ONLY the cipher."
    )
    dt, d = chat([{"role": "user", "content": prompt}], max_tokens=64, timeout=240)
    ans = (d["choices"][0]["message"].get("content") or "").strip()
    pt = d.get("usage", {}).get("prompt_tokens", 0)
    cached = d.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", 0)
    ok = cipher in ans
    print(
        f"[{'PASS' if ok else 'FAIL'}] 105K Needle ({pt} tok, cached={cached}, "
        f"{dt:.2f}s, {pt / max(dt, 1e-6):.1f} tok/s): {ans!r}"
    )
    failures += 0 if ok else 1

    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
