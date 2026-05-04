#!/usr/bin/env python3
"""Async benchmark for OpenAI-compatible /v1/chat/completions."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from dataclasses import dataclass

import httpx


@dataclass
class Result:
    ok: bool
    latency_ms: float
    status: int
    err: str | None = None


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def build_payload(model: str, prompt: str, max_tokens: int, seed: int) -> dict:
    # Optional tiny jitter so not every request is byte-identical (toggle via --vary)
    text = prompt
    if seed:
        text = f"{prompt} [{seed}]"
    return {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": 0.2,
    }


async def one_request(
    client: httpx.AsyncClient,
    url: str,
    payload: dict,
    sem: asyncio.Semaphore,
) -> Result:
    body = json.dumps(payload).encode("utf-8")
    async with sem:
        t0 = time.perf_counter()
        try:
            r = await client.post(
                url,
                content=body,
                headers={"Content-Type": "application/json"},
            )
            ms = (time.perf_counter() - t0) * 1000
            ok = r.status_code == 200
            err = None if ok else (r.text[:500] or f"HTTP {r.status_code}")
            return Result(ok=ok, latency_ms=ms, status=r.status_code, err=err)
        except Exception as e:
            ms = (time.perf_counter() - t0) * 1000
            return Result(ok=False, latency_ms=ms, status=0, err=str(e))


async def run_bench(
    base: str,
    model: str,
    prompt: str,
    max_tokens: int,
    concurrency: int,
    total: int,
    vary: bool,
) -> int:
    url = base.rstrip("/") + "/v1/chat/completions"
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency + 2)
    timeout = httpx.Timeout(600.0, connect=30.0)
    tasks: list[asyncio.Task[Result]] = []

    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        for i in range(total):
            seed = random.randint(1, 1_000_000) if vary else 0
            payload = build_payload(model, prompt, max_tokens, seed)
            tasks.append(asyncio.create_task(one_request(client, url, payload, sem)))
        results = await asyncio.gather(*tasks)

    oks = [r for r in results if r.ok]
    fails = [r for r in results if not r.ok]
    lat = sorted(r.latency_ms for r in oks)

    print(f"URL: {url}")
    print(f"Concurrency: {concurrency}  Total: {total}  OK: {len(oks)}  Fail: {len(fails)}")
    if lat:
        print(
            "Latency (ms) OK only: "
            f"min={lat[0]:.1f} p50={percentile(lat, 50):.1f} "
            f"p95={percentile(lat, 95):.1f} p99={percentile(lat, 99):.1f} max={lat[-1]:.1f} "
            f"mean={statistics.mean(lat):.1f}"
        )
    if fails:
        print("Sample errors:")
        for r in fails[:5]:
            print(f"  status={r.status} err={r.err}")
        return 1
    return 0


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark chat completions endpoint.")
    p.add_argument("--url", default="http://localhost:8080", help="Gateway or vLLM base URL")
    p.add_argument("--model", default="facebook/opt-125m", help="Model id for JSON body")
    p.add_argument("--prompt", default="Write a one-sentence greeting.", help="User prompt")
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--requests", type=int, default=40)
    p.add_argument(
        "--vary",
        action="store_true",
        help="Randomize prompt slightly so Redis cache is bypassed",
    )
    args = p.parse_args()

    rc = asyncio.run(
        run_bench(
            args.url,
            args.model,
            args.prompt,
            args.max_tokens,
            args.concurrency,
            args.requests,
            args.vary,
        )
    )
    sys.exit(rc)


if __name__ == "__main__":
    main()
