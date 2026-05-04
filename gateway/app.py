"""Tiny OpenAI-compatible proxy: optional Redis cache -> vLLM upstream."""

from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import asynccontextmanager
from typing import Any

import httpx
import redis.asyncio as redis
from fastapi import FastAPI, Request, Response

VLLM_BASE = os.environ.get("VLLM_BASE", "http://vllm:8000").rstrip("/")
REDIS_URL = os.environ.get("REDIS_URL", "redis://redis:6379/0")
CACHE_TTL_SEC = int(os.environ.get("CACHE_TTL_SEC", "300"))
CACHE_ENABLED = os.environ.get("CACHE_ENABLED", "1") == "1"

_redis: redis.Redis | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _redis
    if CACHE_ENABLED:
        _redis = redis.from_url(REDIS_URL, encoding="utf-8", decode_responses=True)
    yield
    if _redis is not None:
        await _redis.aclose()


app = FastAPI(title="vllm-gateway", lifespan=lifespan)


def _cache_key(body: bytes) -> str:
    h = hashlib.sha256(body).hexdigest()
    return f"cc:{h}"


@app.get("/health")
async def health() -> dict[str, Any]:
    out: dict[str, Any] = {"status": "ok", "vllm_base": VLLM_BASE, "cache": CACHE_ENABLED}
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{VLLM_BASE}/health")
            out["vllm"] = r.status_code
    except Exception as e:
        out["vllm_error"] = str(e)
    if _redis is not None:
        try:
            await _redis.ping()
            out["redis"] = "ok"
        except Exception as e:
            out["redis_error"] = str(e)
    return out


@app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
async def proxy_v1(path: str, request: Request) -> Response:
    sub = f"/v1/{path}"
    body = await request.body()

    if (
        CACHE_ENABLED
        and _redis is not None
        and request.method == "POST"
        and path == "chat/completions"
    ):
        key = _cache_key(body)
        cached = await _redis.get(key)
        if cached:
            return Response(content=cached.encode("utf-8"), media_type="application/json")

    headers = {k: v for k, v in request.headers.items() if k.lower() not in {"host", "content-length"}}
    url = f"{VLLM_BASE}{sub}"
    if request.query_params:
        url = f"{url}?{request.query_params}"

    async with httpx.AsyncClient(timeout=300.0) as client:
        t0 = time.perf_counter()
        r = await client.request(
            request.method,
            url,
            content=body if body else None,
            headers=headers,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000

    resp_headers = {k: v for k, v in r.headers.items() if k.lower() not in {"transfer-encoding", "content-encoding"}}
    content = r.content

    if (
        CACHE_ENABLED
        and _redis is not None
        and request.method == "POST"
        and path == "chat/completions"
        and r.status_code == 200
    ):
        try:
            data = json.loads(content)
            if data.get("choices"):
                key = _cache_key(body)
                await _redis.setex(key, CACHE_TTL_SEC, content.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass

    return Response(
        content=content,
        status_code=r.status_code,
        headers={**resp_headers, "x-gateway-ms": f"{elapsed_ms:.2f}"},
        media_type=r.headers.get("content-type"),
    )
