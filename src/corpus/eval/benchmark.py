"""6-combination concurrent HTTP benchmark (2 corpus versions x 3 search modes) with warmup and latency stats."""

from __future__ import annotations

import asyncio
import os
import platform
import time
from datetime import datetime, timezone
from typing import Any

import httpx
import numpy as np

from corpus.config import DEFAULT_SEED
from corpus.eval.metrics import nearest_rank_percentile

BENCHMARK_COMBOS: tuple[tuple[str, str], ...] = (
    ("raw", "dense"),
    ("raw", "bm25"),
    ("raw", "hybrid"),
    ("curated", "dense"),
    ("curated", "bm25"),
    ("curated", "hybrid"),
)

_EXPECTED_VIEW_MAP = {"raw": "v1_raw", "curated": "v2_curated"}


async def _run_benchmark_async(
    shuffled_queries: list[str],
    app: Any | None,
    base_url: str | None,
    warmup_requests: int,
    measured_requests: int,
    concurrency: int,
    top_k: int,
) -> tuple[list[dict[str, Any]], int, int]:
    combo_results: list[dict[str, Any]] = []
    total_errors = 0
    total_version_mismatches = 0

    def _build_client() -> httpx.AsyncClient:
        if base_url is not None:
            return httpx.AsyncClient(
                base_url=base_url.rstrip("/"),
                timeout=30.0,
                limits=httpx.Limits(
                    max_connections=max(20, concurrency * 2),
                    max_keepalive_connections=max(10, concurrency),
                ),
            )
        transport = httpx.ASGITransport(app=app)
        return httpx.AsyncClient(
            transport=transport,
            base_url="http://benchmark.local",
            timeout=30.0,
        )

    async with _build_client() as client:
        for corpus_version, search_mode in BENCHMARK_COMBOS:
            expected_view = _EXPECTED_VIEW_MAP[corpus_version]

            # 1) Warmup phase
            for i in range(warmup_requests):
                q = shuffled_queries[i % len(shuffled_queries)]
                await client.post(
                    "/v1/retrieval/search",
                    json={
                        "query": q,
                        "corpus_version": corpus_version,
                        "mode": search_mode,
                        "top_k": top_k,
                    },
                )

            # 2) Measured phase with bounded concurrency over keep-alive client
            sem = asyncio.Semaphore(max(1, concurrency))
            latencies_ms: list[float] = []
            errors = 0
            timeouts = 0
            version_mismatches = 0

            async def _single_call(
                q_text: str,
                c_ver: str = corpus_version,
                s_mode: str = search_mode,
                exp_view: str = expected_view,
                limiter: asyncio.Semaphore = sem,
            ) -> tuple[float | None, bool, bool, bool]:
                async with limiter:
                    t0 = time.perf_counter()
                    try:
                        resp = await client.post(
                            "/v1/retrieval/search",
                            json={
                                "query": q_text,
                                "corpus_version": c_ver,
                                "mode": s_mode,
                                "top_k": top_k,
                            },
                        )
                        elapsed = (time.perf_counter() - t0) * 1000.0
                        if resp.status_code != 200:
                            return elapsed, True, False, False
                        body = resp.json()
                        mismatch = body.get("corpus_version") != exp_view
                        return elapsed, False, False, mismatch
                    except httpx.TimeoutException:
                        return None, True, True, False
                    except Exception:
                        return None, True, False, False

            t_wall_start = time.perf_counter()
            tasks = [
                asyncio.create_task(_single_call(shuffled_queries[i % len(shuffled_queries)]))
                for i in range(measured_requests)
            ]
            outcomes = await asyncio.gather(*tasks)
            wall_sec = max(1e-9, time.perf_counter() - t_wall_start)

            for elapsed, is_err, is_to, is_mis in outcomes:
                if elapsed is not None:
                    latencies_ms.append(elapsed)
                if is_err:
                    errors += 1
                if is_to:
                    timeouts += 1
                if is_mis:
                    version_mismatches += 1

            p50 = nearest_rank_percentile(latencies_ms, 50.0)
            p95 = nearest_rank_percentile(latencies_ms, 95.0)
            p99 = nearest_rank_percentile(latencies_ms, 99.0)
            rps = measured_requests / wall_sec
            err_rate = errors / measured_requests if measured_requests > 0 else 0.0

            total_errors += errors
            total_version_mismatches += version_mismatches

            combo_results.append(
                {
                    "corpus_version": corpus_version,
                    "mode": search_mode,
                    "warmup_requests": warmup_requests,
                    "measured_requests": measured_requests,
                    "concurrency": concurrency,
                    "top_k": top_k,
                    "p50_ms": round(p50, 4) if p50 is not None else None,
                    "p95_ms": round(p95, 4) if p95 is not None else None,
                    "p99_ms": round(p99, 4) if p99 is not None else None,
                    "rps": round(rps, 2),
                    "error_rate": round(err_rate, 6),
                    "timeout_count": timeouts,
                    "version_mismatch_count": version_mismatches,
                }
            )

    return combo_results, total_errors, total_version_mismatches


def run_benchmark(
    queries: list[str],
    app: Any | None = None,
    base_url: str | None = None,
    warmup_requests: int = 100,
    measured_requests: int = 100,
    concurrency: int = 10,
    top_k: int = 10,
    seed: int = DEFAULT_SEED,
    adapter: str = "local_warehouse",
    mode_label: str = "demo",
) -> dict[str, Any]:
    """Execute warmup + 10-concurrency benchmark across all 6 (version x mode) combinations.

    Uses httpx.AsyncClient keep-alive transport (live URL when provided, or ASGITransport against FastAPI app).
    Verifies zero version cross-reads and reports p50/p95/p99, RPS, error rate, and timeouts.
    """
    if not queries:
        raise ValueError("Benchmark requires at least one query.")
    if app is None and base_url is None:
        raise ValueError("Provide either FastAPI 'app' or live 'base_url'.")

    rng = np.random.Generator(np.random.PCG64(seed))
    perm = rng.permutation(len(queries))
    shuffled_queries = [queries[int(i)] for i in perm]

    combo_results, total_errors, total_version_mismatches = asyncio.run(
        _run_benchmark_async(
            shuffled_queries=shuffled_queries,
            app=app,
            base_url=base_url,
            warmup_requests=warmup_requests,
            measured_requests=measured_requests,
            concurrency=concurrency,
            top_k=top_k,
        )
    )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode_label,
        "adapter": adapter,
        "protocol": {
            "warmup_requests": warmup_requests,
            "measured_requests": measured_requests,
            "concurrency": concurrency,
            "top_k": top_k,
            "seed": seed,
            "combinations_tested": len(combo_results),
        },
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.system(),
            "cpu_count": os.cpu_count() or 1,
        },
        "zero_failures": (total_errors == 0 and total_version_mismatches == 0),
        "total_errors": total_errors,
        "total_version_mismatches": total_version_mismatches,
        "results": combo_results,
    }
