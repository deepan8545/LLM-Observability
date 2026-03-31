"""
Latency tracker
---------------
Wraps pipeline functions with a timing decorator that records
per-stage latency in a rolling window and exposes p50/p95/p99.

Usage:
    @track_latency("retrieval")
    def get_relevant_documents(query): ...

    stats = get_percentiles("retrieval")
    # {"p50": 95.2, "p95": 312.4, "p99": 890.1, "count": 47}
"""
import time
import statistics
from collections import deque
from functools import wraps
from typing import Callable

from loguru import logger

# Rolling window per stage — last 200 requests
_latencies: dict[str, deque] = {}
_WINDOW = 200


def track_latency(stage: str) -> Callable:
    """Decorator — records elapsed time for the wrapped function."""
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            elapsed_ms = (time.perf_counter() - start) * 1000

            if stage not in _latencies:
                _latencies[stage] = deque(maxlen=_WINDOW)
            _latencies[stage].append(elapsed_ms)

            logger.debug(f"[latency] {stage}: {elapsed_ms:.1f}ms")
            return result
        return wrapper
    return decorator


def get_percentiles(stage: str) -> dict:
    """Return p50/p95/p99 for a given stage."""
    data = sorted(_latencies.get(stage, []))
    if not data:
        return {"p50": 0, "p95": 0, "p99": 0, "count": 0}
    n = len(data)
    return {
        "p50": round(statistics.median(data), 1),
        "p95": round(data[min(int(n * 0.95), n - 1)], 1),
        "p99": round(data[min(int(n * 0.99), n - 1)], 1),
        "count": n,
    }


def get_all_percentiles() -> dict:
    """Return percentiles for all tracked stages."""
    return {stage: get_percentiles(stage) for stage in _latencies}
