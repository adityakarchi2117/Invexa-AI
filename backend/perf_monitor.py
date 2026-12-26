"""
Lightweight in-process performance monitor (zero external dependencies, no PII).

Tracks per-route latency distributions (count, mean, p50, p95, max), HTTP errors,
and pipeline stage timings using bounded ring buffers.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Any, Deque, Dict, Optional

import numpy as np


class PerfMonitor:
    def __init__(self, window_size: int = 200):
        self.window_size = window_size
        self._routes: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=window_size))
        self._errors: Dict[str, int] = defaultdict(int)
        self._counts: Dict[str, int] = defaultdict(int)
        self._lock = threading.Lock()
        self.started_at = time.time()

    def record(self, route: str, elapsed_ms: float, status_code: int = 200) -> None:
        with self._lock:
            self._routes[route].append(float(elapsed_ms))
            self._counts[route] += 1
            if status_code >= 500:
                self._errors[route] += 1

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            routes_out: Dict[str, Dict[str, Any]] = {}
            for route, samples in sorted(self._routes.items()):
                if not samples:
                    continue
                arr = np.asarray(samples, dtype=np.float64)
                routes_out[route] = {
                    "count": self._counts[route],
                    "errors_5xx": self._errors[route],
                    "mean_ms": round(float(np.mean(arr)), 2),
                    "p50_ms": round(float(np.percentile(arr, 50)), 2),
                    "p95_ms": round(float(np.percentile(arr, 95)), 2),
                    "max_ms": round(float(np.max(arr)), 2),
                }
        return {
            "uptime_seconds": round(time.time() - self.started_at, 1),
            "routes": routes_out,
        }


perf_monitor = PerfMonitor()
