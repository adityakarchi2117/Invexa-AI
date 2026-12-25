"""
Semantic Query Cache & Threshold Sweep Evaluation for Invexa-AI.

Implements an embedding-similarity cache (`SemanticQueryCache`) for repeated
invoice queries and evaluates thresholds 0.85..0.97 across:
  - exact repeats        (expected HIT to matching cached query)
  - paraphrases          (expected HIT to matching cached query)
  - unrelated queries    (expected MISS — hitting counts as a false hit!)

Measures hit rate, false-hit rate, and latency with vs without cache
(using real FAISS search via `EmbeddingEngine` on cache miss / baseline).

Writes results/cache.md and results/cache.json.

Usage:
    python -m eval.semantic_cache
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from backend.embeddings.embedding_engine import EmbeddingEngine
from eval.gen_data import DEFAULT_OUTPUT_DIR, load_dataset

DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
SWEEP_THRESHOLDS = [0.85, 0.87, 0.89, 0.91, 0.93, 0.95, 0.97]


# ============================================
# Semantic Cache Implementation
# ============================================


class SemanticQueryCache:
    """In-memory cosine-similarity cache over normalized query embeddings."""

    def __init__(self, embed_fn: Callable[[str], np.ndarray], threshold: float = 0.91):
        self.embed_fn = embed_fn
        self.threshold = float(threshold)
        self._keys: List[str] = []
        self._embeddings: List[np.ndarray] = []
        self._values: List[Any] = []

    @staticmethod
    def _normalize(vec: np.ndarray) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32).flatten()
        norm = float(np.linalg.norm(arr))
        return (arr / norm) if norm > 0 else arr

    def set(self, query: str, value: Any, embedding: Optional[np.ndarray] = None) -> None:
        vec = self._normalize(embedding if embedding is not None else self.embed_fn(query))
        self._keys.append(query)
        self._embeddings.append(vec)
        self._values.append(value)

    def get(
        self,
        query: str,
        embedding: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[Any], float, Optional[str]]:
        """
        Look up the closest cached query.

        Returns (cached_value_or_none, max_similarity, matched_key_or_none).
        """
        if not self._embeddings:
            return None, 0.0, None
        q_vec = self._normalize(embedding if embedding is not None else self.embed_fn(query))
        mat = np.vstack(self._embeddings)
        sims = mat @ q_vec
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        if best_sim >= self.threshold:
            return self._values[best_idx], best_sim, self._keys[best_idx]
        return None, best_sim, None


# ============================================
# Evaluation Query Set (Seed + Exact + Paraphrase + Unrelated)
# ============================================


def build_cache_benchmark() -> Tuple[List[Dict[str, str]], List[Dict[str, Any]]]:
    """
    Build 15 cached seed queries and 45 labelled evaluation probes:
      - 15 exact repeats       (expect_match=True)
      - 15 paraphrases         (expect_match=True)
      - 15 unrelated queries   (expect_match=False)
    """
    seeds = [
        {"key": "C01", "query": "cloud PostgreSQL hosting invoice January 2025"},
        {"key": "C02", "query": "ergonomic mesh desk chairs August 2024"},
        {"key": "C03", "query": "domestic flight Bengaluru to Mumbai July 2024"},
        {"key": "C04", "query": "SpiceRoute workshop catering bill May 2024"},
        {"key": "C05", "query": "diesel generator fuel utility charge May 2024"},
        {"key": "C06", "query": "trade show booth banners December 2024"},
        {"key": "C07", "query": "trademark filing legal advisory August 2024"},
        {"key": "C08", "query": "fire extinguisher inspection refill August 2024"},
        {"key": "C09", "query": "toll-free support hotline rental December 2024"},
        {"key": "C10", "query": "SSO identity provider license April 2024"},
        {"key": "C11", "query": "intercity document courier dispatch December 2024"},
        {"key": "C12", "query": "SOC 2 readiness gap assessment April 2024"},
        {"key": "C13", "query": "laser printer toner cartridges October 2024"},
        {"key": "C14", "query": "annual statutory compliance audit November 2024"},
        {"key": "C15", "query": "dedicated 1Gbps fiber broadband lease line January 2025"},
    ]

    paraphrases = [
        ("C01", "managed Postgres cloud database bill from Jan 2025"),
        ("C02", "mesh ergonomic office chairs invoice Aug 2024"),
        ("C03", "flight ticket from Bangalore to Mumbai in July 2024"),
        ("C04", "SpiceRoute catering invoice for workshop in May 2024"),
        ("C05", "backup generator diesel utility bill May 2024"),
        ("C06", "banners for trade show booth December 2024"),
        ("C07", "legal advisory invoice for trademark filing Aug 2024"),
        ("C08", "fire extinguisher refill and inspection bill Aug 2024"),
        ("C09", "hotline toll-free rental invoice Dec 2024"),
        ("C10", "single sign-on SSO license invoice April 2024"),
        ("C11", "courier dispatch for intercity documents Dec 2024"),
        ("C12", "SOC2 gap assessment invoice April 2024"),
        ("C13", "toner cartridges for laser printer October 2024"),
        ("C14", "statutory compliance audit annual bill November 2024"),
        ("C15", "1Gbps dedicated fiber internet lease line Jan 2025"),
    ]

    unrelated = [
        "quarterly employee payroll reimbursement September 2023",
        "parking garage monthly pass invoice February 2026",
        "office plant landscaping maintenance March 2023",
        "warehouse forklift battery replacement June 2023",
        "corporate retreat yoga instructor fee November 2023",
        "stainless steel water dispenser purchase July 2023",
        "external translation services Japanese brochure",
        "drone aerial photography for annual report",
        "custom engraved acrylic desk nameplates",
        "commercial pest control fumigation service",
        "rooftop HVAC compressor warranty extension",
        "printed company holiday greeting cards",
        "medical first aid kit restocking pharmacy",
        "video conferencing room acoustic foam panels",
        "conference lanyard badge printing vendor",
    ]

    probes: List[Dict[str, Any]] = []
    for s in seeds:
        probes.append({
            "query": s["query"],
            "bucket": "exact",
            "expected_match": True,
            "expected_key": s["key"],
        })
    for key, q in paraphrases:
        probes.append({
            "query": q,
            "bucket": "paraphrase",
            "expected_match": True,
            "expected_key": key,
        })
    for q in unrelated:
        probes.append({
            "query": q,
            "bucket": "unrelated",
            "expected_match": False,
            "expected_key": None,
        })
    return seeds, probes


# ============================================
# Metric Computation (pure, unit-tested)
# ============================================


def score_cache_outcomes(outcomes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute exact/paraphrase hit rates, overall hit rate, and false-hit rate.

    A false hit is ANY cache hit where:
      - `expected_match` is False (unrelated query hit the cache), OR
      - `matched_key != expected_key` (wrong cached invoice returned!).
    """
    total = len(outcomes)
    hits = sum(1 for o in outcomes if o["is_hit"])
    false_hits = sum(
        1 for o in outcomes
        if o["is_hit"] and ((not o["expected_match"]) or (o["matched_key"] != o["expected_key"]))
    )

    def _bucket_rate(bucket: str) -> float:
        sub = [o for o in outcomes if o["bucket"] == bucket]
        if not sub:
            return 0.0
        correct = sum(1 for o in sub if o["is_hit"] and o["matched_key"] == o["expected_key"])
        return round(correct / len(sub), 4)

    unrel = [o for o in outcomes if not o["expected_match"]]
    unrel_fp = sum(1 for o in unrel if o["is_hit"])

    avg_cached_ms = sum(o["latency_cached_ms"] for o in outcomes) / total if total else 0.0
    avg_uncached_ms = sum(o["latency_uncached_ms"] for o in outcomes) / total if total else 0.0
    saved_ms = avg_uncached_ms - avg_cached_ms
    saved_pct = (saved_ms / avg_uncached_ms * 100.0) if avg_uncached_ms > 0 else 0.0

    return {
        "total_probes": total,
        "hits": hits,
        "hit_rate": round(hits / total, 4) if total else 0.0,
        "exact_hit_rate": _bucket_rate("exact"),
        "paraphrase_hit_rate": _bucket_rate("paraphrase"),
        "false_hits": false_hits,
        "false_hit_rate": round(false_hits / total, 4) if total else 0.0,
        "unrelated_false_hit_rate": round(unrel_fp / len(unrel), 4) if unrel else 0.0,
        "avg_latency_uncached_ms": round(avg_uncached_ms, 2),
        "avg_latency_cached_ms": round(avg_cached_ms, 2),
        "latency_saved_ms": round(saved_ms, 2),
        "latency_saved_pct": round(saved_pct, 1),
    }


def run_cache_eval(
    invoices: List[Dict[str, Any]],
    thresholds: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Run threshold sweep 0.85..0.97 with real EmbeddingEngine + FAISS latency measurements."""
    thresholds = thresholds or SWEEP_THRESHOLDS
    seeds, probes = build_cache_benchmark()

    with tempfile.TemporaryDirectory() as tmp_dir:
        engine = EmbeddingEngine(index_path=tmp_dir)
        engine.rebuild_index(invoices)

        # Warm-up one query so model init doesn't skew latency
        _ = engine.search(seeds[0]["query"], top_k=5)

        # Precompute seed entries and baseline uncached latencies per probe
        seed_entries = []
        for s in seeds:
            emb = engine.embed_text(s["query"])
            res = engine.search(s["query"], top_k=5)
            seed_entries.append((s["key"], s["query"], emb, res))

        uncached_latencies: List[float] = []
        for p in probes:
            t0 = time.perf_counter()
            _ = engine.search(p["query"], top_k=5)
            uncached_latencies.append((time.perf_counter() - t0) * 1000.0)

        sweep_rows: List[Dict[str, Any]] = []
        for thr in thresholds:
            cache = SemanticQueryCache(embed_fn=engine.embed_text, threshold=thr)
            for key, q_text, emb, res in seed_entries:
                cache.set(q_text, {"key": key, "results": res}, embedding=emb)

            outcomes: List[Dict[str, Any]] = []
            for p, base_ms in zip(probes, uncached_latencies):
                t0 = time.perf_counter()
                hit_val, sim, _ = cache.get(p["query"])
                if hit_val is None:
                    # Real cache miss still executes FAISS search
                    _ = engine.search(p["query"], top_k=5)
                cached_ms = (time.perf_counter() - t0) * 1000.0

                matched_key = hit_val["key"] if hit_val is not None else None
                outcomes.append({
                    "query": p["query"],
                    "bucket": p["bucket"],
                    "expected_match": p["expected_match"],
                    "expected_key": p["expected_key"],
                    "is_hit": hit_val is not None,
                    "matched_key": matched_key,
                    "similarity": round(sim, 4),
                    "latency_cached_ms": cached_ms,
                    "latency_uncached_ms": base_ms,
                })

            metrics = score_cache_outcomes(outcomes)
            sweep_rows.append({"threshold": thr, **metrics})

        return {
            "metadata": {
                "is_synthetic": True,
                "corpus_size": len(invoices),
                "seed_queries": len(seeds),
                "total_probes": len(probes),
                "embedding_model": engine.model_name,
                "embedding_backend": "sentence_transformers" if engine._model is not False else "hash_fallback",
            },
            "sweep": sweep_rows,
        }


def render_cache_markdown(report: Dict[str, Any]) -> str:
    meta = report["metadata"]
    lines = [
        "# Invexa-AI Semantic Query Cache Evaluation Report",
        "",
        "> **Data caveat:** Measured with real `EmbeddingEngine` (`"
        f"{meta['embedding_model']}`, `{meta['embedding_backend']}`) over the **SYNTHETIC** invoice "
        f"corpus ({meta['corpus_size']} invoices): {meta['seed_queries']} cached seed queries and "
        f"{meta['total_probes']} probes (15 exact repeats, 15 paraphrases, 15 unrelated queries).",
        "",
        "## Threshold Sweep (0.85 – 0.97)",
        "",
        "| Threshold | Exact Hit | Paraphrase Hit | Overall Hit Rate | False Hits | False-Hit Rate | Unrelated FP | Uncached (ms) | Cached (ms) | Latency Saved |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in report["sweep"]:
        lines.append(
            f"| `{r['threshold']:.2f}` | {r['exact_hit_rate']:.2%} | {r['paraphrase_hit_rate']:.2%} | "
            f"{r['hit_rate']:.2%} | {r['false_hits']}/{r['total_probes']} | {r['false_hit_rate']:.2%} | "
            f"{r['unrelated_false_hit_rate']:.2%} | {r['avg_latency_uncached_ms']:.2f} | "
            f"{r['avg_latency_cached_ms']:.2f} | {r['latency_saved_ms']:+.2f} ms ({r['latency_saved_pct']:+.1f}%) |"
        )

    lines.extend([
        "",
        "## Honest Notes",
        "",
        "- On a tiny 264-vector `IndexFlatIP` index, FAISS search itself is sub-millisecond — so the **dominant "
        "latency cost is query embedding** (`all-MiniLM-L6-v2` on CPU). On a cache *miss*, embedding happens "
        "twice unless the query vector is reused directly by `EmbeddingEngine.search()`, which explains why "
        "savings are small or even negative when miss rate is high.",
        "- In a production system with larger indexes or remote LLM answer generation after retrieval, a cache "
        "hit skips the expensive generation step and yields far larger latency savings.",
        "- False hits are strictly defined as hitting on an unrelated query **or** returning the wrong cached "
        "seed entry for a paraphrase.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    invoices = load_dataset(DEFAULT_OUTPUT_DIR / "synthetic_invoices.json")
    report = run_cache_eval(invoices)

    DEFAULT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    md_path = DEFAULT_RESULTS_DIR / "cache.md"
    json_path = DEFAULT_RESULTS_DIR / "cache.json"

    md_path.write_text(render_cache_markdown(report), encoding="utf-8")
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Saved: {md_path}")
    for r in report["sweep"]:
        print(
            f"  thr={r['threshold']:.2f} exact={r['exact_hit_rate']:.2%} "
            f"para={r['paraphrase_hit_rate']:.2%} false_hit={r['false_hit_rate']:.2%} "
            f"saved={r['latency_saved_ms']:+.2f}ms"
        )


if __name__ == "__main__":
    main()
