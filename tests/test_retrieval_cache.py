"""Tests for Phase 4: retrieval metrics and semantic cache hit/miss/false-hit logic."""

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.gen_data import load_dataset
from eval.retrieval_eval import (
    DEFAULT_GOLDEN_PATH,
    aggregate_retrieval_metrics,
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
)
from eval.semantic_cache import SemanticQueryCache, score_cache_outcomes


def test_retrieval_metric_functions():
    assert recall_at_k([10, 2, 3, 4, 5], [2, 99], k=5) == 0.5
    assert recall_at_k([10, 2, 3, 4, 5], [2, 5], k=5) == 1.0
    assert recall_at_k([10, 2, 3, 4, 5], [99], k=5) == 0.0
    assert recall_at_k([1, 2], [], k=5) == 0.0

    assert hit_at_k([10, 2, 3], [2, 99], k=5) == 1.0
    assert hit_at_k([10, 2, 3], [99], k=5) == 0.0

    assert reciprocal_rank([10, 2, 3], [10]) == 1.0
    assert reciprocal_rank([10, 2, 3], [2]) == 0.5
    assert reciprocal_rank([10, 2, 3, 4], [4]) == 0.25
    assert reciprocal_rank([10, 2, 3], [99]) == 0.0

    agg = aggregate_retrieval_metrics([
        {"recall_at_5": 1.0, "hit_at_5": 1.0, "rr": 1.0, "latency_ms": 10.0},
        {"recall_at_5": 0.5, "hit_at_5": 1.0, "rr": 0.5, "latency_ms": 20.0},
    ])
    assert agg["recall_at_5"] == 0.75
    assert agg["hit_at_5"] == 1.0
    assert agg["mrr"] == 0.75
    assert agg["avg_latency_ms"] == 15.0


def test_golden_queries_valid_against_dataset():
    ds_ids = {r["id"] for r in load_dataset()}
    data = json.loads(DEFAULT_GOLDEN_PATH.read_text(encoding="utf-8"))
    queries = data["queries"]
    assert len(queries) == 25
    for gq in queries:
        assert gq["query"].strip()
        assert len(gq["expected_ids"]) >= 1
        assert set(gq["expected_ids"]).issubset(ds_ids)


def test_semantic_cache_hit_miss_and_threshold():
    vec_map = {
        "a": np.array([1.0, 0.0], dtype=np.float32),
        "a_close": np.array([0.96, 0.28], dtype=np.float32),  # cos = 0.96
        "unrelated": np.array([0.0, 1.0], dtype=np.float32),  # cos = 0.0
    }
    cache_low = SemanticQueryCache(embed_fn=lambda q: vec_map[q], threshold=0.90)
    cache_low.set("a", "VALUE_A")
    val, sim, key = cache_low.get("a_close")
    assert val == "VALUE_A" and key == "a" and sim > 0.95

    val_miss, sim_miss, key_miss = cache_low.get("unrelated")
    assert val_miss is None and key_miss is None and sim_miss < 0.01

    cache_high = SemanticQueryCache(embed_fn=lambda q: vec_map[q], threshold=0.98)
    cache_high.set("a", "VALUE_A")
    val_strict, _, _ = cache_high.get("a_close")
    assert val_strict is None


def test_score_cache_outcomes_detects_false_hits():
    outcomes = [
        {
            "bucket": "exact",
            "expected_match": True,
            "expected_key": "C01",
            "is_hit": True,
            "matched_key": "C01",
            "latency_cached_ms": 1.0,
            "latency_uncached_ms": 10.0,
        },
        {
            "bucket": "paraphrase",
            "expected_match": True,
            "expected_key": "C02",
            "is_hit": True,
            "matched_key": "C01",  # WRONG entry -> false hit!
            "latency_cached_ms": 1.0,
            "latency_uncached_ms": 10.0,
        },
        {
            "bucket": "unrelated",
            "expected_match": False,
            "expected_key": None,
            "is_hit": True,  # unrelated hit -> false hit!
            "matched_key": "C01",
            "latency_cached_ms": 1.0,
            "latency_uncached_ms": 10.0,
        },
        {
            "bucket": "unrelated",
            "expected_match": False,
            "expected_key": None,
            "is_hit": False,
            "matched_key": None,
            "latency_cached_ms": 10.0,
            "latency_uncached_ms": 10.0,
        },
    ]
    m = score_cache_outcomes(outcomes)
    assert m["hits"] == 3
    assert m["exact_hit_rate"] == 1.0
    assert m["paraphrase_hit_rate"] == 0.0
    assert m["false_hits"] == 2
    assert m["false_hit_rate"] == 0.5
    assert m["unrelated_false_hit_rate"] == 0.5
    assert m["latency_saved_ms"] == 6.75
