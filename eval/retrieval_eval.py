"""
Retrieval Evaluation for Invexa-AI (FAISS + optional local Cross-Encoder reranking).

Evaluates the real `EmbeddingEngine` (FAISS IndexFlatIP + all-MiniLM-L6-v2)
and compares:
  1. Reranking OFF (pure bi-encoder FAISS cosine similarity)
  2. Repo keyword reranker (`RAGPipeline._rerank_by_keyword_overlap`)
  3. Local cross-encoder reranking ON (`cross-encoder/ms-marco-MiniLM-L-6-v2`)

Computes Recall@5, MRR, and per-query latency over 25 golden NL queries
(`eval/data/golden_queries.json`) against the 264 SYNTHETIC invoices.

Writes results/retrieval.md and results/retrieval.json.

Usage:
    python -m eval.retrieval_eval
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from backend.embeddings.embedding_engine import EmbeddingEngine
from backend.rag.rag_pipeline import RAGPipeline
from eval.gen_data import DEFAULT_OUTPUT_DIR, load_dataset

DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_GOLDEN_PATH = DEFAULT_OUTPUT_DIR / "golden_queries.json"
DEFAULT_CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


# ============================================
# Metric Functions (pure, unit-tested)
# ============================================


def recall_at_k(retrieved_ids: Sequence[int], expected_ids: Iterable[int], k: int = 5) -> float:
    """Fraction of expected invoice IDs appearing in top-k retrieved IDs."""
    expected = set(expected_ids)
    if not expected:
        return 0.0
    top_k = set(retrieved_ids[:k])
    return len(top_k & expected) / len(expected)


def hit_at_k(retrieved_ids: Sequence[int], expected_ids: Iterable[int], k: int = 5) -> float:
    """1.0 if at least one expected invoice ID appears in top-k, else 0.0."""
    expected = set(expected_ids)
    if not expected:
        return 0.0
    return 1.0 if (set(retrieved_ids[:k]) & expected) else 0.0


def reciprocal_rank(retrieved_ids: Sequence[int], expected_ids: Iterable[int]) -> float:
    """1 / rank of the first relevant result (1-indexed), or 0.0 if absent."""
    expected = set(expected_ids)
    if not expected:
        return 0.0
    for idx, inv_id in enumerate(retrieved_ids, start=1):
        if inv_id in expected:
            return 1.0 / idx
    return 0.0


def aggregate_retrieval_metrics(per_query: List[Dict[str, Any]]) -> Dict[str, float]:
    """Compute mean Recall@5, Hit@5, MRR, and latency across queries."""
    if not per_query:
        return {"recall_at_5": 0.0, "hit_at_5": 0.0, "mrr": 0.0, "avg_latency_ms": 0.0}
    n = len(per_query)
    return {
        "recall_at_5": round(sum(q["recall_at_5"] for q in per_query) / n, 4),
        "hit_at_5": round(sum(q["hit_at_5"] for q in per_query) / n, 4),
        "mrr": round(sum(q["rr"] for q in per_query) / n, 4),
        "avg_latency_ms": round(sum(q["latency_ms"] for q in per_query) / n, 2),
    }


def _load_cross_encoder(model_name: str = DEFAULT_CROSS_ENCODER) -> Any:
    try:
        from sentence_transformers import CrossEncoder
        return CrossEncoder(model_name)
    except Exception:
        return None


def rerank_with_cross_encoder(
    cross_encoder: Any,
    query: str,
    candidates: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Rerank retrieved candidate dicts using a local CrossEncoder."""
    if not candidates or cross_encoder is None:
        return candidates
    pairs = [(query, c.get("text", "")) for c in candidates]
    scores = cross_encoder.predict(pairs)
    ranked = sorted(
        zip(scores, candidates),
        key=lambda item: float(item[0]),
        reverse=True,
    )
    out = []
    for ce_score, item in ranked:
        copy_item = dict(item)
        copy_item["ce_score"] = round(float(ce_score), 4)
        out.append(copy_item)
    return out


# ============================================
# Evaluation Runner
# ============================================


def run_retrieval_eval(
    invoices: List[Dict[str, Any]],
    golden_queries: List[Dict[str, Any]],
    candidate_pool: int = 20,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Build temporary FAISS index via real EmbeddingEngine and compare reranking modes."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        engine = EmbeddingEngine(index_path=tmp_dir)
        engine.rebuild_index(invoices)
        rag = RAGPipeline(embedding_engine=engine)
        cross_encoder = _load_cross_encoder()

        modes: Dict[str, List[Dict[str, Any]]] = {
            "rerank_off": [],
            "keyword_rerank": [],
        }
        if cross_encoder is not None:
            modes["cross_encoder_on"] = []

        for gq in golden_queries:
            q_text = gq["query"]
            expected = gq["expected_ids"]

            # 1. Reranking OFF (pure FAISS top-5)
            t0 = time.perf_counter()
            raw_top = engine.search(q_text, top_k=top_k)
            dt_off = (time.perf_counter() - t0) * 1000.0
            ids_off = [r["invoice_id"] for r in raw_top]
            modes["rerank_off"].append({
                "id": gq["id"],
                "query": q_text,
                "expected_ids": expected,
                "top5_ids": ids_off,
                "recall_at_5": recall_at_k(ids_off, expected, k=top_k),
                "hit_at_5": hit_at_k(ids_off, expected, k=top_k),
                "rr": reciprocal_rank(ids_off, expected),
                "latency_ms": round(dt_off, 2),
            })

            # 2. Existing RAGPipeline._rerank_by_keyword_overlap (over top-20 candidates)
            t1 = time.perf_counter()
            pool = engine.search(q_text, top_k=candidate_pool)
            kw_ranked = rag._rerank_by_keyword_overlap(q_text, pool)[:top_k]
            dt_kw = (time.perf_counter() - t1) * 1000.0
            ids_kw = [r["invoice_id"] for r in kw_ranked]
            modes["keyword_rerank"].append({
                "id": gq["id"],
                "query": q_text,
                "expected_ids": expected,
                "top5_ids": ids_kw,
                "recall_at_5": recall_at_k(ids_kw, expected, k=top_k),
                "hit_at_5": hit_at_k(ids_kw, expected, k=top_k),
                "rr": reciprocal_rank(ids_kw, expected),
                "latency_ms": round(dt_kw, 2),
            })

            # 3. Local Cross-Encoder reranking ON (over top-20 candidates)
            if cross_encoder is not None:
                t2 = time.perf_counter()
                pool_ce = engine.search(q_text, top_k=candidate_pool)
                ce_ranked = rerank_with_cross_encoder(cross_encoder, q_text, pool_ce)[:top_k]
                dt_ce = (time.perf_counter() - t2) * 1000.0
                ids_ce = [r["invoice_id"] for r in ce_ranked]
                modes["cross_encoder_on"].append({
                    "id": gq["id"],
                    "query": q_text,
                    "expected_ids": expected,
                    "top5_ids": ids_ce,
                    "recall_at_5": recall_at_k(ids_ce, expected, k=top_k),
                    "hit_at_5": hit_at_k(ids_ce, expected, k=top_k),
                    "rr": reciprocal_rank(ids_ce, expected),
                    "latency_ms": round(dt_ce, 2),
                })

        summary = {mode: aggregate_retrieval_metrics(rows) for mode, rows in modes.items()}
        return {
            "metadata": {
                "is_synthetic": True,
                "corpus_size": len(invoices),
                "query_count": len(golden_queries),
                "embedding_model": engine.model_name,
                "embedding_backend": "sentence_transformers" if engine._model is not False else "hash_fallback",
                "cross_encoder_model": DEFAULT_CROSS_ENCODER if cross_encoder is not None else None,
                "candidate_pool": candidate_pool,
                "top_k": top_k,
            },
            "summary": summary,
            "per_query": modes,
        }


def render_retrieval_markdown(report: Dict[str, Any]) -> str:
    meta = report["metadata"]
    s = report["summary"]
    lines = [
        "# Invexa-AI Semantic Retrieval Evaluation Report",
        "",
        "> **Data caveat:** Measured over the **SYNTHETIC** invoice corpus "
        f"({meta['corpus_size']} invoices, `eval/data/synthetic_invoices.json`) using "
        f"{meta['query_count']} golden NL queries (`eval/data/golden_queries.json`).",
        "",
        "## Configuration",
        "",
        f"- **Index:** Real `backend.embeddings.embedding_engine.EmbeddingEngine` (`faiss.IndexFlatIP`)",
        f"- **Embedding model:** `{meta['embedding_model']}` (`{meta['embedding_backend']}`)",
        f"- **Candidate pool before rerank:** `top-{meta['candidate_pool']}` → evaluated at `top-{meta['top_k']}`",
        f"- **Cross-encoder:** `{meta['cross_encoder_model'] or 'unavailable'}` (local HuggingFace cache, offline)",
        "",
        "## Summary — Reranking OFF vs ON",
        "",
        "| Mode | Recall@5 | Hit@5 | MRR | Avg Latency (ms) |",
        "| --- | :---: | :---: | :---: | :---: |",
    ]
    labels = {
        "rerank_off": "Reranking OFF (FAISS bi-encoder)",
        "keyword_rerank": "Existing Keyword Reranker (`RAGPipeline`)",
        "cross_encoder_on": f"Reranking ON (`{meta['cross_encoder_model']}`)",
    }
    for mode, m in s.items():
        lines.append(
            f"| {labels.get(mode, mode)} | **{m['recall_at_5']:.4f}** | "
            f"{m['hit_at_5']:.4f} | **{m['mrr']:.4f}** | {m['avg_latency_ms']:.2f} |"
        )

    lines.extend([
        "",
        "## Per-Query Comparison",
        "",
        "| ID | Expected | OFF Top-5 | OFF RR | KW RR | CE Top-5 | CE RR |",
        "| --- | --- | --- | :---: | :---: | --- | :---: |",
    ])
    off_rows = report["per_query"]["rerank_off"]
    kw_rows = report["per_query"]["keyword_rerank"]
    ce_rows = report["per_query"].get("cross_encoder_on")
    for i, r_off in enumerate(off_rows):
        r_kw = kw_rows[i]
        if ce_rows is not None:
            r_ce = ce_rows[i]
            ce_top = str(r_ce["top5_ids"])
            ce_rr = f"{r_ce['rr']:.2f}"
        else:
            ce_top = "—"
            ce_rr = "—"
        lines.append(
            f"| `{r_off['id']}` | `{r_off['expected_ids']}` | `{r_off['top5_ids']}` | "
            f"{r_off['rr']:.2f} | {r_kw['rr']:.2f} | `{ce_top}` | {ce_rr} |"
        )

    lines.extend([
        "",
        "## Honest Notes",
        "",
        "- `EmbeddingEngine.build_invoice_text()` truncates `raw_text` to **300 characters**, which can cut off "
        "later line items and notes on longer invoices.",
        "- Reranking adds cross-encoder inference latency over the top-20 candidate pool on CPU; whether the "
        "Recall@5 / MRR gain justifies that latency depends on workload.",
        "- Note: Invexa-AI's live `RAGPipeline.query()` currently uses only the lightweight keyword-overlap "
        "reranker (not a cross-encoder). No existing backend code was changed here.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    invoices = load_dataset(DEFAULT_OUTPUT_DIR / "synthetic_invoices.json")
    golden = json.loads(DEFAULT_GOLDEN_PATH.read_text(encoding="utf-8"))["queries"]
    report = run_retrieval_eval(invoices, golden)

    DEFAULT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    md_path = DEFAULT_RESULTS_DIR / "retrieval.md"
    json_path = DEFAULT_RESULTS_DIR / "retrieval.json"

    md_path.write_text(render_retrieval_markdown(report), encoding="utf-8")
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Saved: {md_path}")
    for mode, m in report["summary"].items():
        print(
            f"  {mode:18s} Recall@5={m['recall_at_5']:.4f} "
            f"Hit@5={m['hit_at_5']:.4f} MRR={m['mrr']:.4f} latency={m['avg_latency_ms']:.2f}ms"
        )


if __name__ == "__main__":
    main()
