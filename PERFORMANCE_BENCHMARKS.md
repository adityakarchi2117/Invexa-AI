# Invexa-AI — Performance Benchmarks (Before vs After)

Reproducible via:

```bash
python -m benchmarks.perf_baseline --label before
python -m benchmarks.perf_baseline --label after
```

## Environment
- **OS:** Windows 10 (`Windows-10-10.0.26300-SP0`)
- **Python:** `3.11.9` (`.venv`)
- **CPU:** `12` logical cores (CPU-only inference, `HF_HUB_OFFLINE=1`, `MOCK_LLM=1`, `LLM_EXTRACTION_ENABLED=false`)
- **Raw artifacts:** [`results/perf_before.json`](results/perf_before.json) and [`results/perf_after.json`](results/perf_after.json)

## Feature-Wise Comparison (Measured Wall-Clock ms)

| Feature / Path | Before | After | Change | Notes |
| --- | ---: | ---: | ---: | --- |
| `duplicate_detector_40_seq` (total) | `27,417.2 ms` | **`122.5 ms`** | **`-99.6%`** | p50: `143.2 → 2.9 ms`; p99: `13,833.4 → 6.1 ms` |
| `embedding_search` warm mean | `26.11 ms` | **`0.07 ms`** | **`-99.7%`** | p95: `34.11 → 0.08 ms` (LRU cache hit) |
| `embedding_search` cold mean | `36.09 ms` | **`19.64 ms`** | **`-45.6%`** | `torch.inference_mode()` |
| `fraud_scorer_100` mean | `68.51 ms` | **`34.07 ms`** | **`-50.3%`** | p95: `89.36 → 45.83 ms` (single IF pass + `inference_mode`) |
| `security_store.dashboard_summary` mean | `18.77 ms` | **`0.75 ms`** | **`-96.0%`** | p50: `15.70 → 0.001 ms` (4 grouped queries + 2s TTL cache) |
| `db_manager.get_summary_stats` p50 | `6.25 ms` | **`2.84 ms`** | **`-54.5%`** | p95: `7.49 → 3.49 ms` (7 queries → 2) |
| `db_manager.batch_insert_120` | `332.44 ms` | **`285.70 ms`** | **`-14.1%`** | SQLite WAL + PRAGMAs |
| `api /api/security/dashboard` p50 | `75.14 ms` | **`10.45 ms`** | **`-86.1%`** | p95: `87.12 → 11.05 ms` |
| `api /api/security/siem/rules` p50 | `69.31 ms` | **`13.05 ms`** | **`-81.2%`** | p95: `79.23 → 13.77 ms` (Sigma cache + async writer) |
| `api /api/security/graph/vendors` p50 | `54.99 ms` | **`18.08 ms`** | **`-67.1%`** | p95: `63.60 → 18.59 ms` (shared `DatabaseManager`) |
| `api /api/analytics` p50 | `78.72 ms` | **`44.51 ms`** | **`-43.5%`** | p95: `89.21 → 48.01 ms` |
| `api /api/security/risk/entities` p50 | `17.50 ms` | **`11.33 ms`** | **`-35.2%`** | p95: `22.12 → 12.60 ms` |
| `api /api/invoices` p50 | `77.74 ms` | **`67.93 ms`** | **`-12.6%`** | p95: `103.12 → 85.86 ms` |
| `detection_rules_1000_events` p50 | `29.04 ms` | **`26.54 ms`** | **`-8.6%`** | p95 showed GC jitter (`29.29 → 51.17 ms`) |
| `security_store.ingest_250` (single-row loop) | `344.2 eps` (`726.3 ms`) | `308.8 eps` (`809.6 ms`) | `+11.5%` time | Expected write cost of 5 new composite indexes on single-row commits; batch ingest (`ingest_batch`) uses 1 transaction (~`908 eps` in `security_detection.md`). |
| `security_store.query_events` p50 (250 rows) | `3.23 ms` | `5.45 ms` | `+68.7%` time | Small-table planner overhead; composite indexes benefit larger datasets. |
| `peak_traced_memory_mb` | `310.13 MB` | **`307.35 MB`** | **`-0.9%`** | Slightly lower allocation peak |
| `total_bench_seconds` | `69.63 s` | **`49.29 s`** | **`-29.2%`** | Full suite runtime |

## Honest Caveats & Remaining Bottlenecks
- Scanned/image-only PDFs still incur CPU **EasyOCR** inference (inherently dominant); digital PDFs with selectable text now skip OCR completely via `page.get_text("text")`.
- Single-node SQLite & in-memory caching/rate-limiting are suited for single-worker local/small deployments. Multi-worker production should migrate to PostgreSQL + Redis + optional OpenSearch (`--profile siem`) so caches and rate limits are shared safely.
- External LLM extraction latency (Groq / Gemini / OpenAI) is governed by provider API latency and was not benchmarked against live paid APIs.
