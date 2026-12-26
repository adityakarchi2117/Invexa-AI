# Invexa-AI — Implemented Performance Optimisations

Every change below preserves existing public APIs, security controls, authentication, RBAC, and extraction/fraud accuracy. Verified by `95 passed` offline pytest checks.

| Module | Change Made | Trade-off / Safety |
| --- | --- | --- |
| `backend/fraud_detection/duplicate_detector.py` | Pre-normalized `_indexed_records` + O(1) `_exact_inv_map`; skipped redundant `SentenceTransformer` encoding when `compute_embeddings=False` (default); added fingerprint embedding cache (`_emb_cache`) when embeddings *are* requested. | Exact + structured near-dup accuracy preserved identically (verified by regression test). |
| `backend/fraud_detection/vendor_anomaly.py` | Single `decision_function()` pass (derives `prediction = -1 if raw_score < 0 else 1`, halving tree traversals) + direct numpy standardization bypassing sklearn wrapper overhead. | Mathematically identical output to `predict()` + `decision_function()`. |
| `backend/fraud_detection/autoencoder.py` | Switched inference path to `torch.inference_mode()` + zero-copy `torch.from_numpy()`. | Slightly lower dispatch/allocation overhead on CPU. |
| `backend/embeddings/embedding_engine.py` | Added thread-safe bounded `OrderedDict` LRU query-embedding cache (`QUERY_EMBED_CACHE_SIZE`, default `512`), `torch.inference_mode()`, and hit/miss counters; fixed `get_embedding_dimension()` deprecation warning. | Minimal RAM footprint (~768 KB for 512 × 384-dim float32 vectors). |
| `backend/security/detection_rules.py` | Pre-parsed timestamps once into `ts_map`; replaced `O(A × N)` scan in `RULE-AUTH-002` with single-pass `auth_by_actor` grouping. | Identical rule outputs. |
| `backend/security/event_store.py` | Added SQLite `cache_size=-32000`, `temp_store=MEMORY`, `mmap_size=64MB`, 5 non-destructive composite indexes, single-transaction `ingest_batch()`, consolidated 4-query `get_dashboard_summary()` with 2s TTL cache (invalidated on write), and bounded background `BufferedEventWriter`. | Slight extra write overhead on single-row inserts due to composite indexes; bounded queue drops gracefully rather than blocking HTTP under extreme load. |
| `backend/database/db_manager.py` | Added SQLite `WAL`, `synchronous=NORMAL`, `busy_timeout=5000`, `cache_size=-32000`, `temp_store=MEMORY`, `pool_pre_ping=True`; consolidated `get_summary_stats()` from 7 queries to 2. | Non-destructive, backward compatible. |
| `backend/security/siem.py` | Added mtime-keyed cache in `load_sigma_rules()`. | Auto-invalidates immediately when any `.yml`/`.yaml` rule file changes. |
| `backend/api/security_router.py` | Reused singleton `_get_shared_invoice_db()` inside `/api/security/graph/vendors` instead of creating a new SQLAlchemy `Engine` per request. | Eliminates connection/engine leak under load. |
| `backend/api/main.py` | Added `GZipMiddleware(minimum_size=1000)`, non-blocking `_event_writer.enqueue()` in middleware, `X-Response-Time-Ms` header, `GET /api/perf` observability endpoint, and **digital PDF embedded-text fast path** (`page.get_text("text")` skips 220-DPI render + CPU OCR when `>= 60` chars and `not use_layoutlm`). | Scanned/image-only PDFs automatically fall back to OCR unchanged. |
| `backend/perf_monitor.py` | Lightweight thread-safe per-route latency ring buffer (`count`, `errors_5xx`, `mean`, `p50`, `p95`, `max`). Zero external deps, zero PII. | Bounded memory (`maxlen=200` per route). |
| `frontend/streamlit_app.py`, `frontend/soc_dashboard.py` | Scoped `cached_api_get` by hashed active credential (`_auth_cache_scope`) to prevent cross-user cache leakage; added short-TTL (`5s` / `30s`) auth-scoped SOC caching and cleared cache after detection runs. | Safe for multi-user `AUTH_ENABLED=true` sessions. |

## Environment Tuning Variables
- `QUERY_EMBED_CACHE_SIZE=512` — max cached query embeddings in `EmbeddingEngine`.
- `RATE_LIMIT_PER_MINUTE=120` — sliding-window API limit (bounded `max_keys=10000`).
- `MAX_UPLOAD_BYTES=15728640` — 15 MB upload cap.
