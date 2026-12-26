# Invexa-AI — Performance Audit

Measured on Windows 10 (Python 3.11.9, 12 logical CPUs, local CPU-only inference, SQLite). Baseline data: [`results/perf_before.json`](results/perf_before.json).

## Feature-Wise Bottleneck Map

| Severity | Feature / Path | File & Function | Root Cause | Baseline Evidence |
| :---: | --- | --- | --- | --- |
| **Critical** | Duplicate Detection (upload / CSV) | `backend/fraud_detection/duplicate_detector.py` (`load_existing_invoices`) | Re-loaded/re-encoded **all** prior invoices with `SentenceTransformer("all-MiniLM-L6-v2")` on every call (`O(N²)` neural encodings), even though `check_duplicate` uses exact + structured near-dup checks. | 40 sequential calls took **`27,417.2 ms`** (p50 `143.2 ms`, p99 `13,833.4 ms`). |
| **Critical** | Digital PDF Upload | `backend/api/main.py` (`process_single_file`) | Rasterized every PDF page at 220 DPI and invoked CPU EasyOCR even when embedded selectable text already existed. | Unmeasured in microbench; CPU EasyOCR typically takes seconds per page vs milliseconds for `page.get_text("text")`. |
| **High** | HTTP Request Telemetry Middleware | `backend/api/main.py` (`security_telemetry_middleware`) | Executed a synchronous SQLite `INSERT` directly inside the `async` middleware on every API request. | `/api/security/siem/rules` took **`69.31 ms` p50** just to return 5 tiny YAML files. |
| **High** | Vendor Graph API | `backend/api/security_router.py` (`get_vendor_graph_analysis`) | Instantiated a brand-new `DatabaseManager()` + SQLAlchemy `Engine` on every HTTP request. | `/api/security/graph/vendors`: **`54.99 ms` p50**. |
| **High** | Fraud Scoring Warm Path | `backend/fraud_detection/vendor_anomaly.py`, `autoencoder.py` | Called **both** `IsolationForest.predict()` and `decision_function()` (doubling tree traversals) + `scaler.transform()` overhead per row; `Autoencoder` used `torch.no_grad()` + `torch.FloatTensor`. | `fraud_scorer_100`: **`68.51 ms` mean** (p95 `89.36 ms`). |
| **High** | Repeated Semantic Search | `backend/embeddings/embedding_engine.py` (`embed_text`) | Zero query-embedding cache; re-encoded identical strings on CPU every search; `no_grad()` not `inference_mode()`. | Warm repeated search: **`26.11 ms` mean**. |
| **Medium** | SOC Dashboard Summary SQL | `backend/security/event_store.py` (`get_dashboard_summary`) | Ran 9+ separate `COUNT(*)` SQL queries on every call with no composite indexes or TTL cache. | `dashboard_summary`: **`15.70 ms` p50**; `/api/security/dashboard`: **`75.14 ms` p50**. |
| **Medium** | Invoice Summary SQL & PRAGMAs | `backend/database/db_manager.py` | Missing SQLite `WAL`, `synchronous=NORMAL`, `cache_size`, `temp_store=MEMORY`; `get_summary_stats()` ran 7 separate SQL queries. | `get_summary_stats`: **`6.25 ms` p50**. |
| **Medium** | Sigma Rules Loader | `backend/security/siem.py` (`load_sigma_rules`) | Re-read and YAML-parsed all 5 files from disk on every API request. | Added overhead to `/api/security/siem/rules` and `/api/security/dashboard`. |
| **Medium** | Detection Rules Scaling | `backend/security/detection_rules.py` (`evaluate_rules`) | Re-parsed ISO timestamps repeatedly; `RULE-AUTH-002` scanned all events per actor (`O(A × N)`). | 1,000 events / 100 actors: **`29.04 ms` p50**. |
| **Medium** | Streamlit SOC Reruns & Cache Safety | `frontend/streamlit_app.py`, `frontend/soc_dashboard.py` | `cached_api_get` lacked auth-scope key (cross-user cache risk under `AUTH_ENABLED=true`); `soc_dashboard.py` issued uncached HTTP requests across all 6 sub-tabs per rerun. | Redundant API traffic on every widget click. |
