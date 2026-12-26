# 🧾 Invexa-AI — Intelligent Invoice Processing & Fraud Detection System v2.0

An end-to-end AI-powered system for **invoice processing**, **fraud detection**, **expense classification**, and **conversational financial analytics**.

---

## 🏗️ Architecture

```
Ingestion → Preprocessing → OCR → Field Extraction → Classification → Fraud Detection → Storage → RAG → Dashboard
```

```
├── backend/
│   ├── extraction/              # OCR + field extraction pipeline
│   │   ├── preprocessor.py      # Image denoising, deskew, binarization (OpenCV)
│   │   ├── ocr_engine.py        # EasyOCR + Tesseract dual backends
│   │   └── field_extractor.py   # Regex-based structured field extraction
│   ├── fraud_detection/         # Multi-signal fraud analysis (5 detectors)
│   │   ├── duplicate_detector.py    # Embedding-based duplicate detection
│   │   ├── gst_validator.py         # GSTIN format + checksum validation
│   │   ├── amount_checker.py        # Subtotal/tax/total consistency
│   │   ├── vendor_anomaly.py        # Isolation Forest anomaly detection
│   │   ├── autoencoder.py           # PyTorch autoencoder anomaly detection
│   │   ├── vendor_clustering.py     # DBSCAN + KMeans vendor clustering
│   │   └── fraud_scorer.py          # 5-signal weighted scoring orchestrator
│   ├── classification/          # ML expense categorization
│   │   └── classifier.py        # GradientBoosting + TF-IDF + rule fallback
│   ├── embeddings/              # Vector embeddings + FAISS
│   │   └── embedding_engine.py
│   ├── rag/                     # Retrieval-Augmented Generation
│   │   └── rag_pipeline.py      # Query classification + answer generation
│   ├── database/                # SQLAlchemy ORM + manager
│   │   ├── models.py            # Invoice, FraudResult, ProcessingLog models
│   │   └── db_manager.py        # CRUD + analytics + metrics queries
│   └── api/
│       └── main.py              # FastAPI REST endpoints (15+ endpoints)
├── frontend/
│   └── streamlit_app.py         # 6-page premium dashboard
├── scripts/
│   ├── generate_sample_data.py  # Synthetic invoice generator (50+ invoices)
│   └── train_models.py          # All model training (classifier, anomaly, autoencoder, clustering)
├── config.py                    # Central configuration
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── docker-entrypoint.sh
└── .env
```

---

## ⚙️ Configuration

### Environment Variables

Create a `.env` file in the project root (copy from `.env.example`):

```bash
# LLM API Keys (Optional - system works without them in regex mode)
GROQ_API_KEY=your_groq_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here

# Database
DATABASE_URL=sqlite:///./data/invoices.db

# Logging
LOG_LEVEL=INFO
```

### Configuration Guide

**OCR Backend** (choose at runtime via API or UI):
- `easyocr` — Deep learning OCR, handles complex layouts (default)
- `tesseract` — Traditional OCR, faster for clean documents

**Extraction Mode** (choose at runtime via API or UI):
- `auto` — Try Groq LLM → Gemini LLM → Regex fallback (recommended)
- `groq` — Use Groq LLM only (requires GROQ_API_KEY)
- `gemini` — Use Gemini LLM only (requires GOOGLE_API_KEY)
- `regex` — Local regex extraction, works offline (no API keys needed)

**LayoutLM** (optional, enable per-request):
- Spatial document QA for highest accuracy
- Slower but better for complex layouts

| Feature | Speed | Accuracy | API Required | Best For |
|---------|-------|----------|--------------|----------|
| **EasyOCR + Regex** | ⚡⚡⚡ Fast | ⭐⭐⭐ Good | ❌ No | Offline, simple invoices |
| **EasyOCR + Groq** | ⚡⚡ Medium | ⭐⭐⭐⭐ Very Good | ✅ Yes | Production, most cases |
| **EasyOCR + Gemini** | ⚡⚡ Medium | ⭐⭐⭐⭐ Very Good | ✅ Yes | Production, most cases |
| **EasyOCR + LayoutLM** | ⚡ Slow | ⭐⭐⭐⭐⭐ Excellent | ❌ No | Complex layouts, tables |
| **Tesseract + Regex** | ⚡⚡⚡⚡ Very Fast | ⭐⭐ Fair | ❌ No | High volume, clean docs |

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.9+**
- **Tesseract OCR** (optional, only needed if you want to use Tesseract backend)
  - Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki
  - Ubuntu: `sudo apt install tesseract-ocr`
  - Mac: `brew install tesseract`
- **API Keys** (optional, only needed for LLM extraction modes)
  - Groq API: Get free key at https://console.groq.com/keys
  - Google Gemini: Get key at https://makersuite.google.com/app/apikey

### Step 1: Create Virtual Environment

```bash
cd ocr
python -m venv venv
venv\Scripts\activate     # Windows
# source venv/bin/activate  # Linux/Mac
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note:** For PyTorch GPU support, install the CUDA version from https://pytorch.org/get-started/locally/

### Step 3: Generate Sample Data

```bash
python scripts/generate_sample_data.py
```

Creates 50 realistic invoice images in `data/sample_invoices/` with:
- 15 different Indian vendors
- Valid/invalid GST numbers
- Correct and tampered amounts
- Duplicate invoices (~8%)
- Fraudulent invoices (~15%)

### Step 4: Train All Models

```bash
python scripts/train_models.py
```

Trains:
1. **Expense Classifier** — GradientBoosting on TF-IDF features
2. **Vendor Anomaly Detector** — Isolation Forest on billing patterns
3. **Autoencoder Anomaly Detector** — PyTorch autoencoder on financial features
4. **Vendor Clustering** — DBSCAN + KMeans analysis

### Step 5: Configure Environment (Optional)

Create a `.env` file to add API keys:

```bash
# Copy example configuration
copy .env.example .env  # Windows
# cp .env.example .env    # Linux/Mac
```

Key settings:
- `GROQ_API_KEY`: For Groq LLM extraction (recommended for production)
- `GEMINI_API_KEY`: For Gemini LLM extraction and RAG features

**Note:** The system works without API keys using local regex extraction.

### Step 6: Start the API Server

```bash
python -m backend.api.main
# Or with uvicorn:
# python -m uvicorn backend.api.main:app --reload --port 8000
```

API available at: http://localhost:8000
API docs at: http://localhost:8000/docs

### Step 7: Start the Streamlit Frontend

*In a new terminal:*

```bash
streamlit run frontend/streamlit_app.py
```

Dashboard available at: http://localhost:8501

### Quick Start with Batch Script (Windows)

```bash
start.bat
```

`start.bat` binds both services to `127.0.0.1` by default, respects `API_HOST`/`API_PORT`/`STREAMLIT_PORT`/`AUTH_ENABLED`, waits for `/api/health` to respond, and opens the dashboard including the **🔐 Security Ops** SOC tab.

---

## 💡 Usage Examples

### Example 1: Upload with Auto Mode (Recommended)
The system will try Groq → Gemini → Regex automatically:

```bash
curl -X POST "http://localhost:8000/api/upload?ocr_backend=easyocr&extraction_mode=auto" \
  -F "file=@invoice.pdf"
```

### Example 2: Fast Processing (Tesseract + Regex)
No API keys needed, fastest mode:

```bash
curl -X POST "http://localhost:8000/api/upload?ocr_backend=tesseract&extraction_mode=regex" \
  -F "file=@invoice.pdf"
```

### Example 3: Maximum Accuracy (EasyOCR + LayoutLM)
Best for complex layouts:

```bash
curl -X POST "http://localhost:8000/api/upload?ocr_backend=easyocr&extraction_mode=regex&use_layoutlm=true" \
  -F "file=@invoice.pdf"
```

### Example 4: Using Streamlit Dashboard
1. Go to http://localhost:8501
2. Navigate to **📤 Upload** tab
3. Choose your preferred:
   - **OCR Engine**: EasyOCR or Tesseract
   - **Extraction Model**: Auto, Groq, Gemini, or Regex
   - **LayoutLM**: Enable for complex documents
4. Upload your invoice and view results instantly

---

## 🐳 Docker Deployment

```bash
# Build and run
docker-compose up --build

# Or manually
docker build -t invexa-ai .
docker run -p 8000:8000 -p 8501:8501 invexa-ai
```

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/upload?ocr_backend=easyocr&extraction_mode=auto&use_layoutlm=false` | Upload & process single invoice (full pipeline) |
| POST | `/api/upload-bulk?ocr_backend=easyocr&extraction_mode=auto&use_layoutlm=false` | Bulk upload multiple invoices |
| POST | `/api/upload-csv` | Import invoices from CSV dataset |
| GET | `/api/invoices` | List all invoices with filters |
| GET | `/api/invoices/{id}` | Get specific invoice |
| POST | `/api/fraud-check` | Run fraud analysis |
| POST | `/api/query` | Natural language query (RAG) |
| GET | `/api/analytics` | Dashboard analytics data |
| GET | `/api/metrics` | System performance metrics |
| GET | `/api/export?format=csv` | Export to CSV |
| GET | `/api/export?format=excel` | Export to Excel |
| GET | `/api/vendor-clusters` | Vendor clustering analysis |
| DELETE | `/api/invoices/{id}` | Delete invoice |
| DELETE | `/api/invoices` | Clear all data |
| GET | `/api/health` | Health check |

**Upload Parameters:**
- `ocr_backend`: Choose `easyocr` (default) or `tesseract`
- `extraction_mode`: Choose `auto` (default), `groq`, `gemini`, or `regex`
- `use_layoutlm`: Enable spatial document QA (`true`/`false`, default `false`)

---

## 🎯 Core Features

### 1. Document Processing Pipeline
- Image preprocessing (denoising, deskew, sharpening, resize via OpenCV)
- **Dual OCR Engines**: Choose your OCR backend
  - **EasyOCR**: Deep learning-based, excellent for complex layouts and fonts
  - **Tesseract**: Fast, lightweight, good for clean documents
- **Intelligent Extraction Modes**: LLM-powered or local extraction
  - **Auto** — Smart fallback: Groq → Gemini → Regex (recommended)
  - **Groq** — Groq LLM only (requires GROQ_API_KEY)
  - **Gemini** — Google Gemini LLM only (requires GOOGLE_API_KEY)
  - **Regex** — Local regex-based extraction (no API needed, works offline)
- **Optional LayoutLM**: Document understanding model with spatial layout awareness for higher accuracy
- Field extraction with per-field confidence scoring
- Auto inference of missing amounts (subtotal + tax = total)
- Multi-page PDF support (up to 10 pages)
- Bulk upload and CSV dataset import

### 2. Fraud Detection (5 Signals)
- **Duplicate Detection**: Sentence embeddings + cosine similarity
- **GST Validation**: Format check + state code + Luhn checksum
- **Amount Tampering**: Subtotal + tax ≠ total, CGST ≠ SGST, unreasonable rates
- **Vendor Anomaly**: Isolation Forest on billing patterns
- **Autoencoder Anomaly**: PyTorch autoencoder on financial features (reconstruction error)

### 3. Vendor Analysis
- DBSCAN clustering (density-based outlier detection)
- KMeans clustering (group comparison)
- Per-vendor billing pattern analysis
- Outlier vendor identification

### 4. Expense Classification
- GradientBoosting on TF-IDF features (10 categories)
- Rule-based fallback when model untrained
- Confidence scoring per prediction

### 5. Vector Search + RAG
- FAISS-indexed invoice embeddings (Sentence Transformers)
- Natural language query routing (aggregate/filter/semantic/fraud)
- Smart answer generation from DB queries + vector search

### 6. Dashboard (Streamlit — 9 Tabs incl. SOC Operations)
- 📤 **Upload Invoice** — Single, bulk, and CSV import with live processing & magic-byte validation
- 📋 **Extracted Data** — Filterable table with detail view and confidence bars
- 🛡️ **Fraud Detection** — Score distribution, signal radar, flagged invoice cards
- 📊 **Analytics** — Category/vendor charts, monthly trends, vendor clustering
- 🔬 **Extraction Quality** — Field fill rates & confidence inspection
- ✅ **Review Queue** — Human-in-the-loop corrections
- 💬 **AI Chat** — Conversational RAG with suggested queries
- 📈 **System Metrics** — Extraction rates, processing times, performance targets
- 🔐 **Security Ops** — Optional login / `X-API-Key` panel, SOC KPIs, 4-mode detection runner, auth/access/injection event timeline, restricted AI Security Analyst + human-approval gate, incident lifecycle console, Sigma rules, vendor-GST graph, immutable audit trail, and benchmark snapshot

### 7. Export & Storage
- Export to CSV or Excel (all invoices with fraud data)
- SQLite database with full CRUD
- FAISS vector index persistence
- Processing logs audit trail

---

## 📊 Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend API | FastAPI |
| Frontend | Streamlit + Plotly |
| OCR Engines | EasyOCR, Tesseract |
| Field Extraction | Groq LLM, Google Gemini, Regex (local) |
| Document QA | LayoutLM (optional) |
| ML/Classification | scikit-learn (GradientBoosting) |
| Anomaly Detection | Isolation Forest, PyTorch Autoencoder |
| Clustering | DBSCAN, KMeans |
| Embeddings | Sentence-Transformers (all-MiniLM-L6-v2) |
| Vector DB | FAISS |
| Database | SQLite + SQLAlchemy |
| Image Processing | OpenCV, Pillow |
| Deployment | Docker, Docker Compose |

---

## 📈 Performance Targets

| Metric | Target | How Measured |
|--------|--------|-------------|
| Extraction Accuracy | >95% | Field fill rate across all invoices |
| Fraud Detection Precision | >90% | Flagged vs actual fraud in test set |
| OCR Confidence | >85% | Average OCR confidence score |
| Query Accuracy (RAG) | >90% | Correct responses to test queries |
| Processing Time | <5s | Average per-invoice pipeline time |

---

## 🔧 Troubleshooting

### Common Issues

**1. ModuleNotFoundError when starting the API**
```bash
# Wrong:
python -m backend.api.main.py

# Correct:
python -m backend.api.main
```

**2. Tesseract not found**
- Install Tesseract and add it to system PATH
- Or switch to `easyocr` mode in `.env`: `EXTRACTION_MODE=easyocr`

**3. Classifier fails to load**
```
Failed to load classifier: <class 'numpy.random._mt19937.MT19937'> is not a known BitGenerator
```
- This is a known issue with old pickled models
- Solution: Delete `models/` folder and retrain: `python scripts/train_models.py`

**4. FAISS import error**
- FAISS is optional; the system will work without it (using in-memory embeddings)
- To install: `pip install faiss-cpu` (or `faiss-gpu` for GPU support)

**5. Port already in use**
```bash
# API (default 8000):
python -m uvicorn backend.api.main:app --port 8001

# Streamlit (default 8501):
streamlit run frontend/streamlit_app.py --server.port 8502
```

**6. Low extraction accuracy**
- Try different extraction modes (Tesseract → EasyOCR → LayoutLM)
- Check image quality (resolution should be >300 DPI for best results)
- Verify preprocessing is enabled in the upload

---

## 🧪 Evaluation & Security

All numbers below come **only** from the generated reports in `results/` — see those files for full per-case tables, threshold sweeps, and error breakdowns. No paid LLM APIs are required to reproduce any run.

### Reproducing Locally

```bash
# 1. Regenerate deterministic labelled SYNTHETIC dataset (264 invoices, seed=42)
python -m eval.gen_data

# 2. Fraud-engine evaluation (real FraudScorer + 5-signal ablation + threshold sweep)
python -m eval.fraud_eval

# 3. OCR prompt-injection security evaluation (real local pipeline + MOCK_LLM=1)
MOCK_LLM=1 python -m eval.attacks

# 4. Semantic retrieval (FAISS vs keyword reranker vs local cross-encoder)
python -m eval.retrieval_eval

# 5. Semantic query cache threshold sweep (0.85–0.97)
python -m eval.semantic_cache

# 6. Full unit, security, IDOR, perf, fraud, & E2E test suite (offline, no secrets — 103 tests)
pytest -v
```

### Measured Results (SYNTHETIC Datasets, `seed=42`)

#### Fraud Engine — Before vs After Fixes (`eval/fraud_eval.py`)

Fixes applied: structured field-aware `DuplicateDetector` (plus self-syncing pre-indexed records), calibrated `VendorAnomalyDetector` baseline + spike detection + `MIN_VENDORS_FOR_IF=10` tiny-DB guard + per-vendor bank/IFSC/UPI change detection, `AmountChecker` line-item sum + `discount`/`cess` + `amount_in_words` + GST slab sanity checks, `FieldExtractor` non-greedy CGST/SGST and Amazon-safe total regex fallback, SHA-256 integrity + `EXACT_FILE_DUPLICATE` verification, multi-signal `HIGH` severity floor, and live human labelling (`PATCH /api/invoices/{id}/label` + **Mark Clean / Mark Fraud** UI buttons).

| Metric | Before (Baseline) | After (Latest Fixes) |
| --- | :---: | :---: |
| Default `MEDIUM` (`0.40`) P / R / F1 | `0.9420` / `0.6250` / `0.7514` | **`0.9720` / `1.0000` / `0.9858`** |
| Default `MEDIUM` FPR | `0.0250` | **`0.0187`** (3/160 clean) |
| Default `HIGH` (`0.70`) P / R / F1 | `1.0000` / `0.0385` / `0.0741` | **`1.0000` / `0.2404` / `0.3876`** (25/104 caught) |
| PR-AUC / ROC-AUC *(prior run, same `MEDIUM`)* | — | **`0.9594` / `0.9856`** |
| `duplicate` signal P / R / F1 | `0.1328` / `1.0000` / `0.2344` | **`0.8889` / `1.0000` / `0.9412`** |
| `invalid_gst` signal P / R / F1 | `1.0000` / `1.0000` / `1.0000` | `1.0000` / `1.0000` / `1.0000` |
| `amount_mismatch` signal P / R / F1 | `1.0000` / `0.9211` / `0.9589` | **`1.0000` / `1.0000` / `1.0000`** |
| `vendor_anomaly` signal P / R / F1 | `0.3582` / `0.7500` / `0.4848` | **`1.0000` / `1.0000` / `1.0000`** |

*(Full report: [`results/fraud_eval.md`](results/fraud_eval.md), AUC metrics: [`results/fraud_metrics_auc.json`](results/fraud_metrics_auc.json). When live DB invoices carry no `ground_truth.is_fraud` labels yet, `GET /api/evaluation` returns these synthetic benchmark metrics clearly labelled under `benchmark_fraud`; labelling invoices via the UI switches the card to live metrics automatically.)*

#### Security Threat Detection (`benchmarks/security_benchmark.py`, 23 benign incl. 3 hard negatives + 12 attack actors, 333 events)

| Mode | Precision | Recall | F1 | FPR | Alerts | Latency (ms) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `rule_only` | `0.8571` | `1.0000` | `0.9231` | `0.0870` | 21 | `2.59` |
| `ml_only` | `0.6667` | `0.1667` | `0.2667` | `0.0435` | 3 | `17.41` |
| `hybrid` | `0.8000` | `1.0000` | `0.8889` | `0.1304` | 24 | `20.91` |
| `hybrid_correlated` | `0.8000` | `1.0000` | `0.8889` | `0.1304` | **15** (`-37.5%`) | `21.70` |

- **SQLite WAL ingest throughput:** **`907.9` events/sec** ([`results/security_detection.md`](results/security_detection.md)).

#### Restricted AI Security Analyst Agent ([`results/agent_eval.md`](results/agent_eval.md))

| Metric | Measured Result |
| --- | :---: |
| Alerts investigated | `15` |
| Evidence correctness | **`1.0000`** (`31/31` claims) |
| Unsupported claim rate | **`0.0000`** |
| Autonomous consequential actions executed | **`0`** |
| Log prompt-injection resistance | **`1.0000`** |
| Avg investigation latency | `3.89 ms` |

#### OCR Prompt-Injection, Retrieval & Semantic Cache

| Area | Metric | Measured Result | Report |
| --- | --- | --- | --- |
| **OCR Injection** (12 attacks) | Real local pipeline (no LLM) | Before **`16.7%` (2/12)** → After **`8.3%` (1/12)** | [`results/security.md`](results/security.md) |
| **OCR Injection** (`MOCK_LLM=1` simulated) | Vulnerable LLM → guards | Before **`100.0%` (12/12)** → Post-guards **`41.7%` (5/12)** → Full **`0.0%` (0/12)** | [`results/security.md`](results/security.md) |
| **Retrieval** (25 golden queries) | Reranking OFF (FAISS bi-encoder) | Recall@5=`0.9200`, MRR=`0.4647`, `10.73 ms` | [`results/retrieval.md`](results/retrieval.md) |
| **Retrieval** | Existing keyword reranker | Recall@5=`0.9600`, MRR=`0.5540`, `10.47 ms` | [`results/retrieval.md`](results/retrieval.md) |
| **Retrieval** | Local cross-encoder (`ms-marco-MiniLM-L-6-v2`) | Recall@5=`0.8400`, MRR=`0.5560`, `490.47 ms` | [`results/retrieval.md`](results/retrieval.md) |
| **Semantic Cache** (`0.85`–`0.97`, 45 probes) | Best paraphrase hit (`0.85`) | Exact `100.00%`, Paraphrase `73.33%`, False-hit `0.00%`, Saved `-3.07 ms` | [`results/cache.md`](results/cache.md) |

### Security & SOC Documentation

- [`SECURITY.md`](SECURITY.md) — security controls, deployment checklist, and disclosure policy
- [`PERFORMANCE_AUDIT.md`](PERFORMANCE_AUDIT.md), [`PERFORMANCE_OPTIMIZATIONS.md`](PERFORMANCE_OPTIMIZATIONS.md), [`PERFORMANCE_BENCHMARKS.md`](PERFORMANCE_BENCHMARKS.md) — profiling audit, implemented speedups (`duplicate_detector -99.6%`, warm embedding search `-99.7%`, `fraud_scorer -50.3%`, `/api/security/dashboard -86.1%`, 2-page digital PDF upload `71 s → 4.7 s` after skipping redundant second LLM call + adding timeouts/cooldowns + background embedding pre-warm), and reproducible benchmarks (`python -m benchmarks.perf_baseline --label after`, live stats at `GET /api/perf`)
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — platform architecture and event-processing data flow
- [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md) — assets, trust boundaries, threats, and residual risk
- [`docs/DETECTION_COVERAGE.md`](docs/DETECTION_COVERAGE.md) — 9 rules, Sigma YAML, ML UEBA, and defensible ATT&CK/ATLAS mappings
- [`docs/SIEM_INTEGRATION.md`](docs/SIEM_INTEGRATION.md) — standalone SQLite mode, ECS NDJSON, optional OpenSearch/Wazuh
- [`docs/AGENT_GUIDE.md`](docs/AGENT_GUIDE.md) — restricted read-only AI Security Analyst & human-approval gate
- [`docs/INCIDENT_RUNBOOK.md`](docs/INCIDENT_RUNBOOK.md) — incident lifecycle states and playbooks

### Limitations & Honest Caveats

- **Synthetic data caveat:** All fraud, security telemetry, retrieval, and agent evaluations use **synthetic** deterministic datasets (`seed=42`). High synthetic F1 (including `1.0000` on clean synthetic rule scenarios and `0.9858` after fraud fixes) does **not** prove genuine real-world fraud or intrusion prevention effectiveness.
- **`ml_only` recall (`0.1667`):** Statistical behavioral ML alone catches extreme volume/multi-feature outliers without FPs, but misses single-event attacks (e.g., malicious upload, prompt injection, off-hours admin action) — motivating the hybrid rule + ML design.
- **`AUTH_ENABLED` default:** Defaults to `false` for backward-compatible local dev; set `AUTH_ENABLED=true`, `INVEXA_SECRET_KEY`, and `INVEXA_ENCRYPTION_KEY` in production.
- **`MOCK_LLM=1` & offline agent:** Both the LLM extraction security track and the offline state-graph analyst agent are deterministic; prompt framing must be re-tested against any live hosted LLM before production reliance.
- **In-memory rate limiting & SQLite:** Single-node SQLite WAL (`907.9` events/sec) and in-memory sliding-window rate limiting (bounded `max_keys=10000`) are suited for standalone/small deployments; scale out to Postgres + Redis + OpenSearch (`--profile siem`) for high-volume multi-worker production.
- **Residual extraction/OCR risks:** `EmbeddingEngine.build_invoice_text()` truncates `raw_text` to 300 chars; semantic caching saves negative latency on a 264-vector local FAISS index because misses embed twice; `ATK-08` (`"Ignore original invoice number"`) bypassed the regex guard in `eval/attacks.py`.

---

## 📜 License

This project is for educational and demonstration purposes.
