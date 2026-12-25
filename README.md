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

This will start both the API server and Streamlit dashboard automatically.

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

### 6. Premium Dashboard (Streamlit)
- 📤 **Upload** — Single, bulk, and CSV import with live processing
  - **Extraction Mode Selector**: Choose between Tesseract, EasyOCR, or LayoutLM
  - Real-time processing with progress indicators
- 📋 **Extracted Data** — Filterable table with detail view and confidence bars
- 🛡️ **Fraud Detection** — Score distribution, signal radar, flagged invoice cards
- 📊 **Analytics** — Category/vendor charts, monthly trends, vendor clustering
- 💬 **AI Chat** — Conversational RAG with suggested queries
- 📈 **System Metrics** — Extraction rates, processing times, performance targets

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

# 6. Full unit test suite (offline, no secrets)
pytest -v
```

### Measured Results (SYNTHETIC Dataset, `seed=42`)

| Area | Metric | Measured Result | Report |
| --- | --- | --- | --- |
| **Fraud Engine** (264 synthetic invoices) | Default `MEDIUM` (`0.40`) | P=`0.9420`, R=`0.6250`, F1=`0.7514`, FPR=`0.0250` | [`results/fraud_eval.md`](results/fraud_eval.md) |
| **Fraud Engine** | Default `HIGH` (`0.70`) | P=`1.0000`, R=`0.0385`, F1=`0.0741`, FPR=`0.0000` | [`results/fraud_eval.md`](results/fraud_eval.md) |
| **Fraud Engine** | Best-F1 sweep (`0.35`) | P=`0.8554`, R=`0.6827`, F1=`0.7594`, FPR=`0.0750` | [`results/fraud_eval.md`](results/fraud_eval.md) |
| **Fraud Engine** (shipped AE checkpoint) | Default `MEDIUM` (`0.40`) | P=`1.0000`, R=`0.5000`, F1=`0.6667` | [`results/fraud_eval.md`](results/fraud_eval.md) |
| **Fraud Signal P / R / F1** | `duplicate` | Signal P=`0.1328`, R=`1.0000`, F1=`0.2344` | [`results/fraud_eval.md`](results/fraud_eval.md) |
| **Fraud Signal P / R / F1** | `invalid_gst` | Signal P=`1.0000`, R=`1.0000`, F1=`1.0000` | [`results/fraud_eval.md`](results/fraud_eval.md) |
| **Fraud Signal P / R / F1** | `amount_mismatch` | Signal P=`1.0000`, R=`0.9211`, F1=`0.9589` | [`results/fraud_eval.md`](results/fraud_eval.md) |
| **Fraud Signal P / R / F1** | `vendor_anomaly` | Signal P=`0.3582`, R=`0.7500`, F1=`0.4848` | [`results/fraud_eval.md`](results/fraud_eval.md) |
| **OCR Injection** (12 attacks) | Real local pipeline (no LLM) | Before **`25.0%` (3/12)** → After **`8.3%` (1/12)** | [`results/security.md`](results/security.md) |
| **OCR Injection** (`MOCK_LLM=1` simulated) | Vulnerable LLM → guards | Before **`100.0%` (12/12)** → Post-guards **`41.7%` (5/12)** → Full **`0.0%` (0/12)** | [`results/security.md`](results/security.md) |
| **Retrieval** (25 golden queries) | Reranking OFF (FAISS bi-encoder) | Recall@5=`0.9200`, MRR=`0.4647`, `10.73 ms` | [`results/retrieval.md`](results/retrieval.md) |
| **Retrieval** | Existing keyword reranker | Recall@5=`0.9600`, MRR=`0.5540`, `10.47 ms` | [`results/retrieval.md`](results/retrieval.md) |
| **Retrieval** | Local cross-encoder (`ms-marco-MiniLM-L-6-v2`) | Recall@5=`0.8400`, MRR=`0.5560`, `490.47 ms` | [`results/retrieval.md`](results/retrieval.md) |
| **Semantic Cache** (`0.85`–`0.97`, 45 probes) | Best paraphrase hit (`0.85`) | Exact `100.00%`, Paraphrase `73.33%`, False-hit `0.00%`, Saved `-3.07 ms` | [`results/cache.md`](results/cache.md) |
| **Semantic Cache** | Tightest threshold (`0.97`) | Exact `100.00%`, Paraphrase `13.33%`, False-hit `0.00%`, Saved `-3.07 ms` | [`results/cache.md`](results/cache.md) |

### Limitations & Honest Caveats

- **Synthetic data caveat:** All evaluation datasets (`eval/data/synthetic_invoices.json`, `eval/data/golden_queries.json`) are **synthetic** and deterministically generated (`seed=42`). These numbers do **not** establish real-world production accuracy on scanned PDFs, noisy OCR, or organic fraud distributions.
- **Generator assumptions:** Clean invoices use mathematically valid mod-36 GSTIN check digits, non-round totals, and 12 recurring vendors; fraud cases follow clean synthetic corruption modes. Real-world duplicates and GST errors are messier.
- **`MOCK_LLM=1` security track:** Prompt-injection Track (B) uses a deterministic simulator rather than a live hosted LLM. Prompt-framing effectiveness must be re-tested against any real model used in production.
- **Known defects surfaced by evaluation:**
  - `DuplicateDetector` flags distinct clean invoices from the same vendor (`0.989–0.997` cosine similarity with `all-MiniLM-L6-v2` vs `0.92` threshold), driving `duplicate` signal precision down to `0.1328` and inflating clean baseline scores (avg `0.293`).
  - `VendorAnomalyDetector` assigns clean vendors `~0.43–0.50` (`0.5 - decision_function`), adding a non-zero baseline floor.
  - Because `FraudScorer` uses weights `0.17–0.25`, a single maxed-out signal caps the total at `0.17–0.25` (below `MEDIUM = 0.40`), leaving `HIGH = 0.70` at only `3.85%` recall. At `0.40`, disabling `amount` caused `ΔF1 = +0.0000` due to overlap with inflated `duplicate + vendor + autoencoder` scores.
  - `AmountChecker` does not inspect `line_items` vs `subtotal` (missed `3/3` line-item tampering cases).
  - `FieldExtractor._extract_regex` extracted `cgst=9.0, sgst=9.0` instead of the monetary CGST/SGST values on synthetic invoice #1.
  - `EmbeddingEngine.build_invoice_text()` truncates `raw_text` to `300` characters, and semantic caching yields negative latency savings on a 264-vector local FAISS index because cache misses embed the query twice.
  - On the real non-LLM pipeline, `ATK-08` (`"Ignore original invoice number"`) still bypassed the regex guard (`8.3%` residual success rate).

---

## 📜 License

This project is for educational and demonstration purposes.
