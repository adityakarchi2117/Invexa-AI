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

## 🚀 Quick Start

### Prerequisites

- **Python 3.9+**
- **Tesseract OCR** (optional, for Tesseract backend)
  - Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki
  - Ubuntu: `sudo apt install tesseract-ocr`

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

### Step 5: Start the API Server

```bash
python -m uvicorn backend.api.main:app --reload --port 8000
```

API available at: http://localhost:8000
API docs at: http://localhost:8000/docs

### Step 6: Start the Streamlit Frontend

*In a new terminal:*

```bash
streamlit run frontend/streamlit_app.py
```

Dashboard available at: http://localhost:8501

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
| POST | `/api/upload` | Upload & process single invoice (full pipeline) |
| POST | `/api/upload-bulk` | Bulk upload multiple invoices |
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

---

## 🎯 Core Features

### 1. Document Processing Pipeline
- Image preprocessing (denoising, deskew, sharpening, resize via OpenCV)
- Dual OCR: EasyOCR (primary) + Tesseract (fallback)
- Regex-based field extraction with per-field confidence scoring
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
| OCR | EasyOCR, Tesseract |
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

## 📜 License

This project is for educational and demonstration purposes.
