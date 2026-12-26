# System Architecture & Event-Processing Data Flow

## High-Level Architecture

```mermaid
flowchart LR
    U[User / API Client] --> API[FastAPI + Security Middleware]
    API --> RL[Rate Limiter + Auth/RBAC]
    RL --> UP[Upload Validator\nMagic Bytes + Size + Path]
    UP --> OCR[OCR Pipeline\nPyMuPDF + EasyOCR/Tesseract]
    OCR --> GW[RAG AI Security Gateway\nLocal Layer / External URL]
    GW --> EXT[FieldExtractor + Classifier]
    EXT --> FE[Fraud Engine\nDup + GST + Amount + Vendor + AE + Integrity]
    FE --> DB[(SQLite / Invoices + FAISS)]

    API --> EV[SecurityEvent v1.0\nSanitized + Deduplicated]
    GW --> EV
    FE --> EV
    EV --> STORE[(SecurityStore\nSQLite WAL)]
    STORE --> RULES[Rule Engine\n9 Rules + Sigma YAML]
    STORE --> ML[ML Detector\nIForest + AE + TS + Graph]
    RULES --> CORR[Correlation Engine\nSeparate Cyber vs Fraud]
    ML --> CORR
    CORR --> INC[Incident Manager\nLifecycle + Audit + Redacted Export]
    CORR --> AGENT[Restricted AI Analyst\nRead-Only StateGraph + Approval Gate]
    STORE --> SIEM[SIEM Layer\nECS NDJSON + Optional OpenSearch/Wazuh]
    INC --> UI[Streamlit Dashboard + SOC Ops Tab]
```

## Security Event Pipeline Flow

1. **Emission:** Auth, API middleware, RBAC denials, upload validator, RAG gateway, fraud engine, and admin endpoints emit normalized `SecurityEvent` v1.0 records (`backend/security/event_schema.py`).
2. **Sanitization:** Control characters are stripped; sensitive keys (`password`, `token`, `api_key`, etc.) and secret value patterns (`sk-`, `gsk_`, `AIza`, `Bearer ...`) are redacted before persistence.
3. **Deduplication & Persistence:** Deterministic `dedup_key` collapses identical bursts inside `dedup_bucket_seconds`; stored in SQLite WAL (`security_events`) with retention pruning (`prune_events`).
4. **Detection & Correlation:**
   - **Financial fraud** events stay classified as `financial_fraud` (never forced into cyber ATT&CK tags).
   - **Cyber threat** events run through 9 deterministic rules + ML UEBA (`IsolationForest`, PyTorch autoencoder, hourly z-score baseline).
   - `CorrelationEngine` groups alerts per `(classification, actor_id, tenant_id)` within a sliding window and boosts confidence/risk when rule + ML signals agree.
5. **Investigation & Response:**
   - `SecurityAnalystAgent` executes read-only tools over sanitized logs, tracks prompt-injection attempts inside untrusted logs, emits strict Pydantic evidence-linked reports, and marks consequential actions `requires_human_approval=True` / `executed=False`.
   - `IncidentManager` governs valid lifecycle transitions (`new → triaged → investigating → resolved | false_positive → closed`) with immutable `AuditLogRow` entries.
