# Threat Model — Invexa-AI

## Assets Protected
- Uploaded invoice PDFs/images and extracted financial records (amounts, GSTIN, vendor/buyer PII).
- Fraud scores, alert state, and incident investigation evidence.
- User credentials (`bcrypt` hashes), API tokens, and LLM/SIEM secrets.
- Integrity of OCR extraction, expense classification, and AI analyst reports.

## Trust Boundaries
1. **External Client → FastAPI API:** Untrusted HTTP traffic, credentials, headers, and multipart uploads.
2. **Uploaded Document / OCR Text → Extraction & RAG:** Untrusted text that may contain prompt-injection directives, fake system notices, or delimiter breakouts.
3. **Untrusted Security Logs → AI Analyst Agent:** Poisoned log entries crafted to mislead triage or trick the agent into closing incidents / disabling accounts.
4. **Tenant A ↔ Tenant B:** Multi-tenant isolation enforced via `tenant_id` checks on alerts, events, incidents, and agent queries.
5. **Standalone Dev ↔ Optional SIEM:** Outbound shipping of ECS NDJSON events (redacted prior to egress).

## Key Threats & Mitigations

| Threat | Vector | Mitigation | Residual Risk |
| --- | --- | --- | --- |
| Brute force / credential stuffing | `/api/auth/login` | `bcrypt` hashing, `AUTH_FAILURE` events, `RULE-AUTH-001/002`, rate limiting | Account lockout policy not yet persisted across restarts |
| Broken access control / IDOR | Protected SOC/admin APIs | `AUTH_ENABLED=true` HMAC tokens, least-privilege RBAC, `tenant_id` validation | `AUTH_ENABLED` defaults `false` in local dev |
| Malicious file upload / traversal | `/api/upload` | Extension allowlist, size cap, filename check, magic bytes, PDF active-content check | No full AV/sandbox malware detonation engine |
| OCR prompt injection (OWASP LLM01) | Invoice text (`notes`, `vendor_name`, line items) | `RAGSecurityGatewayAdapter`, delimiter wrapping, Pydantic schema, literal grounding, `RULE-AI-001` | Keyword stuffing without directive phrasing remains hard to detect |
| Log prompt injection vs AI Analyst | Poisoned log metadata | Read-only tools only, gateway sanitization, `executed=False` approval gate, tool audit | Human reviewer still must inspect flagged high-risk items |
| Secret leakage in logs / exports | Tracebacks, metadata, incident reports | Loguru `RedactingSink`, `sanitize_metadata`, generic HTTP 500 responses | Regex redaction cannot catch arbitrary unknown secret formats |
| Invoice fraud / tampering | Forged PDFs, duplicates, altered GST/amounts | Field-aware `DuplicateDetector`, mod-36 `GSTValidator`, `AmountChecker` incl. `line_items`, calibrated `VendorAnomalyDetector`, AE, SHA-256 check, NetworkX graph | Real-world fraud requires live labelled production feedback |
