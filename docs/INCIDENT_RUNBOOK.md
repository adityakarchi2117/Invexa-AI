# Incident Response Runbook

## Lifecycle States
`new` → `triaged` → `investigating` → `resolved` / `false_positive` → `closed` (terminal). Illegal transitions (e.g. `new → closed`) are rejected with HTTP 400.

## Playbooks by Threat Category
1. **Brute Force (`RULE-AUTH-001` / `T1110`):** Inspect targeted actor & source IP via `GET /api/security/events?actor_id=...`. Run `POST /api/security/investigate/{alert_id}`. Rotate credentials / block IP only after human approval.
2. **Unauthorized Access (`RULE-AUTHZ-001` / `T1078, T1087`):** Verify actor role & tenant ID. Audit targeted resource IDs for cross-tenant probing.
3. **Malicious Upload (`RULE-UPL-001` / `T1190`):** Keep rejected artifact quarantined; inspect upload metadata (`reason`). Never open rejected PDFs in browser viewers.
4. **OCR / Log Prompt Injection (`RULE-AI-001` / `OWASP LLM01`):** Route invoice to manual Review Queue; verify extracted amounts/GST directly against original image. Ignore embedded directives in notes/logs.
5. **Bulk Export / Download Burst (`RULE-DOC-001`, `RULE-EXP-001` / `T1005, T1213`):** Confirm business justification with user/manager before closing. Check audit trail for export timestamp and row count.
6. **Financial Fraud (`FRAUD-ENGINE-001`):** Handled separately from cyber containment — place payment hold, verify GSTIN and bank details out-of-band, and inspect `explainability.contributions`.

## Evidence Export
Export secret-redacted reports via:
- `GET /api/security/incidents/{incident_id}/export?format=json`
- `GET /api/security/incidents/{incident_id}/export?format=csv`
