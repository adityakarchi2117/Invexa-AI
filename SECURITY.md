# Security Policy — Invexa-AI

## Supported Version

| Version | Status |
| --- | --- |
| `2.x` (current `main`) | Active development & security hardening |

## Security Controls Implemented

- **Authentication & RBAC (`backend/security/auth.py`):** `bcrypt` password hashing (cost 12), HMAC-SHA256 signed bearer tokens with expiry verification and constant-time signature checks, least-privilege roles (`admin`, `analyst`, `auditor`, `viewer`), and tenant isolation. Set `AUTH_ENABLED=true` and a strong `INVEXA_SECRET_KEY` in production.
- **API Hardening (`backend/api/main.py`):** Explicit CORS allowlist (`CORS_ORIGINS`), sliding-window rate limiting (`RATE_LIMIT_PER_MINUTE`), security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `X-Correlation-ID`), and generic HTTP 500 error responses (no tracebacks leaked).
- **Upload Validation (`backend/security/rate_limiter.py`):** Extension allowlist, size cap (`MAX_UPLOAD_BYTES`), path traversal blocking, magic-byte verification, and PDF active-content (`/JavaScript`, `/Launch`) rejection.
- **Encryption & Secrets:** `FieldEncryptor` (Fernet authenticated encryption via `INVEXA_ENCRYPTION_KEY`); secret redaction in `backend/logging_config.py` and `backend/security/event_schema.py` covering API keys, bearer tokens, passwords, and bank/credential keys. Zero hardcoded secrets.
- **AI / RAG Security (`backend/security/rag_gateway_adapter.py`):** Untrusted-data delimiter wrapping, prompt-injection & tool-hijack detection across OCR text, RAG queries, and security logs, plus strict read-only permissions and human-approval gating in `SecurityAnalystAgent`.
- **Container Hardening (`Dockerfile`, `docker-compose.yml`):** Non-root `invexa` user, `no-new-privileges`, `cap_drop: ALL`, localhost-bound ports by default, and container `HEALTHCHECK`.

## Production Deployment Checklist

1. Set `AUTH_ENABLED=true`.
2. Generate and set strong random values for `INVEXA_SECRET_KEY` and `INVEXA_ENCRYPTION_KEY`.
3. Restrict `CORS_ORIGINS` to your dashboard origin(s).
4. Run behind a TLS-terminating reverse proxy.
5. Configure `OPENSEARCH_URL` / `WAZUH_WEBHOOK_URL` if centralized SIEM retention is required.

## Reporting a Vulnerability

Please do not open public issues with exploit details or real financial documents. Report suspected vulnerabilities privately to the repository maintainer with reproduction steps, affected endpoint/module, and impact assessment.

## Known Limitations

- `AUTH_ENABLED` defaults to `false` for backward-compatible local development.
- Rate limiting is in-memory per process (use Redis or an API gateway in multi-worker deployments).
- `FieldEncryptor` and token signing use ephemeral keys if env vars are unset in dev mode.
