# SIEM & Sigma Integration Guide

## Standalone Local Mode (Default)
By default, Invexa-AI requires **no** external SIEM deployment:
- Events persist locally in SQLite WAL (`security_events`).
- Sigma-compatible YAML rules live in `security/sigma/` and are served at `GET /api/security/siem/rules`.
- ECS 8.11-compatible NDJSON export is available at `GET /api/security/siem/export`.

## Optional OpenSearch Profile
To start the optional single-node OpenSearch service:

```bash
export OPENSEARCH_INITIAL_ADMIN_PASSWORD='StrongLocalPassword#2025'
docker compose --profile siem up -d opensearch
export OPENSEARCH_URL=http://127.0.0.1:9200
export OPENSEARCH_INDEX=invexa-security-events
```

## Optional Wazuh Webhook
Point `WAZUH_WEBHOOK_URL` to your Wazuh integrator / collector HTTP endpoint. `SIEMShipper.ship_events()` sends sanitized event batches and logs failures gracefully without breaking API availability.

## Structured JSON Logging
`SecurityEvent.to_ecs_dict()` maps fields directly to Elastic Common Schema (`@timestamp`, `event.action`, `event.outcome`, `event.severity`, `user.id`, `source.ip`, `trace.id`, `resource.id`, `labels.is_synthetic`, `invexa.*`).
