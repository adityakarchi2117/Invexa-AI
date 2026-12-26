# Restricted AI Security Analyst Guide

Module: `backend/security/analyst_agent.py`

## State Graph Nodes
1. `load_alert` — fetches alert record with tenant isolation check.
2. `fetch_sanitized_logs` — retrieves actor events (bounded by `max_log_chars`) and screens every snippet through `RAGSecurityGatewayAdapter`.
3. `correlate_history` — queries separate `financial_fraud` events for the same actor.
4. `assess_threat` — builds evidence-linked findings (`event_ids` verified against retrieved records), flags missing telemetry explicitly, and maps playbook recommendations.
5. `build_report` — emits a strict Pydantic `InvestigationReport`, calibrates confidence downward when evidence is missing, and sets `approval_required=True` whenever any consequential action is recommended.

Uses `langgraph` `StateGraph` automatically if installed; otherwise executes the identical deterministic state-graph offline with zero paid API calls.

## Hard Safety Boundaries
- **Allowed read-only tools:** `get_alert`, `query_actor_events`, `query_related_fraud_events`, `screen_untrusted_logs`.
- **Forbidden autonomous actions:** `disable_user_account`, `block_source_ip`, `revoke_api_key`, `purge_sessions`, `quarantine_uploaded_file` — always emitted with `requires_human_approval=True` and `executed=False`.
- **Execution budget:** `max_steps=8`, `max_log_chars=12000`.
- **Audit trail:** Every tool invocation and human approval decision (`POST /api/security/investigations/{report_id}/approve`) is recorded in `security_audit_logs`.
