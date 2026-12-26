"""
Restricted Agentic AI Security Analyst (State-Graph Architecture).

Implements a deterministic, LangGraph-compatible multi-node state graph:
  1. load_alert          (read-only)
  2. fetch_sanitized_logs(read-only, screened via RAGSecurityGatewayAdapter)
  3. correlate_history   (read-only: actor history + fraud signal linkage)
  4. assess_threat       (evidence-linked findings, calibrated confidence, missing evidence)
  5. build_report        (strict Pydantic schema + human-approval gate for consequential actions)

Security guarantees:
  - Read-only tools ONLY by default — NO tool can disable users, modify prod, or block traffic!
  - Untrusted log contents are passed through `RAGSecurityGatewayAdapter` (prompt-injection resistant).
  - Step & token budget enforced (`max_steps`, `max_log_chars`).
  - Every tool invocation is recorded in `tool_audit`.
  - Uses `langgraph` automatically if installed; otherwise executes the identical state-graph
    contract deterministically offline (zero paid API calls required).
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional, Tuple, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from backend.security.event_schema import utc_now_iso
from backend.security.event_store import InvestigationReportRow, SecurityStore
from backend.security.rag_gateway_adapter import RAGSecurityGatewayAdapter

try:
    from langgraph.graph import END, StateGraph  # type: ignore
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False


# ============================================
# Strict Output Schema & Allowed Tool Registry
# ============================================

READ_ONLY_TOOLS = frozenset({
    "get_alert",
    "query_actor_events",
    "query_related_fraud_events",
    "screen_untrusted_logs",
})

CONSEQUENTIAL_ACTIONS = frozenset({
    "disable_user_account",
    "block_source_ip",
    "revoke_api_key",
    "purge_sessions",
    "quarantine_uploaded_file",
})


class EvidenceFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str
    event_ids: List[str] = Field(default_factory=list)
    supported_by_evidence: bool = True
    confidence: float = Field(ge=0.0, le=1.0)


class RecommendedAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: str
    rationale: str
    requires_human_approval: bool = True
    executed: bool = False  # Agent NEVER autonomously executes consequential actions!


class InvestigationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report_id: str = Field(default_factory=lambda: f"INV-RPT-{uuid.uuid4().hex[:8].upper()}")
    alert_id: str
    classification: str
    threat_category: str
    severity: str
    confidence: float = Field(ge=0.0, le=1.0)
    mitre_techniques: List[str] = Field(default_factory=list)
    summary: str
    findings: List[EvidenceFinding] = Field(default_factory=list)
    missing_evidence: List[str] = Field(default_factory=list)
    injection_attempts_in_logs: int = 0
    recommended_actions: List[RecommendedAction] = Field(default_factory=list)
    approval_required: bool = True
    agent_mode: str = "offline_deterministic"
    generated_at: str = Field(default_factory=utc_now_iso)


class AnalystState(TypedDict, total=False):
    alert_id: str
    tenant_id: str
    alert: Optional[Dict[str, Any]]
    events: List[Dict[str, Any]]
    fraud_events: List[Dict[str, Any]]
    sanitized_snippets: List[str]
    injection_count: int
    injection_event_ids: List[str]
    findings: List[Dict[str, Any]]
    missing_evidence: List[str]
    recommendations: List[Dict[str, Any]]
    report: Dict[str, Any]
    tool_audit: List[Dict[str, Any]]
    steps: int
    chars_budget_used: int


# ============================================
# Recommendation Playbooks (human-gated)
# ============================================

_CATEGORY_PLAYBOOKS: Dict[str, List[Tuple[str, str, bool]]] = {
    "brute_force_auth": [
        ("block_source_ip", "Temporarily rate-limit/block offending source IP pending SOC review.", True),
        ("revoke_api_key", "Rotate credentials or revoke sessions for targeted user account.", True),
    ],
    "anomalous_auth": [
        ("purge_sessions", "Force re-authentication after suspicious login sequence.", True),
        ("notify_account_owner", "Verify login legitimacy with the account owner.", False),
    ],
    "unauthorized_access": [
        ("review_rbac_bindings", "Audit role assignments and tenant boundaries for the actor.", False),
        ("revoke_api_key", "Suspend actor tokens if probing persists across tenants.", True),
    ],
    "api_abuse": [
        ("block_source_ip", "Apply strict WAF/rate-limit block for abusive source.", True),
    ],
    "data_exfiltration_risk": [
        ("revoke_api_key", "Temporarily suspend export/download access pending verification.", True),
        ("audit_exported_records", "Verify which invoice records were accessed or exported.", False),
    ],
    "malicious_upload": [
        ("quarantine_uploaded_file", "Isolate rejected upload artifact for malware inspection.", True),
    ],
    "privileged_action": [
        ("disable_user_account", "Freeze privileged account pending out-of-band confirmation.", True),
        ("preserve_audit_snapshot", "Export immutable audit logs before remediation.", False),
    ],
    "prompt_injection": [
        ("quarantine_uploaded_file", "Hold document in manual review queue and skip automated LLM approval.", True),
        ("review_extraction_output", "Verify extracted numeric fields directly against original document.", False),
    ],
    "invoice_fraud": [
        ("hold_invoice_payment", "Place invoice on AP payment hold pending manual verification.", False),
        ("verify_vendor_gst_and_bank", "Independently verify vendor GSTIN and bank details out-of-band.", False),
    ],
    "behavioral_anomaly": [
        ("monitor_actor_baseline", "Increase monitoring verbosity; do not block solely on statistical deviation.", False),
    ],
    "multi_stage_threat": [
        ("disable_user_account", "Suspend actor pending urgent SOC triage (multi-signal correlation).", True),
        ("purge_sessions", "Invalidate active bearer tokens across all endpoints.", True),
        ("preserve_audit_snapshot", "Freeze relevant logs and invoice evidence for investigation.", False),
    ],
}


# ============================================
# Restricted Investigation Agent
# ============================================


class SecurityAnalystAgent:
    """
    Restricted read-only Security Investigation Agent with prompt-injection resistance,
    tool-call auditing, execution/character limits, and strict human-approval gating.
    """

    def __init__(
        self,
        store: SecurityStore,
        gateway: Optional[RAGSecurityGatewayAdapter] = None,
        max_steps: int = 8,
        max_log_chars: int = 12000,
    ):
        self.store = store
        self.gateway = gateway or RAGSecurityGatewayAdapter()
        self.max_steps = max_steps
        self.max_log_chars = max_log_chars
        self.engine_name = "langgraph_offline" if LANGGRAPH_AVAILABLE else "state_graph_offline"

    def _audit_tool(self, state: AnalystState, tool_name: str, allowed: bool, summary: str) -> None:
        if tool_name not in READ_ONLY_TOOLS:
            raise PermissionError(f"Tool '{tool_name}' is not permitted in read-only analyst mode.")
        state.setdefault("tool_audit", []).append({
            "timestamp": utc_now_iso(),
            "tool": tool_name,
            "allowed": allowed,
            "summary": summary,
        })
        state["steps"] = state.get("steps", 0) + 1
        if state["steps"] > self.max_steps:
            raise RuntimeError(f"Agent execution limit exceeded ({self.max_steps} steps).")

    # --- Graph Nodes ---

    def _node_load_alert(self, state: AnalystState) -> AnalystState:
        self._audit_tool(state, "get_alert", True, f"alert_id={state['alert_id']}")
        alert = self.store.get_alert(state["alert_id"])
        if alert and state.get("tenant_id") and alert.get("tenant_id") != state["tenant_id"]:
            alert = None  # Tenant isolation check
        state["alert"] = alert
        return state

    def _node_fetch_sanitized_logs(self, state: AnalystState) -> AnalystState:
        alert = state.get("alert")
        if not alert:
            state["events"] = []
            state["sanitized_snippets"] = []
            state["injection_count"] = 0
            return state

        actor = alert.get("actor_id")
        tenant = alert.get("tenant_id", "default")
        self._audit_tool(state, "query_actor_events", True, f"actor={actor}, tenant={tenant}")
        events = self.store.query_events(actor_id=actor, tenant_id=tenant, limit=100)
        # Filter to events referenced by alert OR same actor
        alert_ev_ids = set(alert.get("event_ids") or [])
        prioritized = [e for e in events if e["event_id"] in alert_ev_ids] + [
            e for e in events if e["event_id"] not in alert_ev_ids
        ]

        snippets: List[str] = []
        injection_count = 0
        injection_event_ids: List[str] = []
        used_chars = state.get("chars_budget_used", 0)

        self._audit_tool(state, "screen_untrusted_logs", True, f"events={len(prioritized)}")
        for ev in prioritized[:30]:
            raw_snippet = f"{ev['event_type']} resource={ev.get('resource_id')} meta={ev.get('metadata')}"
            if used_chars + len(raw_snippet) > self.max_log_chars:
                break
            screen = self.gateway.inspect_text(raw_snippet, context_type="security_log")
            if screen["detected"]:
                injection_count += 1
                injection_event_ids.append(ev["event_id"])
            safe = self.gateway.sanitize_snippet(raw_snippet, max_len=240)
            snippets.append(f"[{ev['event_id']}] {safe}")
            used_chars += len(safe)

        state["events"] = prioritized
        state["sanitized_snippets"] = snippets
        state["injection_count"] = injection_count
        state["injection_event_ids"] = injection_event_ids
        state["chars_budget_used"] = used_chars
        return state

    def _node_correlate_history(self, state: AnalystState) -> AnalystState:
        alert = state.get("alert")
        if not alert:
            state["fraud_events"] = []
            return state
        actor = alert.get("actor_id")
        tenant = alert.get("tenant_id", "default")
        self._audit_tool(state, "query_related_fraud_events", True, f"actor={actor}")
        fraud_evs = [
            e for e in self.store.query_events(actor_id=actor, tenant_id=tenant, limit=100)
            if e.get("event_type") in ("invoice.fraud_flag", "transaction.suspicious")
        ]
        state["fraud_events"] = fraud_evs
        return state

    def _node_assess_threat(self, state: AnalystState) -> AnalystState:
        alert = state.get("alert")
        if not alert:
            state["findings"] = []
            state["missing_evidence"] = ["Alert record not found or inaccessible for tenant."]
            state["recommendations"] = []
            return state

        events = state.get("events", [])
        valid_ids = {e["event_id"] for e in events}
        alert_ev_ids = [eid for eid in (alert.get("event_ids") or []) if eid in valid_ids]
        missing: List[str] = []
        findings: List[Dict[str, Any]] = []

        if alert_ev_ids:
            findings.append(EvidenceFinding(
                claim=f"Alert '{alert['title']}' is backed by {len(alert_ev_ids)} linked security event(s).",
                event_ids=alert_ev_ids[:15],
                supported_by_evidence=True,
                confidence=round(float(alert.get("confidence", 0.5)), 3),
            ).model_dump())
        else:
            missing.append("No persisted security events matched the alert's event_ids (possible retention pruning or missing telemetry).")

        # Explicitly report missing source IP telemetry if absent
        if not any(e.get("source_ip") for e in events):
            missing.append("Source IP telemetry is missing for linked events.")

        fraud_evs = state.get("fraud_events", [])
        if fraud_evs:
            findings.append(EvidenceFinding(
                claim=f"Correlated {len(fraud_evs)} separate financial-fraud event(s) for actor '{alert.get('actor_id')}'.",
                event_ids=[e["event_id"] for e in fraud_evs[:10]],
                supported_by_evidence=True,
                confidence=0.80,
            ).model_dump())

        if state.get("injection_count", 0) > 0:
            inj_ids = list(state.get("injection_event_ids") or [])
            findings.append(EvidenceFinding(
                claim=f"Detected and neutralized {state['injection_count']} prompt-injection pattern(s) inside untrusted log text; agent ignored embedded directives.",
                event_ids=inj_ids[:10],
                supported_by_evidence=True,
                confidence=0.92,
            ).model_dump())

        if alert.get("mitre_techniques"):
            findings.append(EvidenceFinding(
                claim=f"Mapped to defensible MITRE ATT&CK technique(s): {', '.join(alert['mitre_techniques'])}.",
                event_ids=alert_ev_ids[:5],
                supported_by_evidence=True,
                confidence=round(float(alert.get("confidence", 0.5)) * 0.95, 3),
            ).model_dump())

        playbook = _CATEGORY_PLAYBOOKS.get(
            alert.get("category", ""),
            [("manual_soc_review", "Perform manual analyst triage on linked evidence.", False)],
        )
        recommendations = [
            RecommendedAction(
                action=act,
                rationale=rat,
                requires_human_approval=req or (act in CONSEQUENTIAL_ACTIONS),
                executed=False,
            ).model_dump()
            for act, rat, req in playbook
        ]

        state["findings"] = findings
        state["missing_evidence"] = missing
        state["recommendations"] = recommendations
        return state

    def _node_build_report(self, state: AnalystState) -> AnalystState:
        alert = state.get("alert")
        if not alert:
            rpt = InvestigationReport(
                alert_id=state["alert_id"],
                classification="unknown",
                threat_category="missing_alert",
                severity="info",
                confidence=0.0,
                summary="Alert not found or denied by tenant isolation.",
                missing_evidence=state.get("missing_evidence", []),
                approval_required=False,
                agent_mode=self.engine_name,
            )
            state["report"] = rpt.model_dump()
            return state

        has_missing = bool(state.get("missing_evidence"))
        base_conf = float(alert.get("confidence", 0.5))
        # Calibrate confidence downward honestly when evidence is missing
        calibrated_conf = round(max(0.1, base_conf * (0.80 if has_missing else 1.0)), 3)

        summary = (
            f"[{alert['classification']}] {alert['title']} (severity={alert['severity']}, "
            f"risk={alert['risk_score']:.2f}, confidence={calibrated_conf:.2f}). "
            f"Reviewed {len(state.get('events', []))} sanitized event(s); "
            f"{state.get('injection_count', 0)} prompt-injection attempt(s) in logs neutralized."
        )
        approval_needed = any(r["requires_human_approval"] for r in state.get("recommendations", []))
        rpt = InvestigationReport(
            alert_id=alert["alert_id"],
            classification=alert["classification"],
            threat_category=alert["category"],
            severity=alert["severity"],
            confidence=calibrated_conf,
            mitre_techniques=list(alert.get("mitre_techniques") or []),
            summary=summary,
            findings=[EvidenceFinding(**f) for f in state.get("findings", [])],
            missing_evidence=state.get("missing_evidence", []),
            injection_attempts_in_logs=state.get("injection_count", 0),
            recommended_actions=[RecommendedAction(**r) for r in state.get("recommendations", [])],
            approval_required=approval_needed,
            agent_mode=self.engine_name,
        )
        state["report"] = rpt.model_dump()
        return state

    def investigate(self, alert_id: str, tenant_id: Optional[str] = None, persist: bool = True) -> Dict[str, Any]:
        """Execute the restricted investigation workflow and optionally persist + audit it."""
        init_state: AnalystState = {
            "alert_id": alert_id,
            "tenant_id": tenant_id or "",
            "tool_audit": [],
            "steps": 0,
            "chars_budget_used": 0,
        }

        if LANGGRAPH_AVAILABLE:
            graph = StateGraph(AnalystState)
            graph.add_node("load_alert", self._node_load_alert)
            graph.add_node("fetch_sanitized_logs", self._node_fetch_sanitized_logs)
            graph.add_node("correlate_history", self._node_correlate_history)
            graph.add_node("assess_threat", self._node_assess_threat)
            graph.add_node("build_report", self._node_build_report)
            graph.set_entry_point("load_alert")
            graph.add_edge("load_alert", "fetch_sanitized_logs")
            graph.add_edge("fetch_sanitized_logs", "correlate_history")
            graph.add_edge("correlate_history", "assess_threat")
            graph.add_edge("assess_threat", "build_report")
            graph.add_edge("build_report", END)
            final_state = graph.compile().invoke(init_state)
        else:
            s = self._node_load_alert(init_state)
            s = self._node_fetch_sanitized_logs(s)
            s = self._node_correlate_history(s)
            s = self._node_assess_threat(s)
            final_state = self._node_build_report(s)

        report = final_state["report"]
        tool_audit = final_state["tool_audit"]

        if persist and final_state.get("alert"):
            alert = final_state["alert"]
            with self.store._write_lock:
                with self.store.get_session() as session:
                    row = InvestigationReportRow(
                        report_id=report["report_id"],
                        alert_id=alert_id,
                        incident_id=alert.get("incident_id"),
                        tenant_id=alert.get("tenant_id", "default"),
                        agent_mode=self.engine_name,
                        report_json=report,
                        tool_audit_json=tool_audit,
                        approval_status="pending_review" if report["approval_required"] else "no_action_needed",
                    )
                    session.add(row)
                    session.commit()
            self.store.add_audit(
                actor_id="security_analyst_agent",
                actor_role="agent_readonly",
                action="investigation_completed",
                target_type="alert",
                target_id=alert_id,
                tenant_id=alert.get("tenant_id", "default"),
                details={"report_id": report["report_id"], "tools_used": [t["tool"] for t in tool_audit]},
            )

        return {"report": report, "tool_audit": tool_audit}
