"""
FastAPI Security Operations Router.

Exposes:
  Auth & RBAC:
    POST /api/auth/register      - Register user (bootstrap admin if no users, else admin only when AUTH_ENABLED=true)
    POST /api/auth/login         - Authenticate with bcrypt & issue HMAC bearer token
    GET  /api/auth/me            - Current principal & RBAC permissions

  Security Event Pipeline:
    POST /api/security/events    - Ingest normalized v1.0 SecurityEvent (or batch)
    GET  /api/security/events    - Search/filter events
    POST /api/security/prune     - Retention pruning

  Threat Detection & Correlation:
    POST /api/security/detect    - Run rule_only / ml_only / hybrid / hybrid_correlated detection
    GET  /api/security/alerts    - List alerts
    GET  /api/security/alerts/{alert_id} - Alert detail

  Agentic AI Security Analyst:
    POST /api/security/investigate/{alert_id} - Run read-only analyst agent
    POST /api/security/investigations/{report_id}/approve - Human approval gate

  Incident Management:
    POST  /api/security/incidents
    GET   /api/security/incidents
    GET   /api/security/incidents/{incident_id}
    PATCH /api/security/incidents/{incident_id}
    POST  /api/security/incidents/{incident_id}/transition
    GET   /api/security/incidents/{incident_id}/export

  SIEM, Graph & Dashboard:
    GET /api/security/siem/rules
    GET /api/security/siem/export
    GET /api/security/graph/vendors
    GET /api/security/dashboard
    GET /api/security/risk/entities
    GET /api/security/audit
    GET /api/security/benchmarks
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

import config
from backend.security.analyst_agent import SecurityAnalystAgent
from backend.security.auth import (
    Role,
    auth_enabled,
    check_tenant_access,
    create_access_token,
    has_permission,
    hash_api_key,
    hash_password,
    list_role_permissions,
    verify_access_token,
    verify_password,
)
from backend.security.correlation_engine import CorrelationEngine
from backend.security.event_schema import EventSeverity, EventType, SecurityEvent, utc_now_iso
from backend.security.event_store import BufferedEventWriter, InvestigationReportRow, SecurityStore, UserRow
from backend.security.incident_manager import IncidentManager
from backend.security.ml_detector import BehavioralMLDetector, analyze_vendor_graph
from backend.security.rag_gateway_adapter import RAGSecurityGatewayAdapter
from backend.security.siem import SIEMShipper, format_events_ndjson, load_sigma_rules

# Singleton services attached at import time (re-bindable in tests)
security_store = SecurityStore()
event_writer = BufferedEventWriter(security_store)
incident_manager = IncidentManager(security_store)
rag_gateway = RAGSecurityGatewayAdapter()
ml_detector = BehavioralMLDetector()
correlation_engine = CorrelationEngine(ml_detector=ml_detector)
analyst_agent = SecurityAnalystAgent(store=security_store, gateway=rag_gateway)
siem_shipper = SIEMShipper()
_shared_invoice_db = None


def _get_shared_invoice_db():
    global _shared_invoice_db
    if _shared_invoice_db is None:
        from backend.database.db_manager import DatabaseManager
        _shared_invoice_db = DatabaseManager()
    return _shared_invoice_db

router = APIRouter(tags=["Security Operations"])


# ============================================
# Auth Dependencies
# ============================================


def get_current_principal(
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> Dict[str, Any]:
    """
    Resolve Bearer token or X-API-Key principal when present; enforce strictly
    when AUTH_ENABLED=true. When AUTH_ENABLED=false (default local dev), returns
    an explicit local dev principal.
    """
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
        claims, err = verify_access_token(token)
        if err:
            raise HTTPException(status_code=401, detail=f"Invalid token: {err}")
        return {
            "user_id": claims["sub"],
            "role": claims["role"],
            "tenant_id": claims.get("tenant", "default"),
            "authenticated": True,
        }

    if x_api_key:
        user = security_store.get_user_by_api_key_hash(hash_api_key(x_api_key.strip()))
        if not user or not user.get("is_active", True):
            raise HTTPException(status_code=401, detail="Invalid API key.")
        return {
            "user_id": user["username"],
            "role": user["role"],
            "tenant_id": user["tenant_id"],
            "authenticated": True,
        }

    if auth_enabled():
        raise HTTPException(status_code=401, detail="Authentication required.")

    return {
        "user_id": "local_dev_admin",
        "role": Role.ADMIN.value,
        "tenant_id": "default",
        "authenticated": False,
    }


def require_permission(permission: str):
    def _dep(principal: Dict[str, Any] = Depends(get_current_principal)) -> Dict[str, Any]:
        if not has_permission(principal["role"], permission):
            security_store.ingest_event(SecurityEvent(
                source="rbac",
                event_type=EventType.AUTHZ_DENIED.value,
                actor_id=principal["user_id"],
                actor_role=principal["role"],
                tenant_id=principal["tenant_id"],
                resource_id=permission,
                severity=EventSeverity.MEDIUM,
                outcome="denied",
            ), dedup_bucket_seconds=0)
            raise HTTPException(status_code=403, detail=f"Missing permission: {permission}")
        return principal
    return _dep


# ============================================
# Request Models
# ============================================


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=80)
    password: str = Field(..., min_length=8, max_length=128)
    role: str = Field(default="viewer")
    tenant_id: str = Field(default="default", max_length=64)


class LoginRequest(BaseModel):
    username: str
    password: str


class DetectRequest(BaseModel):
    mode: str = Field(default="hybrid_correlated", pattern="^(rule_only|ml_only|hybrid|hybrid_correlated)$")
    limit: int = Field(default=500, ge=1, le=2000)
    persist_alerts: bool = True
    auto_create_incidents: bool = True


class IncidentCreateRequest(BaseModel):
    title: str = Field(..., min_length=3, max_length=250)
    category: str = Field(..., min_length=2, max_length=100)
    severity: str = Field(default="medium")
    classification: str = Field(default="cyber_incident")
    alert_ids: List[str] = Field(default_factory=list)
    evidence_event_ids: List[str] = Field(default_factory=list)
    summary: str = Field(default="")


class IncidentUpdateRequest(BaseModel):
    severity: Optional[str] = None
    assignee: Optional[str] = None
    note: Optional[str] = None
    add_alert_ids: Optional[List[str]] = None
    add_evidence_ids: Optional[List[str]] = None


class IncidentTransitionRequest(BaseModel):
    status: str
    reason: str = ""


class ApprovalRequest(BaseModel):
    decision: str = Field(..., pattern="^(approved|rejected)$")
    comment: str = ""


# ============================================
# Auth Endpoints
# ============================================


def _enforce_tenant(principal: Dict[str, Any], resource_tenant: str, resource_label: str) -> None:
    if principal["authenticated"] and not check_tenant_access(
        principal["tenant_id"], resource_tenant, principal["role"]
    ):
        security_store.ingest_event(SecurityEvent(
            source="rbac",
            event_type=EventType.AUTHZ_DENIED.value,
            actor_id=principal["user_id"],
            actor_role=principal["role"],
            tenant_id=principal["tenant_id"],
            resource_id=resource_label,
            severity=EventSeverity.HIGH,
            outcome="denied",
            metadata={"reason": "cross_tenant_access"},
        ), dedup_bucket_seconds=0)
        raise HTTPException(status_code=403, detail="Cross-tenant access denied.")


@router.post("/api/auth/register")
async def register_user(
    req: RegisterRequest,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
):
    with security_store.get_session() as session:
        user_count = session.query(UserRow).count()
    existing = security_store.get_user(req.username)
    if existing:
        raise HTTPException(status_code=409, detail="Username already exists.")

    try:
        role_val = Role(req.role).value
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid role: {req.role}")

    # Disallow self-assigning 'global' tenant unless caller is already global admin
    tenant_val = req.tenant_id
    if user_count > 0 and auth_enabled():
        principal = get_current_principal(authorization, x_api_key)
        if not has_permission(principal["role"], "admin:manage"):
            raise HTTPException(status_code=403, detail="Admin permission required to create users.")
        if tenant_val == "global" and principal["tenant_id"] != "global":
            raise HTTPException(status_code=403, detail="Cannot assign global tenant.")
    elif user_count == 0:
        role_val = Role.ADMIN.value
    elif tenant_val == "global":
        tenant_val = "default"

    pw_hash = hash_password(req.password)
    user = security_store.create_user(
        username=req.username,
        password_hash=pw_hash,
        role=role_val,
        tenant_id=tenant_val,
    )
    security_store.add_audit(
        actor_id=req.username,
        action="user_registered",
        target_type="user",
        target_id=req.username,
        tenant_id=tenant_val,
        details={"role": role_val},
    )
    return {"status": "created", "user": user}


@router.post("/api/auth/login")
async def login_user(req: LoginRequest, request: Request):
    client_ip = request.client.host if request.client else None
    user = security_store.get_user(req.username)
    if not user or not verify_password(req.password, user["password_hash"]):
        security_store.ingest_event(SecurityEvent(
            source="auth",
            event_type=EventType.AUTH_FAILURE.value,
            actor_id=req.username,
            source_ip=client_ip,
            resource_id="/api/auth/login",
            severity=EventSeverity.MEDIUM,
            outcome="failure",
            metadata={"reason": "invalid_credentials"},
        ), dedup_bucket_seconds=0)
        raise HTTPException(status_code=401, detail="Invalid username or password.")

    token = create_access_token(
        user_id=user["username"],
        role=user["role"],
        tenant_id=user["tenant_id"],
    )
    security_store.ingest_event(SecurityEvent(
        source="auth",
        event_type=EventType.AUTH_SUCCESS.value,
        actor_id=user["username"],
        actor_role=user["role"],
        tenant_id=user["tenant_id"],
        source_ip=client_ip,
        resource_id="/api/auth/login",
        severity=EventSeverity.INFO,
        outcome="success",
    ), dedup_bucket_seconds=0)
    return {
        "access_token": token,
        "token_type": "bearer",
        "role": user["role"],
        "tenant_id": user["tenant_id"],
    }


@router.get("/api/auth/me")
async def get_me(principal: Dict[str, Any] = Depends(get_current_principal)):
    return {
        **principal,
        "permissions": list_role_permissions().get(principal["role"], []),
    }


# ============================================
# Security Event Pipeline Endpoints
# ============================================


@router.post("/api/security/events")
async def ingest_security_event(
    event: SecurityEvent,
    principal: Dict[str, Any] = Depends(require_permission("security:ingest")),
):
    event.tenant_id = principal["tenant_id"] if principal["authenticated"] else event.tenant_id
    saved, created = security_store.ingest_event(event)
    if created and siem_shipper.mode != "standalone_local":
        siem_shipper.ship_events([saved])
    return {"status": "inserted" if created else "deduplicated", "event": saved}


@router.get("/api/security/events")
async def list_security_events(
    event_type: Optional[str] = None,
    severity: Optional[str] = None,
    actor_id: Optional[str] = None,
    source: Optional[str] = None,
    correlation_id: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = Query(200, ge=1, le=2000),
    principal: Dict[str, Any] = Depends(require_permission("security:read")),
):
    tenant = principal["tenant_id"] if principal["authenticated"] else None
    events = security_store.query_events(
        event_type=event_type,
        severity=severity,
        actor_id=actor_id,
        source=source,
        correlation_id=correlation_id,
        tenant_id=tenant,
        search=search,
        limit=limit,
    )
    return {"count": len(events), "events": events}


@router.post("/api/security/prune")
async def prune_old_events(
    retention_days: int = Query(90, ge=1, le=3650),
    principal: Dict[str, Any] = Depends(require_permission("admin:manage")),
):
    deleted = security_store.prune_events(retention_days=retention_days)
    security_store.add_audit(
        actor_id=principal["user_id"],
        actor_role=principal["role"],
        action="events_pruned",
        target_type="security_events",
        target_id="retention",
        details={"retention_days": retention_days, "deleted": deleted},
    )
    return {"deleted": deleted, "retention_days": retention_days}


# ============================================
# Threat Detection & Correlation Endpoints
# ============================================


@router.post("/api/security/detect")
async def run_threat_detection(
    req: DetectRequest,
    principal: Dict[str, Any] = Depends(require_permission("security:read")),
):
    tenant = principal["tenant_id"] if principal["authenticated"] else None
    events = security_store.query_events(tenant_id=tenant, limit=req.limit)
    alerts = correlation_engine.detect(events, mode=req.mode)
    stored = []
    created_incidents = []
    if req.persist_alerts:
        for al in alerts:
            saved, is_new = security_store.upsert_alert(al)
            stored.append(saved)
            if (
                is_new
                and req.auto_create_incidents
                and saved["severity"] in ("high", "critical")
                and not saved.get("incident_id")
            ):
                inc = incident_manager.create_incident(
                    title=saved["title"],
                    category=saved["category"],
                    severity=saved["severity"],
                    classification=saved["classification"],
                    alert_ids=[saved["alert_id"]],
                    evidence_event_ids=saved["event_ids"],
                    summary=saved["explanation"],
                    actor_id="correlation_engine",
                    tenant_id=saved["tenant_id"],
                    is_synthetic=saved["is_synthetic"],
                )
                created_incidents.append(inc["incident_id"])
    return {
        "mode": req.mode,
        "events_analyzed": len(events),
        "alerts_found": len(alerts),
        "incidents_created": created_incidents,
        "alerts": stored if req.persist_alerts else alerts,
    }


@router.get("/api/security/alerts")
async def list_security_alerts(
    severity: Optional[str] = None,
    classification: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = Query(200, ge=1, le=500),
    principal: Dict[str, Any] = Depends(require_permission("security:read")),
):
    tenant = principal["tenant_id"] if principal["authenticated"] else None
    alerts = security_store.list_alerts(
        severity=severity, classification=classification, status=status, tenant_id=tenant, limit=limit
    )
    return {"count": len(alerts), "alerts": alerts}


@router.get("/api/security/alerts/{alert_id}")
async def get_security_alert(
    alert_id: str,
    principal: Dict[str, Any] = Depends(require_permission("security:read")),
):
    alert = security_store.get_alert(alert_id)
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found.")
    if principal["authenticated"] and alert["tenant_id"] != principal["tenant_id"]:
        raise HTTPException(status_code=403, detail="Cross-tenant access denied.")
    return alert


# ============================================
# Agentic AI Security Analyst Endpoints
# ============================================


@router.post("/api/security/investigate/{alert_id}")
async def investigate_alert(
    alert_id: str,
    principal: Dict[str, Any] = Depends(require_permission("agent:investigate")),
):
    tenant = principal["tenant_id"] if principal["authenticated"] else None
    result = analyst_agent.investigate(alert_id=alert_id, tenant_id=tenant, persist=True)
    return result


@router.post("/api/security/investigations/{report_id}/approve")
async def approve_investigation_action(
    report_id: str,
    req: ApprovalRequest,
    principal: Dict[str, Any] = Depends(require_permission("incidents:approve")),
):
    with security_store._write_lock:
        with security_store.get_session() as session:
            row = session.query(InvestigationReportRow).filter(
                InvestigationReportRow.report_id == report_id
            ).first()
            if not row:
                raise HTTPException(status_code=404, detail="Investigation report not found.")
            _enforce_tenant(principal, row.tenant_id, f"report:{report_id}")
            if row.approval_status in ("approved", "rejected"):
                raise HTTPException(status_code=409, detail=f"Report already {row.approval_status}.")
            row.approval_status = req.decision
            session.commit()
    security_store.add_audit(
        actor_id=principal["user_id"],
        actor_role=principal["role"],
        action=f"investigation_action_{req.decision}",
        target_type="investigation_report",
        target_id=report_id,
        tenant_id=principal["tenant_id"],
        details={"comment": req.comment},
    )
    return {"report_id": report_id, "approval_status": req.decision, "approved_by": principal["user_id"]}


# ============================================
# Incident Management Endpoints
# ============================================


@router.post("/api/security/incidents")
async def create_incident(
    req: IncidentCreateRequest,
    principal: Dict[str, Any] = Depends(require_permission("incidents:write")),
):
    return incident_manager.create_incident(
        title=req.title,
        category=req.category,
        severity=req.severity,
        classification=req.classification,
        alert_ids=req.alert_ids,
        evidence_event_ids=req.evidence_event_ids,
        summary=req.summary,
        actor_id=principal["user_id"],
        tenant_id=principal["tenant_id"],
    )


@router.get("/api/security/incidents")
async def list_incidents(
    status: Optional[str] = None,
    severity: Optional[str] = None,
    classification: Optional[str] = None,
    limit: int = Query(200, ge=1, le=500),
    principal: Dict[str, Any] = Depends(require_permission("incidents:read")),
):
    tenant = principal["tenant_id"] if principal["authenticated"] else None
    items = incident_manager.list_incidents(
        status=status, severity=severity, classification=classification, tenant_id=tenant, limit=limit
    )
    return {"count": len(items), "incidents": items}


@router.get("/api/security/incidents/{incident_id}")
async def get_incident(
    incident_id: str,
    principal: Dict[str, Any] = Depends(require_permission("incidents:read")),
):
    inc = incident_manager.get_incident(incident_id)
    if not inc:
        raise HTTPException(status_code=404, detail="Incident not found.")
    if principal["authenticated"] and inc["tenant_id"] != principal["tenant_id"]:
        raise HTTPException(status_code=403, detail="Cross-tenant access denied.")
    return inc


@router.patch("/api/security/incidents/{incident_id}")
async def update_incident(
    incident_id: str,
    req: IncidentUpdateRequest,
    principal: Dict[str, Any] = Depends(require_permission("incidents:write")),
):
    existing = incident_manager.get_incident(incident_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Incident not found.")
    _enforce_tenant(principal, existing["tenant_id"], f"incident:{incident_id}")
    try:
        return incident_manager.update_incident(
            incident_id=incident_id,
            actor_id=principal["user_id"],
            severity=req.severity,
            assignee=req.assignee,
            note=req.note,
            add_alert_ids=req.add_alert_ids,
            add_evidence_ids=req.add_evidence_ids,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/api/security/incidents/{incident_id}/transition")
async def transition_incident(
    incident_id: str,
    req: IncidentTransitionRequest,
    principal: Dict[str, Any] = Depends(require_permission("incidents:write")),
):
    existing = incident_manager.get_incident(incident_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Incident not found.")
    _enforce_tenant(principal, existing["tenant_id"], f"incident:{incident_id}")
    try:
        return incident_manager.transition_status(
            incident_id=incident_id,
            new_status=req.status,
            actor_id=principal["user_id"],
            reason=req.reason,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/api/security/incidents/{incident_id}/export")
async def export_incident(
    incident_id: str,
    format: str = Query("json", pattern="^(json|csv)$"),
    principal: Dict[str, Any] = Depends(require_permission("incidents:read")),
):
    existing = incident_manager.get_incident(incident_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Incident not found.")
    _enforce_tenant(principal, existing["tenant_id"], f"incident:{incident_id}")
    try:
        content = incident_manager.export_report(incident_id, fmt=format)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    media = "text/csv" if format == "csv" else "application/json"
    return PlainTextResponse(content=content, media_type=media)


# ============================================
# SIEM, Graph, Risk & Dashboard Endpoints
# ============================================


@router.get("/api/security/siem/rules")
async def list_sigma_rules(principal: Dict[str, Any] = Depends(require_permission("security:read"))):
    rules = load_sigma_rules()
    return {"count": len(rules), "siem_mode": siem_shipper.mode, "rules": rules}


@router.get("/api/security/siem/export")
async def export_siem_ndjson(
    limit: int = Query(200, ge=1, le=2000),
    principal: Dict[str, Any] = Depends(require_permission("security:read")),
):
    tenant = principal["tenant_id"] if principal["authenticated"] else None
    events = security_store.query_events(tenant_id=tenant, limit=limit)
    return PlainTextResponse(content=format_events_ndjson(events), media_type="application/x-ndjson")


@router.get("/api/security/graph/vendors")
async def get_vendor_graph_analysis(principal: Dict[str, Any] = Depends(require_permission("admin:manage"))):
    """Admin-only: legacy `invoices` table is not tenant-scoped. Reuses shared DatabaseManager."""
    invoices = _get_shared_invoice_db().get_all_invoices(limit=1000)
    return analyze_vendor_graph(invoices)


@router.get("/api/security/dashboard")
async def get_soc_dashboard(principal: Dict[str, Any] = Depends(require_permission("security:read"))):
    tenant = principal["tenant_id"] if principal["authenticated"] else None
    summary = security_store.get_dashboard_summary(tenant_id=tenant)
    return {
        **summary,
        "gateway_mode": rag_gateway.mode,
        "siem_mode": siem_shipper.mode,
        "agent_mode": analyst_agent.engine_name,
        "sigma_rules_loaded": len(load_sigma_rules()),
    }


@router.get("/api/security/risk/entities")
async def get_entity_risk_summaries(principal: Dict[str, Any] = Depends(require_permission("security:read"))):
    tenant = principal["tenant_id"] if principal["authenticated"] else None
    alerts = security_store.list_alerts(tenant_id=tenant, limit=500)
    by_actor: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"actor_id": "", "max_risk": 0.0, "alert_count": 0, "categories": set(), "classifications": set()}
    )
    for al in alerts:
        actor = al.get("actor_id") or "unknown"
        entry = by_actor[actor]
        entry["actor_id"] = actor
        entry["max_risk"] = max(entry["max_risk"], float(al["risk_score"]))
        entry["alert_count"] += 1
        entry["categories"].add(al["category"])
        entry["classifications"].add(al["classification"])

    entities = sorted(
        [
            {
                "actor_id": v["actor_id"],
                "max_risk": round(v["max_risk"], 3),
                "alert_count": v["alert_count"],
                "categories": sorted(v["categories"]),
                "classifications": sorted(v["classifications"]),
            }
            for v in by_actor.values()
        ],
        key=lambda x: x["max_risk"],
        reverse=True,
    )
    return {"count": len(entities), "entities": entities}


@router.get("/api/security/audit")
async def get_audit_trail(
    target_id: Optional[str] = None,
    limit: int = Query(200, ge=1, le=500),
    principal: Dict[str, Any] = Depends(require_permission("security:read")),
):
    audits = security_store.list_audits(target_id=target_id, limit=limit)
    if principal["authenticated"] and not (
        principal["role"] == Role.ADMIN.value and principal["tenant_id"] == "global"
    ):
        audits = [a for a in audits if a.get("tenant_id") == principal["tenant_id"]]
    return {"audits": audits}


@router.get("/api/security/benchmarks")
async def get_latest_benchmarks(principal: Dict[str, Any] = Depends(require_permission("security:read"))):
    results_dir = config.BASE_DIR / "results"
    out: Dict[str, Any] = {}
    for name in ("fraud_eval", "security_detection", "agent_eval", "security", "retrieval", "cache"):
        p = results_dir / f"{name}.json"
        if p.exists():
            try:
                out[name] = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
    return out
