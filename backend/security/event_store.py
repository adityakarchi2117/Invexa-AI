"""
Persistent Security Event Store (SQLite + SQLAlchemy, WAL-friendly).

Stores:
  - SecurityEventRow      (normalized v1.0 events with dedup_key uniqueness)
  - SecurityAlertRow      (rule/ML/hybrid correlated alerts)
  - IncidentRow           (lifecycle-tracked SOC incidents)
  - InvestigationReportRow(agentic AI analyst reports & approval requests)
  - AuditLogRow           (immutable append-only audit trail)
  - UserRow               (RBAC users with bcrypt password hashes & tenant IDs)

Includes an optional lightweight in-process async queue (`AsyncEventQueue`) for
non-blocking ingestion without requiring Kafka/RabbitMQ.
"""

from __future__ import annotations

import asyncio
import datetime
import json
import queue
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger
from sqlalchemy import (
    Boolean,
    Column,
    Float,
    Integer,
    JSON,
    String,
    Text,
    case,
    create_engine,
    event as sa_event,
    func,
    text as sa_text,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

import config
from backend.security.event_schema import SecurityEvent, utc_now_iso


class SecurityBase(DeclarativeBase):
    """Separate SQLAlchemy Base so existing invoice tables are never altered."""


class UserRow(SecurityBase):
    __tablename__ = "security_users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(120), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(40), nullable=False, default="viewer")
    tenant_id = Column(String(64), nullable=False, default="default", index=True)
    api_key_hash = Column(String(128), nullable=True, index=True)
    is_active = Column(Boolean, default=True)
    created_at = Column(String(64), default=utc_now_iso)


class SecurityEventRow(SecurityBase):
    __tablename__ = "security_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(String(64), unique=True, nullable=False, index=True)
    dedup_key = Column(String(64), nullable=False, index=True)
    schema_version = Column(String(16), nullable=False, default="1.0")
    timestamp = Column(String(64), nullable=False, index=True)
    source = Column(String(100), nullable=False, index=True)
    event_type = Column(String(100), nullable=False, index=True)
    actor_id = Column(String(120), nullable=True, index=True)
    actor_role = Column(String(50), nullable=True)
    tenant_id = Column(String(64), nullable=False, default="default", index=True)
    resource_id = Column(String(200), nullable=True, index=True)
    correlation_id = Column(String(64), nullable=False, index=True)
    severity = Column(String(20), nullable=False, index=True)
    source_ip = Column(String(64), nullable=True)
    outcome = Column(String(32), nullable=False, default="unknown")
    metadata_json = Column(JSON, nullable=False, default=dict)
    is_synthetic = Column(Boolean, default=False, index=True)


class SecurityAlertRow(SecurityBase):
    __tablename__ = "security_alerts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    alert_id = Column(String(64), unique=True, nullable=False, index=True)
    dedup_signature = Column(String(128), nullable=False, index=True)
    classification = Column(String(32), nullable=False, index=True)  # cyber_incident | financial_fraud
    category = Column(String(100), nullable=False, index=True)
    title = Column(String(255), nullable=False)
    severity = Column(String(20), nullable=False, index=True)
    risk_score = Column(Float, nullable=False, default=0.0)
    confidence = Column(Float, nullable=False, default=0.5)
    detection_mode = Column(String(40), nullable=False)  # rule | ml | hybrid | correlated
    rule_ids = Column(JSON, nullable=False, default=list)
    mitre_techniques = Column(JSON, nullable=False, default=list)
    actor_id = Column(String(120), nullable=True, index=True)
    resource_id = Column(String(200), nullable=True)
    tenant_id = Column(String(64), nullable=False, default="default", index=True)
    event_ids = Column(JSON, nullable=False, default=list)
    explanation = Column(Text, nullable=False, default="")
    factors = Column(JSON, nullable=False, default=dict)
    status = Column(String(32), nullable=False, default="open", index=True)
    incident_id = Column(String(64), nullable=True, index=True)
    is_synthetic = Column(Boolean, default=False)
    first_seen = Column(String(64), nullable=False, default=utc_now_iso)
    last_seen = Column(String(64), nullable=False, default=utc_now_iso)
    occurrence_count = Column(Integer, nullable=False, default=1)


class IncidentRow(SecurityBase):
    __tablename__ = "security_incidents"

    id = Column(Integer, primary_key=True, autoincrement=True)
    incident_id = Column(String(64), unique=True, nullable=False, index=True)
    title = Column(String(255), nullable=False)
    classification = Column(String(32), nullable=False, default="cyber_incident")
    category = Column(String(100), nullable=False, index=True)
    severity = Column(String(20), nullable=False, index=True)
    status = Column(String(32), nullable=False, default="new", index=True)
    assignee = Column(String(120), nullable=True)
    tenant_id = Column(String(64), nullable=False, default="default", index=True)
    alert_ids = Column(JSON, nullable=False, default=list)
    evidence_event_ids = Column(JSON, nullable=False, default=list)
    notes = Column(JSON, nullable=False, default=list)
    recommendations = Column(JSON, nullable=False, default=list)
    timeline = Column(JSON, nullable=False, default=list)
    summary = Column(Text, nullable=False, default="")
    is_synthetic = Column(Boolean, default=False)
    created_at = Column(String(64), nullable=False, default=utc_now_iso)
    updated_at = Column(String(64), nullable=False, default=utc_now_iso)


class InvestigationReportRow(SecurityBase):
    __tablename__ = "security_investigation_reports"

    id = Column(Integer, primary_key=True, autoincrement=True)
    report_id = Column(String(64), unique=True, nullable=False, index=True)
    alert_id = Column(String(64), nullable=False, index=True)
    incident_id = Column(String(64), nullable=True, index=True)
    tenant_id = Column(String(64), nullable=False, default="default", index=True)
    agent_mode = Column(String(32), nullable=False, default="offline_deterministic")
    report_json = Column(JSON, nullable=False, default=dict)
    tool_audit_json = Column(JSON, nullable=False, default=list)
    approval_status = Column(String(32), nullable=False, default="pending_review")
    created_at = Column(String(64), nullable=False, default=utc_now_iso)


class AuditLogRow(SecurityBase):
    __tablename__ = "security_audit_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    audit_id = Column(String(64), unique=True, nullable=False, default=lambda: uuid.uuid4().hex)
    timestamp = Column(String(64), nullable=False, default=utc_now_iso, index=True)
    actor_id = Column(String(120), nullable=False)
    actor_role = Column(String(50), nullable=True)
    action = Column(String(100), nullable=False, index=True)
    target_type = Column(String(64), nullable=False)
    target_id = Column(String(120), nullable=False, index=True)
    tenant_id = Column(String(64), nullable=False, default="default")
    details_json = Column(JSON, nullable=False, default=dict)


class SecurityStore:
    """Thread-safe persistent store for security events, alerts, incidents, users & audits."""

    def __init__(self, database_url: Optional[str] = None):
        self.database_url = database_url or config.DATABASE_URL
        is_sqlite = "sqlite" in self.database_url
        self.engine = create_engine(
            self.database_url,
            echo=False,
            connect_args={"check_same_thread": False, "timeout": 30} if is_sqlite else {},
        )
        if is_sqlite:
            @sa_event.listens_for(self.engine, "connect")
            def _set_sqlite_pragma(dbapi_conn, _conn_record):
                cursor = dbapi_conn.cursor()
                cursor.execute("PRAGMA journal_mode=WAL;")
                cursor.execute("PRAGMA synchronous=NORMAL;")
                cursor.execute("PRAGMA busy_timeout=5000;")
                cursor.execute("PRAGMA cache_size=-32000;")
                cursor.execute("PRAGMA temp_store=MEMORY;")
                cursor.execute("PRAGMA mmap_size=67108864;")
                cursor.close()

        self.SessionLocal = sessionmaker(bind=self.engine, autocommit=False, autoflush=False)
        self._write_lock = threading.Lock()
        self._dash_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._dash_cache_ttl: float = 2.0
        self.init_db()

    def _invalidate_dash_cache(self) -> None:
        self._dash_cache.clear()

    def init_db(self) -> None:
        SecurityBase.metadata.create_all(bind=self.engine)
        # Non-destructive composite indexes for common SOC filters & timelines
        if "sqlite" in self.database_url:
            with self.engine.begin() as conn:
                conn.execute(sa_text(
                    "CREATE INDEX IF NOT EXISTS ix_sec_ev_tenant_ts ON security_events (tenant_id, timestamp)"
                ))
                conn.execute(sa_text(
                    "CREATE INDEX IF NOT EXISTS ix_sec_ev_type_ts ON security_events (event_type, timestamp)"
                ))
                conn.execute(sa_text(
                    "CREATE INDEX IF NOT EXISTS ix_sec_ev_actor_type ON security_events (actor_id, event_type)"
                ))
                conn.execute(sa_text(
                    "CREATE INDEX IF NOT EXISTS ix_sec_al_tenant_status ON security_alerts (tenant_id, status)"
                ))
                conn.execute(sa_text(
                    "CREATE INDEX IF NOT EXISTS ix_sec_in_tenant_sev_status ON security_incidents (tenant_id, severity, status)"
                ))

    def get_session(self) -> Session:
        return self.SessionLocal()

    # --- Event ingestion with deduplication ---

    def ingest_event(
        self,
        event: SecurityEvent,
        dedup_bucket_seconds: int = 10,
    ) -> Tuple[Dict[str, Any], bool]:
        """
        Persist a validated SecurityEvent, deduplicating identical events inside
        `dedup_bucket_seconds`. Returns `(event_dict, inserted_bool)`.
        """
        dedup_key = event.compute_dedup_key(bucket_seconds=dedup_bucket_seconds)
        with self._write_lock:
            with self.get_session() as session:
                if dedup_bucket_seconds > 0:
                    existing = (
                        session.query(SecurityEventRow)
                        .filter(SecurityEventRow.dedup_key == dedup_key)
                        .first()
                    )
                    if existing is not None:
                        return self._event_to_dict(existing), False

                row = SecurityEventRow(
                    event_id=event.event_id,
                    dedup_key=dedup_key,
                    schema_version=event.schema_version,
                    timestamp=event.timestamp,
                    source=event.source,
                    event_type=event.event_type,
                    actor_id=event.actor_id,
                    actor_role=event.actor_role,
                    tenant_id=event.tenant_id,
                    resource_id=event.resource_id,
                    correlation_id=event.correlation_id,
                    severity=str(event.severity),
                    source_ip=event.source_ip,
                    outcome=event.outcome,
                    metadata_json=event.metadata,
                    is_synthetic=event.is_synthetic,
                )
                session.add(row)
                session.commit()
                session.refresh(row)
                self._invalidate_dash_cache()
                return self._event_to_dict(row), True

    def ingest_batch(
        self,
        events: List[SecurityEvent],
        dedup_bucket_seconds: int = 10,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Single-transaction batch ingest (much faster than N separate commits)."""
        if not events:
            return [], 0
        inserted: List[Dict[str, Any]] = []
        dups = 0
        seen_keys = set()
        candidates = []
        for ev in events:
            dk = ev.compute_dedup_key(bucket_seconds=dedup_bucket_seconds)
            if dedup_bucket_seconds > 0:
                if dk in seen_keys:
                    dups += 1
                    continue
                seen_keys.add(dk)
            candidates.append((ev, dk))

        with self._write_lock:
            with self.get_session() as session:
                existing_keys = set()
                if dedup_bucket_seconds > 0 and seen_keys:
                    rows = (
                        session.query(SecurityEventRow.dedup_key)
                        .filter(SecurityEventRow.dedup_key.in_(list(seen_keys)))
                        .all()
                    )
                    existing_keys = {r[0] for r in rows}

                new_rows = []
                for ev, dk in candidates:
                    if dk in existing_keys:
                        dups += 1
                        continue
                    row = SecurityEventRow(
                        event_id=ev.event_id,
                        dedup_key=dk,
                        schema_version=ev.schema_version,
                        timestamp=ev.timestamp,
                        source=ev.source,
                        event_type=ev.event_type,
                        actor_id=ev.actor_id,
                        actor_role=ev.actor_role,
                        tenant_id=ev.tenant_id,
                        resource_id=ev.resource_id,
                        correlation_id=ev.correlation_id,
                        severity=str(ev.severity),
                        source_ip=ev.source_ip,
                        outcome=ev.outcome,
                        metadata_json=ev.metadata,
                        is_synthetic=ev.is_synthetic,
                    )
                    new_rows.append(row)
                if new_rows:
                    session.add_all(new_rows)
                    session.commit()
                    inserted = [self._event_to_dict(r) for r in new_rows]
                    self._invalidate_dash_cache()
        return inserted, dups

    def query_events(
        self,
        event_type: Optional[str] = None,
        severity: Optional[str] = None,
        actor_id: Optional[str] = None,
        source: Optional[str] = None,
        correlation_id: Optional[str] = None,
        tenant_id: Optional[str] = None,
        search: Optional[str] = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        limit = max(1, min(int(limit), 2000))
        with self.get_session() as session:
            q = session.query(SecurityEventRow)
            if event_type:
                q = q.filter(SecurityEventRow.event_type == event_type)
            if severity:
                q = q.filter(SecurityEventRow.severity == severity.lower())
            if actor_id:
                q = q.filter(SecurityEventRow.actor_id == actor_id)
            if source:
                q = q.filter(SecurityEventRow.source == source)
            if correlation_id:
                q = q.filter(SecurityEventRow.correlation_id == correlation_id)
            if tenant_id:
                q = q.filter(SecurityEventRow.tenant_id == tenant_id)
            rows = q.order_by(SecurityEventRow.timestamp.desc()).limit(limit).all()
            results = [self._event_to_dict(r) for r in rows]
            if search:
                needle = search.lower()
                results = [
                    r for r in results
                    if needle in json.dumps(r, default=str).lower()
                ]
            return results

    def prune_events(self, retention_days: int = 90) -> int:
        """Delete security events older than `retention_days`."""
        cutoff = (
            datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=retention_days)
        ).isoformat()
        with self._write_lock:
            with self.get_session() as session:
                deleted = (
                    session.query(SecurityEventRow)
                    .filter(SecurityEventRow.timestamp < cutoff)
                    .delete(synchronize_session=False)
                )
                session.commit()
                return int(deleted)

    # --- Alerts ---

    def upsert_alert(self, alert: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        """Insert a new alert or group it into an existing open alert with same dedup_signature."""
        sig = alert["dedup_signature"]
        with self._write_lock:
            with self.get_session() as session:
                existing = (
                    session.query(SecurityAlertRow)
                    .filter(
                        SecurityAlertRow.dedup_signature == sig,
                        SecurityAlertRow.status == "open",
                    )
                    .first()
                )
                if existing is not None:
                    merged_events = sorted(set((existing.event_ids or []) + list(alert.get("event_ids", []))))
                    existing.event_ids = merged_events[:200]
                    existing.risk_score = max(float(existing.risk_score), float(alert.get("risk_score", 0.0)))
                    existing.confidence = max(float(existing.confidence), float(alert.get("confidence", 0.0)))
                    existing.last_seen = alert.get("last_seen", utc_now_iso())
                    existing.occurrence_count = int(existing.occurrence_count) + 1
                    existing.rule_ids = sorted(set((existing.rule_ids or []) + list(alert.get("rule_ids", []))))
                    existing.mitre_techniques = sorted(
                        set((existing.mitre_techniques or []) + list(alert.get("mitre_techniques", [])))
                    )
                    session.commit()
                    session.refresh(existing)
                    return self._alert_to_dict(existing), False

                row = SecurityAlertRow(
                    alert_id=alert.get("alert_id") or f"ALT-{uuid.uuid4().hex[:10].upper()}",
                    dedup_signature=sig,
                    classification=alert.get("classification", "cyber_incident"),
                    category=alert["category"],
                    title=alert["title"],
                    severity=alert["severity"],
                    risk_score=float(alert.get("risk_score", 0.0)),
                    confidence=float(alert.get("confidence", 0.5)),
                    detection_mode=alert.get("detection_mode", "rule"),
                    rule_ids=list(alert.get("rule_ids", [])),
                    mitre_techniques=list(alert.get("mitre_techniques", [])),
                    actor_id=alert.get("actor_id"),
                    resource_id=alert.get("resource_id"),
                    tenant_id=alert.get("tenant_id", "default"),
                    event_ids=list(alert.get("event_ids", [])),
                    explanation=alert.get("explanation", ""),
                    factors=dict(alert.get("factors", {})),
                    status=alert.get("status", "open"),
                    incident_id=alert.get("incident_id"),
                    is_synthetic=bool(alert.get("is_synthetic", False)),
                    first_seen=alert.get("first_seen", utc_now_iso()),
                    last_seen=alert.get("last_seen", utc_now_iso()),
                    occurrence_count=int(alert.get("occurrence_count", 1)),
                )
                session.add(row)
                session.commit()
                session.refresh(row)
                return self._alert_to_dict(row), True

    def list_alerts(
        self,
        severity: Optional[str] = None,
        classification: Optional[str] = None,
        status: Optional[str] = None,
        tenant_id: Optional[str] = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        with self.get_session() as session:
            q = session.query(SecurityAlertRow)
            if severity:
                q = q.filter(SecurityAlertRow.severity == severity.lower())
            if classification:
                q = q.filter(SecurityAlertRow.classification == classification)
            if status:
                q = q.filter(SecurityAlertRow.status == status)
            if tenant_id:
                q = q.filter(SecurityAlertRow.tenant_id == tenant_id)
            rows = q.order_by(SecurityAlertRow.risk_score.desc(), SecurityAlertRow.last_seen.desc()).limit(limit).all()
            return [self._alert_to_dict(r) for r in rows]

    def get_alert(self, alert_id: str) -> Optional[Dict[str, Any]]:
        with self.get_session() as session:
            row = session.query(SecurityAlertRow).filter(SecurityAlertRow.alert_id == alert_id).first()
            return self._alert_to_dict(row) if row else None

    def link_alert_to_incident(self, alert_id: str, incident_id: str) -> None:
        with self._write_lock:
            with self.get_session() as session:
                row = session.query(SecurityAlertRow).filter(SecurityAlertRow.alert_id == alert_id).first()
                if row:
                    row.incident_id = incident_id
                    row.status = "investigating"
                    session.commit()

    # --- Users ---

    def create_user(
        self,
        username: str,
        password_hash: str,
        role: str = "viewer",
        tenant_id: str = "default",
        api_key_hash: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._write_lock:
            with self.get_session() as session:
                row = UserRow(
                    username=username,
                    password_hash=password_hash,
                    role=role,
                    tenant_id=tenant_id,
                    api_key_hash=api_key_hash,
                )
                session.add(row)
                session.commit()
                session.refresh(row)
                return self._user_to_dict(row)

    def get_user(self, username: str) -> Optional[Dict[str, Any]]:
        with self.get_session() as session:
            row = session.query(UserRow).filter(UserRow.username == username).first()
            if not row:
                return None
            return {**self._user_to_dict(row), "password_hash": row.password_hash}

    def get_user_by_api_key_hash(self, api_key_hash: str) -> Optional[Dict[str, Any]]:
        with self.get_session() as session:
            row = session.query(UserRow).filter(UserRow.api_key_hash == api_key_hash).first()
            return self._user_to_dict(row) if row else None

    # --- Audit ---

    def add_audit(
        self,
        actor_id: str,
        action: str,
        target_type: str,
        target_id: str,
        actor_role: Optional[str] = None,
        tenant_id: str = "default",
        details: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        with self._write_lock:
            with self.get_session() as session:
                row = AuditLogRow(
                    actor_id=actor_id,
                    actor_role=actor_role,
                    action=action,
                    target_type=target_type,
                    target_id=target_id,
                    tenant_id=tenant_id,
                    details_json=details or {},
                )
                session.add(row)
                session.commit()
                session.refresh(row)
                return {
                    "audit_id": row.audit_id,
                    "timestamp": row.timestamp,
                    "actor_id": row.actor_id,
                    "actor_role": row.actor_role,
                    "action": row.action,
                    "target_type": row.target_type,
                    "target_id": row.target_id,
                    "tenant_id": row.tenant_id,
                    "details": row.details_json,
                }

    def list_audits(self, target_id: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
        with self.get_session() as session:
            q = session.query(AuditLogRow)
            if target_id:
                q = q.filter(AuditLogRow.target_id == target_id)
            rows = q.order_by(AuditLogRow.timestamp.desc()).limit(limit).all()
            return [
                {
                    "audit_id": r.audit_id,
                    "timestamp": r.timestamp,
                    "actor_id": r.actor_id,
                    "actor_role": r.actor_role,
                    "action": r.action,
                    "target_type": r.target_type,
                    "target_id": r.target_id,
                    "tenant_id": r.tenant_id,
                    "details": r.details_json,
                }
                for r in rows
            ]

    # --- Dashboard aggregates ---

    def get_dashboard_summary(self, tenant_id: Optional[str] = None) -> Dict[str, Any]:
        """Consolidated SOC summary using 4 grouped queries + 2s TTL cache (was 9+ round trips)."""
        cache_key = tenant_id or "__all__"
        now = time.monotonic()
        cached = self._dash_cache.get(cache_key)
        if cached is not None and (now - cached[0]) < self._dash_cache_ttl:
            return cached[1]

        with self.get_session() as session:
            ev_q = session.query(
                func.count(SecurityEventRow.id),
                func.sum(case((SecurityEventRow.event_type == "auth.failure", 1), else_=0)),
                func.sum(case((SecurityEventRow.event_type == "authz.denied", 1), else_=0)),
                func.sum(case((SecurityEventRow.event_type == "ai.prompt_injection", 1), else_=0)),
                func.sum(case((SecurityEventRow.is_synthetic.is_(True), 1), else_=0)),
            )
            al_active_q = session.query(func.count(SecurityAlertRow.id)).filter(
                SecurityAlertRow.status.in_(["open", "investigating"])
            )
            al_cat_q = session.query(SecurityAlertRow.category, func.count(SecurityAlertRow.id))
            in_sev_q = session.query(
                IncidentRow.severity,
                func.count(IncidentRow.id),
                func.sum(case((IncidentRow.status.notin_(["resolved", "false_positive", "closed"]), 1), else_=0)),
            )
            if tenant_id:
                ev_q = ev_q.filter(SecurityEventRow.tenant_id == tenant_id)
                al_active_q = al_active_q.filter(SecurityAlertRow.tenant_id == tenant_id)
                al_cat_q = al_cat_q.filter(SecurityAlertRow.tenant_id == tenant_id)
                in_sev_q = in_sev_q.filter(IncidentRow.tenant_id == tenant_id)

            ev_row = ev_q.one()
            active_alerts = int(al_active_q.scalar() or 0)
            cat_rows = al_cat_q.group_by(SecurityAlertRow.category).all()
            in_rows = in_sev_q.group_by(IncidentRow.severity).all()

            sev_counts = {sev: 0 for sev in ("info", "low", "medium", "high", "critical")}
            total_incidents = 0
            critical_open = 0
            for sev, cnt, open_cnt in in_rows:
                cnt_i = int(cnt or 0)
                total_incidents += cnt_i
                if sev in sev_counts:
                    sev_counts[sev] = cnt_i
                if sev == "critical":
                    critical_open = int(open_cnt or 0)

            summary = {
                "total_events": int(ev_row[0] or 0),
                "synthetic_events": int(ev_row[4] or 0),
                "active_alerts": active_alerts,
                "total_incidents": total_incidents,
                "critical_incidents": critical_open,
                "auth_failures": int(ev_row[1] or 0),
                "authz_denied": int(ev_row[2] or 0),
                "prompt_injection_events": int(ev_row[3] or 0),
                "incident_severity": sev_counts,
                "alerts_by_category": {cat: int(cnt) for cat, cnt in cat_rows},
            }
            self._dash_cache[cache_key] = (now, summary)
            return summary

    # --- Serializers ---

    @staticmethod
    def _event_to_dict(row: SecurityEventRow) -> Dict[str, Any]:
        return {
            "event_id": row.event_id,
            "schema_version": row.schema_version,
            "timestamp": row.timestamp,
            "source": row.source,
            "event_type": row.event_type,
            "actor_id": row.actor_id,
            "actor_role": row.actor_role,
            "tenant_id": row.tenant_id,
            "resource_id": row.resource_id,
            "correlation_id": row.correlation_id,
            "severity": row.severity,
            "source_ip": row.source_ip,
            "outcome": row.outcome,
            "metadata": row.metadata_json,
            "is_synthetic": bool(row.is_synthetic),
        }

    @staticmethod
    def _alert_to_dict(row: SecurityAlertRow) -> Dict[str, Any]:
        return {
            "alert_id": row.alert_id,
            "dedup_signature": row.dedup_signature,
            "classification": row.classification,
            "category": row.category,
            "title": row.title,
            "severity": row.severity,
            "risk_score": row.risk_score,
            "confidence": row.confidence,
            "detection_mode": row.detection_mode,
            "rule_ids": row.rule_ids,
            "mitre_techniques": row.mitre_techniques,
            "actor_id": row.actor_id,
            "resource_id": row.resource_id,
            "tenant_id": row.tenant_id,
            "event_ids": row.event_ids,
            "explanation": row.explanation,
            "factors": row.factors,
            "status": row.status,
            "incident_id": row.incident_id,
            "is_synthetic": bool(row.is_synthetic),
            "first_seen": row.first_seen,
            "last_seen": row.last_seen,
            "occurrence_count": row.occurrence_count,
        }

    @staticmethod
    def _user_to_dict(row: UserRow) -> Dict[str, Any]:
        return {
            "id": row.id,
            "username": row.username,
            "role": row.role,
            "tenant_id": row.tenant_id,
            "is_active": bool(row.is_active),
            "created_at": row.created_at,
        }


class AsyncEventQueue:
    """Lightweight in-process asyncio queue for non-blocking security event persistence."""

    def __init__(self, store: SecurityStore, maxsize: int = 2000):
        self.store = store
        self.maxsize = maxsize
        self._queue: Optional[asyncio.Queue[SecurityEvent]] = None
        self._worker_task: Optional[asyncio.Task[None]] = None
        self.processed = 0
        self.dropped = 0

    async def start(self) -> None:
        if self._queue is None:
            self._queue = asyncio.Queue(maxsize=self.maxsize)
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._worker())

    async def stop(self) -> None:
        if self._worker_task is not None:
            await self._drain()
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None

    def enqueue_nowait(self, event: SecurityEvent) -> bool:
        if self._queue is None:
            # Fallback to direct synchronous write when loop/worker is not running
            self.store.ingest_event(event)
            self.processed += 1
            return True
        try:
            self._queue.put_nowait(event)
            return True
        except asyncio.QueueFull:
            self.dropped += 1
            logger.warning("Security event queue full — event dropped.")
            return False

    async def _drain(self) -> None:
        if self._queue is None:
            return
        while not self._queue.empty():
            ev = self._queue.get_nowait()
            try:
                self.store.ingest_event(ev)
                self.processed += 1
            finally:
                self._queue.task_done()


class BufferedEventWriter:
    """
    Lightweight bounded background thread that batches non-critical HTTP telemetry
    events into single SQLite transactions so middleware never blocks request latency.
    """

    def __init__(
        self,
        store: SecurityStore,
        batch_size: int = 50,
        flush_interval_s: float = 0.25,
        maxsize: int = 4000,
    ):
        self.store = store
        self.batch_size = batch_size
        self.flush_interval_s = flush_interval_s
        self._q: "queue.Queue[SecurityEvent]" = queue.Queue(maxsize=maxsize)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.flushed = 0
        self.dropped = 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="invexa-sec-writer", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
        self.flush()

    def enqueue(self, event: SecurityEvent) -> bool:
        try:
            self._q.put_nowait(event)
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def flush(self) -> int:
        batch: List[SecurityEvent] = []
        while True:
            try:
                batch.append(self._q.get_nowait())
            except queue.Empty:
                break
        if not batch:
            return 0
        inserted, _ = self.store.ingest_batch(batch)
        self.flushed += len(inserted)
        return len(inserted)

    def _loop(self) -> None:
        while not self._stop.is_set():
            batch: List[SecurityEvent] = []
            deadline = time.monotonic() + self.flush_interval_s
            while len(batch) < self.batch_size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    batch.append(self._q.get(timeout=min(remaining, 0.1)))
                except queue.Empty:
                    if self._stop.is_set():
                        break
            if batch:
                try:
                    inserted, _ = self.store.ingest_batch(batch)
                    self.flushed += len(inserted)
                except Exception as exc:
                    logger.warning(f"Buffered security event batch flush failed: {exc}")

    async def _worker(self) -> None:
        assert self._queue is not None
        while True:
            ev = await self._queue.get()
            try:
                self.store.ingest_event(ev)
                self.processed += 1
            except Exception as exc:
                logger.error(f"Async security event persistence failed: {exc}")
            finally:
                self._queue.task_done()


class BufferedEventWriter:
    """
    Lightweight bounded background thread that batches non-critical HTTP telemetry
    events into single SQLite transactions so middleware never blocks request latency.
    """

    def __init__(
        self,
        store: SecurityStore,
        batch_size: int = 50,
        flush_interval_s: float = 0.25,
        maxsize: int = 4000,
    ):
        self.store = store
        self.batch_size = batch_size
        self.flush_interval_s = flush_interval_s
        self._q: "queue.Queue[SecurityEvent]" = queue.Queue(maxsize=maxsize)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.flushed = 0
        self.dropped = 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="invexa-sec-writer", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
        self.flush()

    def enqueue(self, event: SecurityEvent) -> bool:
        try:
            self._q.put_nowait(event)
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def flush(self) -> int:
        batch: List[SecurityEvent] = []
        while True:
            try:
                batch.append(self._q.get_nowait())
            except queue.Empty:
                break
        if not batch:
            return 0
        inserted, _ = self.store.ingest_batch(batch)
        self.flushed += len(inserted)
        return len(inserted)

    def _loop(self) -> None:
        while not self._stop.is_set():
            batch: List[SecurityEvent] = []
            deadline = time.monotonic() + self.flush_interval_s
            while len(batch) < self.batch_size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    batch.append(self._q.get(timeout=min(remaining, 0.1)))
                except queue.Empty:
                    if self._stop.is_set():
                        break
            if batch:
                try:
                    inserted, _ = self.store.ingest_batch(batch)
                    self.flushed += len(inserted)
                except Exception as exc:
                    logger.warning(f"Buffered security event batch flush failed: {exc}")
