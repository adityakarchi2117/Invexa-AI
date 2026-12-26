"""
Incident Management & Lifecycle Service.

Supported states & transitions:
  new            -> triaged | investigating | false_positive
  triaged        -> investigating | resolved | false_positive
  investigating  -> resolved | false_positive | triaged
  resolved       -> closed | investigating
  false_positive -> closed | investigating
  closed         -> (terminal)

Guarantees:
  - Full audit history on every create/transition/note/severity/assignment change
  - Secret redaction before exporting JSON/CSV reports
  - Evidence & alert association
"""

from __future__ import annotations

import csv
import io
import json
import uuid
from typing import Any, Dict, List, Optional, Set

from backend.security.event_schema import sanitize_metadata, sanitize_string, utc_now_iso
from backend.security.event_store import IncidentRow, SecurityStore
from backend.security.rate_limiter import sanitize_csv_cell

VALID_STATUSES: Set[str] = {"new", "triaged", "investigating", "resolved", "false_positive", "closed"}
VALID_SEVERITIES: Set[str] = {"info", "low", "medium", "high", "critical"}

ALLOWED_TRANSITIONS: Dict[str, Set[str]] = {
    "new": {"triaged", "investigating", "false_positive"},
    "triaged": {"investigating", "resolved", "false_positive"},
    "investigating": {"resolved", "false_positive", "triaged"},
    "resolved": {"closed", "investigating"},
    "false_positive": {"closed", "investigating"},
    "closed": set(),
}


class IncidentManager:
    """Manages SOC incident lifecycle over `SecurityStore`."""

    def __init__(self, store: SecurityStore):
        self.store = store

    def create_incident(
        self,
        title: str,
        category: str,
        severity: str = "medium",
        classification: str = "cyber_incident",
        alert_ids: Optional[List[str]] = None,
        evidence_event_ids: Optional[List[str]] = None,
        recommendations: Optional[List[str]] = None,
        summary: str = "",
        actor_id: str = "system",
        tenant_id: str = "default",
        is_synthetic: bool = False,
    ) -> Dict[str, Any]:
        sev = severity.lower() if severity.lower() in VALID_SEVERITIES else "medium"
        now = utc_now_iso()
        inc_id = f"INC-{uuid.uuid4().hex[:8].upper()}"
        timeline_entry = {
            "timestamp": now,
            "actor_id": actor_id,
            "event": "created",
            "details": f"Incident created with severity={sev}, status=new",
        }
        with self.store._write_lock:
            with self.store.get_session() as session:
                row = IncidentRow(
                    incident_id=inc_id,
                    title=sanitize_string(title, max_len=250),
                    classification=classification,
                    category=category,
                    severity=sev,
                    status="new",
                    tenant_id=tenant_id,
                    alert_ids=list(alert_ids or []),
                    evidence_event_ids=list(evidence_event_ids or []),
                    notes=[],
                    recommendations=list(recommendations or []),
                    timeline=[timeline_entry],
                    summary=sanitize_string(summary, max_len=1500),
                    is_synthetic=is_synthetic,
                    created_at=now,
                    updated_at=now,
                )
                session.add(row)
                session.commit()
                session.refresh(row)
                out = self._to_dict(row)

        for aid in alert_ids or []:
            self.store.link_alert_to_incident(aid, inc_id)

        self.store.add_audit(
            actor_id=actor_id,
            action="incident_created",
            target_type="incident",
            target_id=inc_id,
            tenant_id=tenant_id,
            details={"severity": sev, "category": category, "alerts": len(alert_ids or [])},
        )
        return out

    def get_incident(self, incident_id: str) -> Optional[Dict[str, Any]]:
        with self.store.get_session() as session:
            row = session.query(IncidentRow).filter(IncidentRow.incident_id == incident_id).first()
            return self._to_dict(row) if row else None

    def list_incidents(
        self,
        status: Optional[str] = None,
        severity: Optional[str] = None,
        classification: Optional[str] = None,
        tenant_id: Optional[str] = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        with self.store.get_session() as session:
            q = session.query(IncidentRow)
            if status:
                q = q.filter(IncidentRow.status == status)
            if severity:
                q = q.filter(IncidentRow.severity == severity.lower())
            if classification:
                q = q.filter(IncidentRow.classification == classification)
            if tenant_id:
                q = q.filter(IncidentRow.tenant_id == tenant_id)
            rows = q.order_by(IncidentRow.updated_at.desc()).limit(limit).all()
            return [self._to_dict(r) for r in rows]

    def transition_status(
        self,
        incident_id: str,
        new_status: str,
        actor_id: str,
        reason: str = "",
    ) -> Dict[str, Any]:
        if new_status not in VALID_STATUSES:
            raise ValueError(f"Invalid status '{new_status}'. Allowed: {sorted(VALID_STATUSES)}")
        now = utc_now_iso()
        with self.store._write_lock:
            with self.store.get_session() as session:
                row = session.query(IncidentRow).filter(IncidentRow.incident_id == incident_id).first()
                if not row:
                    raise LookupError(f"Incident '{incident_id}' not found.")
                if new_status == row.status:
                    return self._to_dict(row)
                allowed = ALLOWED_TRANSITIONS.get(row.status, set())
                if new_status not in allowed:
                    raise ValueError(
                        f"Illegal transition '{row.status}' -> '{new_status}'. Allowed: {sorted(allowed)}"
                    )
                old_status = row.status
                row.status = new_status
                row.updated_at = now
                tl = list(row.timeline or [])
                tl.append({
                    "timestamp": now,
                    "actor_id": actor_id,
                    "event": "status_changed",
                    "details": f"{old_status} -> {new_status}" + (f": {sanitize_string(reason, 200)}" if reason else ""),
                })
                row.timeline = tl
                session.commit()
                session.refresh(row)
                out = self._to_dict(row)

        self.store.add_audit(
            actor_id=actor_id,
            action="incident_status_transition",
            target_type="incident",
            target_id=incident_id,
            tenant_id=out["tenant_id"],
            details={"from": old_status, "to": new_status, "reason": sanitize_string(reason, 200)},
        )
        return out

    def update_incident(
        self,
        incident_id: str,
        actor_id: str,
        severity: Optional[str] = None,
        assignee: Optional[str] = None,
        note: Optional[str] = None,
        add_alert_ids: Optional[List[str]] = None,
        add_evidence_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        changes: Dict[str, Any] = {}
        with self.store._write_lock:
            with self.store.get_session() as session:
                row = session.query(IncidentRow).filter(IncidentRow.incident_id == incident_id).first()
                if not row:
                    raise LookupError(f"Incident '{incident_id}' not found.")
                tl = list(row.timeline or [])

                if severity is not None:
                    sev = severity.lower()
                    if sev not in VALID_SEVERITIES:
                        raise ValueError(f"Invalid severity '{severity}'.")
                    old_sev = row.severity
                    row.severity = sev
                    changes["severity"] = {"from": old_sev, "to": sev}
                    tl.append({"timestamp": now, "actor_id": actor_id, "event": "severity_changed", "details": f"{old_sev} -> {sev}"})

                if assignee is not None:
                    row.assignee = sanitize_string(assignee, 120)
                    changes["assignee"] = row.assignee
                    tl.append({"timestamp": now, "actor_id": actor_id, "event": "assigned", "details": f"Assigned to {row.assignee}"})

                if note:
                    notes = list(row.notes or [])
                    safe_note = sanitize_string(note, 1000)
                    notes.append({"timestamp": now, "actor_id": actor_id, "text": safe_note})
                    row.notes = notes
                    changes["note_added"] = True
                    tl.append({"timestamp": now, "actor_id": actor_id, "event": "note_added", "details": safe_note[:120]})

                if add_alert_ids:
                    row.alert_ids = sorted(set((row.alert_ids or []) + list(add_alert_ids)))
                    changes["added_alerts"] = list(add_alert_ids)

                if add_evidence_ids:
                    row.evidence_event_ids = sorted(set((row.evidence_event_ids or []) + list(add_evidence_ids)))
                    changes["added_evidence"] = list(add_evidence_ids)

                row.timeline = tl
                row.updated_at = now
                session.commit()
                session.refresh(row)
                out = self._to_dict(row)

        if add_alert_ids:
            for aid in add_alert_ids:
                self.store.link_alert_to_incident(aid, incident_id)

        self.store.add_audit(
            actor_id=actor_id,
            action="incident_updated",
            target_type="incident",
            target_id=incident_id,
            tenant_id=out["tenant_id"],
            details=changes,
        )
        return out

    def export_report(self, incident_id: str, fmt: str = "json") -> str:
        """Export a secret-redacted incident report as JSON or CSV."""
        inc = self.get_incident(incident_id)
        if not inc:
            raise LookupError(f"Incident '{incident_id}' not found.")
        redacted = sanitize_metadata(inc)
        if fmt == "csv":
            buf = io.StringIO()
            fields = [
                "incident_id", "title", "classification", "category", "severity",
                "status", "assignee", "alert_count", "evidence_count", "created_at", "updated_at",
            ]
            writer = csv.DictWriter(buf, fieldnames=fields)
            writer.writeheader()
            writer.writerow({
                "incident_id": sanitize_csv_cell(redacted["incident_id"]),
                "title": sanitize_csv_cell(redacted["title"]),
                "classification": sanitize_csv_cell(redacted["classification"]),
                "category": sanitize_csv_cell(redacted["category"]),
                "severity": sanitize_csv_cell(redacted["severity"]),
                "status": sanitize_csv_cell(redacted["status"]),
                "assignee": sanitize_csv_cell(redacted.get("assignee") or ""),
                "alert_count": len(redacted.get("alert_ids") or []),
                "evidence_count": len(redacted.get("evidence_event_ids") or []),
                "created_at": redacted["created_at"],
                "updated_at": redacted["updated_at"],
            })
            return buf.getvalue()
        return json.dumps(redacted, indent=2)

    @staticmethod
    def _to_dict(row: IncidentRow) -> Dict[str, Any]:
        return {
            "incident_id": row.incident_id,
            "title": row.title,
            "classification": row.classification,
            "category": row.category,
            "severity": row.severity,
            "status": row.status,
            "assignee": row.assignee,
            "tenant_id": row.tenant_id,
            "alert_ids": row.alert_ids,
            "evidence_event_ids": row.evidence_event_ids,
            "notes": row.notes,
            "recommendations": row.recommendations,
            "timeline": row.timeline,
            "summary": row.summary,
            "is_synthetic": bool(row.is_synthetic),
            "created_at": row.created_at,
            "updated_at": row.updated_at,
        }
