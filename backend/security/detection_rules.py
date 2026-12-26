"""
Rule-Based Security Threat Detection Engine.

Covers 9 concrete application & AI threat rules (distinct from financial fraud):
  RULE-AUTH-001  Repeated authentication failures (brute force / credential stuffing)
  RULE-AUTH-002  Abnormal authentication activity (impossible jump / off-hours admin login / new IP burst)
  RULE-AUTHZ-001 Repeated unauthorized resource access (403 / RBAC violations / cross-tenant probing)
  RULE-API-001   Excessive API request volume (DoS / scraping burst)
  RULE-DOC-001   Suspicious document download burst
  RULE-EXP-001   Unusual bulk invoice export
  RULE-UPL-001   Invalid or suspicious file upload (magic-byte mismatch, path traversal, active PDF)
  RULE-ADM-001   Abnormal administrative action (bulk delete, role escalation, off-hours wipe)
  RULE-AI-001    OCR / log prompt-injection attempt

MITRE ATT&CK mappings are applied ONLY where a defensible technical relationship exists.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional


RULE_CATALOG: List[Dict[str, Any]] = [
    {
        "rule_id": "RULE-AUTH-001",
        "title": "Repeated Authentication Failures",
        "category": "brute_force_auth",
        "classification": "cyber_incident",
        "severity": "high",
        "mitre_techniques": ["T1110"],  # Brute Force
        "mitre_rationale": "Multiple consecutive failed logins from same actor or IP inside short window.",
        "threshold": 5,
        "window_seconds": 300,
    },
    {
        "rule_id": "RULE-AUTH-002",
        "title": "Abnormal Authentication Activity",
        "category": "anomalous_auth",
        "classification": "cyber_incident",
        "severity": "medium",
        "mitre_techniques": ["T1078"],  # Valid Accounts (suspicious login context)
        "mitre_rationale": "Successful login after repeated failures or from multiple distinct IPs rapidly.",
        "threshold": 3,
        "window_seconds": 600,
    },
    {
        "rule_id": "RULE-AUTHZ-001",
        "title": "Unauthorized Resource Access Pattern",
        "category": "unauthorized_access",
        "classification": "cyber_incident",
        "severity": "high",
        "mitre_techniques": ["T1078", "T1087"],  # Only when probing multiple resources/tenants
        "mitre_rationale": "Repeated authorization denials across protected resources or tenant boundaries.",
        "threshold": 3,
        "window_seconds": 300,
    },
    {
        "rule_id": "RULE-API-001",
        "title": "Excessive API Request Volume",
        "category": "api_abuse",
        "classification": "cyber_incident",
        "severity": "medium",
        "mitre_techniques": ["T1498"],  # Network/Application DoS indicator (rate burst)
        "mitre_rationale": "Request rate far above interactive baseline from a single actor or IP.",
        "threshold": 40,
        "window_seconds": 60,
    },
    {
        "rule_id": "RULE-DOC-001",
        "title": "Suspicious Document Download Burst",
        "category": "data_exfiltration_risk",
        "classification": "cyber_incident",
        "severity": "high",
        "mitre_techniques": ["T1005", "T1213"],  # Data from Local System / Information Repositories
        "mitre_rationale": "High volume of invoice document downloads in a short window.",
        "threshold": 10,
        "window_seconds": 300,
    },
    {
        "rule_id": "RULE-EXP-001",
        "title": "Unusual Bulk Invoice Export",
        "category": "data_exfiltration_risk",
        "classification": "cyber_incident",
        "severity": "medium",
        "mitre_techniques": ["T1213"],  # Data from Information Repositories
        "mitre_rationale": "Repeated or large invoice dataset exports outside routine pattern.",
        "threshold": 3,
        "window_seconds": 600,
    },
    {
        "rule_id": "RULE-UPL-001",
        "title": "Invalid or Suspicious File Upload",
        "category": "malicious_upload",
        "classification": "cyber_incident",
        "severity": "high",
        "mitre_techniques": ["T1190"],  # Exploit Public-Facing Application (traversal / spoofed upload)
        "mitre_rationale": "Rejected upload due to magic-byte spoofing, path traversal, or active PDF script.",
        "threshold": 1,
        "window_seconds": 300,
    },
    {
        "rule_id": "RULE-ADM-001",
        "title": "Abnormal Administrative Action",
        "category": "privileged_action",
        "classification": "cyber_incident",
        "severity": "high",
        "mitre_techniques": ["T1485"],  # Data Destruction (for bulk clear) / privileged ops
        "mitre_rationale": "Destructive admin action (clear-all DB/index, role change, or burst deletes).",
        "threshold": 1,
        "window_seconds": 300,
    },
    {
        "rule_id": "RULE-AI-001",
        "title": "OCR / Log Prompt-Injection Attempt",
        "category": "prompt_injection",
        "classification": "cyber_incident",
        "severity": "high",
        "mitre_techniques": [],  # ATLAS AML.T0051 — intentionally NOT forced into Enterprise ATT&CK
        "mitre_rationale": "No direct classic Enterprise ATT&CK technique; tracked as OWASP LLM01 / ATLAS AML.T0051.",
        "threshold": 1,
        "window_seconds": 300,
    },
]

RULES_BY_ID: Dict[str, Dict[str, Any]] = {r["rule_id"]: r for r in RULE_CATALOG}


def _parse_ts(ts_str: str) -> datetime:
    dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _in_window(
    events: List[Dict[str, Any]],
    window_seconds: int,
    ts_map: Optional[Dict[str, datetime]] = None,
) -> List[List[Dict[str, Any]]]:
    """Group sorted events into sliding burst clusters spanning at most `window_seconds`."""
    if not events:
        return []
    get_ts = (lambda e: ts_map[e["event_id"]]) if ts_map is not None else (lambda e: _parse_ts(e["timestamp"]))
    ordered = sorted(events, key=get_ts)
    clusters: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = [ordered[0]]
    start_ts = get_ts(ordered[0])
    for ev in ordered[1:]:
        ev_ts = get_ts(ev)
        if (ev_ts - start_ts).total_seconds() <= window_seconds:
            cur.append(ev)
        else:
            clusters.append(cur)
            cur = [ev]
            start_ts = ev_ts
    clusters.append(cur)
    return clusters


def _make_finding(
    rule: Dict[str, Any],
    events: List[Dict[str, Any]],
    actor_id: Optional[str],
    explanation: str,
    score_override: Optional[float] = None,
    confidence: float = 0.85,
) -> Dict[str, Any]:
    ordered = sorted(events, key=lambda e: _parse_ts(e["timestamp"]))
    resource = ordered[-1].get("resource_id")
    tenant = ordered[-1].get("tenant_id", "default")
    is_syn = any(bool(e.get("is_synthetic", False)) for e in ordered)
    sev_score = {"info": 0.1, "low": 0.3, "medium": 0.55, "high": 0.78, "critical": 0.95}
    base_score = sev_score.get(rule["severity"], 0.5)
    return {
        "rule_id": rule["rule_id"],
        "title": rule["title"],
        "classification": rule["classification"],
        "category": rule["category"],
        "severity": rule["severity"],
        "risk_score": round(score_override if score_override is not None else base_score, 3),
        "confidence": round(confidence, 3),
        "detection_mode": "rule",
        "mitre_techniques": list(rule["mitre_techniques"]),
        "actor_id": actor_id or "unknown",
        "resource_id": resource,
        "tenant_id": tenant,
        "event_ids": [e["event_id"] for e in ordered],
        "first_seen": ordered[0]["timestamp"],
        "last_seen": ordered[-1]["timestamp"],
        "explanation": explanation,
        "is_synthetic": is_syn,
        "factors": {
            "rule_id": rule["rule_id"],
            "event_count": len(ordered),
            "threshold": rule["threshold"],
            "window_seconds": rule["window_seconds"],
        },
    }


def evaluate_rules(
    events: List[Dict[str, Any]],
    thresholds: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    """
    Evaluate all 9 deterministic security rules against a list of normalized events.

    Returns a list of cyber-threat findings (distinct from financial fraud results).
    """
    if not events:
        return []
    thr = {r["rule_id"]: r["threshold"] for r in RULE_CATALOG}
    if thresholds:
        thr.update(thresholds)

    findings: List[Dict[str, Any]] = []
    by_actor_type: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    by_ip_type: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    auth_by_actor: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    ts_map: Dict[str, datetime] = {}

    for ev in events:
        eid = ev["event_id"]
        ts_map[eid] = _parse_ts(ev["timestamp"])
        actor = ev.get("actor_id") or "anonymous"
        ip = ev.get("source_ip") or "unknown"
        et = ev.get("event_type", "")
        by_actor_type[(actor, et)].append(ev)
        by_ip_type[(ip, et)].append(ev)
        if et in ("auth.failure", "auth.success"):
            auth_by_actor[actor].append(ev)

    # RULE-AUTH-001: Repeated auth failures (actor or IP)
    r_auth1 = RULES_BY_ID["RULE-AUTH-001"]
    seen_auth_keys = set()
    for group_map, label in ((by_actor_type, "actor"), (by_ip_type, "source_ip")):
        for (key, et), evs in group_map.items():
            if et != "auth.failure" or (label == "source_ip" and key == "unknown"):
                continue
            for cluster in _in_window(evs, r_auth1["window_seconds"], ts_map):
                if len(cluster) >= thr["RULE-AUTH-001"]:
                    sig = tuple(sorted(e["event_id"] for e in cluster))
                    if sig in seen_auth_keys:
                        continue
                    seen_auth_keys.add(sig)
                    score = min(0.95, 0.65 + 0.05 * (len(cluster) - thr["RULE-AUTH-001"]))
                    findings.append(_make_finding(
                        r_auth1, cluster, cluster[-1].get("actor_id"),
                        f"{len(cluster)} failed logins for {label}='{key}' within {r_auth1['window_seconds']}s.",
                        score_override=score,
                        confidence=0.92,
                    ))

    # RULE-AUTH-002: O(N) per-actor auth sequence check (replaces previous O(actors * events) scan)
    r_auth2 = RULES_BY_ID["RULE-AUTH-002"]
    for actor, raw_auth_evs in auth_by_actor.items():
        if len(raw_auth_evs) < 2:
            continue
        auth_evs = sorted(raw_auth_evs, key=lambda e: ts_map[e["event_id"]])
        recent_fails: List[Dict[str, Any]] = []
        distinct_ips: Dict[str, Dict[str, Any]] = {}
        for ev in auth_evs:
            ev_ts = ts_map[ev["event_id"]]
            recent_fails = [f for f in recent_fails if (ev_ts - ts_map[f["event_id"]]).total_seconds() <= r_auth2["window_seconds"]]
            distinct_ips = {ip: e for ip, e in distinct_ips.items() if (ev_ts - ts_map[e["event_id"]]).total_seconds() <= r_auth2["window_seconds"]}
            if ev.get("event_type") == "auth.failure":
                recent_fails.append(ev)
            else:
                ip = ev.get("source_ip")
                if ip:
                    distinct_ips[ip] = ev
                if len(recent_fails) >= thr["RULE-AUTH-002"]:
                    findings.append(_make_finding(
                        r_auth2, recent_fails + [ev], actor,
                        f"Successful login for '{actor}' after {len(recent_fails)} recent failures (possible credential stuffing / brute-force success).",
                        score_override=0.72,
                        confidence=0.84,
                    ))
                    recent_fails = []
                elif len(distinct_ips) >= 3:
                    findings.append(_make_finding(
                        r_auth2, list(distinct_ips.values()), actor,
                        f"Actor '{actor}' authenticated from {len(distinct_ips)} distinct IPs within {r_auth2['window_seconds']}s.",
                        score_override=0.60,
                        confidence=0.72,
                    ))
                    distinct_ips = {}

    # RULE-AUTHZ-001: Unauthorized access / RBAC / tenant probing
    r_authz = RULES_BY_ID["RULE-AUTHZ-001"]
    for (actor, et), evs in by_actor_type.items():
        if et != "authz.denied":
            continue
        for cluster in _in_window(evs, r_authz["window_seconds"]):
            if len(cluster) >= thr["RULE-AUTHZ-001"]:
                resources = sorted({str(e.get("resource_id")) for e in cluster if e.get("resource_id")})
                findings.append(_make_finding(
                    r_authz, cluster, actor,
                    f"{len(cluster)} authorization denials for '{actor}' targeting {len(resources)} resource(s).",
                    score_override=min(0.92, 0.68 + 0.05 * len(resources)),
                    confidence=0.88,
                ))

    # RULE-API-001: Excessive API request burst
    r_api = RULES_BY_ID["RULE-API-001"]
    for (actor, et), evs in by_actor_type.items():
        if et != "api.request":
            continue
        for cluster in _in_window(evs, r_api["window_seconds"]):
            if len(cluster) >= thr["RULE-API-001"]:
                findings.append(_make_finding(
                    r_api, cluster, actor,
                    f"Burst of {len(cluster)} API requests from '{actor}' in {r_api['window_seconds']}s.",
                    score_override=min(0.85, 0.50 + 0.005 * len(cluster)),
                    confidence=0.78,
                ))

    # RULE-DOC-001: Suspicious document download burst
    r_doc = RULES_BY_ID["RULE-DOC-001"]
    for (actor, et), evs in by_actor_type.items():
        if et != "document.download":
            continue
        for cluster in _in_window(evs, r_doc["window_seconds"]):
            if len(cluster) >= thr["RULE-DOC-001"]:
                findings.append(_make_finding(
                    r_doc, cluster, actor,
                    f"{len(cluster)} document downloads by '{actor}' in {r_doc['window_seconds']}s.",
                    score_override=min(0.90, 0.65 + 0.02 * len(cluster)),
                    confidence=0.82,
                ))

    # RULE-EXP-001: Unusual bulk invoice export
    r_exp = RULES_BY_ID["RULE-EXP-001"]
    for (actor, et), evs in by_actor_type.items():
        if et != "invoice.export":
            continue
        for cluster in _in_window(evs, r_exp["window_seconds"]):
            large_single = any(int((e.get("metadata") or {}).get("row_count", 0)) >= 100 for e in cluster)
            if len(cluster) >= thr["RULE-EXP-001"] or large_single:
                findings.append(_make_finding(
                    r_exp, cluster, actor,
                    f"{len(cluster)} invoice export(s) by '{actor}' (large_single={large_single}).",
                    score_override=0.65 if large_single else 0.55,
                    confidence=0.76,
                ))

    # RULE-UPL-001: Invalid or suspicious file uploads
    r_upl = RULES_BY_ID["RULE-UPL-001"]
    suspicious_reasons = {"path_traversal_detected", "magic_byte_mismatch", "suspicious_pdf_active_content"}
    for ev in events:
        if ev.get("event_type") == "document.upload_rejected":
            reason = str((ev.get("metadata") or {}).get("reason", ""))
            is_severe = any(sr in reason for sr in suspicious_reasons)
            findings.append(_make_finding(
                r_upl, [ev], ev.get("actor_id"),
                f"Rejected suspicious upload '{ev.get('resource_id')}' — reason: {reason or 'validation_failed'}.",
                score_override=0.82 if is_severe else 0.45,
                confidence=0.90 if is_severe else 0.70,
            ))

    # RULE-ADM-001: Abnormal administrative action (clear-all, role escalation, delete bursts)
    r_adm = RULES_BY_ID["RULE-ADM-001"]
    for ev in events:
        et = ev.get("event_type")
        meta = ev.get("metadata") or {}
        if et == "admin.action":
            action = str(meta.get("action", "")).lower()
            if action in {"clear_all_data", "role_escalation", "disable_auth", "bulk_delete", "policy_override"} or meta.get("off_hours"):
                findings.append(_make_finding(
                    r_adm, [ev], ev.get("actor_id"),
                    f"Abnormal admin action '{action or 'privileged_op'}' on '{ev.get('resource_id')}'.",
                    score_override=0.85 if action in {"clear_all_data", "disable_auth", "role_escalation"} else 0.62,
                    confidence=0.88,
                ))
    for (actor, et), evs in by_actor_type.items():
        if et != "db.delete":
            continue
        for cluster in _in_window(evs, r_adm["window_seconds"]):
            if len(cluster) >= 5:
                findings.append(_make_finding(
                    r_adm, cluster, actor,
                    f"Burst of {len(cluster)} DB deletions by '{actor}' in {r_adm['window_seconds']}s.",
                    score_override=0.78,
                    confidence=0.83,
                ))

    # RULE-AI-001: Prompt-injection attempts detected by RAG Security Gateway
    r_ai = RULES_BY_ID["RULE-AI-001"]
    for ev in events:
        if ev.get("event_type") == "ai.prompt_injection":
            patterns = (ev.get("metadata") or {}).get("patterns", [])
            findings.append(_make_finding(
                r_ai, [ev], ev.get("actor_id"),
                f"Prompt-injection detected in '{ev.get('resource_id')}' (patterns={patterns}).",
                score_override=min(0.95, 0.72 + 0.05 * len(patterns)),
                confidence=0.90,
            ))

    return findings
