"""
Hybrid Event Correlation Engine.

Combines:
  - Deterministic rule findings (`detection_rules.evaluate_rules`)
  - ML behavioral anomalies (`BehavioralMLDetector.score_actors`)
  - Financial fraud signals (kept explicitly classified as `financial_fraud`,
    NEVER conflated with `cyber_incident`!)

Features:
  - Configurable sliding correlation window (default 600s)
  - Alert deduplication via stable `dedup_signature`
  - Contextual risk boost when multiple independent signals hit the same actor
  - Clear human-readable factor explanations
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from backend.security.detection_rules import evaluate_rules
from backend.security.event_schema import SEVERITY_ORDER, max_severity
from backend.security.ml_detector import BehavioralMLDetector


def _parse_ts(ts_str: str) -> datetime:
    dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _dedup_sig(classification: str, category: str, actor_id: str, tenant_id: str) -> str:
    raw = f"{classification}|{category}|{actor_id}|{tenant_id}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _score_to_severity(score: float) -> str:
    if score >= 0.85:
        return "critical"
    if score >= 0.68:
        return "high"
    if score >= 0.45:
        return "medium"
    if score >= 0.25:
        return "low"
    return "info"


class CorrelationEngine:
    """Orchestrates rule-only, ML-only, hybrid, and correlated detection modes."""

    def __init__(
        self,
        ml_detector: Optional[BehavioralMLDetector] = None,
        correlation_window_seconds: int = 600,
    ):
        self.ml_detector = ml_detector
        self.correlation_window_seconds = correlation_window_seconds

    def detect(
        self,
        events: List[Dict[str, Any]],
        mode: str = "hybrid_correlated",
        ml_threshold: float = 0.55,
    ) -> List[Dict[str, Any]]:
        """
        Run threat detection in one of 4 modes (used directly in Phase 10 benchmarks!):
          - `rule_only`
          - `ml_only`
          - `hybrid` (union of rule + ML, ungrouped)
          - `hybrid_correlated` (grouped by actor within time window, multi-signal boost, dedup)
        """
        if mode not in ("rule_only", "ml_only", "hybrid", "hybrid_correlated"):
            raise ValueError(f"Unsupported detection mode: {mode}")

        rule_findings = evaluate_rules(events) if mode in ("rule_only", "hybrid", "hybrid_correlated") else []
        ml_findings = (
            self.ml_detector.score_actors(events, score_threshold=ml_threshold)
            if self.ml_detector is not None and mode in ("ml_only", "hybrid", "hybrid_correlated")
            else []
        )

        # Convert financial fraud events into SEPARATE `financial_fraud` alerts
        fraud_findings = self._extract_fraud_alerts(events) if mode in ("rule_only", "hybrid", "hybrid_correlated") else []

        raw_alerts = rule_findings + ml_findings + fraud_findings

        if mode != "hybrid_correlated":
            for a in raw_alerts:
                a["dedup_signature"] = _dedup_sig(
                    a["classification"], a["category"], a.get("actor_id", "unknown"), a.get("tenant_id", "default")
                )
            return raw_alerts

        return self._correlate(raw_alerts)

    @staticmethod
    def _extract_fraud_alerts(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Keep financial fraud explicitly classified as `financial_fraud`."""
        out: List[Dict[str, Any]] = []
        for ev in events:
            if ev.get("event_type") not in ("invoice.fraud_flag", "transaction.suspicious"):
                continue
            meta = ev.get("metadata") or {}
            score = float(meta.get("fraud_score", 0.5))
            flags = meta.get("flags", [])
            out.append({
                "rule_id": "FRAUD-ENGINE-001",
                "title": f"Financial Fraud Alert on {ev.get('resource_id') or 'Invoice'}",
                "classification": "financial_fraud",
                "category": "invoice_fraud",
                "severity": _score_to_severity(score),
                "risk_score": round(min(1.0, max(0.0, score)), 3),
                "confidence": round(min(0.95, 0.5 + 0.4 * score), 3),
                "detection_mode": "rule",
                "mitre_techniques": [],  # Financial fraud is NOT mapped to cyber ATT&CK
                "actor_id": ev.get("actor_id") or "unknown",
                "resource_id": ev.get("resource_id"),
                "tenant_id": ev.get("tenant_id", "default"),
                "event_ids": [ev["event_id"]],
                "first_seen": ev["timestamp"],
                "last_seen": ev["timestamp"],
                "explanation": f"Invoice fraud engine flagged score={score:.3f}, flags={flags}.",
                "is_synthetic": bool(ev.get("is_synthetic", False)),
                "factors": {"fraud_score": score, "flags": flags},
            })
        return out

    def _correlate(self, findings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Group alerts sharing `(classification, actor_id, tenant_id)` within
        `correlation_window_seconds`. Boosts risk score when independent rule + ML
        signals agree; deduplicates duplicate rule firings.
        """
        if not findings:
            return []

        groups: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
        for f in findings:
            key = (f["classification"], f.get("actor_id") or "unknown", f.get("tenant_id", "default"))
            groups[key].append(f)

        correlated: List[Dict[str, Any]] = []
        for (classification, actor_id, tenant_id), items in groups.items():
            ordered = sorted(items, key=lambda x: _parse_ts(x["first_seen"]))
            windows: List[List[Dict[str, Any]]] = []
            cur = [ordered[0]]
            win_start = _parse_ts(ordered[0]["first_seen"])
            for it in ordered[1:]:
                if (_parse_ts(it["first_seen"]) - win_start).total_seconds() <= self.correlation_window_seconds:
                    cur.append(it)
                else:
                    windows.append(cur)
                    cur = [it]
                    win_start = _parse_ts(it["first_seen"])
            windows.append(cur)

            for win in windows:
                unique_rules = sorted({r for x in win for r in ([x["rule_id"]] if x.get("rule_id") else x.get("rule_ids", []))})
                modes = {x["detection_mode"] for x in win}
                categories = sorted({x["category"] for x in win})
                mitre = sorted({t for x in win for t in x.get("mitre_techniques", [])})
                event_ids = sorted({eid for x in win for eid in x.get("event_ids", [])})
                base_max = max(float(x["risk_score"]) for x in win)
                # Contextual correlation boost: distinct rules/signals increase confidence & risk
                multi_rule_bonus = min(0.18, 0.06 * max(0, len(unique_rules) - 1))
                hybrid_bonus = 0.08 if ("rule" in modes and "ml" in modes) else 0.0
                risk_score = round(min(1.0, base_max + multi_rule_bonus + hybrid_bonus), 3)
                conf = round(min(0.98, max(float(x["confidence"]) for x in win) + (0.07 if hybrid_bonus else 0.0)), 3)

                primary_cat = "multi_stage_threat" if len(categories) > 1 and classification == "cyber_incident" else categories[0]
                severity = max_severity([_score_to_severity(risk_score), *(x["severity"] for x in win)])
                if len(unique_rules) >= 2 and "rule" in modes and "ml" in modes and risk_score >= 0.80:
                    severity = "critical"

                explanations = [x["explanation"] for x in win]
                title = (
                    f"Correlated {primary_cat.replace('_', ' ').title()} ({len(unique_rules)} signals) — {actor_id}"
                    if len(win) > 1
                    else win[0]["title"]
                )
                correlated.append({
                    "classification": classification,
                    "category": primary_cat,
                    "title": title,
                    "severity": severity,
                    "risk_score": risk_score,
                    "confidence": conf,
                    "detection_mode": "correlated" if len(win) > 1 else win[0]["detection_mode"],
                    "rule_ids": unique_rules,
                    "mitre_techniques": mitre,
                    "actor_id": actor_id,
                    "resource_id": win[-1].get("resource_id"),
                    "tenant_id": tenant_id,
                    "event_ids": event_ids[:200],
                    "first_seen": ordered[0]["first_seen"],
                    "last_seen": max(win, key=lambda x: _parse_ts(x["last_seen"]))["last_seen"],
                    "occurrence_count": len(win),
                    "dedup_signature": _dedup_sig(classification, primary_cat, actor_id, tenant_id),
                    "explanation": " | ".join(dict.fromkeys(explanations))[:1000],
                    "factors": {
                        "correlated_categories": categories,
                        "signals": unique_rules,
                        "hybrid_agreement": bool(hybrid_bonus),
                        "base_max_score": round(base_max, 3),
                        "multi_rule_bonus": round(multi_rule_bonus, 3),
                        "hybrid_bonus": round(hybrid_bonus, 3),
                    },
                    "is_synthetic": any(bool(x.get("is_synthetic", False)) for x in win),
                })

        return correlated
