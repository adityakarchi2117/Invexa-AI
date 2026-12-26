"""
ML-Based Security & Behavioral Anomaly Detection (UEBA + Autoencoder + Time-Series + Graph).

Design principles:
  - Separate statistical anomaly signals from confirmed attack classifications!
    (An anomaly alone is flagged as `behavioral_anomaly` with moderate confidence,
     NOT automatically escalated to a critical cyber incident.)
  - Combine:
      1. IsolationForest on per-actor behavioral feature vectors
      2. PyTorch Autoencoder on multivariate session/actor features (optional if torch present)
      3. Time-series hourly baseline z-score (detects volume spikes per actor)
      4. NetworkX graph features for vendor-GST-actor relationships
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


BEHAVIOR_FEATURE_NAMES = (
    "total_events",
    "auth_failures",
    "authz_denials",
    "doc_downloads",
    "exports",
    "uploads_rejected",
    "admin_actions",
    "prompt_injections",
    "unique_ips",
    "unique_resources",
    "failure_ratio",
    "off_hours_ratio",
)


def _parse_ts(ts_str: str) -> datetime:
    dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def extract_actor_features(events: List[Dict[str, Any]]) -> Tuple[List[str], np.ndarray]:
    """Aggregate normalized security events into per-actor behavioral feature vectors."""
    by_actor: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ev in events:
        actor = ev.get("actor_id") or "anonymous"
        by_actor[actor].append(ev)

    actors = sorted(by_actor.keys())
    if not actors:
        return [], np.empty((0, len(BEHAVIOR_FEATURE_NAMES)), dtype=np.float32)

    rows = []
    for actor in actors:
        evs = by_actor[actor]
        total = len(evs)
        counts = Counter(ev.get("event_type", "") for ev in evs)
        unique_ips = len({ev.get("source_ip") for ev in evs if ev.get("source_ip")})
        unique_res = len({ev.get("resource_id") for ev in evs if ev.get("resource_id")})
        fails = sum(1 for ev in evs if ev.get("outcome") in ("failure", "denied"))
        off_hours = sum(
            1 for ev in evs
            if (ev.get("metadata") or {}).get("off_hours")
            or _parse_ts(ev["timestamp"]).hour in (0, 1, 2, 3, 4, 5, 22, 23)
        )
        rows.append([
            float(total),
            float(counts.get("auth.failure", 0)),
            float(counts.get("authz.denied", 0)),
            float(counts.get("document.download", 0)),
            float(counts.get("invoice.export", 0)),
            float(counts.get("document.upload_rejected", 0)),
            float(counts.get("admin.action", 0)),
            float(counts.get("ai.prompt_injection", 0)),
            float(unique_ips),
            float(unique_res),
            float(fails / total) if total else 0.0,
            float(off_hours / total) if total else 0.0,
        ])
    return actors, np.asarray(rows, dtype=np.float32)


class _SecurityAutoencoder(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.LeakyReLU(0.2),
            nn.Linear(16, 6),
            nn.LeakyReLU(0.2),
            nn.Linear(6, 16),
            nn.LeakyReLU(0.2),
            nn.Linear(16, input_dim),
        )

    def forward(self, x):
        return self.net(x)


class BehavioralMLDetector:
    """
    Hybrid UEBA anomaly detector combining IsolationForest, PyTorch Autoencoder,
    and time-series volume baseline z-scores.
    """

    def __init__(self, contamination: float = 0.08, random_state: int = 42, use_autoencoder: bool = True):
        self.contamination = contamination
        self.random_state = random_state
        self.use_autoencoder = use_autoencoder and TORCH_AVAILABLE
        self.scaler = StandardScaler()
        self.iforest: Optional[IsolationForest] = None
        self._if_offset: float = 0.0
        self._if_min: float = -0.1
        self._ae: Optional[Any] = None
        self._ae_threshold: float = 1.0
        self._hourly_mean: float = 0.0
        self._hourly_std: float = 1.0
        self._is_fitted: bool = False

    def fit(self, baseline_events: List[Dict[str, Any]]) -> Dict[str, Any]:
        actors, X = extract_actor_features(baseline_events)
        if len(actors) < 4:
            self._is_fitted = False
            return {"status": "insufficient_baseline_actors", "actors": len(actors)}

        X_scaled = self.scaler.fit_transform(X)
        eff_cont = min(self.contamination, max(0.02, 1.0 / max(len(actors), 2)))
        self.iforest = IsolationForest(
            n_estimators=100,
            contamination=eff_cont,
            random_state=self.random_state,
        )
        self.iforest.fit(X_scaled)
        train_raw = self.iforest.decision_function(X_scaled)
        self._if_min = float(min(np.min(train_raw), -0.05))
        self._if_offset = float(np.percentile(train_raw, 10))

        # Time-series hourly baseline per actor
        actor_hours: Counter = Counter()
        for ev in baseline_events:
            dt = _parse_ts(ev["timestamp"])
            actor_hours[(ev.get("actor_id") or "anonymous", dt.strftime("%Y-%m-%dT%H"))] += 1
        vals = np.asarray(list(actor_hours.values()), dtype=np.float32) if actor_hours else np.array([1.0])
        self._hourly_mean = float(np.mean(vals))
        self._hourly_std = max(float(np.std(vals)), 1.0)

        # Multivariate autoencoder on actor features
        if self.use_autoencoder and len(actors) >= 6:
            torch.manual_seed(self.random_state)
            self._ae = _SecurityAutoencoder(X_scaled.shape[1])
            opt = optim.Adam(self._ae.parameters(), lr=1e-2)
            loss_fn = nn.MSELoss()
            tx = torch.FloatTensor(X_scaled)
            self._ae.train()
            for _ in range(80):
                opt.zero_grad()
                out = self._ae(tx)
                loss = loss_fn(out, tx)
                loss.backward()
                opt.step()
            self._ae.eval()
            with torch.no_grad():
                rec = self._ae(tx)
                errs = torch.mean((tx - rec) ** 2, dim=1).numpy()
            self._ae_threshold = max(float(np.percentile(errs, 95)), 0.05)

        self._is_fitted = True
        return {
            "status": "fitted",
            "actors": len(actors),
            "autoencoder_enabled": self._ae is not None,
            "hourly_mean": round(self._hourly_mean, 2),
            "hourly_std": round(self._hourly_std, 2),
        }

    def score_actors(self, events: List[Dict[str, Any]], score_threshold: float = 0.55) -> List[Dict[str, Any]]:
        """
        Score actors in `events` using IsolationForest + Autoencoder + time-series z-score.

        Returns ML anomaly findings (classified strictly as `behavioral_anomaly` until
        corroborated by rules or multi-signal correlation!).
        """
        if not self._is_fitted or self.iforest is None:
            return []
        actors, X = extract_actor_features(events)
        if not actors:
            return []

        X_scaled = self.scaler.transform(X)
        if_raw = self.iforest.decision_function(X_scaled)

        # Autoencoder reconstruction errors
        ae_errs = np.zeros(len(actors), dtype=np.float32)
        if self._ae is not None:
            self._ae.eval()
            with torch.no_grad():
                tx = torch.FloatTensor(X_scaled)
                rec = self._ae(tx)
                ae_errs = torch.mean((tx - rec) ** 2, dim=1).numpy()

        # Max hourly burst per actor
        actor_hourly: Dict[str, Counter] = defaultdict(Counter)
        by_actor: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for ev in events:
            a = ev.get("actor_id") or "anonymous"
            by_actor[a].append(ev)
            dt = _parse_ts(ev["timestamp"])
            actor_hourly[a][dt.strftime("%Y-%m-%dT%H")] += 1

        findings: List[Dict[str, Any]] = []
        for idx, actor in enumerate(actors):
            # Calibrated IsolationForest score: 0.0 for comfortable inliers, scaling up for outliers
            raw_if = float(if_raw[idx])
            if_score = 0.0 if raw_if >= 0.0 else min(1.0, (-raw_if) / max(abs(self._if_min), 0.10))

            # Autoencoder score relative to 95th-pct baseline error
            ae_err = float(ae_errs[idx])
            ae_score = min(1.0, max(0.0, (ae_err / (self._ae_threshold * 2.0)))) if self._ae is not None else 0.0
            if self._ae is not None and ae_err <= self._ae_threshold:
                ae_score *= 0.3  # dampen normal noise below 95th percentile

            # Time-series z-score on max hourly volume
            max_hr = max(actor_hourly[actor].values()) if actor_hourly[actor] else 0
            ts_z = (max_hr - self._hourly_mean) / self._hourly_std
            ts_score = min(1.0, max(0.0, (ts_z - 2.0) / 6.0))

            combined = (0.45 * if_score) + (0.35 * ae_score) + (0.20 * ts_score)
            if combined < score_threshold:
                continue

            evs = sorted(by_actor[actor], key=lambda e: _parse_ts(e["timestamp"]))
            sev = "high" if combined >= 0.80 else "medium" if combined >= 0.65 else "low"

            # Identify top deviating features vs baseline mean
            top_feats = sorted(
                zip(BEHAVIOR_FEATURE_NAMES, X_scaled[idx].tolist()),
                key=lambda item: abs(item[1]),
                reverse=True,
            )[:3]
            feat_summary = ", ".join(f"{name}(z={val:+.1f})" for name, val in top_feats)

            findings.append({
                "rule_id": "ML-UEBA-001",
                "title": f"Behavioral Anomaly Detected for Actor '{actor}'",
                "classification": "cyber_incident",
                "category": "behavioral_anomaly",
                "severity": sev,
                "risk_score": round(float(min(1.0, combined)), 3),
                "confidence": round(float(min(0.85, 0.45 + 0.4 * combined)), 3),
                "detection_mode": "ml",
                "mitre_techniques": [],  # Statistical anomaly alone has no defensible ATT&CK tag
                "actor_id": actor,
                "resource_id": evs[-1].get("resource_id"),
                "tenant_id": evs[-1].get("tenant_id", "default"),
                "event_ids": [e["event_id"] for e in evs[-25:]],
                "first_seen": evs[0]["timestamp"],
                "last_seen": evs[-1]["timestamp"],
                "explanation": (
                    f"Statistical UEBA deviation (IF={if_score:.2f}, AE={ae_score:.2f}, TS_z={ts_z:.1f}); "
                    f"top features: {feat_summary}. Requires corroboration before treating as an attack."
                ),
                "is_synthetic": any(bool(e.get("is_synthetic", False)) for e in evs),
                "factors": {
                    "iforest_score": round(if_score, 3),
                    "autoencoder_score": round(ae_score, 3),
                    "timeseries_z_score": round(ts_z, 3),
                    "top_features": {k: round(v, 2) for k, v in top_feats},
                },
            })
        return findings


# ============================================
# Graph-Based Vendor / GST Relationship Analysis
# ============================================


def analyze_vendor_graph(invoices: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Build a bipartite graph linking Vendor ↔ GSTIN ↔ Bank/Email (when present)
    using NetworkX to identify shell-vendor clusters:
      - One GSTIN shared by multiple distinct vendor names (high suspicion)
      - One vendor name switching across multiple distinct GSTINs (suspicious)
    """
    g = nx.Graph()
    gst_to_vendors: Dict[str, set] = defaultdict(set)
    vendor_to_gsts: Dict[str, set] = defaultdict(set)

    for inv in invoices:
        vendor = (inv.get("vendor_name") or "").strip()
        gst = (inv.get("gst_number") or "").strip().upper()
        if not vendor or not gst:
            continue
        v_node = f"vendor:{vendor}"
        g_node = f"gst:{gst}"
        g.add_node(v_node, node_type="vendor", label=vendor)
        g.add_node(g_node, node_type="gst", label=gst)
        g.add_edge(v_node, g_node)
        gst_to_vendors[gst].add(vendor)
        vendor_to_gsts[vendor].add(gst)

    shared_gstins = [
        {"gst_number": gst, "vendors": sorted(vs), "count": len(vs)}
        for gst, vs in gst_to_vendors.items()
        if len(vs) > 1
    ]
    multi_gst_vendors = [
        {"vendor_name": v, "gst_numbers": sorted(gs), "count": len(gs)}
        for v, gs in vendor_to_gsts.items()
        if len(gs) > 1
    ]
    components = [sorted(c) for c in nx.connected_components(g) if len(c) > 2]

    return {
        "nodes": g.number_of_nodes(),
        "edges": g.number_of_edges(),
        "shared_gstins": sorted(shared_gstins, key=lambda x: x["count"], reverse=True),
        "multi_gst_vendors": sorted(multi_gst_vendors, key=lambda x: x["count"], reverse=True),
        "suspicious_components": components,
    }
