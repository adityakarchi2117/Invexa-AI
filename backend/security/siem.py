"""
SIEM Integration Layer — Standalone ECS JSON + Sigma YAML Loader + Optional OpenSearch/Wazuh Shipper.

Lightweight by default: zero external SIEM services required for local dev/CI.
When `OPENSEARCH_URL` or `WAZUH_WEBHOOK_URL` is configured, events can be shipped
via HTTP without altering core detection logic.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from loguru import logger

import config
from backend.security.event_schema import SecurityEvent

DEFAULT_SIGMA_DIR = config.BASE_DIR / "security" / "sigma"
_SIGMA_CACHE: Dict[str, tuple] = {}


def load_sigma_rules(sigma_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Load and cache Sigma-compatible YAML rules keyed by directory file mtimes."""
    directory = Path(sigma_dir or DEFAULT_SIGMA_DIR)
    if not directory.exists():
        return []
    files = sorted(directory.glob("*.yml")) + sorted(directory.glob("*.yaml"))
    signature = tuple((p.name, p.stat().st_mtime_ns) for p in files)
    cache_key = str(directory.resolve())
    cached = _SIGMA_CACHE.get(cache_key)
    if cached is not None and cached[0] == signature:
        return cached[1]

    rules: List[Dict[str, Any]] = []
    for path in files:
        try:
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and doc.get("title"):
                doc["_file"] = path.name
                rules.append(doc)
        except Exception as exc:
            logger.warning(f"Failed to parse Sigma rule {path.name}: {exc}")
    _SIGMA_CACHE[cache_key] = (signature, rules)
    return rules


def format_events_ndjson(events: List[Dict[str, Any]]) -> str:
    """Export normalized events as ECS-compatible NDJSON (OpenSearch/Elastic Bulk-ready)."""
    lines = []
    for ev in events:
        if isinstance(ev, SecurityEvent):
            ecs = ev.to_ecs_dict()
        else:
            model = SecurityEvent(
                event_id=ev.get("event_id", "unknown"),
                timestamp=ev["timestamp"],
                source=ev["source"],
                event_type=ev["event_type"],
                actor_id=ev.get("actor_id"),
                actor_role=ev.get("actor_role"),
                tenant_id=ev.get("tenant_id", "default"),
                resource_id=ev.get("resource_id"),
                correlation_id=ev.get("correlation_id", "none"),
                severity=ev.get("severity", "info"),
                source_ip=ev.get("source_ip"),
                outcome=ev.get("outcome", "unknown"),
                metadata=ev.get("metadata") or {},
                is_synthetic=bool(ev.get("is_synthetic", False)),
            )
            ecs = model.to_ecs_dict()
        lines.append(json.dumps(ecs, ensure_ascii=False))
    return "\n".join(lines)


class SIEMShipper:
    """Optional shipper for OpenSearch / Elastic / Wazuh webhook endpoints."""

    def __init__(
        self,
        opensearch_url: Optional[str] = None,
        opensearch_index: Optional[str] = None,
        wazuh_webhook_url: Optional[str] = None,
    ):
        self.opensearch_url = (opensearch_url if opensearch_url is not None else os.getenv("OPENSEARCH_URL", "")).strip()
        self.opensearch_index = opensearch_index or os.getenv("OPENSEARCH_INDEX", "invexa-security-events")
        self.wazuh_webhook_url = (wazuh_webhook_url if wazuh_webhook_url is not None else os.getenv("WAZUH_WEBHOOK_URL", "")).strip()

    @property
    def mode(self) -> str:
        targets = []
        if self.opensearch_url:
            targets.append("opensearch")
        if self.wazuh_webhook_url:
            targets.append("wazuh")
        return "+".join(targets) if targets else "standalone_local"

    def ship_events(self, events: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Ship events to configured SIEM endpoints; gracefully no-ops in standalone mode."""
        if not events:
            return {"mode": self.mode, "shipped": 0, "status": "empty"}
        if self.mode == "standalone_local":
            return {"mode": "standalone_local", "shipped": 0, "status": "skipped_local_mode"}

        result: Dict[str, Any] = {"mode": self.mode, "shipped": 0, "errors": []}
        try:
            import httpx
            if self.opensearch_url:
                ndjson_lines = []
                for ev in events:
                    ndjson_lines.append(json.dumps({"index": {"_index": self.opensearch_index}}))
                    ndjson_lines.append(format_events_ndjson([ev]))
                payload = "\n".join(ndjson_lines) + "\n"
                resp = httpx.post(
                    f"{self.opensearch_url.rstrip('/')}/_bulk",
                    content=payload,
                    headers={"Content-Type": "application/x-ndjson"},
                    timeout=5.0,
                )
                if 200 <= resp.status_code < 300:
                    result["shipped"] += len(events)
                else:
                    result["errors"].append(f"opensearch_http_{resp.status_code}")

            if self.wazuh_webhook_url:
                resp = httpx.post(
                    self.wazuh_webhook_url,
                    json={"events": events},
                    timeout=5.0,
                )
                if not (200 <= resp.status_code < 300):
                    result["errors"].append(f"wazuh_http_{resp.status_code}")
        except Exception as exc:
            result["errors"].append(str(exc))
            logger.warning(f"SIEM shipping error: {exc}")

        result["status"] = "ok" if not result["errors"] else "partial_or_failed"
        return result
