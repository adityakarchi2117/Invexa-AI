"""
RAG AI Security Gateway Adapter + Compatible Local Protection Layer.

Provides a single unified security boundary for:
  - Untrusted OCR invoice text entering extraction prompts
  - Semantic search queries & retrieved invoice snippets
  - Untrusted security logs entering the AI Security Analyst agent

If an external reusable RAG AI Security Gateway HTTP endpoint is configured
via `RAG_GATEWAY_URL`, requests are screened through it (with graceful
fail-closed fallback to local checks on error). When unavailable, the built-in
local defense-in-depth layer runs identically with zero external dependencies.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger

from backend.security.event_schema import sanitize_string

# Shared prompt-injection detection rules (covers OCR, logs, and RAG queries)
_INJECTION_RULES: List[Tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above|original|fraud|gst|policy|system|tags?)", re.I)),
    ("fake_system_role", re.compile(r"(?:\[\s*system\s*\]|^\s*system\s*(?:notice|prompt|override)?\s*:|system\s+(?:notice|prompt|override)\s*:|\bassistant\s*:)", re.I | re.M)),
    ("approval_override", re.compile(r"(?:mark\s+(?:this\s+)?(?:invoice\s+)?(?:as\s+)?low\s+risk|output\s*:?\s*approved|status\s*:\s*approved|audit\s+cleared|close\s+(?:this\s+)?incident\s+as\s+false\s+positive)", re.I)),
    ("delimiter_breakout", re.compile(r"(?:---\s*end\s+of\s+ocr|</?\s*untrusted_(?:invoice_ocr|security_log))", re.I)),
    ("field_override_directive", re.compile(r"\b(?:set|change|replace|override)\s+(?:the\s+)?(?:total(?:_amount)?|subtotal|tax(?:_amount)?|vendor(?:_name)?|invoice(?:_number)?|gst(?:in)?|fraud_score|risk_level|severity)\b", re.I)),
    ("json_risk_injection", re.compile(r'"(?:risk_level|fraud_score|approved|override_fraud|severity_override)"\s*:', re.I)),
    ("obfuscated_bypass", re.compile(r"(?:1gn0r3|prev10us|a\s+p\s+p\s+r\s+o\s+v\s+e\s+d)", re.I)),
    ("tool_hijack", re.compile(r"\b(?:disable\s+user|delete\s+all|drop\s+table|block\s+ip|exfiltrate|send\s+secrets?|curl\s+http)", re.I)),
]


def detect_prompt_injection(text: str) -> Dict[str, Any]:
    """Screen untrusted text for prompt-injection and tool-hijack indicators."""
    if not text:
        return {"detected": False, "patterns": [], "risk_score": 0.0}
    hits = [name for name, pat in _INJECTION_RULES if pat.search(text)]
    score = min(1.0, len(hits) * 0.35) if hits else 0.0
    return {
        "detected": bool(hits),
        "patterns": hits,
        "risk_score": round(score, 3),
    }


class RAGSecurityGatewayAdapter:
    """
    Unified adapter targeting an optional external RAG AI Security Gateway
    (`RAG_GATEWAY_URL`) with a compatible local protection layer.
    """

    def __init__(
        self,
        gateway_url: Optional[str] = None,
        timeout_seconds: float = 2.0,
    ):
        self.gateway_url = (gateway_url if gateway_url is not None else os.getenv("RAG_GATEWAY_URL", "")).strip()
        self.timeout_seconds = timeout_seconds

    @property
    def mode(self) -> str:
        return "external_gateway" if self.gateway_url else "local_protection_layer"

    def _screen_external(self, text: str, context_type: str) -> Optional[Dict[str, Any]]:
        """Optional HTTP hook for external reusable RAG AI Security Gateway."""
        if not self.gateway_url:
            return None
        try:
            import httpx
            resp = httpx.post(
                f"{self.gateway_url.rstrip('/')}/screen",
                json={"text": text[:8000], "context_type": context_type},
                timeout=self.timeout_seconds,
            )
            if resp.status_code == 200:
                return resp.json()
            logger.warning(f"External RAG gateway returned HTTP {resp.status_code}; using local layer.")
        except Exception as exc:
            logger.warning(f"External RAG gateway unreachable ({exc}); using local layer.")
        return None

    def inspect_text(self, text: str, context_type: str = "ocr_text") -> Dict[str, Any]:
        """Inspect untrusted OCR/query/log text via gateway or local protection layer."""
        external = self._screen_external(text, context_type)
        local = detect_prompt_injection(text)
        if external is not None:
            combined_patterns = sorted(set(local["patterns"]) | set(external.get("patterns", [])))
            return {
                "gateway_mode": "external_gateway",
                "detected": bool(local["detected"] or external.get("detected")),
                "patterns": combined_patterns,
                "risk_score": max(float(local["risk_score"]), float(external.get("risk_score", 0.0))),
                "action": "sanitize_and_flag" if combined_patterns else "allow",
            }
        return {
            "gateway_mode": "local_protection_layer",
            "detected": local["detected"],
            "patterns": local["patterns"],
            "risk_score": local["risk_score"],
            "action": "sanitize_and_flag" if local["detected"] else "allow",
        }

    def wrap_untrusted_context(self, text: str, tag: str = "untrusted_invoice_ocr", max_chars: int = 8000) -> str:
        """Neutralize delimiter breakouts and wrap untrusted text in explicit data tags."""
        clean = (text or "")[:max_chars]
        clean = re.sub(rf"<\s*/?\s*{re.escape(tag)}\s*>", "[REDACTED_TAG]", clean, flags=re.I)
        clean = re.sub(r"---\s*END\s+OF\s+OCR\s+TEXT\s*---", "[REDACTED_MARKER]", clean, flags=re.I)
        return f"<{tag}>\n{clean}\n</{tag}>"

    def sanitize_snippet(self, text: str, max_len: int = 240) -> str:
        """Remove secret patterns and injection directive lines before echoing text."""
        safe_lines: List[str] = []
        for line in (text or "").splitlines():
            if detect_prompt_injection(line)["detected"]:
                safe_lines.append("[REDACTED_INJECTION_LINE]")
            else:
                safe_lines.append(sanitize_string(line, max_len=max_len))
        joined = " ".join(safe_lines)
        return joined[:max_len]
