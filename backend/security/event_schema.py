"""
Versioned Security Event Schema (v1.0) & Sanitization Helpers.

Every security-relevant action across authentication, API requests, RBAC,
document uploads/downloads, invoice processing, DB access, admin actions,
application errors, and suspicious transactions is normalized into `SecurityEvent`.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

SCHEMA_VERSION = "1.0"


class EventSeverity(str, Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class EventType(str, Enum):
    AUTH_SUCCESS = "auth.success"
    AUTH_FAILURE = "auth.failure"
    AUTH_LOCKOUT = "auth.lockout"
    API_REQUEST = "api.request"
    AUTHZ_DENIED = "authz.denied"
    DOC_UPLOAD = "document.upload"
    DOC_UPLOAD_REJECTED = "document.upload_rejected"
    DOC_DOWNLOAD = "document.download"
    INVOICE_PROCESSED = "invoice.processed"
    INVOICE_MODIFIED = "invoice.modified"
    INVOICE_EXPORT = "invoice.export"
    INVOICE_FRAUD_FLAG = "invoice.fraud_flag"
    DB_ACCESS = "db.access"
    DB_DELETE = "db.delete"
    ADMIN_ACTION = "admin.action"
    APP_ERROR = "app.error"
    PROMPT_INJECTION = "ai.prompt_injection"
    AGENT_TOOL_CALL = "agent.tool_call"
    AGENT_APPROVAL_REQUIRED = "agent.approval_required"
    SUSPICIOUS_TRANSACTION = "transaction.suspicious"


# Keys whose values must NEVER be stored verbatim in security events or logs
_SENSITIVE_KEY_RE = re.compile(
    r"(?i)(password|passwd|secret|token|authorization|api[_\-]?key|cookie|credential|private[_\-]?key|ssn|bank[_\-]?account)"
)
_SECRET_VALUE_PATTERNS = [
    re.compile(r"gsk_[A-Za-z0-9]{16,}"),
    re.compile(r"sk-[A-Za-z0-9]{16,}"),
    re.compile(r"AIza[A-Za-z0-9_-]{24,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]{12,}"),
    re.compile(r"eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"),
]

MAX_METADATA_DEPTH = 3
MAX_STRING_LEN = 500


def sanitize_string(value: str, max_len: int = MAX_STRING_LEN) -> str:
    """Redact known secret patterns and strip control characters from text."""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", str(value))
    for pat in _SECRET_VALUE_PATTERNS:
        text = pat.sub("[REDACTED_SECRET]", text)
    if len(text) > max_len:
        text = text[:max_len] + "...[TRUNCATED]"
    return text


def sanitize_metadata(data: Any, depth: int = 0) -> Any:
    """Recursively sanitize metadata dicts/lists, redacting sensitive keys and secrets."""
    if depth >= MAX_METADATA_DEPTH:
        return "[MAX_DEPTH]"
    if isinstance(data, dict):
        out: Dict[str, Any] = {}
        for k, v in list(data.items())[:50]:
            key = str(k)[:80]
            if _SENSITIVE_KEY_RE.search(key):
                out[key] = "[REDACTED]"
            else:
                out[key] = sanitize_metadata(v, depth + 1)
        return out
    if isinstance(data, (list, tuple)):
        return [sanitize_metadata(item, depth + 1) for item in list(data)[:25]]
    if isinstance(data, str):
        return sanitize_string(data)
    if isinstance(data, (int, float, bool)) or data is None:
        return data
    return sanitize_string(str(data))


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class SecurityEvent(BaseModel):
    """Normalized, versioned security event record."""

    model_config = ConfigDict(extra="ignore", use_enum_values=True)

    schema_version: str = Field(default=SCHEMA_VERSION)
    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    timestamp: str = Field(default_factory=utc_now_iso)
    source: str = Field(..., min_length=1, max_length=100)
    event_type: str = Field(..., min_length=1, max_length=100)
    actor_id: Optional[str] = Field(default="anonymous", max_length=120)
    actor_role: Optional[str] = Field(default=None, max_length=50)
    tenant_id: str = Field(default="default", max_length=64)
    resource_id: Optional[str] = Field(default=None, max_length=200)
    correlation_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16], max_length=64)
    severity: EventSeverity = Field(default=EventSeverity.INFO)
    source_ip: Optional[str] = Field(default=None, max_length=64)
    outcome: str = Field(default="unknown", max_length=32)  # success | failure | denied | flagged
    metadata: Dict[str, Any] = Field(default_factory=dict)
    is_synthetic: bool = Field(default=False)
    dedup_key: Optional[str] = Field(default=None, max_length=64)

    @field_validator("timestamp")
    @classmethod
    def _validate_iso_timestamp(cls, v: str) -> str:
        # Accept standard ISO-8601 with optional trailing 'Z'
        check = v.replace("Z", "+00:00")
        datetime.fromisoformat(check)
        return v

    @field_validator("metadata", mode="before")
    @classmethod
    def _sanitize_meta(cls, v: Any) -> Dict[str, Any]:
        if not isinstance(v, dict):
            return {}
        return sanitize_metadata(v)

    @field_validator("source", "event_type", "actor_id", "resource_id", "correlation_id", mode="before")
    @classmethod
    def _clean_fields(cls, v: Any) -> Any:
        if v is None:
            return None
        return sanitize_string(str(v), max_len=200)

    def compute_dedup_key(self, bucket_seconds: int = 10) -> str:
        """
        Compute a deterministic deduplication key over a short time bucket.
        Identical events arriving inside the same bucket collapse cleanly.
        """
        if self.dedup_key:
            return self.dedup_key
        dt = datetime.fromisoformat(self.timestamp.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        bucket = int(dt.timestamp()) // max(1, bucket_seconds)
        raw = f"{self.source}|{self.event_type}|{self.actor_id}|{self.resource_id}|{self.outcome}|{bucket}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]

    def to_ecs_dict(self) -> Dict[str, Any]:
        """Serialize as structured JSON compatible with OpenSearch/Elastic/Wazuh ingestion."""
        return {
            "@timestamp": self.timestamp,
            "ecs": {"version": "8.11.0"},
            "event": {
                "id": self.event_id,
                "schema_version": self.schema_version,
                "kind": "event",
                "category": self.event_type.split(".")[0],
                "action": self.event_type,
                "outcome": self.outcome,
                "severity": self.severity,
                "module": self.source,
            },
            "user": {"id": self.actor_id, "roles": [self.actor_role] if self.actor_role else []},
            "organization": {"id": self.tenant_id},
            "source": {"ip": self.source_ip},
            "trace": {"id": self.correlation_id},
            "resource": {"id": self.resource_id},
            "labels": {"is_synthetic": self.is_synthetic},
            "invexa": self.metadata,
        }


SEVERITY_ORDER: Dict[str, int] = {
    "info": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
    "critical": 4,
}


def max_severity(values: List[str]) -> str:
    if not values:
        return "info"
    return max(values, key=lambda s: SEVERITY_ORDER.get(str(s).lower(), 0))
