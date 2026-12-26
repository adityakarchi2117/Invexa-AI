"""
Authentication, Password Hashing (bcrypt), HMAC-Signed Tokens, RBAC & Tenant Isolation.

Uses only stdlib (`hmac`, `hashlib`, `base64`, `secrets`) + installed `bcrypt` —
zero external auth SaaS or extra JWT dependency needed.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

import bcrypt
from loguru import logger


class Role(str, Enum):
    ADMIN = "admin"
    ANALYST = "analyst"
    AUDITOR = "auditor"
    VIEWER = "viewer"


# Least-privilege RBAC permission matrix
ROLE_PERMISSIONS: Dict[Role, Set[str]] = {
    Role.ADMIN: {
        "invoices:read", "invoices:write", "invoices:delete", "invoices:export",
        "security:read", "security:write", "security:ingest",
        "incidents:read", "incidents:write", "incidents:approve",
        "agent:investigate", "admin:manage",
    },
    Role.ANALYST: {
        "invoices:read", "invoices:write", "invoices:export",
        "security:read", "security:ingest",
        "incidents:read", "incidents:write",
        "agent:investigate",
    },
    Role.AUDITOR: {
        "invoices:read", "invoices:export",
        "security:read",
        "incidents:read",
    },
    Role.VIEWER: {
        "invoices:read",
        "security:read",
        "incidents:read",
    },
}


# Ephemeral secret if none set in env (logged clearly; never hardcoded!)
_EPHEMERAL_SECRET = secrets.token_urlsafe(32)
_WARNED_EPHEMERAL = False


def _get_signing_secret() -> bytes:
    global _WARNED_EPHEMERAL
    env_secret = os.getenv("INVEXA_SECRET_KEY", "").strip()
    if env_secret:
        if len(env_secret) < 16:
            raise RuntimeError("INVEXA_SECRET_KEY must be at least 16 characters long.")
        return env_secret.encode("utf-8")
    if auth_enabled() and not _WARNED_EPHEMERAL:
        _WARNED_EPHEMERAL = True
        logger.warning(
            "AUTH_ENABLED=true but INVEXA_SECRET_KEY is unset — using ephemeral per-process secret. "
            "Set INVEXA_SECRET_KEY in production so tokens survive restarts and workers."
        )
    return _EPHEMERAL_SECRET.encode("utf-8")


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    if not password or len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """Constant-time password check against a bcrypt hash."""
    if not password or not password_hash:
        return False
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    pad = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + pad)


def create_access_token(
    user_id: str,
    role: str,
    tenant_id: str = "default",
    ttl_seconds: int = 3600,
) -> str:
    """Issue a compact HMAC-SHA256 signed bearer token (`header.payload.signature`)."""
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": user_id,
        "role": role,
        "tenant": tenant_id,
        "iat": now,
        "exp": now + ttl_seconds,
        "jti": secrets.token_hex(8),
    }
    signing_input = (
        f"{_b64url_encode(json.dumps(header, separators=(',', ':')).encode('utf-8'))}."
        f"{_b64url_encode(json.dumps(payload, separators=(',', ':')).encode('utf-8'))}"
    )
    sig = hmac.new(_get_signing_secret(), signing_input.encode("ascii"), hashlib.sha256).digest()
    return f"{signing_input}.{_b64url_encode(sig)}"


def verify_access_token(token: str) -> Tuple[Optional[Dict], Optional[str]]:
    """Verify token signature and expiry. Returns `(claims, error_reason)`."""
    if not token or token.count(".") != 2:
        return None, "malformed_token"
    header_b64, payload_b64, sig_b64 = token.split(".")
    signing_input = f"{header_b64}.{payload_b64}"
    expected_sig = hmac.new(_get_signing_secret(), signing_input.encode("ascii"), hashlib.sha256).digest()
    try:
        actual_sig = _b64url_decode(sig_b64)
    except Exception:
        return None, "invalid_signature_encoding"

    if not hmac.compare_digest(expected_sig, actual_sig):
        return None, "invalid_signature"

    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        if header.get("alg") != "HS256":
            return None, "unsupported_algorithm"
        claims = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception:
        return None, "invalid_payload"

    if int(claims.get("exp", 0)) < int(time.time()):
        return None, "token_expired"
    if not claims.get("sub") or not claims.get("role"):
        return None, "missing_required_claims"
    return claims, None


def has_permission(role: str, permission: str) -> bool:
    """Check whether `role` grants `permission`."""
    try:
        r = Role(role)
    except ValueError:
        return False
    return permission in ROLE_PERMISSIONS.get(r, set())


def check_tenant_access(actor_tenant: str, resource_tenant: str, actor_role: str) -> bool:
    """Enforce tenant isolation (only matching tenant, or global platform admin)."""
    if actor_role == Role.ADMIN.value and actor_tenant == "global":
        return True
    return actor_tenant == resource_tenant


def auth_enabled() -> bool:
    """Feature flag: default False preserves backward compatibility for existing local dev/tests."""
    return os.getenv("AUTH_ENABLED", "false").lower() in ("1", "true", "yes")


def hash_api_key(api_key: str) -> str:
    """SHA-256 hash of a high-entropy API key for safe DB storage."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def verify_api_key(provided: str, stored_hash: str) -> bool:
    if not provided or not stored_hash:
        return False
    return hmac.compare_digest(hash_api_key(provided), stored_hash)


def list_role_permissions() -> Dict[str, List[str]]:
    return {r.value: sorted(perms) for r, perms in ROLE_PERMISSIONS.items()}
