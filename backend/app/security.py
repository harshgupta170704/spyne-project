"""Security primitives: Meta HMAC signature check, SSRF host guard, and log redaction."""

import hashlib
import hmac
import ipaddress
import re
from pathlib import Path
from urllib.parse import urlparse


META_MEDIA_ALLOWED_SUFFIXES = (
    ".facebook.com",
    ".fbcdn.net",
    ".fbsbx.com",
    ".whatsapp.net",
)

SENSITIVE_HEADER_NAMES = {"authorization", "x-api-key", "cookie", "set-cookie"}


def compute_meta_signature(raw_body: bytes, app_secret: str) -> str:
    """Compute Meta X-Hub-Signature-256 header value for raw payload bytes."""
    digest = hmac.new(
        app_secret.encode("utf-8"),
        msg=raw_body,
        digestmod=hashlib.sha256,
    ).hexdigest()
    return f"sha256={digest}"


def verify_meta_signature(
    raw_body: bytes,
    signature_header: str | None,
    app_secret: str,
    allow_unsigned_local: bool = False,
) -> bool:
    """Verify Meta webhook X-Hub-Signature-256 in constant time over raw bytes."""
    secret = app_secret.strip()
    if not secret:
        return allow_unsigned_local

    if not signature_header or "=" not in signature_header:
        return False

    algo, provided_hex = signature_header.split("=", 1)
    if algo.lower() != "sha256" or not provided_hex:
        return False

    expected_hex = hmac.new(
        secret.encode("utf-8"),
        msg=raw_body,
        digestmod=hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected_hex, provided_hex.strip().lower())


def validate_meta_media_url(url: str) -> str:
    """Ensure media URL is HTTPS and hosted on an allowlisted Meta/WhatsApp domain."""
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("Blocked unsafe media URL scheme or missing hostname")

    host = parsed.hostname.lower().rstrip(".")
    try:
        ipaddress.ip_address(host)
        raise ValueError("Direct IP media URLs are blocked")
    except ValueError as exc:
        if "blocked" in str(exc).lower():
            raise

    if not any(host == suffix.lstrip(".") or host.endswith(suffix) for suffix in META_MEDIA_ALLOWED_SUFFIXES):
        raise ValueError(f"Blocked untrusted media download host: {host}")

    if parsed.port not in (None, 443):
        raise ValueError("Blocked non-standard HTTPS port in media URL")

    return url


def sanitize_caption(text: str | None, max_length: int = 240) -> str:
    """Strip control characters, collapse extra spaces, and bound caption length."""
    if not text:
        return ""
    stripped = re.sub(r"[\x00-\x1f\x7f]+", " ", text)
    cleaned = re.sub(r"\s+", " ", stripped).strip()
    return cleaned[:max_length]


def sanitize_sender_id(sender_id: str) -> str:
    """Normalize sender identifier to safe alphanumeric/phone characters."""
    cleaned = re.sub(r"[^a-zA-Z0-9_+\-.]", "", sender_id.strip())
    return cleaned[:64] or "anonymous"


def sanitize_headers(headers: dict[str, str]) -> dict[str, str]:
    """Redact authentication/secret headers before saving to inspector logs."""
    redacted: dict[str, str] = {}
    for key, value in headers.items():
        if key.lower() in SENSITIVE_HEADER_NAMES:
            redacted[key] = "***REDACTED***"
        else:
            redacted[key] = value
    return redacted


def safe_storage_path(base_dir: Path, filename: str) -> Path:
    """Resolve filename strictly inside base_dir to prevent path traversal."""
    resolved_base = base_dir.resolve()
    candidate = (resolved_base / Path(filename).name).resolve()
    if resolved_base not in candidate.parents:
        raise ValueError("Invalid storage path outside base directory")
    return candidate
