"""Unit tests for HMAC webhook verification, SSRF host allowlisting, and path safety."""

from pathlib import Path

import pytest

from app.security import (
    compute_meta_signature,
    safe_storage_path,
    sanitize_caption,
    validate_meta_media_url,
    verify_meta_signature,
)


def test_meta_signature_verification() -> None:
    secret = "super_secret_meta_key"
    body = b'{"object":"whatsapp_business_account"}'
    sig = compute_meta_signature(body, secret)

    assert verify_meta_signature(body, sig, secret, allow_unsigned_local=False) is True
    assert verify_meta_signature(body + b" ", sig, secret, allow_unsigned_local=False) is False
    assert verify_meta_signature(body, "sha256=deadbeef", secret, allow_unsigned_local=False) is False
    assert verify_meta_signature(body, None, secret, allow_unsigned_local=False) is False
    assert verify_meta_signature(body, None, "", allow_unsigned_local=True) is True
    assert verify_meta_signature(body, None, "", allow_unsigned_local=False) is False


def test_validate_meta_media_url_allows_meta_hosts() -> None:
    assert validate_meta_media_url("https://lookaside.fbsbx.com/whatsapp_business/attachments/?mid=123")
    assert validate_meta_media_url("https://scontent.whatsapp.net/v/t62/image.jpg")
    assert validate_meta_media_url("https://graph.facebook.com/v26.0/123")


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://lookaside.fbsbx.com/file.jpg",
        "https://127.0.0.1/secret",
        "https://169.254.169.254/latest/meta-data",
        "https://evil.example.com/car.jpg",
        "https://lookaside.fbsbx.com:8443/file.jpg",
    ],
)
def test_validate_meta_media_url_blocks_ssrf(bad_url: str) -> None:
    with pytest.raises(ValueError):
        validate_meta_media_url(bad_url)


def test_safe_storage_path_and_caption() -> None:
    base = Path("storage/before")
    resolved = safe_storage_path(base, "../../etc/passwd")
    assert resolved.parent == base.resolve()
    assert resolved.name == "passwd"

    cleaned = sanitize_caption("Fix\x00 dent\nplease  ", max_length=12)
    assert cleaned == "Fix dent ple"
