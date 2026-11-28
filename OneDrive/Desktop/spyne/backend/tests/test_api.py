"""Integration tests for WhatsApp Cloud API webhooks and Web Simulator repair pipeline."""

import json
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from app.security import compute_meta_signature


def _make_sample_jpeg_bytes(color: tuple[int, int, int] = (180, 190, 200)) -> bytes:
    img = Image.new("RGB", (320, 240), color)
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _create_test_client(tmp_path: Path, *, app_secret: str = "test_secret") -> TestClient:
    assets_dir = Path(__file__).resolve().parent.parent / "assets" / "samples"
    settings = Settings(
        app_env="test",
        ai_provider="demo",
        whatsapp_verify_token="spyne_verify_123",
        whatsapp_app_secret=app_secret,
        whatsapp_allow_unsigned_local=False,
        storage_dir=tmp_path / "storage",
        assets_dir=assets_dir,
        db_path=tmp_path / "test.db",
    )
    app = create_app(settings)
    return TestClient(app)


def test_whatsapp_webhook_get_verification(tmp_path: Path) -> None:
    with _create_test_client(tmp_path) as client:
        ok = client.get(
            "/api/webhook/whatsapp",
            params={
                "hub.mode": "subscribe",
                "hub.verify_token": "spyne_verify_123",
                "hub.challenge": "challenge_xyz",
            },
        )
        assert ok.status_code == 200
        assert ok.text == "challenge_xyz"

        bad = client.get(
            "/api/webhook/whatsapp",
            params={
                "hub.mode": "subscribe",
                "hub.verify_token": "wrong_token",
                "hub.challenge": "challenge_xyz",
            },
        )
        assert bad.status_code == 403


def test_whatsapp_webhook_signature_and_deduplication(tmp_path: Path) -> None:
    secret = "test_secret"
    with _create_test_client(tmp_path, app_secret=secret) as client:
        sample_bytes = _make_sample_jpeg_bytes()
        client.app.state.whatsapp.download_media = AsyncMock(return_value=sample_bytes)

        payload = {
            "object": "whatsapp_business_account",
            "entry": [
                {
                    "id": "WABA_1",
                    "changes": [
                        {
                            "field": "messages",
                            "value": {
                                "messaging_product": "whatsapp",
                                "messages": [
                                    {
                                        "from": "919876543210",
                                        "id": "wamid.unique.001",
                                        "type": "image",
                                        "image": {"id": "media_999", "caption": "Fix door dent"},
                                    }
                                ],
                            },
                        }
                    ],
                }
            ],
        }
        raw = json.dumps(payload).encode("utf-8")

        # Missing/bad signature rejected
        rejected = client.post(
            "/api/webhook/whatsapp",
            content=raw,
            headers={"Content-Type": "application/json", "X-Hub-Signature-256": "sha256=invalid"},
        )
        assert rejected.status_code == 403

        # Valid signature accepted and queued once
        valid_sig = compute_meta_signature(raw, secret)
        first = client.post(
            "/api/webhook/whatsapp",
            content=raw,
            headers={"Content-Type": "application/json", "X-Hub-Signature-256": valid_sig},
        )
        assert first.status_code == 200
        assert first.json()["queued_jobs"] == 1

        # Duplicate Meta retry ignored via idempotency table
        retry = client.post(
            "/api/webhook/whatsapp",
            content=raw,
            headers={"Content-Type": "application/json", "X-Hub-Signature-256": valid_sig},
        )
        assert retry.status_code == 200
        assert retry.json()["queued_jobs"] == 0

        jobs = client.get("/api/jobs").json()
        assert len(jobs) == 1
        assert jobs[0]["status"] == "completed"
        assert jobs[0]["provider_used"] == "demo"
        assert jobs[0]["before_url"].startswith("/media/before/")
        assert jobs[0]["after_url"].startswith("/media/after/")


def test_simulator_sample_and_custom_upload_and_reprocess(tmp_path: Path) -> None:
    with _create_test_client(tmp_path) as client:
        samples = client.get("/api/simulator/samples")
        assert samples.status_code == 200
        sample_list = samples.json()
        assert len(sample_list) >= 2

        # 1. Sample repair in dent_only mode
        resp = client.post(
            "/api/simulator/upload",
            data={"sample_id": "silver_sedan", "mode": "dent_only", "sender_id": "tester1"},
        )
        assert resp.status_code == 200
        job = resp.json()["job"]
        assert job["status"] == "completed"
        assert job["damage_report"]["zones"]
        assert client.get(job["before_url"]).status_code == 200
        assert client.get(job["after_url"]).status_code == 200

        # 2. Reprocess in showroom mode via interactive button
        reproc = client.post(
            "/api/simulator/text",
            json={
                "sender_id": "tester1",
                "text": "Try Showroom Studio",
                "button_id": f"reprocess:{job['id']}:showroom",
            },
        )
        assert reproc.status_code == 200
        all_jobs = client.get("/api/jobs").json()
        assert len(all_jobs) == 2
        assert all_jobs[0]["mode"] == "showroom"

        # 3. Custom uploaded JPEG
        custom_jpeg = _make_sample_jpeg_bytes((40, 80, 140))
        custom_resp = client.post(
            "/api/simulator/upload",
            data={"mode": "full_detail", "caption": "Rear scuff", "sender_id": "tester1"},
            files={"file": ("mycar.jpg", custom_jpeg, "image/jpeg")},
        )
        assert custom_resp.status_code == 200
        assert custom_resp.json()["job"]["status"] == "completed"

        # 4. Invalid file rejected cleanly
        bad_resp = client.post(
            "/api/simulator/upload",
            data={"mode": "dent_only", "sender_id": "tester1"},
            files={"file": ("fake.jpg", b"not-an-image", "image/jpeg")},
        )
        assert bad_resp.status_code == 400
