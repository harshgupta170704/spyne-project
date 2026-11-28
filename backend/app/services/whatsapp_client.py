"""Meta WhatsApp Cloud API client with SSRF-guarded media downloads and outbound messaging."""

import logging
from typing import Any

import httpx

from app.config import Settings
from app.db import Database
from app.schemas import QuickReplyButton
from app.security import validate_meta_media_url


logger = logging.getLogger(__name__)


class WhatsAppClient:
    """Async client for Meta WhatsApp Cloud API media and message operations."""

    def __init__(self, settings: Settings, db: Database) -> None:
        self.settings = settings
        self.db = db

    @property
    def _base_url(self) -> str:
        return f"https://graph.facebook.com/{self.settings.whatsapp_graph_version}"

    @property
    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.settings.whatsapp_access_token}"}

    async def download_media(self, media_id: str) -> bytes:
        """Resolve temporary Meta media URL and download binary bytes immediately."""
        if not self.settings.whatsapp_access_token.strip():
            raise RuntimeError("WHATSAPP_ACCESS_TOKEN is required to download WhatsApp media.")

        meta_url = f"{self._base_url}/{media_id}"
        async with httpx.AsyncClient(timeout=20.0) as client:
            meta_resp = await client.get(meta_url, headers=self._auth_headers)
            meta_resp.raise_for_status()
            download_url = meta_resp.json().get("url")
            if not download_url:
                raise RuntimeError("Meta Graph API returned no media download URL.")

            safe_url = validate_meta_media_url(download_url)
            chunks: list[bytes] = []
            total = 0
            async with client.stream(
                "GET",
                safe_url,
                headers=self._auth_headers,
                follow_redirects=False,
            ) as media_resp:
                media_resp.raise_for_status()
                async for chunk in media_resp.aiter_bytes():
                    total += len(chunk)
                    if total > self.settings.max_image_bytes:
                        raise ValueError("WhatsApp media exceeds maximum allowed image size.")
                    chunks.append(chunk)
            return b"".join(chunks)

    async def upload_media(self, image_bytes: bytes, filename: str, mime_type: str) -> str:
        """Upload repaired car image bytes to Meta and return the resulting media_id."""
        if not self.settings.whatsapp_outbound_configured:
            raise RuntimeError("WhatsApp outbound credentials are not configured.")

        url = f"{self._base_url}/{self.settings.whatsapp_phone_number_id}/media"
        files = {"file": (filename, image_bytes, mime_type)}
        data = {"messaging_product": "whatsapp"}

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, headers=self._auth_headers, data=data, files=files)
            resp.raise_for_status()
            media_id = resp.json().get("id")
            if not media_id:
                raise RuntimeError("Meta media upload succeeded without returning a media ID.")
            return media_id

    async def _post_message(self, payload: dict[str, Any]) -> None:
        if not self.settings.whatsapp_outbound_configured:
            logger.debug("Skipping Meta outbound call (credentials not configured).")
            return

        endpoint = f"/{self.settings.whatsapp_phone_number_id}/messages"
        url = f"{self._base_url}{endpoint}"
        headers = {**self._auth_headers, "Content-Type": "application/json"}

        status_code = 0
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(url, headers=headers, json=payload)
                status_code = resp.status_code
                resp.raise_for_status()
        finally:
            await self.db.log_webhook_event(
                direction="outbound",
                endpoint=endpoint,
                status_code=status_code or 500,
                signature_valid=None,
                headers={"Authorization": "***REDACTED***", "Content-Type": "application/json"},
                payload=payload,
            )

    async def send_text_message(self, to: str, body: str) -> None:
        await self._post_message(
            {
                "messaging_product": "whatsapp",
                "recipient_type": "individual",
                "to": to,
                "type": "text",
                "text": {"preview_url": False, "body": body[:4096]},
            }
        )

    async def send_image_message(self, to: str, media_id: str, caption: str) -> None:
        await self._post_message(
            {
                "messaging_product": "whatsapp",
                "recipient_type": "individual",
                "to": to,
                "type": "image",
                "image": {"id": media_id, "caption": caption[:1024]},
            }
        )

    async def send_interactive_buttons(
        self,
        to: str,
        body: str,
        buttons: list[QuickReplyButton],
    ) -> None:
        action_buttons = [
            {"type": "reply", "reply": {"id": btn.id[:256], "title": btn.title[:20]}}
            for btn in buttons[:3]
        ]
        await self._post_message(
            {
                "messaging_product": "whatsapp",
                "recipient_type": "individual",
                "to": to,
                "type": "interactive",
                "interactive": {
                    "type": "button",
                    "body": {"text": body[:1024]},
                    "action": {"buttons": action_buttons},
                },
            }
        )
