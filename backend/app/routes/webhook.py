"""Meta WhatsApp Cloud API webhook verification and inbound event router."""

import hmac
import json
import logging
from typing import Any

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, Request, Response

from app.security import sanitize_headers, verify_meta_signature


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/webhook", tags=["whatsapp-webhook"])


@router.get("/whatsapp")
async def verify_whatsapp_webhook(
    request: Request,
    hub_mode: str | None = Query(default=None, alias="hub.mode"),
    hub_verify_token: str | None = Query(default=None, alias="hub.verify_token"),
    hub_challenge: str | None = Query(default=None, alias="hub.challenge"),
) -> Response:
    """Handle Meta Graph API initial webhook handshake."""
    settings = request.app.state.settings
    expected_token = settings.whatsapp_verify_token

    token_ok = (
        hub_mode == "subscribe"
        and hub_verify_token is not None
        and hub_challenge is not None
        and hmac.compare_digest(hub_verify_token, expected_token)
    )
    if not token_ok:
        raise HTTPException(status_code=403, detail="Invalid WhatsApp webhook verification token.")

    return Response(content=hub_challenge, media_type="text/plain", status_code=200)


async def _dispatch_whatsapp_messages(request: Request, payload: dict[str, Any], background_tasks: BackgroundTasks) -> int:
    db = request.app.state.db
    orchestrator = request.app.state.orchestrator
    queued = 0

    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            value = change.get("value", {})
            for msg in value.get("messages", []):
                message_id = msg.get("id")
                sender = msg.get("from")
                msg_type = msg.get("type")
                if not message_id or not sender:
                    continue

                # Atomic idempotency check prevents duplicate Meta retries from double-running AI repair.
                claimed = await db.try_claim_webhook_message(message_id)
                if not claimed:
                    logger.info("Ignoring duplicate WhatsApp webhook message_id=%s", message_id)
                    continue

                if msg_type == "image":
                    image_obj = msg.get("image", {})
                    media_id = image_obj.get("id")
                    caption = image_obj.get("caption", "")
                    if media_id:
                        background_tasks.add_task(
                            orchestrator.process_whatsapp_image,
                            sender_id=sender,
                            media_id=media_id,
                            caption=caption,
                        )
                        queued += 1
                elif msg_type == "text":
                    body = msg.get("text", {}).get("body", "")
                    background_tasks.add_task(
                        orchestrator.handle_text_or_button,
                        sender_id=sender,
                        text=body,
                        source="whatsapp",
                    )
                    queued += 1
                elif msg_type == "interactive":
                    interactive = msg.get("interactive", {})
                    btn_reply = interactive.get("button_reply") or {}
                    if btn_reply:
                        background_tasks.add_task(
                            orchestrator.handle_text_or_button,
                            sender_id=sender,
                            text=btn_reply.get("title", ""),
                            button_id=btn_reply.get("id"),
                            source="whatsapp",
                        )
                        queued += 1

    return queued


@router.post("/whatsapp")
async def receive_whatsapp_webhook(request: Request, background_tasks: BackgroundTasks) -> dict[str, Any]:
    """Validate raw-body HMAC signature, log event, deduplicate messages, and enqueue async processing."""
    settings = request.app.state.settings
    db = request.app.state.db

    raw_body = await request.body()
    sig_header = request.headers.get("X-Hub-Signature-256")
    sig_valid = verify_meta_signature(
        raw_body,
        sig_header,
        settings.whatsapp_app_secret,
        allow_unsigned_local=settings.whatsapp_allow_unsigned_local,
    )

    try:
        payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
    except json.JSONDecodeError as exc:
        await db.log_webhook_event(
            direction="inbound",
            endpoint="/api/webhook/whatsapp",
            status_code=400,
            signature_valid=sig_valid,
            headers=sanitize_headers(dict(request.headers)),
            payload={"raw_error": str(exc)},
        )
        raise HTTPException(status_code=400, detail="Malformed JSON webhook payload.") from exc

    if not sig_valid:
        await db.log_webhook_event(
            direction="inbound",
            endpoint="/api/webhook/whatsapp",
            status_code=403,
            signature_valid=False,
            headers=sanitize_headers(dict(request.headers)),
            payload=payload,
        )
        raise HTTPException(status_code=403, detail="Invalid X-Hub-Signature-256 header.")

    queued = await _dispatch_whatsapp_messages(request, payload, background_tasks)
    await db.log_webhook_event(
        direction="inbound",
        endpoint="/api/webhook/whatsapp",
        status_code=200,
        signature_valid=True,
        headers=sanitize_headers(dict(request.headers)),
        payload=payload,
    )

    return {"status": "received", "queued_jobs": queued}
