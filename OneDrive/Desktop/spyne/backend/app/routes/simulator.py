"""Interactive Web WhatsApp Simulator and webhook signature test endpoints."""

import json
import uuid
from typing import Any

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Request, UploadFile

from app.schemas import (
    ChatMessageResponse,
    ProviderPreference,
    RepairJobResponse,
    RepairMode,
    SampleCarResponse,
    SimulatorTextRequest,
    WebhookTestRequest,
)
from app.security import compute_meta_signature, sanitize_headers, sanitize_sender_id
from app.services.ai.demo_provider import SAMPLE_DEFINITIONS
from app.services.image_utils import ImageValidationError


router = APIRouter(prefix="/api/simulator", tags=["simulator"])


@router.get("/samples", response_model=list[SampleCarResponse])
async def list_samples(request: Request) -> list[SampleCarResponse]:
    """Return built-in dented car sample presets for 1-click simulator testing."""
    assets_dir = request.app.state.settings.assets_dir
    samples: list[SampleCarResponse] = []
    for item in SAMPLE_DEFINITIONS:
        before_file = assets_dir / item["before_file"]
        if before_file.exists():
            samples.append(
                SampleCarResponse(
                    id=item["id"],
                    title=item["title"],
                    subtitle=item["subtitle"],
                    vehicle_summary=item["report"].vehicle_summary,
                    before_url=f"/samples/{item['before_file']}",
                    default_caption=item["default_caption"],
                )
            )
    return samples


@router.get("/messages", response_model=list[ChatMessageResponse])
async def get_messages(request: Request, sender_id: str = "demo-user-1") -> list[ChatMessageResponse]:
    orchestrator = request.app.state.orchestrator
    return await orchestrator.ensure_welcome_thread(sender_id)


@router.delete("/messages")
async def reset_messages(request: Request, sender_id: str = "demo-user-1") -> dict[str, Any]:
    db = request.app.state.db
    orchestrator = request.app.state.orchestrator
    clean_sender = sanitize_sender_id(sender_id)
    await db.clear_chat_messages(clean_sender)
    messages = await orchestrator.ensure_welcome_thread(clean_sender)
    return {"status": "reset", "messages": messages}


@router.post("/text", response_model=list[ChatMessageResponse])
async def send_simulator_text(request: Request, body: SimulatorTextRequest) -> list[ChatMessageResponse]:
    orchestrator = request.app.state.orchestrator
    return await orchestrator.handle_text_or_button(
        sender_id=body.sender_id,
        text=body.text,
        button_id=body.button_id,
        source="simulator",
    )


@router.post("/upload")
async def upload_car_photo(
    request: Request,
    sender_id: str = Form(default="demo-user-1"),
    mode: RepairMode = Form(default=RepairMode.DENT_ONLY),
    caption: str = Form(default=""),
    provider: ProviderPreference | None = Form(default=None),
    sample_id: str | None = Form(default=None),
    file: UploadFile | None = File(default=None),
    mask: UploadFile | None = File(default=None),
) -> dict[str, Any]:
    """Process either a user-uploaded dented car photo or a bundled sample preset."""
    settings = request.app.state.settings
    orchestrator = request.app.state.orchestrator
    db = request.app.state.db

    raw_bytes: bytes | None = None
    if file is not None:
        raw_bytes = await file.read(settings.max_image_bytes + 1)
        if len(raw_bytes) > settings.max_image_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Image exceeds max size of {settings.max_image_bytes // (1024 * 1024)} MB.",
            )
    elif sample_id:
        match = next((s for s in SAMPLE_DEFINITIONS if s["id"] == sample_id), None)
        if not match:
            raise HTTPException(status_code=404, detail=f"Unknown sample_id '{sample_id}'.")
        sample_path = settings.assets_dir / match["before_file"]
        if not sample_path.exists():
            raise HTTPException(status_code=404, detail="Sample asset file missing on server.")
        raw_bytes = sample_path.read_bytes()
        if not caption:
            caption = match["default_caption"]
    else:
        raise HTTPException(status_code=400, detail="Provide either an image file or sample_id.")

    raw_mask_bytes: bytes | None = None
    if mask is not None:
        raw_mask_bytes = await mask.read(settings.max_image_bytes + 1)
        if len(raw_mask_bytes) > settings.max_image_bytes:
            raise HTTPException(status_code=413, detail="Mask exceeds max allowed image size.")

    try:
        job: RepairJobResponse = await orchestrator.process_image_bytes(
            raw_bytes=raw_bytes,
            sender_id=sender_id,
            mode=mode,
            caption=caption,
            source="simulator",
            provider_override=provider,
            raw_mask_bytes=raw_mask_bytes,
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    messages = await db.list_chat_messages(sanitize_sender_id(sender_id))
    return {"job": job, "messages": messages}


@router.post("/webhook-test")
async def trigger_webhook_test(
    request: Request,
    body: WebhookTestRequest,
    background_tasks: BackgroundTasks,
) -> dict[str, Any]:
    """Simulate an official signed Meta WhatsApp Cloud API POST payload against the real webhook handler."""
    from app.routes.webhook import _dispatch_whatsapp_messages
    from app.security import verify_meta_signature

    settings = request.app.state.settings
    db = request.app.state.db

    sample_payload = {
        "object": "whatsapp_business_account",
        "entry": [
            {
                "id": "SIMULATED_WABA_ID",
                "changes": [
                    {
                        "field": "messages",
                        "value": {
                            "messaging_product": "whatsapp",
                            "metadata": {
                                "display_phone_number": "15550100000",
                                "phone_number_id": settings.whatsapp_phone_number_id or "SIM_PHONE_ID",
                            },
                            "messages": [
                                {
                                    "from": sanitize_sender_id(body.sender_id),
                                    "id": f"wamid.sim.{uuid.uuid4().hex}",
                                    "timestamp": "1795858000",
                                    "type": "text",
                                    "text": {"body": body.text},
                                }
                            ],
                        },
                    }
                ],
            }
        ],
    }

    raw_bytes = json.dumps(sample_payload).encode("utf-8")
    secret = settings.whatsapp_app_secret or "local_dev_test_secret"
    signature = (
        compute_meta_signature(raw_bytes, secret)
        if body.include_valid_signature
        else "sha256=0000000000000000000000000000000000000000000000000000000000000000"
    )

    sig_valid = verify_meta_signature(
        raw_bytes,
        signature,
        settings.whatsapp_app_secret,
        allow_unsigned_local=settings.whatsapp_allow_unsigned_local and body.include_valid_signature,
    )
    status_code = 200 if sig_valid else 403
    headers = sanitize_headers({"Content-Type": "application/json", "X-Hub-Signature-256": signature})

    if sig_valid:
        queued = await _dispatch_whatsapp_messages(request, sample_payload, background_tasks)
    else:
        queued = 0

    event = await db.log_webhook_event(
        direction="inbound",
        endpoint="/api/webhook/whatsapp",
        status_code=status_code,
        signature_valid=sig_valid,
        headers=headers,
        payload=sample_payload,
    )
    return {"status_code": status_code, "signature_valid": sig_valid, "queued_jobs": queued, "event": event}
