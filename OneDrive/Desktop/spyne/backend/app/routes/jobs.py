"""Job history, provider readiness, and webhook inspector routes."""

from fastapi import APIRouter, HTTPException, Request

from app.schemas import (
    ProviderStatusResponse,
    ProviderUpdateRequest,
    RepairJobResponse,
    WebhookEventResponse,
)


router = APIRouter(prefix="/api", tags=["jobs-and-config"])


@router.get("/health")
async def health(request: Request) -> dict[str, str]:
    router_obj = request.app.state.ai_router
    return {"status": "ok", "ai_provider": router_obj.preference.value}


@router.get("/jobs", response_model=list[RepairJobResponse])
async def list_jobs(request: Request, limit: int = 50) -> list[RepairJobResponse]:
    db = request.app.state.db
    return await db.list_jobs(limit=min(max(limit, 1), 100))


@router.get("/jobs/{job_id}", response_model=RepairJobResponse)
async def get_job(request: Request, job_id: str) -> RepairJobResponse:
    db = request.app.state.db
    job = await db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Repair job not found.")
    return job


@router.get("/providers", response_model=ProviderStatusResponse)
async def get_provider_status(request: Request) -> ProviderStatusResponse:
    settings = request.app.state.settings
    ai_router = request.app.state.ai_router
    return ProviderStatusResponse(
        active_preference=ai_router.preference,
        allow_demo_fallback=settings.ai_allow_demo_fallback,
        gemini_configured=settings.gemini_configured,
        gemini_image_model=settings.gemini_image_model,
        openai_configured=settings.openai_configured,
        openai_image_model=settings.openai_image_model,
        qwen_configured=settings.qwen_configured,
        nemotron_configured=settings.nemotron_configured,
        whatsapp_outbound_configured=settings.whatsapp_outbound_configured,
        whatsapp_signature_enforced=bool(settings.whatsapp_app_secret.strip()) or not settings.whatsapp_allow_unsigned_local,
        whatsapp_graph_version=settings.whatsapp_graph_version,
    )


@router.put("/providers", response_model=ProviderStatusResponse)
async def update_provider_preference(request: Request, body: ProviderUpdateRequest) -> ProviderStatusResponse:
    ai_router = request.app.state.ai_router
    ai_router.preference = body.provider
    return await get_provider_status(request)


@router.get("/webhooks/events", response_model=list[WebhookEventResponse])
async def list_webhook_events(request: Request, limit: int = 50) -> list[WebhookEventResponse]:
    db = request.app.state.db
    return await db.list_webhook_events(limit=min(max(limit, 1), 100))
