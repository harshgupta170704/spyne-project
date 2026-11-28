"""FastAPI application entrypoint for the Spyne WhatsApp Car Dent-Repair Bot."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import Settings, get_settings
from app.db import Database
from app.routes import jobs, simulator, webhook
from app.services.ai.registry import RepairRouter
from app.services.bot_orchestrator import BotOrchestrator
from app.services.whatsapp_client import WhatsAppClient


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    """Build and configure FastAPI app with dependency wiring."""
    settings = custom_settings or get_settings()
    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    (settings.storage_dir / "before").mkdir(parents=True, exist_ok=True)
    (settings.storage_dir / "after").mkdir(parents=True, exist_ok=True)
    settings.assets_dir.mkdir(parents=True, exist_ok=True)

    db = Database(settings.db_path)
    ai_router = RepairRouter(settings)
    whatsapp = WhatsAppClient(settings, db)
    orchestrator = BotOrchestrator(settings=settings, db=db, router=ai_router, whatsapp=whatsapp)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await db.init()
        yield

    app = FastAPI(
        title="Spyne WhatsApp Car Dent-Repair Bot",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.state.settings = settings
    app.state.db = db
    app.state.ai_router = ai_router
    app.state.whatsapp = whatsapp
    app.state.orchestrator = orchestrator

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.mount("/media", StaticFiles(directory=str(settings.storage_dir)), name="media")
    app.mount("/samples", StaticFiles(directory=str(settings.assets_dir)), name="samples")

    app.include_router(webhook.router)
    app.include_router(simulator.router)
    app.include_router(jobs.router)

    frontend_dist = settings.assets_dir.parent.parent.parent / "frontend" / "dist"
    if frontend_dist.exists():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    return app


app = create_app()
