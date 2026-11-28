"""Pydantic schemas for WhatsApp webhooks, AI repair reports, and simulator APIs."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class RepairMode(str, Enum):
    DENT_ONLY = "dent_only"
    SHOWROOM = "showroom"
    FULL_DETAIL = "full_detail"


class ProviderPreference(str, Enum):
    AUTO = "auto"
    GEMINI = "gemini"
    OPENAI = "openai"
    QWEN = "qwen"
    NEMOTRON = "nemotron"
    DEMO = "demo"


class JobStatus(str, Enum):
    PENDING = "pending"
    INSPECTING = "inspecting"
    REPAIRING = "repairing"
    COMPLETED = "completed"
    FAILED = "failed"


class DamageZone(BaseModel):
    area: str = Field(description="Vehicle panel or component name")
    damage_type: str = Field(description="dent, crease, scratch, scuff, or paint_chip")
    severity: str = Field(description="minor, moderate, or severe")
    description: str = Field(description="Brief visual observation")


class DamageReport(BaseModel):
    vehicle_summary: str
    overall_severity: str
    estimated_repair_hours: str
    estimated_cost_range: str
    repair_notes: str
    zones: list[DamageZone] = Field(default_factory=list)


class QuickReplyButton(BaseModel):
    id: str
    title: str


class RepairJobResponse(BaseModel):
    id: str
    source: str
    sender_id: str
    mode: RepairMode
    provider_requested: str
    provider_used: str | None = None
    status: JobStatus
    caption: str = ""
    before_url: str
    after_url: str | None = None
    damage_report: DamageReport | None = None
    error_message: str | None = None
    latency_ms: int | None = None
    created_at: str
    updated_at: str


class ChatMessageResponse(BaseModel):
    id: str
    sender_id: str
    direction: str
    msg_type: str
    text: str = ""
    image_url: str | None = None
    job_id: str | None = None
    buttons: list[QuickReplyButton] = Field(default_factory=list)
    created_at: str


class SampleCarResponse(BaseModel):
    id: str
    title: str
    subtitle: str
    vehicle_summary: str
    before_url: str
    default_caption: str


class ProviderStatusResponse(BaseModel):
    active_preference: ProviderPreference
    allow_demo_fallback: bool
    gemini_configured: bool
    gemini_image_model: str
    openai_configured: bool
    openai_image_model: str
    qwen_configured: bool = False
    nemotron_configured: bool = False
    whatsapp_outbound_configured: bool
    whatsapp_signature_enforced: bool
    whatsapp_graph_version: str


class ProviderUpdateRequest(BaseModel):
    provider: ProviderPreference


class SimulatorTextRequest(BaseModel):
    sender_id: str = "demo-user-1"
    text: str
    button_id: str | None = None


class WebhookEventResponse(BaseModel):
    id: str
    direction: str
    endpoint: str
    status_code: int
    signature_valid: bool | None = None
    headers: dict[str, Any] = Field(default_factory=dict)
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class WebhookTestRequest(BaseModel):
    sender_id: str = "+15550199999"
    text: str = "Hi, can you fix the dents on my car?"
    include_valid_signature: bool = True
