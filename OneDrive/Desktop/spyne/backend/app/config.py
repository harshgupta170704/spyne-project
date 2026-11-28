"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: Literal["development", "production", "test"] = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    public_base_url: str = "http://localhost:8000"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # AI provider routing
    ai_provider: Literal["auto", "gemini", "openai", "qwen", "nemotron", "demo"] = "auto"
    ai_allow_demo_fallback: bool = True

    # Google Gemini
    gemini_api_key: str = ""
    gemini_vision_model: str = "gemini-2.5-flash"
    gemini_image_model: str = "gemini-2.5-flash-image"

    # OpenAI
    openai_api_key: str = ""
    openai_vision_model: str = "gpt-4o-mini"
    openai_image_model: str = "gpt-image-1.5"

    # Qwen (Alibaba DashScope)
    qwen_api_key: str = ""
    qwen_base_url: str = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    qwen_vl_model: str = "qwen-vl-max"
    qwen_text_model: str = "qwen-plus"

    # OpenRouter (supports NVIDIA Nemotron VL free + Web Search + Image Edit when funded)
    # Supports comma-separated keys for automatic rotation: key1,key2,key3
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    @property
    def openrouter_keys(self) -> list[str]:
        """Return all OpenRouter keys as a list (supports comma-separated rotation)."""
        raw = self.openrouter_api_key.strip()
        if not raw:
            return []
        return [k.strip() for k in raw.split(",") if k.strip()]

    # NVIDIA Nemotron (direct NIM nvapi-... or via OpenRouter sk-or-v1-...)
    nemotron_api_key: str = ""
    nemotron_base_url: str = "https://integrate.api.nvidia.com/v1"
    nemotron_vl_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    nemotron_text_model: str = "nvidia/nemotron-3-ultra-550b-a55b"

    # Meta WhatsApp Cloud API
    whatsapp_graph_version: str = "v26.0"
    whatsapp_verify_token: str = "spyne_verify_token_change_me"
    whatsapp_app_secret: str = ""
    whatsapp_access_token: str = ""
    whatsapp_phone_number_id: str = ""
    whatsapp_allow_unsigned_local: bool = True

    # Media & storage
    max_image_bytes: int = 10 * 1024 * 1024
    max_image_dimension: int = 4096
    storage_dir: Path = Field(default_factory=lambda: BASE_DIR / "storage")
    assets_dir: Path = Field(default_factory=lambda: BASE_DIR / "assets" / "samples")
    db_path: Path = Field(default_factory=lambda: BASE_DIR / "storage" / "spyne_bot.db")

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def whatsapp_outbound_configured(self) -> bool:
        return bool(self.whatsapp_access_token.strip() and self.whatsapp_phone_number_id.strip())

    @property
    def gemini_configured(self) -> bool:
        return bool(self.gemini_api_key.strip())

    @property
    def openai_configured(self) -> bool:
        return bool(self.openai_api_key.strip())

    @property
    def qwen_configured(self) -> bool:
        return bool(self.qwen_api_key.strip())

    @property
    def nemotron_configured(self) -> bool:
        return bool(self.nemotron_api_key.strip() or self.openrouter_api_key.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
