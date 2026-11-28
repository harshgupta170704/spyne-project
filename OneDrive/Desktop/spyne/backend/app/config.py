"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed runtime settings for the Spyne WhatsApp dent-repair application."""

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
    ai_provider: Literal["auto", "gemini", "openai", "demo"] = "auto"
    ai_allow_demo_fallback: bool = True

    gemini_api_key: str = ""
    gemini_vision_model: str = "gemini-2.5-flash"
    gemini_image_model: str = "gemini-2.5-flash-image"

    openai_api_key: str = ""
    openai_vision_model: str = "gpt-4o-mini"
    openai_image_model: str = "gpt-image-1.5"

    # Meta WhatsApp Cloud API
    whatsapp_graph_version: str = "v26.0"
    whatsapp_verify_token: str = "spyne_verify_token_change_me"
    whatsapp_app_secret: str = ""
    whatsapp_access_token: str = ""
    whatsapp_phone_number_id: str = ""
    whatsapp_allow_unsigned_local: bool = True

    # Media & storage limits
    max_image_bytes: int = 10 * 1024 * 1024
    max_image_dimension: int = 4096
    storage_dir: Path = Field(default_factory=lambda: BASE_DIR / "storage")
    assets_dir: Path = Field(default_factory=lambda: BASE_DIR / "assets" / "samples")
    db_path: Path = Field(default_factory=lambda: BASE_DIR / "storage" / "spyne_bot.db")

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def whatsapp_outbound_configured(self) -> bool:
        return bool(self.whatsapp_access_token.strip() and self.whatsapp_phone_number_id.strip())

    @property
    def gemini_configured(self) -> bool:
        return bool(self.gemini_api_key.strip())

    @property
    def openai_configured(self) -> bool:
        return bool(self.openai_api_key.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
