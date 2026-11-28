"""Provider router — auto-selects across Nemotron, Gemini, OpenAI, Qwen, Demo."""

import logging

from app.config import Settings
from app.schemas import ProviderPreference, RepairMode
from app.services.ai.base import AIRepairProvider, RepairResult
from app.services.ai.demo_provider import DemoRepairProvider
from app.services.ai.gemini_provider import GeminiRepairProvider
from app.services.ai.nemotron_provider import NemotronRepairProvider
from app.services.ai.openai_provider import OpenAIRepairProvider
from app.services.ai.qwen_provider import QwenRepairProvider

logger = logging.getLogger(__name__)


class RepairRouter:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.preference = ProviderPreference(settings.ai_provider)
        self.providers: dict[str, AIRepairProvider] = {
            "gemini": GeminiRepairProvider(settings),
            "openai": OpenAIRepairProvider(settings),
            "qwen": QwenRepairProvider(settings),
            "nemotron": NemotronRepairProvider(settings),
            "demo": DemoRepairProvider(settings),
        }

    def _ordered_candidates(self, requested: ProviderPreference) -> list[AIRepairProvider]:
        if requested == ProviderPreference.DEMO:
            return [self.providers["demo"]]
        if requested == ProviderPreference.GEMINI:
            return [self.providers["gemini"]] + (
                [self.providers["demo"]] if self.settings.ai_allow_demo_fallback else []
            )
        if requested == ProviderPreference.OPENAI:
            return [self.providers["openai"]] + (
                [self.providers["demo"]] if self.settings.ai_allow_demo_fallback else []
            )
        if requested == ProviderPreference.QWEN:
            return [self.providers["qwen"]] + (
                [self.providers["demo"]] if self.settings.ai_allow_demo_fallback else []
            )
        if requested == ProviderPreference.NEMOTRON:
            return [self.providers["nemotron"]] + (
                [self.providers["demo"]] if self.settings.ai_allow_demo_fallback else []
            )
        # AUTO: Nemotron → Gemini → Qwen → OpenAI → Demo
        candidates: list[AIRepairProvider] = [
            self.providers[name]
            for name in ("nemotron", "gemini", "qwen", "openai")
            if self.providers[name].is_configured()
        ]
        candidates.append(self.providers["demo"])
        return candidates

    async def repair(
        self,
        image_bytes: bytes,
        *,
        mode: RepairMode,
        caption: str,
        raw_sha256: str = "",
        mask_bytes: bytes | None = None,
        preference_override: ProviderPreference | None = None,
    ) -> RepairResult:
        requested = preference_override or self.preference
        candidates = self._ordered_candidates(requested)
        last_error: Exception | None = None

        for provider in candidates:
            if not provider.is_configured():
                continue
            try:
                return await provider.repair_car(
                    image_bytes,
                    mode=mode,
                    caption=caption,
                    raw_sha256=raw_sha256,
                    mask_bytes=mask_bytes,
                )
            except Exception as exc:
                logger.warning("Provider '%s' failed: %s — trying next.", provider.name, exc)
                last_error = exc

        if last_error:
            raise last_error
        raise RuntimeError(f"No provider available for '{requested.value}'.")
