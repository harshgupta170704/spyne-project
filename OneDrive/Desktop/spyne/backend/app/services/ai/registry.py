"""Provider router handling auto selection, explicit overrides, and graceful demo fallback."""

import logging

from app.config import Settings
from app.schemas import ProviderPreference, RepairMode
from app.services.ai.base import AIRepairProvider, RepairResult
from app.services.ai.demo_provider import DemoRepairProvider
from app.services.ai.gemini_provider import GeminiRepairProvider
from app.services.ai.openai_provider import OpenAIRepairProvider


logger = logging.getLogger(__name__)


class RepairRouter:
    """Routes dent-repair requests across configured AI backends."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.preference = ProviderPreference(settings.ai_provider)
        self.providers: dict[str, AIRepairProvider] = {
            "gemini": GeminiRepairProvider(settings),
            "openai": OpenAIRepairProvider(settings),
            "demo": DemoRepairProvider(settings),
        }

    def _ordered_candidates(self, requested: ProviderPreference) -> list[AIRepairProvider]:
        if requested == ProviderPreference.DEMO:
            return [self.providers["demo"]]

        if requested == ProviderPreference.GEMINI:
            order = [self.providers["gemini"]]
            if self.settings.ai_allow_demo_fallback:
                order.append(self.providers["demo"])
            return order

        if requested == ProviderPreference.OPENAI:
            order = [self.providers["openai"]]
            if self.settings.ai_allow_demo_fallback:
                order.append(self.providers["demo"])
            return order

        # AUTO mode: prefer configured Gemini -> configured OpenAI -> Demo
        candidates: list[AIRepairProvider] = []
        for name in ("gemini", "openai"):
            provider = self.providers[name]
            if provider.is_configured():
                candidates.append(provider)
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
                logger.warning("Provider '%s' failed (%s); checking next fallback.", provider.name, exc)
                last_error = exc

        if last_error is not None:
            raise last_error
        raise RuntimeError(f"Requested provider '{requested.value}' is not configured.")
