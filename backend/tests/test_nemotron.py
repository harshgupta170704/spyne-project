"""Nemotron provider: OpenRouter key rotation on quota errors and fallback behaviour."""

import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from app.config import Settings
from app.schemas import RepairMode
from app.services.ai.nemotron_provider import NemotronRepairProvider

REPORT_JSON = json.dumps(
    {
        "vehicle_summary": "Red hatchback, front view",
        "overall_severity": "minor",
        "estimated_repair_hours": "2 - 3 hours",
        "estimated_cost_range": "$150 - $250",
        "repair_notes": "PDR on bonnet.",
        "zones": [{"area": "Bonnet", "damage_type": "dent", "severity": "minor", "description": "Small dent"}],
    }
)


class QuotaError(Exception):
    status_code = 429


class FakeClient:
    """Minimal stand-in for AsyncOpenAI: key 'bad' always hits quota, others return a report."""

    def __init__(self, api_key: str, calls: list[str]) -> None:
        self.api_key = api_key
        self.calls = calls
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.calls.append(self.api_key)
        if self.api_key.startswith("bad"):
            raise QuotaError("Error code: 429 - rate limit exceeded")
        content = "" if "plugins" in kwargs.get("extra_body", {}) else REPORT_JSON
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def _settings(tmp_path: Path, openrouter_keys: str, nemotron_key: str = "") -> Settings:
    return Settings(
        app_env="test",
        openrouter_api_key=openrouter_keys,
        nemotron_api_key=nemotron_key,
        storage_dir=tmp_path / "storage",
        db_path=tmp_path / "test.db",
    )


def _jpeg() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (320, 240), (150, 30, 30)).save(buf, format="JPEG")
    return buf.getvalue()


def _provider(settings: Settings, calls: list[str]) -> NemotronRepairProvider:
    provider = NemotronRepairProvider(settings)
    provider._client = lambda api_key, base_url: FakeClient(api_key, calls)  # type: ignore[method-assign]
    return provider


async def test_rotates_to_next_key_on_quota_error(tmp_path: Path) -> None:
    calls: list[str] = []
    provider = _provider(_settings(tmp_path, "bad-key-1,good-key-2"), calls)

    result = await provider.repair_car(_jpeg(), mode=RepairMode.DENT_ONLY, caption="")

    assert calls[0] == "bad-key-1"
    assert "good-key-2" in calls
    assert result.damage_report.vehicle_summary == "Red hatchback, front view"
    assert result.provider_name == "nemotron"


async def test_all_keys_exhausted_returns_fallback_report(tmp_path: Path) -> None:
    calls: list[str] = []
    provider = _provider(_settings(tmp_path, "bad-1,bad-2"), calls)

    result = await provider.repair_car(_jpeg(), mode=RepairMode.DENT_ONLY, caption="")

    assert calls == ["bad-1", "bad-2"]
    assert "quota" in result.damage_report.repair_notes
    assert result.repaired_bytes


async def test_openrouter_key_in_nemotron_var_is_used(tmp_path: Path) -> None:
    calls: list[str] = []
    provider = _provider(_settings(tmp_path, "", nemotron_key="sk-or-v1-test"), calls)

    result = await provider.repair_car(_jpeg(), mode=RepairMode.DENT_ONLY, caption="")

    assert calls and calls[0] == "sk-or-v1-test"
    assert result.damage_report.vehicle_summary == "Red hatchback, front view"
