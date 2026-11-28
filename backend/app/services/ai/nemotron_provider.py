"""NVIDIA Nemotron provider supporting both OpenRouter (nemotron-3.5-super-vl:free + Web Search)
and NVIDIA NIM direct API, paired with local HSV paint restoration."""

import base64
import json
import logging
from io import BytesIO
from typing import Any

import numpy as np
from openai import AsyncOpenAI
from PIL import Image

from app.config import Settings
from app.schemas import DamageReport, DamageZone, RepairMode
from app.services.ai.base import AIRepairProvider, RepairResult
from app.services.image_utils import match_output_dimensions, resize_for_ai_edit

logger = logging.getLogger(__name__)

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
NIM_NEMOTRON_VL_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
OPENROUTER_NEMOTRON_VL_MODEL = "nvidia/nemotron-3.5-super-vl:free"


def _normalize_severity(raw: Any) -> str:
    val = str(raw or "moderate").strip().lower()
    if val in {"high", "severe", "major", "critical"}:
        return "severe"
    if val in {"low", "minor", "light"}:
        return "minor"
    return "moderate"


def _normalize_hours(raw: Any) -> str:
    if isinstance(raw, (int, float)):
        return f"{int(raw)} hours" if raw == int(raw) else f"{raw} hours"
    text = str(raw or "").strip()
    return text or "3 - 5 hours"


_QUOTA_MARKERS = ("429", "quota", "rate_limit", "rate limit", "daily", "insufficient", "402")


def _is_quota_error(exc: Exception) -> bool:
    """True for rate-limit / quota / credit errors that warrant trying the next API key."""
    status = getattr(exc, "status_code", None)
    if status in (402, 429):
        return True
    err = str(exc).lower()
    return any(marker in err for marker in _QUOTA_MARKERS)


def _fallback_report(note: str) -> DamageReport:
    """Generic report used when the vision model is unavailable; the local paint engine still runs."""
    return DamageReport(
        vehicle_summary="Customer vehicle (Nemotron fallback summary)",
        overall_severity="moderate",
        estimated_repair_hours="3 - 5 hours",
        estimated_cost_range="$220 - $420",
        repair_notes=f"Local repair applied ({note}).",
        zones=[
            DamageZone(
                area="Exterior body",
                damage_type="dent",
                severity="moderate",
                description="Detected surface dent and paint abrasion targeted for restoration.",
            )
        ],
    )


def _build_nemotron_prompt(caption: str) -> str:
    user_note = f"User caption: {caption}" if caption else ""
    return (
        "You are a professional automotive body-shop estimator and AI vehicle damage inspector.\n"
        "Carefully examine this car photo for all visible body damage.\n"
        "Return ONLY a valid JSON object (no markdown, no explanation) with these exact string/list fields:\n"
        "{\n"
        '  "vehicle_summary": "color, body style, approximate make/model, camera angle",\n'
        '  "overall_severity": "minor | moderate | severe",\n'
        '  "estimated_repair_hours": "e.g. 4 - 6 hours",\n'
        '  "estimated_cost_range": "e.g. $280 - $450 USD",\n'
        '  "repair_notes": "specific bodywork needed: PDR, panel replacement, paint blend, etc.",\n'
        '  "zones": [\n'
        '    {\n'
        '      "area": "exact panel/location",\n'
        '      "damage_type": "dent | crease | scratch | scuff | rust | paint_chip",\n'
        '      "severity": "minor | moderate | severe",\n'
        '      "description": "precise damage detail"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        f"{user_note}"
    )


class NemotronRepairProvider(AIRepairProvider):
    """Uses NVIDIA Nemotron-3.5-Super-VL (via OpenRouter or NIM) + Web Search + local paint fill."""

    name = "nemotron"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def is_configured(self) -> bool:
        return self.settings.nemotron_configured

    def _resolve_endpoints(self) -> list[tuple[str, str, str, bool]]:
        """Return list of (api_key, base_url, model_id, is_openrouter) to try in order."""
        endpoints = []

        # OpenRouter keys (comma-separated rotation)
        or_keys = self.settings.openrouter_keys
        or_base = self.settings.openrouter_base_url or OPENROUTER_BASE_URL
        or_model = self.settings.nemotron_vl_model
        if not or_model or or_model == NIM_NEMOTRON_VL_MODEL:
            or_model = OPENROUTER_NEMOTRON_VL_MODEL
        nem_key = self.settings.nemotron_api_key.strip()
        # An OpenRouter key placed in NEMOTRON_API_KEY is treated as one more OpenRouter key.
        if nem_key.startswith("sk-or-") and nem_key not in or_keys:
            or_keys = [*or_keys, nem_key]
        for k in or_keys:
            endpoints.append((k, or_base, or_model, True))

        # Direct NVIDIA NIM key
        if nem_key and not nem_key.startswith("sk-or-"):
            endpoints.append((
                nem_key,
                self.settings.nemotron_base_url or NVIDIA_BASE_URL,
                self.settings.nemotron_vl_model or NIM_NEMOTRON_VL_MODEL,
                False,
            ))

        return endpoints

    def _client(self, api_key: str, base_url: str) -> AsyncOpenAI:
        return AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=90.0,
        )

    @staticmethod
    def _parse_report_json(raw: str) -> DamageReport:
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            cleaned = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:]).strip()
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            start = cleaned.index("{")
            end = cleaned.rindex("}") + 1
            data = json.loads(cleaned[start:end])

        zones = [
            DamageZone(
                area=str(z.get("area", "Body panel")),
                damage_type=str(z.get("damage_type", "dent")),
                severity=_normalize_severity(z.get("severity")),
                description=str(z.get("description", "")),
            )
            for z in (data.get("zones") or [])
            if isinstance(z, dict)
        ]
        return DamageReport(
            vehicle_summary=str(data.get("vehicle_summary") or "Customer vehicle"),
            overall_severity=_normalize_severity(data.get("overall_severity")),
            estimated_repair_hours=_normalize_hours(data.get("estimated_repair_hours")),
            estimated_cost_range=str(data.get("estimated_cost_range") or "$220 - $420"),
            repair_notes=str(data.get("repair_notes") or "Structural body and paint repair required."),
            zones=zones
            or [
                DamageZone(
                    area="Exterior body",
                    damage_type="dent",
                    severity="moderate",
                    description="Nemotron-VL inspection completed.",
                )
            ],
        )

    async def _inspect_damage(
        self,
        client: AsyncOpenAI,
        model: str,
        is_openrouter: bool,
        image_bytes: bytes,
        caption: str,
    ) -> DamageReport:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        prompt = _build_nemotron_prompt(caption)

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }
            ],
            "max_tokens": 2000,
            "temperature": 0.1,
        }
        if is_openrouter:
            kwargs["extra_body"] = {"reasoning": {"effort": "low"}}

        try:
            resp = await client.chat.completions.create(**kwargs)
            raw = resp.choices[0].message.content or "{}"
            return self._parse_report_json(raw)
        except Exception as exc:
            # Quota/rate-limit errors must propagate so repair_car can rotate to the next key.
            if _is_quota_error(exc):
                raise
            logger.warning("Nemotron-VL inspection error: %s", exc)
            return _fallback_report(f"Nemotron note: {str(exc)[:100]}")

    async def _search_repair_guidance(
        self,
        client: AsyncOpenAI,
        model: str,
        is_openrouter: bool,
        report: DamageReport,
    ) -> str:
        """Query LLM with live web search (OpenRouter web plugin) for repair cost/method grounding."""
        if not is_openrouter or not report.zones:
            return ""
        zone_summary = ", ".join(f"{z.area} {z.damage_type}" for z in report.zones[:3])
        query = (
            f"For a {report.vehicle_summary} with {report.overall_severity} damage ({zone_summary}), "
            "give a concise 2-sentence body-shop estimate covering typical cost range and whether "
            "paintless dent repair (PDR) or full panel repainting is needed."
        )
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": query}],
                max_tokens=2200,
                extra_body={
                    "plugins": [{"id": "web", "max_results": 2}],
                    "reasoning": {"effort": "low"},
                },
            )
            text = (resp.choices[0].message.content or "").strip()
            return text[:900]
        except Exception as exc:
            logger.debug("OpenRouter web search skipped: %s", exc)
            return ""

    async def repair_car(
        self,
        image_bytes: bytes,
        *,
        mode: RepairMode,
        caption: str,
        raw_sha256: str = "",
        mask_bytes: bytes | None = None,
    ) -> RepairResult:
        if not self.is_configured():
            raise RuntimeError("Neither OPENROUTER_API_KEY nor NEMOTRON_API_KEY is configured.")

        endpoints = self._resolve_endpoints()
        with Image.open(BytesIO(image_bytes)) as orig:
            orig_size = orig.size

        prepared, _ = resize_for_ai_edit(image_bytes, max_side=1024)
        with Image.open(BytesIO(prepared)) as tmp:
            jbuf = BytesIO()
            tmp.convert("RGB").save(jbuf, format="JPEG", quality=88)
            prepared_jpg = jbuf.getvalue()

        damage_report = None
        search_note = ""

        for idx, (api_key, base_url, model, is_openrouter) in enumerate(endpoints):
            client = self._client(api_key, base_url)
            try:
                damage_report = await self._inspect_damage(client, model, is_openrouter, prepared_jpg, caption)
                try:
                    search_note = await self._search_repair_guidance(client, model, is_openrouter, damage_report)
                except Exception:
                    search_note = ""
                logger.info("Used OpenRouter key #%d (...%s)", idx + 1, api_key[-8:])
                break
            except Exception as exc:
                if _is_quota_error(exc):
                    logger.warning("Key #%d (...%s) quota hit — rotating to next key.", idx + 1, api_key[-8:])
                    continue
                raise

        if damage_report is None:
            damage_report = _fallback_report("all API keys hit their quota")

        if search_note:
            damage_report.repair_notes = f"{damage_report.repair_notes}\n\nWeb-Grounded Benchmark: {search_note}".strip()

        from app.services.ai.demo_provider import (
            _apply_paint_restoration,
            _detect_damage_mask,
            _get_dominant_paint_color,
            _post_process_repaired,
        )

        with Image.open(BytesIO(image_bytes)) as img_rgb:
            arr = np.asarray(img_rgb.convert("RGB"), dtype=np.uint8)

        fill_mask = None
        if mask_bytes:
            with Image.open(BytesIO(mask_bytes)) as m_img:
                alpha_arr = np.asarray(
                    m_img.convert("RGBA").resize(orig_size, Image.Resampling.NEAREST)
                )[:, :, 3]
            brush_mask = alpha_arr < 128
            if np.any(brush_mask):
                fill_mask = brush_mask | _detect_damage_mask(arr)

        if fill_mask is None:
            fill_mask = _detect_damage_mask(arr)

        dominant_color = _get_dominant_paint_color(arr, fill_mask)
        repaired_arr = _apply_paint_restoration(arr, fill_mask, dominant_color)
        out_img = _post_process_repaired(Image.fromarray(repaired_arr), mode)

        buf = BytesIO()
        out_img.save(buf, format="JPEG", quality=95, optimize=True)
        final_bytes = match_output_dimensions(buf.getvalue(), orig_size)

        return RepairResult(
            repaired_bytes=final_bytes,
            mime_type="image/jpeg",
            damage_report=damage_report,
            provider_name=self.name,
        )
