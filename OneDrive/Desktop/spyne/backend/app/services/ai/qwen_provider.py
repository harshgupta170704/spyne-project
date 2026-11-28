"""Qwen-VL provider — uses Alibaba DashScope Qwen-VL for vision damage analysis
   combined with the local HSV paint restoration engine for the actual pixel repair."""

import asyncio
import base64
import json
import logging
from io import BytesIO

from openai import AsyncOpenAI
from PIL import Image

from app.config import Settings
from app.schemas import DamageReport, DamageZone, RepairMode
from app.services.ai.base import AIRepairProvider, RepairResult, build_inspection_prompt
from app.services.image_utils import match_output_dimensions, resize_for_ai_edit

logger = logging.getLogger(__name__)

QWEN_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
QWEN_VL_MODEL = "qwen-vl-max"
QWEN_TEXT_MODEL = "qwen-plus"


def _build_qwen_inspection_prompt(caption: str) -> str:
    user_note = f"User note: {caption}" if caption else ""
    return (
        "You are a professional automotive body-shop estimator and AI vehicle damage inspector.\n"
        "Examine this car photograph carefully and return ONLY valid JSON (no markdown, no explanation) "
        "with exactly these fields:\n"
        "{\n"
        '  "vehicle_summary": "Brief description: color, body style, approximate make, camera angle",\n'
        '  "overall_severity": "minor | moderate | severe",\n'
        '  "estimated_repair_hours": "e.g. 4 - 6 hours",\n'
        '  "estimated_cost_range": "e.g. $280 - $450",\n'
        '  "repair_notes": "What body work is needed: PDR, panel replacement, paint blend, etc.",\n'
        '  "zones": [\n'
        '    {\n'
        '      "area": "Panel/location name",\n'
        '      "damage_type": "dent | crease | scratch | scuff | rust | paint_chip",\n'
        '      "severity": "minor | moderate | severe",\n'
        '      "description": "Specific damage detail"\n'
        '    }\n'
        "  ]\n"
        "}\n"
        "List ALL visible damage zones. If the car is heavily rusted or oxidized, include each affected panel.\n"
        f"{user_note}"
    )


class QwenRepairProvider(AIRepairProvider):
    """Uses Qwen-VL to intelligently analyse vehicle damage, then applies local paint restoration."""

    name = "qwen"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def is_configured(self) -> bool:
        return self.settings.qwen_configured

    def _client(self) -> AsyncOpenAI:
        return AsyncOpenAI(
            api_key=self.settings.qwen_api_key,
            base_url=self.settings.qwen_base_url or QWEN_BASE_URL,
            timeout=60.0,
        )

    async def _inspect_damage_qwen(
        self,
        client: AsyncOpenAI,
        image_bytes: bytes,
        caption: str,
    ) -> DamageReport:
        """Call Qwen-VL to get a structured JSON damage assessment."""
        b64 = base64.b64encode(image_bytes).decode("ascii")
        prompt = _build_qwen_inspection_prompt(caption)

        try:
            resp = await client.chat.completions.create(
                model=self.settings.qwen_vl_model or QWEN_VL_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                            },
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
                max_tokens=800,
                timeout=45.0,
            )
            raw = resp.choices[0].message.content or "{}"
            # Strip any accidental markdown fences
            raw = raw.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            data = json.loads(raw)
            zones = [
                DamageZone(
                    area=z.get("area", "Body panel"),
                    damage_type=z.get("damage_type", "dent"),
                    severity=z.get("severity", "moderate"),
                    description=z.get("description", ""),
                )
                for z in data.get("zones", [])
            ]
            return DamageReport(
                vehicle_summary=data.get("vehicle_summary", "Vehicle"),
                overall_severity=data.get("overall_severity", "moderate"),
                estimated_repair_hours=data.get("estimated_repair_hours", "3 - 5 hours"),
                estimated_cost_range=data.get("estimated_cost_range", "$200 - $400"),
                repair_notes=data.get("repair_notes", ""),
                zones=zones or [
                    DamageZone(
                        area="Body",
                        damage_type="dent",
                        severity="moderate",
                        description="Qwen-VL analysis complete.",
                    )
                ],
            )
        except Exception as exc:
            logger.warning("Qwen-VL inspection error: %s", exc)
            return DamageReport(
                vehicle_summary="Vehicle (Qwen-VL analysis unavailable)",
                overall_severity="moderate",
                estimated_repair_hours="3 - 5 hours",
                estimated_cost_range="$200 - $400",
                repair_notes="Qwen-VL could not parse a full report; local repair engine applied.",
                zones=[
                    DamageZone(
                        area="Exterior body panel",
                        damage_type="dent",
                        severity="moderate",
                        description=str(exc)[:120],
                    )
                ],
            )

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
            raise RuntimeError("QWEN_API_KEY is not configured.")

        # 1. Resize to 1024px for Qwen-VL (saves tokens and avoids upload limits)
        with Image.open(BytesIO(image_bytes)) as orig:
            orig_size = orig.size
        prepared_jpg, _ = resize_for_ai_edit(image_bytes, max_side=1024)
        # Convert PNG→JPEG for Qwen (smaller payload)
        with Image.open(BytesIO(prepared_jpg)) as tmp:
            jbuf = BytesIO()
            tmp.convert("RGB").save(jbuf, format="JPEG", quality=88)
            prepared_jpg = jbuf.getvalue()

        client = self._client()

        # 2. Qwen-VL damage analysis (runs first so report is ready)
        damage_report = await self._inspect_damage_qwen(client, prepared_jpg, caption)

        # 3. Local HSV paint restoration (Qwen doesn't have image-editing API)
        #    Import here to avoid circular deps at module level
        from app.services.ai.demo_provider import (
            _detect_damage_mask,
            _get_dominant_paint_color,
            _apply_paint_restoration,
            _post_process_repaired,
        )
        import numpy as np

        with Image.open(BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.uint8)

        # Honour user brush mask if provided
        fill_mask = None
        if mask_bytes:
            with Image.open(BytesIO(mask_bytes)) as m_img:
                alpha_arr = np.asarray(
                    m_img.convert("RGBA").resize(orig_size, Image.Resampling.NEAREST)
                )[:, :, 3]
            brush_mask = alpha_arr < 128
            if np.any(brush_mask):
                auto = _detect_damage_mask(arr)
                fill_mask = brush_mask | auto

        if fill_mask is None:
            fill_mask = _detect_damage_mask(arr)

        dominant_color = _get_dominant_paint_color(arr, fill_mask)
        repaired_arr = _apply_paint_restoration(arr, fill_mask, dominant_color)
        out_img = _post_process_repaired(Image.fromarray(repaired_arr), mode)

        buf = BytesIO()
        out_img.save(buf, format="JPEG", quality=93, optimize=True)
        final_bytes = match_output_dimensions(buf.getvalue(), orig_size)

        return RepairResult(
            repaired_bytes=final_bytes,
            mime_type="image/jpeg",
            damage_report=damage_report,
            provider_name=self.name,
        )
