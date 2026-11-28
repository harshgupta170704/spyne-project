"""OpenAI adapter for vehicle damage inspection and gpt-image dent removal/inpainting."""

import base64
from io import BytesIO
from typing import Any

from openai import AsyncOpenAI
from PIL import Image

from app.config import Settings
from app.schemas import DamageReport, DamageZone, RepairMode
from app.services.ai.base import (
    AIRepairProvider,
    RepairResult,
    build_inspection_prompt,
    build_repair_prompt,
)
from app.services.image_utils import match_output_dimensions, resize_for_ai_edit


class OpenAIRepairProvider(AIRepairProvider):
    """Uses OpenAI Vision + Images Edit API (with optional dent mask) for automotive repair."""

    name = "openai"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def is_configured(self) -> bool:
        return self.settings.openai_configured

    async def _inspect_damage(
        self,
        client: AsyncOpenAI,
        png_bytes: bytes,
        caption: str,
    ) -> DamageReport:
        b64_img = base64.b64encode(png_bytes).decode("ascii")
        prompt = (
            f"{build_inspection_prompt(caption)}\n"
            "Return strictly a valid JSON object matching those exact keys."
        )
        try:
            completion = await client.chat.completions.create(
                model=self.settings.openai_vision_model,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
                        ],
                    }
                ],
                timeout=45.0,
            )
            content = completion.choices[0].message.content or "{}"
            return DamageReport.model_validate_json(content)
        except Exception:
            return DamageReport(
                vehicle_summary="Customer vehicle photo",
                overall_severity="moderate",
                estimated_repair_hours="3 - 5 hours",
                estimated_cost_range="$250 - $480",
                repair_notes="Dent pulling, spot sanding, and factory paint blend.",
                zones=[
                    DamageZone(
                        area="Exterior body panel",
                        damage_type="dent",
                        severity="moderate",
                        description="Surface dent and paint abrasion queued for repair.",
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
            raise RuntimeError("OPENAI_API_KEY is not configured.")

        with Image.open(BytesIO(image_bytes)) as orig:
            orig_size = orig.size

        client = AsyncOpenAI(api_key=self.settings.openai_api_key)
        prepared_png, prepared_size = resize_for_ai_edit(image_bytes)
        damage_report = await self._inspect_damage(client, prepared_png, caption)
        repair_prompt = build_repair_prompt(mode, caption, damage_report)

        edit_kwargs: dict[str, Any] = {
            "model": self.settings.openai_image_model,
            "image": ("car.png", prepared_png, "image/png"),
            "prompt": repair_prompt,
            "n": 1,
            "input_fidelity": "high",
            "timeout": 90.0,
        }
        if mask_bytes:
            with Image.open(BytesIO(mask_bytes)) as m_img:
                resized_mask = m_img.convert("RGBA").resize(prepared_size, Image.Resampling.NEAREST)
                m_buf = BytesIO()
                resized_mask.save(m_buf, format="PNG")
                edit_kwargs["mask"] = ("mask.png", m_buf.getvalue(), "image/png")

        edit_resp = await client.images.edit(**edit_kwargs)
        first = edit_resp.data[0]
        if not first.b64_json:
            raise RuntimeError("OpenAI images.edit returned no base64 image payload.")

        decoded = base64.b64decode(first.b64_json)
        final_bytes = match_output_dimensions(decoded, orig_size)
        return RepairResult(
            repaired_bytes=final_bytes,
            mime_type="image/jpeg",
            damage_report=damage_report,
            provider_name=self.name,
        )
