"""AI repair provider interfaces and shared automotive restoration prompts."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from app.schemas import DamageReport, RepairMode


@dataclass
class RepairResult:
    """Output produced by an AI car dent-repair provider."""

    repaired_bytes: bytes
    mime_type: str
    damage_report: DamageReport
    provider_name: str


def build_inspection_prompt(caption: str) -> str:
    """Build structured automotive damage inspection prompt."""
    user_note = f"User note: {caption}" if caption else "User note: None provided."
    return (
        "You are an expert automotive body-shop estimator and Spyne AI vehicle inspector.\n"
        "Inspect the uploaded car photograph and return a concise JSON assessment matching the schema:\n"
        "- vehicle_summary: Short description (color, body style, approximate make/angle)\n"
        "- overall_severity: minor | moderate | severe\n"
        "- estimated_repair_hours: realistic shop time estimate (e.g., '4 - 6 hours')\n"
        "- estimated_cost_range: realistic INR/USD estimate range (e.g., '$250 - $450')\n"
        "- repair_notes: brief summary of body work needed (PDR, sanding, primer, clear coat)\n"
        "- zones: list of damaged areas with area, damage_type (dent|crease|scratch|scuff|paint_chip), "
        "severity (minor|moderate|severe), and description.\n"
        "If no obvious dents are visible, report minor cosmetic wear and recommend surface detailing.\n"
        f"{user_note}"
    )


def build_repair_prompt(
    mode: RepairMode,
    caption: str,
    report: DamageReport | None = None,
    *,
    mask_hint: str = "",
) -> str:
    """Build image-editing instructions preserving vehicle identity while fixing body damage."""
    damage_focus = ""
    if report and report.zones:
        zone_list = "; ".join(f"{z.area} ({z.damage_type}: {z.description})" for z in report.zones[:5])
        damage_focus = f"Specifically target these detected issues: {zone_list}. "

    mask_section = f"{mask_hint} " if mask_hint else ""
    user_note = f"Additional user instruction (apply only if automotive repair-related): {caption}. " if caption else ""

    base_preservation = (
        "Strictly preserve the exact vehicle make, model, body proportions, camera angle, trim, headlights, "
        "taillights, windows, wheels, badges, and license plate text. "
        "Completely remove all dents, crumpled sheet metal, panel creases, paint scratches, scrapes, and dark scuff marks, "
        "restoring smooth factory-grade metallic/gloss paintwork with natural continuous reflections and proper panel gaps. "
    )

    if mode == RepairMode.SHOWROOM:
        return (
            f"{base_preservation}{damage_focus}{mask_section}{user_note}"
            "After fixing the bodywork, replace the messy outdoor background with a clean, bright Spyne-style "
            "automotive dealership studio cyclorama (light gray epoxy floor, soft studio ceiling light reflections, "
            "natural contact shadows beneath the tires)."
        )
    if mode == RepairMode.FULL_DETAIL:
        return (
            f"{base_preservation}{damage_focus}{mask_section}{user_note}"
            "Also polish the clear coat, brighten dull/oxidized paint, clean tire sidewalls and alloy wheels, "
            "and remove surface dust/water spots while keeping the original outdoor environment and lighting unchanged."
        )
    return (
        f"{base_preservation}{damage_focus}{mask_section}{user_note}"
        "Keep the exact original background, neighboring objects, ground surface, and natural lighting unchanged."
    )


class AIRepairProvider(ABC):
    """Abstract base class for dent-repair AI backends."""

    name: str

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True when required credentials or assets are available."""

    @abstractmethod
    async def repair_car(
        self,
        image_bytes: bytes,
        *,
        mode: RepairMode,
        caption: str,
        raw_sha256: str = "",
        mask_bytes: bytes | None = None,
    ) -> RepairResult:
        """Inspect vehicle damage and return repaired after-image bytes."""
