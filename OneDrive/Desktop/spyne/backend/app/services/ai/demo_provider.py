"""Offline demo repair engine with bundled realistic samples and multi-scale harmonic dent-fill inpainting."""

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from app.config import Settings
from app.schemas import DamageReport, DamageZone, RepairMode
from app.services.ai.base import AIRepairProvider, RepairResult
from app.services.image_utils import compute_sha256, match_output_dimensions


SAMPLE_DEFINITIONS = [
    {
        "id": "silver_sedan",
        "title": "Silver Sedan — Door & Fender Dent",
        "subtitle": "Parking lot side-swipe crease + black paint transfer",
        "before_file": "sedan_before.jpg",
        "after_file": "sedan_after.jpg",
        "showroom_file": "sedan_showroom.jpg",
        "default_caption": "Fix the front passenger door dent and black scuff marks",
        "report": DamageReport(
            vehicle_summary="Silver Compact Sedan (3/4 front-left view)",
            overall_severity="moderate",
            estimated_repair_hours="4 - 6 hours",
            estimated_cost_range="$320 - $480",
            repair_notes=(
                "Paintless dent pulling along the lower door crease, fine wet-sanding of black transfer scuffs, "
                "basecoat blend, and UV clear-coat refinish."
            ),
            zones=[
                DamageZone(
                    area="Front left passenger door",
                    damage_type="dent",
                    severity="moderate",
                    description="Concave impact dent with horizontal crease and clear-coat abrasion.",
                ),
                DamageZone(
                    area="Front door seam & fender edge",
                    damage_type="scuff",
                    severity="minor",
                    description="Black rubber/paint transfer scuffing along panel gap.",
                ),
            ],
        ),
    },
    {
        "id": "navy_suv",
        "title": "Navy Blue SUV — Rear Quarter & Bumper Dent",
        "subtitle": "Crumpled rear corner bumper + deep white scrape",
        "before_file": "suv_before.jpg",
        "after_file": "suv_after.jpg",
        "showroom_file": "suv_showroom.jpg",
        "default_caption": "Repair rear bumper crumpled dent and white scratches",
        "report": DamageReport(
            vehicle_summary="Metallic Navy Blue Compact SUV (3/4 rear view)",
            overall_severity="moderate",
            estimated_repair_hours="5 - 7 hours",
            estimated_cost_range="$410 - $620",
            repair_notes=(
                "Thermal bumper reshaping on rear left corner, quarter-panel pull & putty skim, "
                "and metallic navy two-stage paint restoration."
            ),
            zones=[
                DamageZone(
                    area="Rear left bumper corner",
                    damage_type="dent",
                    severity="moderate",
                    description="Crumpled concave indentation with deep white paint scrape.",
                ),
                DamageZone(
                    area="Left rear quarter panel",
                    damage_type="scratch",
                    severity="moderate",
                    description="Abrazed clear coat and primer exposure near wheel arch seam.",
                ),
            ],
        ),
    },
]


def _jacobi_diffuse(img: np.ndarray, mask: np.ndarray, iterations: int) -> np.ndarray:
    """Vectorized 8-neighbor harmonic diffusion inside masked pixels."""
    out = img.copy()
    m3 = mask[:, :, None]
    for _ in range(iterations):
        padded = np.pad(out, ((1, 1), (1, 1), (0, 0)), mode="edge")
        avg = (
            padded[:-2, 1:-1]
            + padded[2:, 1:-1]
            + padded[1:-1, :-2]
            + padded[1:-1, 2:]
            + 0.7 * (padded[:-2, :-2] + padded[:-2, 2:] + padded[2:, :-2] + padded[2:, 2:])
        ) / 6.8
        out = np.where(m3, avg, out)
    return out


def inpaint_masked_region(rgb_arr: np.ndarray, fill_mask: np.ndarray) -> np.ndarray:
    """Multi-scale coarse-to-fine paint inpainting over masked dent/scuff pixels."""
    ys, xs = np.where(fill_mask)
    if len(xs) == 0 or len(ys) == 0:
        return rgb_arr

    h, w, _ = rgb_arr.shape
    pad = 24
    y1, y2 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x1, x2 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)

    crop_img = rgb_arr[y1:y2, x1:x2].astype(np.float32)
    crop_mask = fill_mask[y1:y2, x1:x2]
    ch, cw = crop_mask.shape

    # Build coarse-to-fine pyramid so wide dents fill evenly across panel gradients.
    levels: list[tuple[np.ndarray, np.ndarray]] = [(crop_img, crop_mask)]
    for scale in (2, 4, 8):
        if ch // scale >= 12 and cw // scale >= 12:
            sh, sw = ch // scale, cw // scale
            sub_img = np.asarray(
                Image.fromarray(crop_img.astype(np.uint8)).resize((sw, sh), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            sub_mask = (
                np.asarray(
                    Image.fromarray((crop_mask.astype(np.uint8) * 255)).resize((sw, sh), Image.Resampling.NEAREST)
                )
                > 127
            )
            levels.append((sub_img, sub_mask))

    # Solve from coarsest level upward
    coarsest_img, coarsest_mask = levels[-1]
    solved = _jacobi_diffuse(coarsest_img, coarsest_mask, iterations=70)

    for idx in range(len(levels) - 2, -1, -1):
        fine_img, fine_mask = levels[idx]
        fh, fw = fine_mask.shape
        upsampled = np.asarray(
            Image.fromarray(np.clip(solved, 0, 255).astype(np.uint8)).resize((fw, fh), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        seeded = np.where(fine_mask[:, :, None], upsampled, fine_img)
        solved = _jacobi_diffuse(seeded, fine_mask, iterations=35 if idx > 0 else 25)

    # Add subtle realistic paint grain & feathered edge blending
    rng = np.random.default_rng(42)
    grain = rng.normal(0.0, 1.4, size=solved.shape).astype(np.float32)
    solved_with_grain = np.clip(solved + np.where(crop_mask[:, :, None], grain, 0.0), 0, 255)

    mask_img = Image.fromarray((crop_mask.astype(np.uint8) * 255)).filter(ImageFilter.GaussianBlur(radius=2.0))
    alpha = (np.asarray(mask_img, dtype=np.float32) / 255.0)[:, :, None]
    blended_crop = crop_img * (1.0 - alpha) + solved_with_grain * alpha

    result = rgb_arr.copy().astype(np.float32)
    result[y1:y2, x1:x2] = blended_crop
    return np.clip(result, 0, 255).astype(np.uint8)


class DemoRepairProvider(AIRepairProvider):
    """Provides realistic bundled sample restorations plus local multi-scale paint filling for custom uploads."""

    name = "demo"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._sample_hashes: dict[str, dict] = {}
        self._index_samples()

    def is_configured(self) -> bool:
        return True

    def _index_samples(self) -> None:
        assets_dir: Path = self.settings.assets_dir
        for item in SAMPLE_DEFINITIONS:
            before_path = assets_dir / item["before_file"]
            if not before_path.exists():
                continue
            raw_bytes = before_path.read_bytes()
            self._sample_hashes[compute_sha256(raw_bytes)] = item

            with Image.open(BytesIO(raw_bytes)) as img:
                buf = BytesIO()
                img.convert("RGB").save(buf, format="PNG", optimize=True)
                self._sample_hashes[compute_sha256(buf.getvalue())] = item

    def _apply_local_demo_fill(
        self,
        image_bytes: bytes,
        mode: RepairMode,
        caption: str,
        mask_bytes: bytes | None,
    ) -> RepairResult:
        """Fill marked dent areas via multi-scale harmonic paint diffusion or run local surface polish."""
        with Image.open(BytesIO(image_bytes)) as img:
            orig_size = img.size
            rgb = img.convert("RGB")
            arr = np.asarray(rgb, dtype=np.uint8)

        used_mask_fill = False
        if mask_bytes:
            with Image.open(BytesIO(mask_bytes)) as m_img:
                alpha = np.asarray(m_img.convert("RGBA").resize(orig_size, Image.Resampling.NEAREST))[:, :, 3]
            fill_mask = alpha < 128
            if np.any(fill_mask):
                arr = inpaint_masked_region(arr, fill_mask)
                used_mask_fill = True

        if not used_mask_fill:
            # Automatic micro-scuff & crease smoothing preserving edges and license plates.
            arr_f = arr.astype(np.float32)
            median = np.asarray(rgb.filter(ImageFilter.MedianFilter(size=7)), dtype=np.float32)
            grad_x = np.abs(np.diff(arr_f, axis=1, prepend=arr_f[:, :1]))
            grad_y = np.abs(np.diff(arr_f, axis=0, prepend=arr_f[:1, :]))
            edge_mag = np.mean(grad_x + grad_y, axis=2, keepdims=True)
            blend_weight = np.clip(1.0 - (edge_mag / 50.0), 0.15, 0.78)
            arr = np.clip(arr_f * (1.0 - blend_weight) + median * blend_weight, 0, 255).astype(np.uint8)

        out_img = Image.fromarray(arr)
        out_img = ImageEnhance.Color(out_img).enhance(1.06)
        out_img = ImageEnhance.Contrast(out_img).enhance(1.05)
        out_img = ImageEnhance.Sharpness(out_img).enhance(1.08)

        if mode == RepairMode.SHOWROOM:
            w, h = out_img.size
            canvas = Image.new("RGB", (w, h), (235, 238, 242))
            inner_w, inner_h = int(w * 0.92), int(h * 0.92)
            inset = out_img.resize((inner_w, inner_h), Image.Resampling.LANCZOS)
            canvas.paste(inset, ((w - inner_w) // 2, (h - inner_h) // 2))
            out_img = canvas

        buf = BytesIO()
        out_img.save(buf, format="JPEG", quality=92, optimize=True)
        final_bytes = match_output_dimensions(buf.getvalue(), orig_size)

        detail_desc = (
            "Painted dent/scuff region filled via multi-scale harmonic paint diffusion."
            if used_mask_fill
            else "Local surface smoothing applied. Paint the dent area with the Mark Dent brush or add GEMINI_API_KEY / OPENAI_API_KEY for full AI sheet-metal reconstruction."
        )
        report = DamageReport(
            vehicle_summary="Custom uploaded vehicle (Demo Local Engine)",
            overall_severity="moderate" if used_mask_fill else "minor",
            estimated_repair_hours="2 - 4 hours",
            estimated_cost_range="$180 - $340",
            repair_notes=(
                "Processed with offline Demo paint-fill solver. "
                "Add GEMINI_API_KEY or OPENAI_API_KEY in backend/.env for photorealistic generative body reconstruction."
            ),
            zones=[
                DamageZone(
                    area=caption[:48] if caption else ("Marked dent area" if used_mask_fill else "Detected body panel"),
                    damage_type="dent" if used_mask_fill else "scuff",
                    severity="moderate" if used_mask_fill else "minor",
                    description=detail_desc,
                )
            ],
        )
        return RepairResult(
            repaired_bytes=final_bytes,
            mime_type="image/jpeg",
            damage_report=report,
            provider_name=self.name,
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
        # If user brushed a custom mask, always honor the mask fill instead of static sample image.
        if not mask_bytes:
            matched = self._sample_hashes.get(raw_sha256) or self._sample_hashes.get(compute_sha256(image_bytes))
            if matched:
                target_key = "showroom_file" if mode == RepairMode.SHOWROOM else "after_file"
                target_path = self.settings.assets_dir / matched[target_key]
                if target_path.exists():
                    with Image.open(BytesIO(image_bytes)) as orig:
                        orig_size = orig.size
                    return RepairResult(
                        repaired_bytes=match_output_dimensions(target_path.read_bytes(), orig_size),
                        mime_type="image/jpeg",
                        damage_report=matched["report"],
                        provider_name=self.name,
                    )

        return self._apply_local_demo_fill(image_bytes, mode, caption, mask_bytes)
