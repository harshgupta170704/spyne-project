"""Offline demo repair engine — produces visually convincing before→after for custom uploads via
   HSV-aware damage detection, dominant-color paint restoration, and multi-scale diffusion inpainting."""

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
                    description="Abraded clear coat and primer exposure near wheel arch seam.",
                ),
            ],
        ),
    },
]


# ---------------------------------------------------------------------------
# HSV helpers
# ---------------------------------------------------------------------------

def _rgb_to_hsv(arr: np.ndarray) -> np.ndarray:
    """Vectorised RGB→HSV (H∈[0,360], S∈[0,1], V∈[0,1])."""
    r, g, b = arr[..., 0] / 255.0, arr[..., 1] / 255.0, arr[..., 2] / 255.0
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    v = maxc
    delta = maxc - minc
    s = np.where(maxc > 0, delta / np.where(maxc > 0, maxc, 1), 0)
    h = np.zeros_like(maxc)
    mask_r = (maxc == r) & (delta > 0)
    mask_g = (maxc == g) & (delta > 0)
    mask_b = (maxc == b) & (delta > 0)
    h = np.where(mask_r, 60 * (((g - b) / np.where(delta > 0, delta, 1)) % 6), h)
    h = np.where(mask_g, 60 * ((b - r) / np.where(delta > 0, delta, 1) + 2), h)
    h = np.where(mask_b, 60 * ((r - g) / np.where(delta > 0, delta, 1) + 4), h)
    return np.stack([h, s, v], axis=-1)


def _detect_damage_mask(arr: np.ndarray) -> np.ndarray:
    """Return boolean mask of likely-damaged pixels: rust/oxidation/scratches/exposed primer."""
    hsv = _rgb_to_hsv(arr)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    r, g, b = arr[..., 0].astype(float), arr[..., 1].astype(float), arr[..., 2].astype(float)

    # Rust / oxidation: warm hues, medium-high saturation, mid-low value
    rust = ((h >= 10) & (h <= 40) & (s > 0.28) & (v < 0.75))
    # Exposed primer / bare metal: desaturated dark-grey areas on body panels
    bare_metal = ((s < 0.12) & (v > 0.18) & (v < 0.62))
    # White chalk / paint transfer scratches
    white_scratch = ((s < 0.08) & (v > 0.82) & ((r + g + b) > 600))
    # Heavy surface oxidation (faded, chalky paint): low-saturation, medium-high value
    oxidation = ((s < 0.18) & (v > 0.45) & (v < 0.80) & (r > 150))
    # Very dark isolated damage spots (deep dents catching shadow)
    dark_dent = ((v < 0.22) & (s < 0.35))

    combined = rust | bare_metal | white_scratch | oxidation | dark_dent

    # Morphological dilation – expand to cover transition edges
    mask_img = Image.fromarray(combined.astype(np.uint8) * 255).filter(
        ImageFilter.MaxFilter(size=9)
    )
    return np.asarray(mask_img) > 127


def _get_dominant_paint_color(arr: np.ndarray, damage_mask: np.ndarray) -> np.ndarray:
    """Estimate the car's body paint color by sampling undamaged regions."""
    good_pixels = arr[~damage_mask]
    if len(good_pixels) < 500:
        return np.array([180, 180, 180], dtype=np.float32)
    # Use median to be robust against background sky/ground
    hsv_good = _rgb_to_hsv(good_pixels.reshape(-1, 1, 3)).reshape(-1, 3)
    # Focus on 'body-like' pixels: not pure sky blue, not pure ground
    h, s, v = hsv_good[:, 0], hsv_good[:, 1], hsv_good[:, 2]
    body_mask = (s > 0.08) & (v > 0.15) & ~((h >= 195) & (h <= 240) & (s > 0.4) & (v > 0.5))
    body_pixels = good_pixels[body_mask]
    if len(body_pixels) < 200:
        body_pixels = good_pixels
    return np.median(body_pixels, axis=0).astype(np.float32)


def _jacobi_diffuse(img: np.ndarray, mask: np.ndarray, iterations: int) -> np.ndarray:
    """Vectorised 8-neighbour harmonic diffusion inside masked pixels."""
    out = img.copy()
    m3 = mask[:, :, None]
    for _ in range(iterations):
        padded = np.pad(out, ((1, 1), (1, 1), (0, 0)), mode="edge")
        avg = (
            padded[:-2, 1:-1] + padded[2:, 1:-1] +
            padded[1:-1, :-2] + padded[1:-1, 2:] +
            0.7 * (padded[:-2, :-2] + padded[:-2, 2:] + padded[2:, :-2] + padded[2:, 2:])
        ) / 6.8
        out = np.where(m3, avg, out)
    return out


def _apply_paint_restoration(
    arr: np.ndarray,
    damage_mask: np.ndarray,
    dominant_color: np.ndarray,
) -> np.ndarray:
    """Replace damaged pixels with harmonically-diffused body-color fills."""
    result = arr.astype(np.float32)
    h, w = damage_mask.shape

    # Seed damaged pixels with dominant body colour ± smooth local context average
    seeded = result.copy()
    # For each damaged pixel, blend dominant color with the local 15×15 neighbourhood median
    pil_img = Image.fromarray(arr)
    local_smooth = np.asarray(pil_img.filter(ImageFilter.MedianFilter(size=15)), dtype=np.float32)
    local_blur = np.asarray(pil_img.filter(ImageFilter.GaussianBlur(radius=8)), dtype=np.float32)

    # Weight: rust → pure dominant body color; scratches → local neighbour colour
    hsv = _rgb_to_hsv(arr)
    h_ch, s_ch = hsv[..., 0], hsv[..., 1]
    r_ch = arr[..., 0].astype(float)
    is_rust = ((h_ch >= 10) & (h_ch <= 40) & (s_ch > 0.28)).astype(np.float32)
    is_white = ((s_ch < 0.08) & (arr[..., 2].astype(float) > 200)).astype(np.float32)

    fill = (
        is_rust[:, :, None] * dominant_color[None, None, :] +
        is_white[:, :, None] * local_blur +
        (1 - is_rust - is_white)[:, :, None].clip(0, 1) * local_smooth
    )
    seeded = np.where(damage_mask[:, :, None], fill, result)

    # Multi-scale Jacobi diffusion to blend fills into surroundings
    diffused = _jacobi_diffuse(seeded, damage_mask, iterations=60)

    # Feathered composite back using dilated-then-blurred alpha
    blur_radius = max(4.0, min(w, h) * 0.012)
    alpha_img = Image.fromarray((damage_mask.astype(np.uint8) * 255)).filter(
        ImageFilter.GaussianBlur(radius=blur_radius)
    )
    alpha = (np.asarray(alpha_img, dtype=np.float32) / 255.0)[:, :, None]

    # Add fine metallic paint grain
    rng = np.random.default_rng(7)
    grain = rng.normal(0.0, 2.2, size=diffused.shape).astype(np.float32)
    diffused_grain = np.clip(diffused + np.where(damage_mask[:, :, None], grain, 0.0), 0, 255)

    final = result * (1 - alpha) + diffused_grain * alpha
    return np.clip(final, 0, 255).astype(np.uint8)


def _post_process_repaired(img_pil: Image.Image, mode: RepairMode) -> Image.Image:
    """Apply finishing passes: saturation boost, contrast, sharpness, optional showroom staging."""
    img = ImageEnhance.Color(img_pil).enhance(1.22)      # richer post-repair paint
    img = ImageEnhance.Contrast(img).enhance(1.12)
    img = ImageEnhance.Brightness(img).enhance(1.06)
    img = ImageEnhance.Sharpness(img).enhance(1.18)

    if mode == RepairMode.SHOWROOM:
        w, h = img.size
        canvas = Image.new("RGB", (w, h), (232, 236, 241))
        inner_w, inner_h = int(w * 0.90), int(h * 0.90)
        inset = img.resize((inner_w, inner_h), Image.Resampling.LANCZOS)
        canvas.paste(inset, ((w - inner_w) // 2, (h - inner_h) // 2))
        img = canvas

    return img


class DemoRepairProvider(AIRepairProvider):
    """Realistic bundled sample restorations + HSV-aware local paint restoration for custom uploads."""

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

    def _apply_local_demo_repair(
        self,
        image_bytes: bytes,
        mode: RepairMode,
        caption: str,
        mask_bytes: bytes | None,
    ) -> RepairResult:
        """Visually convincing dent/rust/scratch removal via HSV damage detection + paint diffusion."""
        with Image.open(BytesIO(image_bytes)) as img:
            orig_size = img.size
            rgb = img.convert("RGB")

        arr = np.asarray(rgb, dtype=np.uint8)

        # --- Determine fill mask ---
        used_explicit_mask = False
        if mask_bytes:
            with Image.open(BytesIO(mask_bytes)) as m_img:
                alpha_arr = np.asarray(m_img.convert("RGBA").resize(orig_size, Image.Resampling.NEAREST))[:, :, 3]
            fill_mask = alpha_arr < 128
            if np.any(fill_mask):
                used_explicit_mask = True
                # Also union in auto-detected damage within the mask bounding box to fix edges
                auto_mask = _detect_damage_mask(arr)
                # Restrict auto to within 1.5× the bounding box of the brush region
                ys, xs = np.where(fill_mask)
                pad = max(40, int(max(ys.max() - ys.min(), xs.max() - xs.min()) * 0.3))
                y1b = max(0, int(ys.min()) - pad)
                y2b = min(arr.shape[0], int(ys.max()) + pad + 1)
                x1b = max(0, int(xs.min()) - pad)
                x2b = min(arr.shape[1], int(xs.max()) + pad + 1)
                restricted_auto = np.zeros_like(auto_mask)
                restricted_auto[y1b:y2b, x1b:x2b] = auto_mask[y1b:y2b, x1b:x2b]
                fill_mask = fill_mask | restricted_auto
            else:
                fill_mask = _detect_damage_mask(arr)
        else:
            fill_mask = _detect_damage_mask(arr)

        damage_coverage = fill_mask.sum() / fill_mask.size

        # If less than 0.5% detected, still apply mild surface polish
        if damage_coverage < 0.005:
            out_img = _post_process_repaired(rgb, mode)
            severity = "minor"
            detail = "No major structural damage detected. Surface polish and clear-coat simulation applied."
        else:
            dominant_color = _get_dominant_paint_color(arr, fill_mask)
            repaired_arr = _apply_paint_restoration(arr, fill_mask, dominant_color)
            out_img = _post_process_repaired(Image.fromarray(repaired_arr), mode)
            severity = "moderate" if damage_coverage > 0.08 else "minor"
            pct = int(damage_coverage * 100)
            detail = (
                f"{'Brush-targeted' if used_explicit_mask else 'Auto-detected'} damage covering ~{pct}% of image. "
                f"Rust/oxidation pixels replaced with matched body-colour paint fill "
                f"(dominant: R={int(dominant_color[0])} G={int(dominant_color[1])} B={int(dominant_color[2])}), "
                f"scratch regions inpainted via multi-scale harmonic diffusion."
            )

        buf = BytesIO()
        out_img.save(buf, format="JPEG", quality=93, optimize=True)
        final_bytes = match_output_dimensions(buf.getvalue(), orig_size)

        report = DamageReport(
            vehicle_summary="Custom uploaded vehicle (Demo Engine — add GEMINI_API_KEY for photorealistic AI repair)",
            overall_severity=severity,
            estimated_repair_hours="3 - 5 hours",
            estimated_cost_range="$220 - $420",
            repair_notes=(
                "Demo paint-fill engine applied. For photo-realistic generative dent reconstruction "
                "set GEMINI_API_KEY or OPENAI_API_KEY in backend/.env."
            ),
            zones=[
                DamageZone(
                    area="Detected damage regions",
                    damage_type="dent" if used_explicit_mask else "scuff",
                    severity=severity,
                    description=detail,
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
        # Bundled samples → return pre-made high-quality pairs (unless user painted a mask)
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

        return self._apply_local_demo_repair(image_bytes, mode, caption, mask_bytes)
