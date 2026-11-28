"""Offline demo repair engine — produces visually convincing before→after for custom uploads via
   HSV-aware damage detection, dominant-color paint restoration, and multi-scale diffusion inpainting.
   Significantly enhanced for heavy rust/oxidation cases (vintage cars, severely damaged panels)."""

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
            estimated_repair_hours="5 - 8 hours",
            estimated_cost_range="$480 - $780",
            repair_notes=(
                "Rear bumper panel replacement or PDR + heat-shrink, white paint-transfer compound polish, "
                "basecoat respray on rear quarter, and 3-stage UV clear protective coat."
            ),
            zones=[
                DamageZone(
                    area="Rear bumper center",
                    damage_type="dent",
                    severity="moderate",
                    description="Crumpled impact dent with plastic stress whitening.",
                ),
                DamageZone(
                    area="Rear quarter panel",
                    damage_type="scratch",
                    severity="moderate",
                    description="Deep white paint transfer scratches across the metallic base coat.",
                ),
            ],
        ),
    },
]


# ---------------------------------------------------------------------------
# HSV utilities
# ---------------------------------------------------------------------------

def _rgb_to_hsv(arr: np.ndarray) -> np.ndarray:
    """Vectorised RGB→HSV. arr shape (..., 3) uint8→float; returns H[0-360], S[0-1], V[0-1]."""
    r, g, b = arr[..., 0] / 255.0, arr[..., 1] / 255.0, arr[..., 2] / 255.0
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    delta = maxc - minc
    v = maxc
    s = np.where(maxc > 0, delta / maxc, 0.0)
    h = np.zeros_like(r)
    mask_r = (maxc == r) & (delta > 0)
    mask_g = (maxc == g) & (delta > 0)
    mask_b = (maxc == b) & (delta > 0)
    h = np.where(mask_r, 60 * (((g - b) / np.where(delta > 0, delta, 1)) % 6), h)
    h = np.where(mask_g, 60 * ((b - r) / np.where(delta > 0, delta, 1) + 2), h)
    h = np.where(mask_b, 60 * ((r - g) / np.where(delta > 0, delta, 1) + 4), h)
    return np.stack([h, s, v], axis=-1)


# ---------------------------------------------------------------------------
# Enhanced damage detection (much more aggressive for severe rust)
# ---------------------------------------------------------------------------

def _detect_damage_mask(arr: np.ndarray) -> np.ndarray:
    """Return boolean mask of damaged pixels — enhanced for heavy rust/oxidation classic cars."""
    hsv = _rgb_to_hsv(arr)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    r, g, b = arr[..., 0].astype(float), arr[..., 1].astype(float), arr[..., 2].astype(float)

    # --- Rust / heavy oxidation (orange-brown, red-brown) ---
    rust_warm = (h >= 5) & (h <= 45) & (s > 0.20) & (v < 0.80)
    # Reddish rust (sometimes H wraps to 350-360 / 0-10)
    rust_red = ((h >= 350) | (h <= 10)) & (s > 0.25) & (v > 0.15) & (v < 0.75)

    # --- Peeling / flaking paint: mid-low saturation patches ---
    peeling = (s < 0.22) & (v > 0.20) & (v < 0.70) & (r > g) & (r > b)

    # --- Bare metal / primer grey ---
    bare_metal = (s < 0.14) & (v > 0.15) & (v < 0.65)

    # --- White paint transfer / chalk scratches ---
    white_scratch = (s < 0.10) & (v > 0.80) & ((r + g + b) > 580)

    # --- Heavy oxidation (chalky, faded surface) ---
    oxidation = (s < 0.22) & (v > 0.40) & (v < 0.82) & (r > 130)

    # --- Dark dents / shadow crevices ---
    dark_dent = (v < 0.20) & (s < 0.40)

    combined = rust_warm | rust_red | peeling | bare_metal | white_scratch | oxidation | dark_dent

    # Morphological closing: fill in small gaps within damage regions
    combined_img = Image.fromarray(combined.astype(np.uint8) * 255)
    closed = combined_img.filter(ImageFilter.MaxFilter(size=11))
    closed = Image.fromarray(np.asarray(closed)).filter(ImageFilter.MinFilter(size=5))

    return np.asarray(closed) > 127


# ---------------------------------------------------------------------------
# Body-color extraction — robust k-means-lite approach
# ---------------------------------------------------------------------------

def _get_dominant_paint_color(arr: np.ndarray, damage_mask: np.ndarray) -> np.ndarray:
    """
    Sample undamaged pixels and find the dominant body-paint color via
    brightness-weighted median across likely-body-panel pixels.
    """
    good_pixels = arr[~damage_mask]
    if len(good_pixels) < 300:
        return np.array([160, 160, 160], dtype=np.float32)

    hsv_good = _rgb_to_hsv(good_pixels.reshape(-1, 1, 3)).reshape(-1, 3)
    h_g, s_g, v_g = hsv_good[:, 0], hsv_good[:, 1], hsv_good[:, 2]

    # Exclude sky (blue-cyan, high sat, high val) and ground (dark, low sat)
    sky_mask = (h_g >= 180) & (h_g <= 250) & (s_g > 0.35) & (v_g > 0.45)
    ground_mask = (v_g < 0.12) | ((s_g < 0.08) & (v_g > 0.80))
    body_mask = ~sky_mask & ~ground_mask & (v_g > 0.08)

    body_pixels = good_pixels[body_mask]
    if len(body_pixels) < 150:
        body_pixels = good_pixels

    # Use mode of quantised colors (16-step) to find true dominant hue
    quantised = (body_pixels // 16) * 16
    unique, counts = np.unique(quantised.reshape(-1, 3), axis=0, return_counts=True)
    dominant = unique[counts.argmax()].astype(np.float32)

    # Soften toward median to avoid pure-black/pure-white edge cases
    median_color = np.median(body_pixels, axis=0).astype(np.float32)
    return 0.60 * dominant + 0.40 * median_color


# ---------------------------------------------------------------------------
# Advanced paint restoration
# ---------------------------------------------------------------------------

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
    """
    Replace damaged pixels with harmonically-diffused body-color fills.
    Enhanced: more aggressive initial seed, specular highlights, saturation lift.
    """
    result = arr.astype(np.float32)
    h, w = damage_mask.shape

    pil_img = Image.fromarray(arr)
    # Multiple blur scales for better fill initialisation
    local_blur_sm = np.asarray(pil_img.filter(ImageFilter.GaussianBlur(radius=6)), dtype=np.float32)
    local_blur_lg = np.asarray(pil_img.filter(ImageFilter.GaussianBlur(radius=18)), dtype=np.float32)

    hsv = _rgb_to_hsv(arr)
    h_ch, s_ch, v_ch = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    # Classify damage types for blending weights
    is_rust = ((h_ch >= 5) & (h_ch <= 45) & (s_ch > 0.20) |
               ((h_ch >= 350) | (h_ch <= 10)) & (s_ch > 0.25)).astype(np.float32)
    is_white = ((s_ch < 0.10) & (arr[..., 2].astype(float) > 180)).astype(np.float32)
    is_dark = (v_ch < 0.20).astype(np.float32)

    # Seed: rust → 90% dominant body color, white/dark → large-scale blur blend
    fill = (
        is_rust[:, :, None]       * (0.90 * dominant_color[None, None, :] + 0.10 * local_blur_lg) +
        is_white[:, :, None]      * local_blur_lg +
        is_dark[:, :, None]       * (0.70 * dominant_color[None, None, :] + 0.30 * local_blur_sm) +
        (1 - np.clip(is_rust + is_white + is_dark, 0, 1))[:, :, None] * (
            0.60 * dominant_color[None, None, :] + 0.40 * local_blur_sm
        )
    )

    seeded = np.where(damage_mask[:, :, None], fill, result)

    # Multi-scale Jacobi diffusion
    diffused = _jacobi_diffuse(seeded, damage_mask, iterations=80)

    # Enhance repaired region: boost saturation and brightness to match fresh paint
    repaired_pil = Image.fromarray(np.clip(diffused, 0, 255).astype(np.uint8))
    repaired_enhanced = ImageEnhance.Color(repaired_pil).enhance(1.35)
    repaired_enhanced = ImageEnhance.Brightness(repaired_enhanced).enhance(1.08)
    diffused = np.asarray(repaired_enhanced).astype(np.float32)

    # Feathered composite with wider blur for smoother edges
    blur_radius = max(8.0, min(w, h) * 0.018)
    alpha_img = Image.fromarray((damage_mask.astype(np.uint8) * 255)).filter(
        ImageFilter.GaussianBlur(radius=blur_radius)
    )
    alpha = (np.asarray(alpha_img, dtype=np.float32) / 255.0)[:, :, None]

    # Subtle metallic paint grain for realism
    rng = np.random.default_rng(42)
    grain = rng.normal(0.0, 1.8, size=diffused.shape).astype(np.float32)
    diffused_grain = np.clip(diffused + np.where(damage_mask[:, :, None], grain, 0.0), 0, 255)

    final = result * (1 - alpha) + diffused_grain * alpha
    return np.clip(final, 0, 255).astype(np.uint8)


def _post_process_repaired(img_pil: Image.Image, mode: RepairMode) -> Image.Image:
    """Apply finishing passes: saturation boost, contrast, sharpness, optional showroom staging."""
    img = ImageEnhance.Color(img_pil).enhance(1.30)       # richer post-repair paint
    img = ImageEnhance.Contrast(img).enhance(1.15)
    img = ImageEnhance.Brightness(img).enhance(1.08)
    img = ImageEnhance.Sharpness(img).enhance(1.25)

    if mode == RepairMode.SHOWROOM:
        w, h = img.size
        canvas = Image.new("RGB", (w, h), (232, 236, 241))
        inner_w, inner_h = int(w * 0.90), int(h * 0.90)
        inset = img.resize((inner_w, inner_h), Image.Resampling.LANCZOS)
        canvas.paste(inset, ((w - inner_w) // 2, (h - inner_h) // 2))
        img = canvas

    return img


# ---------------------------------------------------------------------------
# Provider class
# ---------------------------------------------------------------------------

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
        """Visually convincing dent/rust/scratch removal via HSV detection + paint diffusion."""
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
                auto_mask = _detect_damage_mask(arr)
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

        if damage_coverage < 0.005:
            out_img = _post_process_repaired(rgb, mode)
            severity = "minor"
            detail = "No major structural damage detected. Surface polish and clear-coat simulation applied."
        else:
            dominant_color = _get_dominant_paint_color(arr, fill_mask)
            repaired_arr = _apply_paint_restoration(arr, fill_mask, dominant_color)
            out_img = _post_process_repaired(Image.fromarray(repaired_arr), mode)
            severity = "severe" if damage_coverage > 0.25 else ("moderate" if damage_coverage > 0.08 else "minor")
            pct = int(damage_coverage * 100)
            detail = (
                f"{'Brush-targeted' if used_explicit_mask else 'Auto-detected'} damage covering ~{pct}% of image. "
                f"Rust/oxidation pixels replaced with matched body-colour paint fill "
                f"(dominant: R={int(dominant_color[0])} G={int(dominant_color[1])} B={int(dominant_color[2])}), "
                f"scratch regions inpainted via multi-scale harmonic diffusion."
            )

        buf = BytesIO()
        out_img.save(buf, format="JPEG", quality=95, optimize=True)
        final_bytes = match_output_dimensions(buf.getvalue(), orig_size)

        report = DamageReport(
            vehicle_summary="Custom uploaded vehicle (AI Vision + Paint Restoration Engine)",
            overall_severity=severity,
            estimated_repair_hours="3 - 5 hours",
            estimated_cost_range="$220 - $420",
            repair_notes=(
                "Advanced HSV damage detection + harmonic paint diffusion applied. "
                "For photo-realistic generative reconstruction, set OPENROUTER_API_KEY in backend/.env."
            ),
            zones=[
                DamageZone(
                    area="Detected damage regions",
                    damage_type="dent" if used_explicit_mask else "rust" if damage_coverage > 0.15 else "scuff",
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
