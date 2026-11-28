"""Image validation, mask normalization, dimension matching, and EXIF-safe encoding helpers."""

import hashlib
from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError


SUPPORTED_FORMATS = {"JPEG": ("image/jpeg", ".jpg"), "PNG": ("image/png", ".png"), "WEBP": ("image/webp", ".webp")}


class ImageValidationError(ValueError):
    """Raised when uploaded or downloaded media is invalid or exceeds safety limits."""


def compute_sha256(data: bytes) -> str:
    """Return hex SHA-256 digest for image bytes."""
    return hashlib.sha256(data).hexdigest()


def validate_and_normalize_image(
    raw_bytes: bytes,
    *,
    max_bytes: int,
    max_dimension: int,
    output_format: str = "PNG",
) -> tuple[bytes, str, tuple[int, int]]:
    """Validate magic bytes/dimensions, apply EXIF orientation, and strip unsafe metadata."""
    if not raw_bytes:
        raise ImageValidationError("Uploaded file is empty.")
    if len(raw_bytes) > max_bytes:
        raise ImageValidationError(f"Image exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.")

    # Large phone photos (up to ~50 MP) are accepted; they are downscaled to max_dimension right after opening.
    Image.MAX_IMAGE_PIXELS = max(max_dimension * max_dimension * 2, 50_000_000)
    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt not in SUPPORTED_FORMATS:
                raise ImageValidationError("Unsupported image format. Please send a JPEG, PNG, or WEBP photo.")
            width, height = img.size
            if width < 64 or height < 64:
                raise ImageValidationError("Image resolution is too small (minimum 64x64 px).")
            if width > max_dimension or height > max_dimension:
                img.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)

            oriented = ImageOps.exif_transpose(img).convert("RGB")
            final_size = oriented.size
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise ImageValidationError(f"Invalid or corrupted image file: {exc}") from exc

    buf = BytesIO()
    fmt_upper = output_format.upper()
    if fmt_upper == "JPEG":
        oriented.save(buf, format="JPEG", quality=92, optimize=True)
        mime_type = "image/jpeg"
    else:
        oriented.save(buf, format="PNG", optimize=True)
        mime_type = "image/png"

    return buf.getvalue(), mime_type, final_size


def validate_and_normalize_mask(
    mask_bytes: bytes,
    *,
    target_size: tuple[int, int],
    max_bytes: int,
) -> bytes:
    """
    Convert user brush mask (painted white/colored strokes on transparent or black canvas)
    into an OpenAI-compatible RGBA PNG where alpha=0 marks pixels to repair/fill.
    """
    if not mask_bytes or len(mask_bytes) > max_bytes:
        raise ImageValidationError("Invalid dent mask size.")

    try:
        with Image.open(BytesIO(mask_bytes)) as img:
            rgba = img.convert("RGBA").resize(target_size, Image.Resampling.NEAREST)
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageValidationError(f"Invalid mask image: {exc}") from exc

    r, g, b, a = rgba.split()
    # Accept either opaque brush strokes on transparent canvas (a > 20) OR white strokes on black canvas.
    a_bytes = a.tobytes()
    has_transparency = any(val < 250 for val in a_bytes)

    if has_transparency:
        # Brush strokes have alpha > 0 -> invert alpha so painted area becomes alpha=0 (editable).
        edit_alpha = a.point(lambda val: 0 if val > 20 else 255)
    else:
        # Grayscale/black-and-white mask: bright pixels (> 30) become alpha=0 (editable).
        gray = rgba.convert("L")
        edit_alpha = gray.point(lambda val: 0 if val > 30 else 255)

    out = Image.new("RGBA", target_size, (0, 0, 0, 255))
    out.putalpha(edit_alpha)
    buf = BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


def match_output_dimensions(output_bytes: bytes, target_size: tuple[int, int]) -> bytes:
    """Re-encode AI output as JPEG matching original image dimensions for pixel-accurate Before/After comparison."""
    with Image.open(BytesIO(output_bytes)) as img:
        rgb = img.convert("RGB")
        if rgb.size != target_size:
            rgb = rgb.resize(target_size, Image.Resampling.LANCZOS)
        buf = BytesIO()
        rgb.save(buf, format="JPEG", quality=92, optimize=True)
        return buf.getvalue()


def resize_for_ai_edit(image_bytes: bytes, max_side: int = 1536) -> tuple[bytes, tuple[int, int]]:
    """Downscale huge photos to a clean PNG size suited for image-editing APIs and return its size."""
    with Image.open(BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        if max(rgb.size) > max_side:
            rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        size = rgb.size
        buf = BytesIO()
        rgb.save(buf, format="PNG", optimize=True)
        return buf.getvalue(), size
