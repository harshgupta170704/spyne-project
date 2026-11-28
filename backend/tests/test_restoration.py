"""Local paint-restoration engine: conservative auto-detection and bounded working resolution."""

from io import BytesIO

from PIL import Image, ImageDraw

from app.schemas import RepairMode
from app.services.ai.demo_provider import restore_locally


def _png(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_grey_scene_is_not_repainted() -> None:
    """Silver paint / asphalt used to be flagged as 'damage' and smeared; it must be left alone."""
    img = Image.new("RGB", (640, 480), (150, 152, 155))
    ImageDraw.Draw(img).rectangle((0, 360, 640, 480), fill=(55, 55, 58))  # dark road

    _, stats = restore_locally(_png(img), RepairMode.DENT_ONLY)

    assert stats["coverage"] == 0.0
    assert stats["dominant_color"] is None


def test_rust_patch_is_detected() -> None:
    img = Image.new("RGB", (640, 480), (150, 152, 155))
    ImageDraw.Draw(img).ellipse((250, 180, 390, 300), fill=(150, 70, 30))

    _, stats = restore_locally(_png(img), RepairMode.DENT_ONLY)

    assert 0.01 < stats["coverage"] < 0.30
    assert stats["dominant_color"] is not None


def test_large_photo_keeps_full_size_output() -> None:
    img = Image.new("RGB", (3000, 2000), (150, 152, 155))
    ImageDraw.Draw(img).ellipse((1300, 800, 1700, 1100), fill=(150, 70, 30))

    out, stats = restore_locally(_png(img), RepairMode.DENT_ONLY)

    assert Image.open(BytesIO(out)).size == (3000, 2000)
    assert stats["dominant_color"] is not None
