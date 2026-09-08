"""Input processing -- file -> list of PIL page images.

PDF rasterization and content-type detection are delegated to
:mod:`docmore_utility` (PyMuPDF + Magika); this module only keeps
PaddleOCR-VL-specific policy (DPI, minimum dimension, page ranges), mirroring
the chandra / navidc ``input.py`` convention.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from docmore_utility import pdf_to_images

from docmore.paddleocr_vl.settings import settings

_SNIFF_BYTES = 64 * 1024


def parse_range_str(range_str: str) -> list[int]:
    """Parse a ``"1-5,7,9-12"`` page-range string into 1-based ints.

    Args:
        range_str: comma-separated ranges and singletons.

    Returns:
        Deduped ascending 1-based page numbers.
    """
    pages: set[int] = set()
    for part in range_str.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            pages.update(range(int(start), int(end) + 1))
        else:
            pages.add(int(part))
    return sorted(pages)


def _is_pdf(path: Path) -> bool:
    """Detect whether a path is a PDF.

    Uses :func:`docmore_utility.identify` (Magika) when available, falling
    back to the ``.pdf`` suffix check.
    """
    try:
        from docmore_utility import identify
    except ImportError:
        return path.suffix.lower() == ".pdf"
    try:
        return identify(path.read_bytes()[:_SNIFF_BYTES]).label == "pdf"
    except Exception:  # noqa: BLE001 - fall back to suffix on any detection error
        return path.suffix.lower() == ".pdf"


def load_image(
    filepath: str,
    min_image_dim: int = settings.MIN_IMAGE_DIM,
) -> Image.Image:
    """Load a standalone image file as RGB, upscaled to a minimum short side.

    Args:
        filepath: path to the image.
        min_image_dim: minimum short-side pixel count.

    Returns:
        An RGB PIL image with short side >= ``min_image_dim``.
    """
    img = Image.open(filepath).convert("RGB")
    short = min(img.size)
    if short < min_image_dim:
        scale = min_image_dim / short
        img = img.resize(
            (int(img.width * scale), int(img.height * scale)),
            Image.Resampling.LANCZOS,
        )
    return img


def load_pdf_images(
    filepath: str,
    page_range: list[int] | None = None,
    image_dpi: int = settings.IMAGE_DPI,
    min_pdf_image_dim: int = settings.MIN_PDF_IMAGE_DIM,
) -> list[Image.Image]:
    """Render a PDF to one RGB PIL image per page.

    Delegates to :func:`docmore_utility.pdf_to_images` with PaddleOCR-VL
    policy (DPI, minimum short side, annotation flattening).

    Args:
        filepath: path to the PDF.
        page_range: optional 1-based page numbers (None = all pages).
        image_dpi: render resolution.
        min_pdf_image_dim: minimum rendered short-side pixels per page.

    Returns:
        One PIL image per requested page.
    """
    pages_0 = [p - 1 for p in page_range] if page_range else None
    return pdf_to_images(
        filepath,
        dpi=image_dpi,
        pages=pages_0,
        min_dim=min_pdf_image_dim,
        flatten=True,
        return_pil=True,
    )


def load_file(filepath: str, config: dict[str, Any] | None = None) -> list[Image.Image]:
    """Load a file into a list of per-page PIL images.

    Args:
        filepath: path to a PDF or an image.
        config: optional ``{"page_range": "1-5"}`` for PDFs.

    Returns:
        One PIL image per page.
    """
    config = config or {}
    path = Path(filepath)
    if _is_pdf(path):
        page_range_str = config.get("page_range")
        page_range = parse_range_str(page_range_str) if page_range_str else None
        return load_pdf_images(filepath, page_range=page_range)
    return [load_image(filepath)]
