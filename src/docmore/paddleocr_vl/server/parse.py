"""Convert PaddleOCR-VL LightBlock results to unified-parse/v1 output schema.

Maps the internal block model (:class:`docmore.paddleocr_vl.schema.LightBlock`)
into the /v1/parse output format defined in docs/ocr-api-design-v4.0.md.
"""

from __future__ import annotations

import base64
import io
import time
import uuid
from typing import Any

from docmore.paddleocr_vl.schema import LightBlock, PageResult


# Label -> unified block type
_BLOCK_TYPE_MAP: dict[str, str] = {
    "text": "paragraph",
    "vertical_text": "paragraph",
    "reference_content": "reference",
    "vision_footnote": "footnote",
    "content": "paragraph",
    "doc_title": "title",
    "paragraph_title": "title",
    "figure_title": "title",
    "table": "table",
    "image": "image",
    "header_image": "image",
    "footer_image": "image",
    "chart": "chart",
    "seal": "seal",
    "formula": "formula",
    "display_formula": "formula",
    "inline_formula": "formula",
    "formula_number": "formula_number",
    "algorithm": "algorithm",
    "code": "code",
    "footnote": "footnote",
    "number": "page_number",
    "header": "page_header",
    "footer": "page_footer",
    "aside_text": "aside_text",
    "abstract": "abstract",
    "reference": "reference",
    "spotting": "paragraph",
}

_TABLE_LABELS = {"table", "chart"}
_IMAGE_LABELS = {"image", "chart", "seal", "header_image", "footer_image"}
_FORMULA_LABELS = {"formula", "display_formula", "inline_formula"}
_TITLE_LABELS = {"doc_title", "paragraph_title", "figure_title"}


def _label_to_block_type(label: str) -> str:
    return _BLOCK_TYPE_MAP.get(label, "paragraph")


def _build_page(
    result: PageResult,
    page_idx: int,
    include_lines: bool,
    include_images: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Convert a single PageResult into a unified-parse/v1 page dict + assets."""
    w, h = result.page_box[2], result.page_box[3]
    blocks: list[LightBlock] = result.blocks
    assets: list[dict[str, Any]] = []

    blocks_out: list[dict[str, Any]] = []

    for blk_idx, block in enumerate(blocks):
        btype = _label_to_block_type(block.label)
        bbox: list[float] | None = (
            [float(v) for v in block.bbox] if block.bbox else None
        )
        level = 1 if block.label in _TITLE_LABELS else None

        content_dict: dict[str, Any] = {}

        if btype == "table":
            content_dict["html"] = block.content or ""
        elif btype == "formula" and block.content:
            content_dict["latex"] = block.content
            content_dict["format"] = "latex"
        elif btype == "algorithm" and block.content:
            content_dict["code"] = block.content
        elif btype in _IMAGE_LABELS and block.image is not None:
            if include_images:
                buf = io.BytesIO()
                block.image.save(buf, format="JPEG", quality=85)
                content_dict["base64"] = base64.b64encode(buf.getvalue()).decode()
                content_dict["mime_type"] = "image/jpeg"
            if block.content:
                content_dict["caption"] = block.content.strip()
        else:
            if block.content:
                content_dict["text"] = block.content

        block_out: dict[str, Any] = {
            "id": f"p{page_idx}-b{blk_idx}",
            "type": btype,
            "reading_order": blk_idx,
            "content": content_dict,
        }
        if bbox is not None:
            block_out["bbox"] = bbox
        if level is not None:
            block_out["level"] = level
        if block.score > 0.0:
            block_out["meta"] = {"score": block.score}
        if block.polygon_points:
            block_out["polygon"] = block.polygon_points

        # Image/chart/seal blocks always produce an asset entry
        if btype in _IMAGE_LABELS:
            asset: dict[str, Any] = {
                "id": block_out["id"],
                "type": btype,
                "page_index": page_idx,
            }
            if bbox is not None:
                asset["bbox"] = bbox
            if block.image is not None:
                if include_images:
                    asset["base64"] = content_dict.get("base64")
                    asset["mime_type"] = content_dict.get("mime_type", "image/jpeg")
                else:
                    asset["base64"] = None
            assets.append(asset)

        blocks_out.append(block_out)

    page_out = {
        "index": page_idx,
        "number": page_idx + 1,
        "size": {
            "width": w,
            "height": h,
            "unit": "px",
            "dpi": 200,
        },
        "markdown": result.markdown,
        "blocks": blocks_out,
    }
    return page_out, assets


def build_parse_result(
    results: list[PageResult],
    *,
    model_id: str = "paddleocr-vl",
    include_lines: bool = False,
    include_images: bool = True,
) -> dict[str, Any]:
    """Build a complete /v1/parse response from PageResult objects.

    Args:
        results: one PageResult per page, in order.
        model_id: the model identifier to report.
        include_lines: currently unused (no line-level structure in paddleocr-vl).
        include_images: whether to inline image crops into assets[].

    Returns:
        A dict conforming to the unified-parse/v1 output schema.
    """
    pages: list[dict[str, Any]] = []
    all_assets: list[dict[str, Any]] = []
    total_tokens = 0
    warnings: list[str] = []

    for idx, result in enumerate(results):
        if result.error:
            warnings.append(f"page {idx + 1}: inference error")
            continue

        page_data, page_assets = _build_page(result, idx, include_lines, include_images)
        all_assets.extend(page_assets)
        total_tokens += result.token_count
        pages.append(page_data)

    content = "\n\n---\n\n".join(p["markdown"] for p in pages)

    return {
        "id": f"ocr-{uuid.uuid4().hex[:12]}",
        "object": "parse.result",
        "created": int(time.time()),
        "model": model_id,
        "schema": "unified-parse/v1",
        "finish_reason": "stop",
        "pages": pages,
        "assets": all_assets,
        "content": content,
        "annotation": None,
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": total_tokens,
            "total_tokens": total_tokens,
            "pages_processed": len(pages),
        },
        "warnings": warnings,
    }
