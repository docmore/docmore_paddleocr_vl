"""Markdown assembly from recognized blocks.

Iterates blocks in reading order, skips ignored labels, and renders each
label to its markdown form (headings, paragraphs, tables, formulas, image
links). Ported faithfully from the upstream ``paddleocr_vl`` markdown module.
"""

from __future__ import annotations

import re

from docmore.paddleocr_vl.constants import MARKDOWN_IGNORE_LABEL_SET
from docmore.paddleocr_vl.schema import LightBlock


def markdown_from_blocks(
    blocks: list[LightBlock],
    page_width: int,
    include_formula_numbers: bool = True,
    ignore_labels: set[str] | None = None,
) -> str:
    """Assemble the page markdown from a list of recognized blocks.

    Args:
        blocks: blocks in reading order.
        page_width: page width in pixels (unused by the per-block renderer
            but kept for API parity with the upstream signature).
        include_formula_numbers: emit ``formula_number`` blocks.
        ignore_labels: labels to drop from the markdown; defaults to
            :data:`MARKDOWN_IGNORE_LABEL_SET` (header/footer/aside/...).
            Pass an empty set to keep everything.

    Returns:
        The assembled markdown string.
    """
    skip = MARKDOWN_IGNORE_LABEL_SET if ignore_labels is None else ignore_labels
    markdown = ""
    for _idx, block in enumerate(blocks):
        if block.label in skip:
            continue
        if block.label == "formula_number" and not include_formula_numbers:
            continue
        content = markdown_content_for_block(block, page_width)
        if content is None:
            continue
        if markdown:
            markdown += "\n\n" + content
        else:
            markdown = content
    return markdown


def prettify_markdown(text: str) -> str:
    """Collapse runs of blank lines and strip trailing whitespace (LF only)."""
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip("\n") + "\n"


def _collapse_soft_newlines(text: str) -> str:
    return text.replace("-\n", "").replace("\n", " ")


def _normalize_markdown_newlines(text: str) -> str:
    return text.replace("\n\n", "\n").replace("\n", "\n\n")


def _format_title_text(content: str) -> str:
    title = content.rstrip(".")
    match = re.match(
        r"^\s*((?:\d+(?:\.\d+)*\.?|[一二三四五六七八九十百千万零]+[、.．]?))\s*(.*)$", title
    )
    if match and match.group(2):
        title = f"{match.group(1).strip()} {match.group(2).lstrip()}"
    level = title.count(".") + 1 if "." in title else 1
    return _collapse_soft_newlines(f"{'#' * (level + 1)} {title}")


def markdown_content_for_block(block: LightBlock, page_width: int) -> str | None:
    """Render a single block to its markdown form (or ``None`` to skip)."""
    label = block.label
    content = block.content
    if label == "doc_title":
        return _collapse_soft_newlines(f"# {content}")
    if label == "paragraph_title":
        return _format_title_text(content)
    if label in {"text", "ocr", "vertical_text", "reference_content", "vision_footnote"}:
        return _normalize_markdown_newlines(content)
    if label == "content":
        return content.replace("-\n", "  \n").replace("\n", "  \n")
    if label in {"formula", "display_formula", "inline_formula"}:
        return content
    if label == "table":
        return "\n\n" + content.replace("<html>", "").replace("</html>", "").replace(
            "<body>", ""
        ).replace("</body>", "")
    if label in {"image", "chart", "seal"} and block.image is not None:
        x1, y1, x2, y2 = block.bbox
        return f"![](imgs/img_in_{label}_box_{x1}_{y1}_{x2}_{y2}.jpg)"
    if label == "chart":
        return content
    if label == "algorithm":
        return content.strip("\n")
    return content
