"""Plain dataclasses shared across the pipeline.

Kept at the package top-level (rather than inside ``model/``) so every layer
-- layout, geometry, preprocess, imageio, content, table, markdown, the
inference manager -- can import them without forming a circular import
through the ``model`` subpackage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from PIL import Image


@dataclass(frozen=True)
class LayoutBox:
    """A detected layout element (PP-DocLayoutV3 output)."""

    cls_id: int
    label: str
    score: float
    coordinate: list[int]
    order: int | None = None
    polygon_points: list[list[float]] | None = None

    def to_dict(self) -> dict[str, Any]:
        x1, y1, x2, y2 = self.coordinate
        polygon_points = self.polygon_points or [
            [float(x1), float(y1)],
            [float(x2), float(y1)],
            [float(x2), float(y2)],
            [float(x1), float(y2)],
        ]
        return {
            "cls_id": self.cls_id,
            "label": self.label,
            "score": self.score,
            "coordinate": self.coordinate,
            "order": self.order,
            "polygon_points": polygon_points,
        }


@dataclass
class LightBlock:
    """A layout box promoted to a VLM-recognizable block."""

    label: str
    content: str
    bbox: list[int]
    score: float
    cls_id: int
    image: Image.Image | None = None
    group_id: int | None = None
    merged: bool = False
    polygon_points: list[list[float]] | None = None
    figure_token_map: dict[str, str] = field(default_factory=dict)


@dataclass
class TableCell:
    """A single cell decoded from an OTSL table stream."""

    text: str
    row_span: int
    col_span: int
    start_row: int
    end_row: int
    start_col: int
    end_col: int


@dataclass
class GenerationResult:
    """Raw VLM output for one image request."""

    raw: str
    token_count: int = 0
    error: bool = False


@dataclass
class PageResult:
    """Full pipeline output for one page image."""

    page_box: list[int]
    blocks: list[LightBlock] = field(default_factory=list)
    markdown: str = ""
    middle_json: dict[str, Any] = field(default_factory=dict)
    images: dict[str, Image.Image] = field(default_factory=dict)
    token_count: int = 0
    error: bool = False
