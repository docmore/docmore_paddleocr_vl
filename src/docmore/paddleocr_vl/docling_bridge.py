"""Optional bridge: PageResult list -> DoclingDocument (docling-core).

Importing this module does not require docling-core; the heavy imports are
performed lazily inside :func:`to_docling_document`. Install the extra with
``pip install docmore-paddleocr-vl[docling]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
from html.parser import HTMLParser
from typing import TYPE_CHECKING, Any

from docmore.paddleocr_vl.table import (
    OTSL_TAGS,
    _otsl_extract_tokens_and_text,
    _otsl_pad_to_square,
    _otsl_parse_texts,
)

if TYPE_CHECKING:
    from docmore.paddleocr_vl.schema import LightBlock, PageResult


_TEXT_LABELS = {
    "text": "text",
    "vertical_text": "text",
    "content": "text",
    "abstract": "paragraph",
    "aside_text": "text",
    "spotting": "text",
    "reference": "reference",
    "reference_content": "reference",
    "footnote": "footnote",
    "vision_footnote": "footnote",
    "formula_number": "text",
}
_FURNITURE_LABELS = {"header", "footer", "number", "header_image", "footer_image"}
_FORMULA_LABELS = {"formula", "display_formula", "inline_formula"}
_PICTURE_LABELS = {"image", "header_image", "footer_image", "chart", "seal"}


@dataclass
class _HTMLCell:
    row_span: int = 1
    col_span: int = 1
    column_header: bool = False
    text_parts: list[str] = field(default_factory=list)


class _TableHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[_HTMLCell]] = []
        self.table_depth = 0
        self.current_row: int | None = None
        self.current_cell: _HTMLCell | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "table":
            if self.table_depth == 0 and self.rows:
                return
            self.table_depth += 1
            return
        if self.table_depth != 1:
            return
        if tag == "tr":
            self._finish_cell()
            self.rows.append([])
            self.current_row = len(self.rows) - 1
        elif tag in {"td", "th"} and self.current_row is not None:
            self._finish_cell()
            attributes = dict(attrs)
            self.current_cell = _HTMLCell(
                row_span=self._positive_int(attributes.get("rowspan")),
                col_span=self._positive_int(attributes.get("colspan")),
                column_header=tag == "th",
            )
            self.rows[self.current_row].append(self.current_cell)
        elif self.current_cell is not None and tag == "br":
            self.current_cell.text_parts.append("\n")
        elif self.current_cell is not None and tag == "img":
            src = dict(attrs).get("src")
            if src:
                self.current_cell.text_parts.append(f'<img src="{escape(src, quote=True)}" />')

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in {"td", "th"}:
            self._finish_cell()
        elif tag == "tr":
            self._finish_cell()
            self.current_row = None
        elif tag == "table" and self.table_depth:
            self._finish_cell()
            self.table_depth -= 1

    def handle_data(self, data: str) -> None:
        if self.table_depth == 1 and self.current_cell is not None:
            self.current_cell.text_parts.append(data)

    def _finish_cell(self) -> None:
        self.current_cell = None

    @staticmethod
    def _positive_int(value: str | None) -> int:
        try:
            return max(1, min(int(value or "1"), 1000))
        except ValueError:
            return 1


def _html_table_to_data(content: str):
    """Parse an HTML table, including spans, into docling TableData."""
    from docling_core.types.doc import TableData  # noqa: PLC0415

    parser = _TableHTMLParser()
    parser.feed(content)
    parser.close()
    parser._finish_cell()
    if not parser.rows:
        return None

    occupied: set[tuple[int, int]] = set()
    table_cells: list[dict[str, Any]] = []
    num_rows = len(parser.rows)
    num_cols = 0
    for row_idx, row in enumerate(parser.rows):
        col_idx = 0
        for cell in row:
            while (row_idx, col_idx) in occupied:
                col_idx += 1
            if cell.row_span * cell.col_span > 100_000:
                return None
            for r in range(row_idx, row_idx + cell.row_span):
                for c in range(col_idx, col_idx + cell.col_span):
                    occupied.add((r, c))
            num_rows = max(num_rows, row_idx + cell.row_span)
            num_cols = max(num_cols, col_idx + cell.col_span)
            table_cells.append(
                {
                    "start_row_offset_idx": row_idx,
                    "end_row_offset_idx": row_idx + cell.row_span,
                    "start_col_offset_idx": col_idx,
                    "end_col_offset_idx": col_idx + cell.col_span,
                    "row_span": cell.row_span,
                    "col_span": cell.col_span,
                    "column_header": cell.column_header,
                    "text": "".join(cell.text_parts).strip(),
                }
            )
            col_idx += cell.col_span
    return TableData(num_rows=num_rows, num_cols=num_cols, table_cells=table_cells)


def _table_content_to_data(content: str):
    """Decode the pipeline's OTSL-derived HTML, with raw OTSL as fallback."""
    from docling_core.types.doc import TableData  # noqa: PLC0415

    if any(tag in content for tag in OTSL_TAGS):
        padded = _otsl_pad_to_square(content)
        tokens, texts = _otsl_extract_tokens_and_text(padded)
        cells, rows = _otsl_parse_texts(texts, tokens)
        if cells and rows:
            return TableData(
                num_rows=len(rows),
                num_cols=max((len(row) for row in rows), default=0),
                table_cells=[
                    {
                        "start_row_offset_idx": cell.start_row,
                        "end_row_offset_idx": cell.end_row,
                        "start_col_offset_idx": cell.start_col,
                        "end_col_offset_idx": cell.end_col,
                        "row_span": cell.row_span,
                        "col_span": cell.col_span,
                        "text": cell.text,
                    }
                    for cell in cells
                ],
            )
    return _html_table_to_data(content)


def _block_metadata(block: LightBlock, meta_type: Any) -> Any:
    meta = meta_type()
    values: dict[str, Any] = {
        "label": block.label,
        "score": block.score,
        "cls_id": block.cls_id,
    }
    if block.group_id is not None:
        values["group_id"] = block.group_id
    if block.merged:
        values["merged"] = True
    if block.polygon_points:
        values["polygon"] = block.polygon_points
    for key, value in values.items():
        meta.set_custom_field("paddleocr_vl", key, value)
    return meta


def _bbox_distance_squared(left: Any, right: Any) -> float:
    dx = max(left.l - right.r, right.l - left.r, 0.0)
    dy = max(left.t - right.b, right.t - left.b, 0.0)
    return dx * dx + dy * dy


def to_docling_document(
    outputs: list[PageResult],
    *,
    name: str = "paddleocr-vl",
    include_images: bool = True,
    dpi: int = 200,
):
    """Build a :class:`DoclingDocument` without dropping recognized blocks.

    Args:
        outputs: one :class:`PageResult` per page, in reading order.
        name: document name.
        include_images: attach block crops to picture and table items.
        dpi: DPI metadata for embedded crops; defaults to the PDF render DPI.

    Returns:
        A ``docling_core.types.doc.DoclingDocument``.

    Raises:
        ImportError: if docling-core is not installed.
    """
    try:
        from docling_core.types.doc import (  # noqa: PLC0415
            BaseMeta,
            BoundingBox,
            ContentLayer,
            CoordOrigin,
            DescriptionMetaField,
            DocItemLabel,
            DoclingDocument,
            FloatingMeta,
            ImageRef,
            PictureMeta,
            ProvenanceItem,
            Size,
        )
    except ImportError as exc:
        raise ImportError(
            "docling-core is required for docling export: "
            "pip install docmore-paddleocr-vl[docling]"
        ) from exc

    doc = DoclingDocument(name=name)
    floating_items: list[tuple[Any, int]] = []
    captions: list[tuple[Any, int]] = []

    for page_idx, result in enumerate(outputs):
        page_no = page_idx + 1
        page_width = result.page_box[2] - result.page_box[0]
        page_height = result.page_box[3] - result.page_box[1]
        doc.add_page(page_no=page_no, size=Size(width=page_width, height=page_height))

        for block in result.blocks:
            x1, y1, x2, y2 = (float(value) for value in block.bbox)
            provenance = ProvenanceItem(
                page_no=page_no,
                bbox=BoundingBox(
                    l=x1,
                    t=y1,
                    r=x2,
                    b=y2,
                    coord_origin=CoordOrigin.TOPLEFT,
                ),
                charspan=(0, 0),
            )
            content_layer = (
                ContentLayer.FURNITURE
                if block.label in _FURNITURE_LABELS
                else ContentLayer.BODY
            )
            text = block.content or ""

            if block.label == "table":
                data = _table_content_to_data(text)
                if data is None:
                    item = doc.add_text(
                        label=DocItemLabel.TEXT,
                        text=text,
                        prov=provenance,
                        content_layer=content_layer,
                    )
                    item.meta = _block_metadata(block, BaseMeta)
                else:
                    item = doc.add_table(
                        data=data,
                        prov=provenance,
                        content_layer=content_layer,
                    )
                    item.meta = _block_metadata(block, FloatingMeta)
                    if include_images and block.image is not None:
                        item.image = ImageRef.from_pil(image=block.image, dpi=dpi)
                    floating_items.append((item, page_no))
                continue
            elif block.label in _PICTURE_LABELS:
                image = block.image
                if image is None:
                    from docmore.paddleocr_vl.preprocess import _construct_img_path

                    image = result.images.get(_construct_img_path(block.label, block.bbox))
                meta = _block_metadata(block, PictureMeta)
                if text:
                    meta.description = DescriptionMetaField(
                        text=text,
                        created_by="paddleocr-vl",
                    )
                item = doc.add_picture(
                    image=ImageRef.from_pil(image=image, dpi=dpi)
                    if include_images and image is not None
                    else None,
                    prov=provenance,
                    content_layer=content_layer,
                )
                if block.label == "chart":
                    item.label = DocItemLabel.CHART
                item.meta = meta
                floating_items.append((item, page_no))
                continue
            elif block.label == "doc_title":
                item = doc.add_title(
                    text=text,
                    prov=provenance,
                    content_layer=content_layer,
                )
            elif block.label == "paragraph_title":
                item = doc.add_heading(
                    text=text,
                    level=min(text.count(".") + 1, 100),
                    prov=provenance,
                    content_layer=content_layer,
                )
            elif block.label == "figure_title":
                item = doc.add_text(
                    label=DocItemLabel.CAPTION,
                    text=text,
                    prov=provenance,
                    content_layer=content_layer,
                )
                captions.append((item, page_no))
            elif block.label in _FORMULA_LABELS:
                item = doc.add_text(
                    label=DocItemLabel.FORMULA,
                    text=text,
                    prov=provenance,
                    content_layer=content_layer,
                )
            elif block.label in {"algorithm", "code"}:
                item = doc.add_text(
                    label=DocItemLabel.CODE,
                    text=text,
                    prov=provenance,
                    content_layer=content_layer,
                )
            else:
                label_value = _TEXT_LABELS.get(block.label, "text")
                if block.label == "header":
                    label_value = "page_header"
                elif block.label in {"footer", "number"}:
                    label_value = "page_footer"
                item = doc.add_text(
                    label=DocItemLabel(label_value),
                    text=text,
                    prov=provenance,
                    content_layer=content_layer,
                )
            item.meta = _block_metadata(
                block,
                FloatingMeta if item.label == DocItemLabel.CODE else BaseMeta,
            )

    for caption, page_no in captions:
        candidates = [
            item
            for item, item_page_no in floating_items
            if item_page_no == page_no and item.prov and caption.prov
        ]
        if candidates:
            target = min(
                candidates,
                key=lambda item: _bbox_distance_squared(
                    caption.prov[0].bbox, item.prov[0].bbox
                ),
            )
            target.captions.append(caption.get_ref())

    return doc


def export_to_doclang(doc: Any, *, include_images: bool = True) -> str:
    """Serialize a DoclingDocument without dropping charts or captions.

    Docling's default DocLang label allowlist excludes ``chart``. Explicitly
    allowing every Docling label keeps PaddleOCR-VL picture and chart regions in
    the output; embedded image data keeps the exported document self-contained.
    """
    from docling_core.transforms.serializer.doclang import (  # noqa: PLC0415
        DocLangDocSerializer,
        DocLangParams,
        ImageRefMode,
    )
    from docling_core.types.doc import DocItemLabel  # noqa: PLC0415

    params = DocLangParams(
        labels=set(DocItemLabel),
        image_mode=ImageRefMode.EMBEDDED if include_images else ImageRefMode.PLACEHOLDER,
    )
    return DocLangDocSerializer(doc=doc, params=params).serialize().text
