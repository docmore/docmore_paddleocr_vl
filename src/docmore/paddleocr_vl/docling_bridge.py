"""Optional bridge: PageResult list -> DoclingDocument (docling-core).

Importing this module does NOT require docling-core; the heavy import is
performed lazily inside :func:`to_docling_document`. Install the extra with
``pip install docmore-paddleocr-vl[docling]``.

PaddleOCR-VL blocks are flat (one ``content`` per block, no line/span tree),
so this bridge is simpler than the navidc one: each :class:`LightBlock`
becomes a single docling text / heading / table / picture item.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from docmore.paddleocr_vl.schema import PageResult


def _html_table_to_data(html: str):  # pragma: no cover - depends on docling
    """Parse a simple HTML table into docling TableData (best-effort)."""
    from docling_core.types.doc import TableData  # noqa: PLC0415
    from bs4 import BeautifulSoup  # noqa: PLC0415

    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table")
    if table is None:
        return None
    rows = []
    for tr in table.find_all("tr"):
        cells = []
        for td in tr.find_all(["td", "th"]):
            cells.append(td.get_text(strip=True))
        if cells:
            rows.append(cells)
    if not rows:
        return None
    num_cols = max(len(r) for r in rows)
    data = TableData(num_rows=len(rows), num_cols=num_cols, table_cells=[])
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            data.table_cells.append(  # type: ignore[attr-defined]
                {
                    "row_idx": r,
                    "col_idx": c,
                    "row_span": 1,
                    "col_span": 1,
                    "text": text,
                }
            )
    return data


def to_docling_document(
    outputs: "list[PageResult]",
    *,
    name: str = "paddleocr-vl",
    include_images: bool = True,
):
    """Build a :class:`DoclingDocument` from a list of page results.

    Args:
        outputs: one :class:`PageResult` per page (from InferenceManager).
        name: document name.
        include_images: attach cropped images as picture items.

    Returns:
        A ``docling_core.types.doc.DoclingDocument``.

    Raises:
        ImportError: if docling-core is not installed.
    """
    try:
        from docling_core.types.doc import (  # noqa: PLC0415
            DocItemLabel,
            DoclingDocument,
            ImageRef,
            ProvenanceItem,
            Size,
        )
    except ImportError as exc:
        raise ImportError(
            "docling-core is required for docling export: "
            "pip install docmore-paddleocr-vl[docling]"
        ) from exc

    doc = DoclingDocument(name=name)

    for page_idx, result in enumerate(outputs):
        w, h = result.page_box[2], result.page_box[3]
        page_no = page_idx + 1
        try:
            doc.add_page(page_no=page_no, size=Size(w, h))
        except Exception:  # noqa: BLE001 - tolerate docling API drift
            pass

        for block in result.blocks:
            bbox = [float(v) for v in block.bbox]
            provenance = ProvenanceItem(
                page_no=page_no, bbox=bbox, coord_origin="TOPLEFT"
            )
            label = block.label
            text = block.content or ""
            try:
                if label == "table":
                    data = _html_table_to_data(text)
                    if data is not None:
                        doc.add_table(data=data, provenance=[provenance])
                    else:
                        doc.add_text(
                            label=DocItemLabel.TEXT,
                            text=text,
                            provenance=[provenance],
                        )
                elif label in {"image", "chart", "seal"} and include_images:
                    from docmore.paddleocr_vl.preprocess import _construct_img_path

                    img_name = _construct_img_path(label, block.bbox)
                    pil = result.images.get(img_name)
                    if pil is not None:
                        doc.add_picture(
                            image=ImageRef.from_pil(image=pil, dpi=96),
                            provenance=[provenance],
                        )
                    else:
                        doc.add_text(
                            label=DocItemLabel.TEXT,
                            text=f"[{label}]",
                            provenance=[provenance],
                        )
                elif label in {"doc_title", "paragraph_title", "figure_title"}:
                    level = 1 if label == "doc_title" else 2
                    doc.add_heading(text=text, level=level, provenance=[provenance])
                elif label in {"formula", "display_formula", "inline_formula"}:
                    doc.add_text(
                        label=DocItemLabel.FORMULA,
                        text=text,
                        provenance=[provenance],
                    )
                elif label == "algorithm":
                    doc.add_text(
                        label=DocItemLabel.CODE,
                        text=text,
                        provenance=[provenance],
                    )
                else:
                    doc.add_text(
                        label=DocItemLabel.TEXT,
                        text=text,
                        provenance=[provenance],
                    )
            except Exception as exc:  # noqa: BLE001 - one bad block never aborts the doc
                print(f"[paddleocr-vl] docling block skipped ({label}): {exc}")
                continue

    return doc
