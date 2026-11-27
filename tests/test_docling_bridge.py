"""Tests for lossless PageResult -> DoclingDocument conversion."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest
from PIL import Image

pytest.importorskip("docling_core")

from docling_core.types.doc import (  # noqa: E402
    ContentLayer,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
)

from docmore.paddleocr_vl.docling_bridge import (  # noqa: E402
    export_to_doclang,
    to_docling_document,
)
from docmore.paddleocr_vl.schema import LightBlock, PageResult  # noqa: E402


def _block(
    label: str,
    content: str = "",
    *,
    index: int = 0,
    image: Image.Image | None = None,
    score: float = 0.9,
    cls_id: int | None = None,
    **kwargs,
) -> LightBlock:
    top = index * 20
    return LightBlock(
        label=label,
        content=content,
        bbox=[10, top, 190, top + 10],
        score=score,
        cls_id=index if cls_id is None else cls_id,
        image=image,
        **kwargs,
    )


def _page(blocks: list[LightBlock], *, width: int = 200, height: int = 2000) -> PageResult:
    return PageResult(page_box=[0, 0, width, height], blocks=blocks)


def test_all_layout_labels_are_represented_in_reading_order():
    labels = [
        "doc_title",
        "paragraph_title",
        "figure_title",
        "text",
        "vertical_text",
        "content",
        "abstract",
        "aside_text",
        "spotting",
        "reference",
        "reference_content",
        "footnote",
        "vision_footnote",
        "header",
        "footer",
        "number",
        "formula",
        "display_formula",
        "inline_formula",
        "formula_number",
        "algorithm",
        "code",
        "table",
        "image",
        "header_image",
        "footer_image",
        "chart",
        "seal",
        "future_label",
    ]
    blocks = [
        _block(label, "1.2 Heading" if label == "paragraph_title" else label, index=idx)
        for idx, label in enumerate(labels)
    ]
    blocks[labels.index("table")].content = "<table><tr><td>cell</td></tr></table>"

    doc = to_docling_document([_page(blocks)], name="all-labels")

    assert len(doc.texts) + len(doc.tables) + len(doc.pictures) == len(labels)
    ordered = [ref.resolve(doc) for ref in doc.body.children]
    assert [item.meta.get_custom_part()["paddleocr_vl__label"] for item in ordered] == labels
    assert [item.prov[0].page_no for item in ordered] == [1] * len(labels)
    assert [item.prov[0].bbox.coord_origin for item in ordered] == [CoordOrigin.TOPLEFT] * len(labels)

    by_label = {item.meta.get_custom_part()["paddleocr_vl__label"]: item for item in ordered}
    assert by_label["doc_title"].label == DocItemLabel.TITLE
    assert by_label["paragraph_title"].label == DocItemLabel.SECTION_HEADER
    assert by_label["paragraph_title"].level == 2
    assert by_label["figure_title"].label == DocItemLabel.CAPTION
    assert by_label["abstract"].label == DocItemLabel.PARAGRAPH
    assert by_label["reference"].label == DocItemLabel.REFERENCE
    assert by_label["reference_content"].label == DocItemLabel.REFERENCE
    assert by_label["footnote"].label == DocItemLabel.FOOTNOTE
    assert by_label["vision_footnote"].label == DocItemLabel.FOOTNOTE
    assert by_label["header"].label == DocItemLabel.PAGE_HEADER
    assert by_label["footer"].label == DocItemLabel.PAGE_FOOTER
    assert by_label["number"].label == DocItemLabel.PAGE_FOOTER
    assert by_label["formula_number"].label == DocItemLabel.TEXT
    assert by_label["algorithm"].label == DocItemLabel.CODE
    assert by_label["code"].label == DocItemLabel.CODE
    assert by_label["future_label"].label == DocItemLabel.TEXT
    assert by_label["table"].label == DocItemLabel.TABLE
    assert by_label["chart"].label == DocItemLabel.CHART
    assert by_label["image"].label == DocItemLabel.PICTURE

    for label in ("header", "footer", "number", "header_image", "footer_image"):
        assert by_label[label].content_layer == ContentLayer.FURNITURE
    for label in ("formula", "display_formula", "inline_formula"):
        assert by_label[label].label == DocItemLabel.FORMULA
    for label in ("chart", "seal"):
        assert by_label[label].meta.description.text == label

    dumped = doc.export_to_dict()
    assert dumped["name"] == "all-labels"
    assert dumped["pages"]["1"]["size"] == {"width": 200.0, "height": 2000.0}


def test_otsl_table_preserves_merged_cells_and_empty_cells():
    content = "<fcel>A<lcel><fcel>B<nl><ucel><fcel>C<nl>"
    doc = to_docling_document([_page([_block("table", content)])])

    assert len(doc.tables) == 1
    assert not doc.texts
    table = doc.tables[0]
    assert (table.data.num_rows, table.data.num_cols) == (2, 3)
    cells = {(cell.start_row_offset_idx, cell.start_col_offset_idx): cell for cell in table.data.table_cells}
    assert (cells[(0, 0)].row_span, cells[(0, 0)].col_span) == (2, 2)
    assert cells[(0, 0)].text == "A"
    assert cells[(0, 2)].text == "B"
    assert cells[(1, 1)].text == "C"
    assert cells[(1, 2)].text == ""


def test_html_table_preserves_headers_spans_entities_and_line_breaks():
    content = """
        <table>
          <tr><th colspan="2">Header</th></tr>
          <tr><td rowspan="2">A</td><td>B<br>C</td></tr>
          <tr><td>D &amp; E</td></tr>
        </table>
    """
    doc = to_docling_document([_page([_block("table", content)])])

    table = doc.tables[0]
    assert (table.data.num_rows, table.data.num_cols) == (3, 2)
    cells = {(cell.start_row_offset_idx, cell.start_col_offset_idx): cell for cell in table.data.table_cells}
    assert cells[(0, 0)].column_header is True
    assert cells[(0, 0)].col_span == 2
    assert cells[(1, 0)].row_span == 2
    assert cells[(1, 1)].text == "B\nC"
    assert cells[(2, 1)].text == "D & E"


def test_unparseable_table_falls_back_to_text_without_losing_content():
    content = "not a table"
    doc = to_docling_document([_page([_block("table", content)])])

    assert not doc.tables
    assert doc.texts[0].text == content
    assert doc.texts[0].meta.get_custom_part()["paddleocr_vl__label"] == "table"


def test_pictures_chart_description_caption_and_image_switch():
    crop = Image.new("RGB", (40, 30), "red")
    image_name = "imgs/img_in_image_box_10_0_190_10.jpg"
    result = _page(
        [
            _block("image", index=0),
            _block("figure_title", "Figure 1", index=1),
            _block("chart", "Recognized chart data", index=2, image=crop),
            _block("seal", "Recognized seal text", index=3),
        ]
    )
    result.images[image_name] = crop

    doc = to_docling_document([result], dpi=144)
    assert len(doc.pictures) == 3
    picture, chart, seal = doc.pictures
    assert picture.image is not None
    assert picture.image.dpi == 144
    assert str(picture.image.uri).startswith("data:image/png;base64,")
    assert picture.captions[0].resolve(doc) is doc.texts[0]
    assert doc.texts[0].label == DocItemLabel.CAPTION
    assert chart.label == DocItemLabel.CHART
    assert chart.image is not None
    assert chart.meta.description.text == "Recognized chart data"
    assert seal.image is None
    assert seal.meta.description.text == "Recognized seal text"

    without_images = to_docling_document([result], include_images=False)
    assert len(without_images.pictures) == 3
    assert all(item.image is None for item in without_images.pictures)
    assert without_images.pictures[1].meta.description.text == "Recognized chart data"
    assert without_images.pictures[2].meta.description.text == "Recognized seal text"


def test_table_crop_is_embedded_only_when_images_are_enabled():
    crop = Image.new("RGB", (40, 30), "blue")
    result = _page(
        [_block("table", "<table><tr><td>A</td></tr></table>", image=crop)]
    )

    assert to_docling_document([result]).tables[0].image is not None
    assert to_docling_document([result], include_images=False).tables[0].image is None


def test_metadata_multipage_and_json_round_trip(tmp_path):
    polygon = [[10.0, 0.0], [190.0, 0.0], [190.0, 10.0], [10.0, 10.0]]
    first = _page(
        [
            _block(
                "text",
                "识别结果",
                score=0.0,
                cls_id=26,
                group_id=0,
                merged=True,
                polygon_points=polygon,
            )
        ],
        width=640,
        height=480,
    )
    second = PageResult(page_box=[0, 0, 800, 600], error=True)
    doc = to_docling_document([first, second], name="中文文档")

    assert set(doc.pages) == {1, 2}
    assert doc.pages[1].size.width == 640
    assert doc.pages[2].size.height == 600
    assert len(doc.texts) == 1
    item = doc.texts[0]
    assert item.text == "识别结果"
    assert item.prov[0].bbox.as_tuple() == (10.0, 0.0, 190.0, 10.0)
    assert item.meta.get_custom_part() == {
        "paddleocr_vl__label": "text",
        "paddleocr_vl__score": 0.0,
        "paddleocr_vl__cls_id": 26,
        "paddleocr_vl__group_id": 0,
        "paddleocr_vl__merged": True,
        "paddleocr_vl__polygon": polygon,
    }

    path = tmp_path / "document.docling.json"
    doc.save_as_json(path, ensure_ascii=False)
    serialized = path.read_text(encoding="utf-8")
    assert "识别结果" in serialized
    loaded = DoclingDocument.model_validate_json(serialized)
    assert loaded.name == "中文文档"
    assert loaded.texts[0].text == "识别结果"
    assert loaded.pages[2].size.width == 800
    assert loaded.texts[0].meta.get_custom_part() == item.meta.get_custom_part()


def test_doclang_export_keeps_charts_images_descriptions_and_captions():
    crop = Image.new("RGB", (40, 30), "green")
    doc = to_docling_document(
        [
            _page(
                [
                    _block("text", "Body text"),
                    _block("chart", "Recognized chart data", index=1, image=crop),
                    _block("figure_title", "Figure 1", index=2),
                ]
            )
        ]
    )

    serialized = export_to_doclang(doc)
    root = ET.fromstring(serialized)
    pictures = root.findall(".//picture")
    assert root.tag == "doclang"
    assert root.attrib["version"] == "0.7"
    assert len(pictures) == 1
    assert len(root.findall(".//src")) == 1
    assert root.find(".//src").attrib["uri"].startswith("data:image/png;base64,")
    assert "Recognized chart data" in serialized
    assert "Figure 1" in serialized
    assert '<paddleocr_vl__label>chart</paddleocr_vl__label>' in serialized

    text_only = export_to_doclang(doc, include_images=False)
    text_root = ET.fromstring(text_only)
    assert len(text_root.findall(".//picture")) == 1
    assert not text_root.findall(".//src")
    assert "Recognized chart data" in text_only
    assert "Figure 1" in text_only


def test_convert_writes_docling_json_and_honors_no_images(tmp_path, monkeypatch):
    from docmore.paddleocr_vl import api

    source = tmp_path / "source.png"
    Image.new("RGB", (200, 100), "white").save(source)
    result = _page(
        [
            _block("text", "中文识别结果"),
            _block(
                "image",
                index=1,
                image=Image.new("RGB", (40, 30), "red"),
            ),
        ],
        width=200,
        height=100,
    )

    class FakeManager:
        def analyze_page(self, page, *, page_index, include_headers_footers):
            return result

    monkeypatch.setattr(api, "load_file", lambda *args, **kwargs: [Image.new("RGB", (200, 100))])
    output_dir = api.convert(
        source,
        tmp_path / "output",
        model=FakeManager(),
        output_format="docling",
        include_images=False,
        progress=lambda *_: None,
    )

    path = output_dir / "source" / "source.docling.json"
    serialized = path.read_text(encoding="utf-8")
    assert "中文识别结果" in serialized
    doc = DoclingDocument.model_validate_json(serialized)
    assert doc.texts[0].text == "中文识别结果"
    assert len(doc.pictures) == 1
    assert doc.pictures[0].image is None
