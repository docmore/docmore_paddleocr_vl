"""Tests for the /v1/parse endpoint in docmore.paddleocr_vl.server."""

from __future__ import annotations

import base64
import io
import threading

import pytest
from PIL import Image

from mock_server import start_server as start_mock_server  # noqa: E402

pytest.importorskip("fastapi")

from docmore.paddleocr_vl.model import InferenceManager  # noqa: E402
from docmore.paddleocr_vl.model.client import VLMClient  # noqa: E402
from docmore.paddleocr_vl.server import create_app  # noqa: E402
from docmore.paddleocr_vl.server.config import ServeSettings  # noqa: E402
from docmore.paddleocr_vl.schema import PageResult  # noqa: E402
from docmore.paddleocr_vl.settings import settings  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mock_base_url():
    """Start the mock VLM endpoint for integration tests."""
    server, port = start_mock_server(0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}/v1"
    server.shutdown()


@pytest.fixture(scope="module")
def parse_client(mock_base_url):
    """Build a FastAPI TestClient wired to the mock upstream."""
    serve_settings = ServeSettings(API_KEYS=["secret"], MAX_CONCURRENT=2)
    app = create_app(serve_settings, client=VLMClient(base_url=mock_base_url))
    from fastapi.testclient import TestClient

    with TestClient(app) as tc:
        yield tc


def _headers(token: str = "secret"):
    return {"Authorization": f"Bearer {token}"}


def _make_page_result(page_idx=0, w=1000, h=1200, error=False):
    """Create a minimal PageResult for testing the converter."""
    from docmore.paddleocr_vl.schema import LightBlock

    return PageResult(
        page_box=[0, 0, w, h],
        blocks=[
            LightBlock(
                label="doc_title",
                content="Title",
                bbox=[50, 36, 950, 96],
                score=0.97,
                cls_id=6,
            ),
            LightBlock(
                label="text",
                content="Body text here.",
                bbox=[50, 120, 950, 300],
                score=0.95,
                cls_id=26,
            ),
            LightBlock(
                label="table",
                content=(
                    "<fcel>H1<fcel>H2<nl>"
                    "<fcel>A<fcel>1<nl>"
                    "<fcel>B<fcel>2<nl>"
                ),
                bbox=[50, 320, 950, 480],
                score=0.93,
                cls_id=24,
            ),
            LightBlock(
                label="display_formula",
                content=r"E=mc^2",
                bbox=[50, 500, 950, 560],
                score=0.90,
                cls_id=5,
            ),
        ],
        markdown="# Title\n\nBody text here.\n\n<table>\n<tr><th>H1</th><th>H2</th></tr>\n<tr><td>A</td><td>1</td></tr>\n</table>\n\n$$E=mc^2$$",
        token_count=150,
        error=error,
    )


# ---------------------------------------------------------------------------
# Unit tests for build_parse_result
# ---------------------------------------------------------------------------


def test_build_parse_result_single_page():
    """build_parse_result produces a valid unified-parse/v1 structure."""
    from docmore.paddleocr_vl.server.parse import build_parse_result

    result = _make_page_result(page_idx=0)
    output = build_parse_result([result], model_id="paddleocr-vl")

    assert output["object"] == "parse.result"
    assert output["schema"] == "unified-parse/v1"
    assert output["model"] == "paddleocr-vl"
    assert output["finish_reason"] == "stop"
    assert len(output["pages"]) == 1

    page = output["pages"][0]
    assert page["index"] == 0
    assert page["number"] == 1
    assert page["size"]["width"] == 1000
    assert page["size"]["height"] == 1200
    assert page["size"]["unit"] == "px"
    assert page["size"]["dpi"] == 200
    assert "Title" in page["markdown"]

    blocks = page["blocks"]
    assert len(blocks) >= 4

    block_types = {b["type"] for b in blocks}
    assert "title" in block_types
    assert "paragraph" in block_types
    assert "table" in block_types
    assert "formula" in block_types

    # Check title block has level
    title_block = next(b for b in blocks if b["type"] == "title")
    assert "level" in title_block
    assert title_block["content"]["text"] == "Title"

    # Check table block has html
    table_block = next(b for b in blocks if b["type"] == "table")
    assert "html" in table_block["content"]
    assert "<fcel>" in table_block["content"]["html"]

    # Check formula block
    formula_block = next(b for b in blocks if b["type"] == "formula")
    assert "latex" in formula_block["content"]
    assert r"E=mc^2" in formula_block["content"]["latex"]

    # Check usage
    assert output["usage"]["pages_processed"] == 1
    assert output["usage"]["completion_tokens"] == 150

    # Check top-level fields
    assert "id" in output
    assert "created" in output
    assert "warnings" in output
    assert output["warnings"] == []


def test_build_parse_result_with_error_page():
    """Pages with error=True produce warnings and are skipped."""
    from docmore.paddleocr_vl.server.parse import build_parse_result

    good = _make_page_result(page_idx=0)
    bad = _make_page_result(page_idx=1, error=True)

    output = build_parse_result([good, bad], model_id="paddleocr-vl")

    assert len(output["pages"]) == 1
    assert len(output["warnings"]) == 1
    assert "page 2: inference error" in output["warnings"][0]
    assert output["usage"]["pages_processed"] == 1


def test_build_parse_result_multi_page():
    """Multiple pages are joined correctly."""
    from docmore.paddleocr_vl.server.parse import build_parse_result
    from docmore.paddleocr_vl.schema import LightBlock

    p1 = _make_page_result(page_idx=0, w=800, h=1000)
    p1 = PageResult(
        page_box=[0, 0, 800, 1000],
        blocks=[
            LightBlock(label="doc_title", content="Page 1 Title", bbox=[50, 36, 750, 96], score=0.97, cls_id=6),
        ] + list(p1.blocks[1:]),
        markdown="# Page 1",
    )

    p2 = _make_page_result(page_idx=1, w=800, h=1000)
    p2 = PageResult(
        page_box=[0, 0, 800, 1000],
        blocks=[
            LightBlock(label="doc_title", content="Page 2 Title", bbox=[50, 36, 750, 96], score=0.97, cls_id=6),
        ] + list(p2.blocks[1:]),
        markdown="# Page 2",
    )

    output = build_parse_result([p1, p2], model_id="paddleocr-vl")

    assert len(output["pages"]) == 2
    assert output["pages"][0]["index"] == 0
    assert output["pages"][1]["index"] == 1
    assert output["pages"][0]["number"] == 1
    assert output["pages"][1]["number"] == 2
    assert output["content"] == "# Page 1\n\n---\n\n# Page 2"
    assert output["usage"]["pages_processed"] == 2


def test_build_parse_result_no_blocks():
    """Empty blocks produces a page with no blocks."""
    from docmore.paddleocr_vl.server.parse import build_parse_result
    from docmore.paddleocr_vl.schema import PageResult

    result = PageResult(
        page_box=[0, 0, 500, 700],
        blocks=[],
        markdown="",
        token_count=0,
    )
    output = build_parse_result([result])
    assert len(output["pages"]) == 1
    assert output["pages"][0]["blocks"] == []


def test_image_blocks_produce_assets():
    """Image blocks generate asset entries."""
    from docmore.paddleocr_vl.server.parse import build_parse_result
    from docmore.paddleocr_vl.schema import LightBlock

    img = Image.new("RGB", (100, 80), "red")
    result = PageResult(
        page_box=[0, 0, 1000, 1200],
        blocks=[
            LightBlock(label="image", content="Figure 1", bbox=[50, 200, 500, 600], score=0.9, cls_id=16, image=img),
            LightBlock(label="text", content="Caption text", bbox=[50, 700, 500, 750], score=0.9, cls_id=26),
        ],
        markdown="![Figure 1](imgs/img_in_image_box_50_200_500_600.jpg)",
    )
    output = build_parse_result([result], include_images=True)

    assert len(output["assets"]) == 1
    asset = output["assets"][0]
    assert asset["type"] == "image"
    assert asset["page_index"] == 0
    assert asset["base64"] is not None
    assert asset["bbox"] == [50.0, 200.0, 500.0, 600.0]


def test_formula_block_type_mapping():
    """Formula labels all map to unified type 'formula'."""
    from docmore.paddleocr_vl.server.parse import build_parse_result
    from docmore.paddleocr_vl.schema import LightBlock

    result = PageResult(
        page_box=[0, 0, 1000, 1200],
        blocks=[
            LightBlock(label="display_formula", content=r"\frac{a}{b}", bbox=[0,0,1000,100], score=1.0, cls_id=5),
            LightBlock(label="inline_formula", content="x+y", bbox=[0,100,1000,200], score=1.0, cls_id=17),
            LightBlock(label="formula_number", content="(1)", bbox=[0,200,1000,250], score=1.0, cls_id=11),
        ],
        markdown="",
    )
    output = build_parse_result([result])

    types = {b["type"] for b in output["pages"][0]["blocks"]}
    assert "formula" in types
    assert "formula_number" in types

    formula_blocks = [b for b in output["pages"][0]["blocks"] if b["type"] == "formula"]
    assert len(formula_blocks) == 2
    for fb in formula_blocks:
        assert "latex" in fb["content"]


# ---------------------------------------------------------------------------
# Integration tests against the production server
# ---------------------------------------------------------------------------


def test_parse_endpoint_returns_unified_schema(parse_client):
    """POST /v1/parse returns unified-parse/v1 output."""
    img = Image.new("RGB", (400, 300), "white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    resp = parse_client.post(
        "/v1/parse",
        headers=_headers(),
        json={
            "model": "paddleocr-vl-1.6-text",
            "content": [
                {"type": "text", "text": "识别图片内容"},
                {
                    "type": "image",
                    "source": {"type": "base64", "data": b64},
                },
            ],
            "options": {"include_bounding_boxes": True},
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "parse.result"
    assert data["schema"] == "unified-parse/v1"
    assert len(data["pages"]) >= 1
    page = data["pages"][0]
    assert "blocks" in page
    assert "size" in page
    assert page["size"]["unit"] == "px"


def test_parse_endpoint_rejects_get(parse_client):
    """GET /v1/parse returns 405."""
    resp = parse_client.get("/v1/parse")
    assert resp.status_code == 405


def test_parse_endpoint_missing_image(parse_client):
    """Request without any image content returns 400."""
    resp = parse_client.post(
        "/v1/parse",
        headers=_headers(),
        json={
            "model": "paddleocr-vl-1.6-doc",
            "content": [{"type": "text", "text": "only text"}],
        },
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["type"] == "missing_content"


def test_parse_endpoint_legacy_messages_format(parse_client):
    """The endpoint also accepts legacy OpenAI messages format."""
    img = Image.new("RGB", (400, 300), "white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    resp = parse_client.post(
        "/v1/parse",
        headers=_headers(),
        json={
            "model": "paddleocr-vl-1.6-text",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }
            ],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "parse.result"
    assert data["pages"][0]["markdown"].strip()  # has some content


def test_parse_endpoint_multi_image(parse_client):
    """Multiple images in one request produce multiple pages."""
    img = Image.new("RGB", (400, 300), "white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    resp = parse_client.post(
        "/v1/parse",
        headers=_headers(),
        json={
            "model": "paddleocr-vl-1.6-text",
            "content": [
                {"type": "text", "text": "识别"},
                {"type": "image", "source": {"type": "base64", "data": b64}},
                {"type": "image", "source": {"type": "base64", "data": b64}},
            ],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["usage"]["pages_processed"] == 2
    assert len(data["pages"]) == 2


def test_parse_endpoint_table_mode(parse_client):
    """The -table alias produces a table block with HTML content."""
    img = Image.new("RGB", (400, 300), "white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    resp = parse_client.post(
        "/v1/parse",
        headers=_headers(),
        json={
            "model": "paddleocr-vl-1.6-table",
            "content": [
                {"type": "image", "source": {"type": "base64", "data": b64}},
            ],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["usage"]["pages_processed"] == 1
    blocks = data["pages"][0]["blocks"]
    # In table mode, the whole page becomes one table block
    table_blocks = [b for b in blocks if b["type"] == "table"]
    assert len(table_blocks) >= 1
    assert "<table" in table_blocks[0]["content"]["html"]
    assert "Alice" in table_blocks[0]["content"]["html"]


def test_parse_endpoint_rejects_unknown_model(parse_client):
    """Model names outside the six aliases return 404 model_not_found."""
    img = Image.new("RGB", (400, 300), "white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    resp = parse_client.post(
        "/v1/parse",
        headers=_headers(),
        json={
            "model": "paddleocr-vl",
            "content": [
                {"type": "image", "source": {"type": "base64", "data": b64}},
            ],
        },
    )
    assert resp.status_code == 404
    error = resp.json()["error"]
    assert error["param"] == "model"
    assert error["code"] == "model_not_found"
    assert "paddleocr-vl-1.6-doc" in error["message"]


def test_parse_endpoint_missing_model_defaults_to_doc(parse_client):
    """An omitted model defaults to ``<prefix>-doc`` and is echoed back."""
    img = Image.new("RGB", (400, 300), "white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    # Whole-page OCR instead of ONNX layout so the blank image still yields
    # a recognition (layout finds no blocks and would 502 on empty output).
    previous = settings.USE_LAYOUT_DETECTION
    settings.USE_LAYOUT_DETECTION = False
    try:
        resp = parse_client.post(
            "/v1/parse",
            headers=_headers(),
            json={
                "content": [
                    {"type": "image", "source": {"type": "base64", "data": b64}},
                ],
            },
        )
    finally:
        settings.USE_LAYOUT_DETECTION = previous
    assert resp.status_code == 200
    assert resp.json()["model"] == "paddleocr-vl-1.6-doc"
