"""Pipeline tests against the mock PaddleOCR-VL OpenAI endpoint.

Covers:
* pure OTSL->HTML decoding and content normalization (no external deps);
* the end-to-end whole-page OCR path (no ONNX layout) against the mock;
* per-block table extraction (OTSL -> HTML) via the InferenceManager internals;
* convert() artifact writing on the sample PDF.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from mock_server import start_server
from PIL import Image

from docmore.paddleocr_vl.api import convert
from docmore.paddleocr_vl.content import (
    _normalize_vlm_result,
    _should_keep_text_newlines,
    _truncate_repetitive_content,
)
from docmore.paddleocr_vl.mode import model_aliases, resolve_pipeline_mode
from docmore.paddleocr_vl.model import InferenceManager
from docmore.paddleocr_vl.model.client import VLMClient
from docmore.paddleocr_vl.schema import LightBlock
from docmore.paddleocr_vl.settings import settings
from docmore.paddleocr_vl.table import convert_otsl_to_html

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_PDF = REPO_ROOT / "test_files" / "1.pdf"


# -- pure unit tests --------------------------------------------------------


def test_otsl_to_html_basic():
    """A 2x3 all-filled-cell OTSL stream decodes to an HTML table."""
    otsl = (
        "<fcel>Name<fcel>Age<nl>"
        "<fcel>Alice<fcel>30<nl>"
        "<fcel>Bob<fcel>25<nl>"
    )
    html = convert_otsl_to_html(otsl)
    assert html.startswith("<table>")
    for cell in ("Alice", "Bob", "Name", "Age", "30", "25"):
        assert cell in html
    assert html.count("<tr>") == 3


def test_otsl_to_html_empty():
    """Garbage input yields an empty string (no crash)."""
    assert convert_otsl_to_html("no tokens here") == ""


def test_normalize_vlm_result_latex():
    r"""Inline LaTeX \( ... \) is wrapped in $ ... $."""
    result = _normalize_vlm_result("formula", r"energy is \( E = mc^2 \) here")
    assert "E = mc^2" in result
    assert "$" in result
    assert "\\(" not in result and "\\)" not in result


def test_normalize_vlm_result_formula_number_strips_dollars():
    r"""formula_number strips all $ after LaTeX normalization."""
    result = _normalize_vlm_result("formula_number", r"\( x^2 \) and $y$")
    assert "$" not in result


def test_truncate_repetitive_content_suffix():
    """A long degenerate suffix repetition is truncated to its prefix."""
    content = "keep this part" + ("abc" * 2000)
    truncated = _truncate_repetitive_content(content, min_count=500)
    assert truncated.startswith("keep this part")
    assert "abc" * 100 not in truncated


def test_should_keep_text_newlines_table():
    """Table content always keeps newlines."""
    assert _should_keep_text_newlines("table", "a\nb", False)


# -- pipeline mode resolution -----------------------------------------------


def test_mode_from_model_suffix():
    """Each model-name suffix maps to its pipeline mode."""
    cases = {
        "paddleocr-vl-1.6-doc": ("doc", None, True),
        "paddleocr-vl-1.6-table": ("table", "table", False),
        "paddleocr-vl-1.6-text": ("text", "text", False),
        "paddleocr-vl-1.6-formula": ("formula", "display_formula", False),
        "paddleocr-vl-1.6-seal": ("seal", "seal", False),
        "paddleocr-vl-1.6-chart": ("chart", "chart", False),
    }
    for model, (name, label, use_layout) in cases.items():
        mode = resolve_pipeline_mode(model)
        assert mode.name == name
        assert mode.block_label == label
        assert mode.use_layout == use_layout


def test_model_aliases_are_the_six_supported_names():
    """The served aliases are exactly the six ``<prefix>-<mode>`` names."""
    assert list(model_aliases()) == [
        "paddleocr-vl-1.6-doc",
        "paddleocr-vl-1.6-table",
        "paddleocr-vl-1.6-text",
        "paddleocr-vl-1.6-formula",
        "paddleocr-vl-1.6-seal",
        "paddleocr-vl-1.6-chart",
    ]


def test_mode_default_doc():
    """An omitted (or blank) model name defaults to the doc mode."""
    for model in (None, "", "   "):
        mode = resolve_pipeline_mode(model)
        assert mode.name == "doc"
        assert mode.use_layout


def test_mode_rejects_unknown_model():
    """Model names outside the six aliases are rejected."""
    for model in (
        "paddleocr-vl",
        "PaddleOCR-VL-1.6-GGUF.gguf",
        "paddleocr-vl-1.6-bogus",
        "some-other-doc",
    ):
        with pytest.raises(ValueError, match="supported models"):
            resolve_pipeline_mode(model)


def test_mode_override_wins():
    """An explicit override beats model-name inference."""
    mode = resolve_pipeline_mode("paddleocr-vl-1.6-doc", override="seal")
    assert mode.name == "seal"


def test_mode_unknown_override_raises():
    """An unknown override name raises ValueError."""
    with pytest.raises(ValueError):
        resolve_pipeline_mode(override="bogus")


# -- end-to-end against the mock endpoint -----------------------------------


@pytest.fixture(scope="module")
def base_url():
    """Start the mock endpoint on a free port for the module's lifetime."""
    server, port = start_server(0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    # Disable ONNX layout detection so the pipeline runs without onnxruntime.
    settings.USE_LAYOUT_DETECTION = False
    yield f"http://127.0.0.1:{port}/v1"
    settings.USE_LAYOUT_DETECTION = True
    server.shutdown()


@pytest.fixture(scope="module")
def manager(base_url) -> InferenceManager:
    # Pin the alias so the test does not depend on a local `.env`.
    return InferenceManager(
        client=VLMClient(base_url=base_url, model_name="paddleocr-vl-1.6-doc")
    )


def test_analyze_page_whole_ocr(manager):
    """analyze_page on a blank image returns markdown from the mock OCR text."""
    image = Image.new("RGB", (1200, 900), "white")
    result = manager.analyze_page(image, page_index=0)

    assert not result.error
    assert result.token_count > 0
    # The mock OCR response carries inline math.
    assert "measured value" in result.markdown
    # One whole-page block.
    assert len(result.blocks) == 1
    assert result.blocks[0].label == settings.PROMPT_LABEL


def test_table_block_extraction(manager):
    """A synthetic table block is recognized to HTML via the mock OTSL stream."""
    block = LightBlock(
        label="table",
        content="",
        bbox=[80, 320, 920, 480],
        score=1.0,
        cls_id=21,
        image=Image.new("RGB", (840, 160), "white"),
    )
    tokens, dropped = manager._extract_blocks([block], [])

    assert not dropped
    assert "<table" in block.content
    assert "Alice" in block.content and "Bob" in block.content
    assert tokens > 0


def test_formula_block_extraction(manager):
    """A formula block is recognized and LaTeX is normalized to $...$."""
    block = LightBlock(
        label="display_formula",
        content="",
        bbox=[80, 500, 920, 560],
        score=1.0,
        cls_id=5,
        image=Image.new("RGB", (840, 60), "white"),
    )
    manager._extract_blocks([block], [])
    assert "$" in block.content  # \( ... \) -> $ ... $


def test_convert_writes_artifacts(manager, tmp_path):
    """convert() on the sample PDF produces md / middle_json / metadata."""
    assert SAMPLE_PDF.exists(), f"missing sample: {SAMPLE_PDF}"
    out_dir = convert(
        SAMPLE_PDF,
        tmp_path,
        model=manager,
        progress=lambda *_: None,
    )

    doc_dir = out_dir / SAMPLE_PDF.stem
    md_path = doc_dir / f"{SAMPLE_PDF.stem}.md"
    middle_path = doc_dir / f"{SAMPLE_PDF.stem}_middle.json"
    meta_path = doc_dir / f"{SAMPLE_PDF.stem}_metadata.json"

    assert md_path.exists()
    assert middle_path.exists()
    assert meta_path.exists()

    import json

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    assert metadata["num_pages"] >= 1
    assert metadata["total_tokens"] > 0

    md = md_path.read_text(encoding="utf-8")
    assert "measured value" in md  # pipeline really ran against the mock endpoint
