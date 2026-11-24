"""End-to-end tests for the OpenAI-compatible server against the mock endpoint.

Starts ``tests/mock_server.py`` as the upstream VLM, builds the FastAPI app
with a client pointed at it, and exercises the routes with fastapi's TestClient.
"""

from __future__ import annotations

import threading

import pytest
from mock_server import start_server
from PIL import Image

pytest.importorskip("fastapi")

from docmore.paddleocr_vl.model.client import VLMClient  # noqa: E402
from docmore.paddleocr_vl.server.app import create_app  # noqa: E402
from docmore.paddleocr_vl.server.config import ServeSettings  # noqa: E402
from docmore.paddleocr_vl.settings import settings  # noqa: E402
from docmore_utility import pil_to_base64  # noqa: E402

DATA_URI = pil_to_base64(Image.new("RGB", (400, 300), "white"), with_data_uri=True)


def _chat_body(model: str | None = None, url: str = DATA_URI, **extra):
    body: dict = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": url}},
                ],
            }
        ],
    }
    if model is not None:
        body["model"] = model
    body.update(extra)
    return body


@pytest.fixture(scope="module")
def base_url():
    """Start the mock upstream and disable ONNX layout for the module."""
    server, port = start_server(0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    settings.USE_LAYOUT_DETECTION = False
    yield f"http://127.0.0.1:{port}/v1"
    settings.USE_LAYOUT_DETECTION = True
    server.shutdown()


@pytest.fixture(scope="module")
def client(base_url):
    serve_settings = ServeSettings(API_KEYS=["secret"], MAX_CONCURRENT=2)
    app = create_app(serve_settings, client=VLMClient(base_url=base_url))
    from fastapi.testclient import TestClient

    with TestClient(app) as test_client:
        yield test_client


def _headers(token: str = "secret"):
    return {"Authorization": f"Bearer {token}"}


# -- metadata routes ----------------------------------------------------------


def test_models_lists_all_aliases(client):
    response = client.get("/v1/models", headers=_headers())
    assert response.status_code == 200
    ids = [item["id"] for item in response.json()["data"]]
    assert ids == [
        "paddleocr-vl-1.6-doc",
        "paddleocr-vl-1.6-table",
        "paddleocr-vl-1.6-text",
        "paddleocr-vl-1.6-formula",
        "paddleocr-vl-1.6-seal",
        "paddleocr-vl-1.6-chart",
    ]


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert "layout_available" in payload


# -- auth ---------------------------------------------------------------------


def test_missing_api_key_rejected(client):
    response = client.post("/v1/chat/completions", json=_chat_body())
    assert response.status_code == 401
    assert response.json()["error"]["type"] == "authentication_error"


def test_wrong_api_key_rejected(client):
    response = client.post(
        "/v1/chat/completions", json=_chat_body(), headers=_headers("nope")
    )
    assert response.status_code == 401


# -- validation ---------------------------------------------------------------


def test_missing_image_rejected(client):
    response = client.post(
        "/v1/chat/completions",
        json={"model": "paddleocr-vl-1.6-doc", "messages": [{"role": "user", "content": "text only"}]},
        headers=_headers(),
    )
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "messages"


def test_n_and_stream_rejected(client):
    for body in (_chat_body(n=2), _chat_body(stream=True)):
        response = client.post("/v1/chat/completions", json=body, headers=_headers())
        assert response.status_code == 400
        assert "error" in response.json()


def test_bad_base64_rejected(client):
    body = _chat_body(url="data:image/png;base64,%%%bad%%%")
    response = client.post("/v1/chat/completions", json=body, headers=_headers())
    assert response.status_code == 400


# -- pipeline behaviour per alias ----------------------------------------------


def test_table_alias_uses_table_prompt(client):
    """The -table alias hits the mock's Table Recognition rule (OTSL -> HTML)."""
    response = client.post(
        "/v1/chat/completions",
        json=_chat_body(model="paddleocr-vl-1.6-table"),
        headers=_headers(),
    )
    assert response.status_code == 200
    payload = response.json()
    assert "<table" in payload["choices"][0]["message"]["content"]
    assert "Alice" in payload["choices"][0]["message"]["content"]
    assert payload["usage"]["completion_tokens"] > 0


def test_text_alias_uses_ocr_prompt(client):
    response = client.post(
        "/v1/chat/completions",
        json=_chat_body(model="paddleocr-vl-1.6-text"),
        headers=_headers(),
    )
    assert response.status_code == 200
    assert "measured value" in response.json()["choices"][0]["message"]["content"]


def test_doc_alias_runs_whole_page_ocr(client):
    """The -doc alias runs the doc pipeline (whole-page OCR here)."""
    response = client.post(
        "/v1/chat/completions",
        json=_chat_body(model="paddleocr-vl-1.6-doc"),
        headers=_headers(),
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["model"] == "paddleocr-vl-1.6-doc"
    assert "measured value" in payload["choices"][0]["message"]["content"]


def test_formula_alias_uses_formula_prompt(client):
    response = client.post(
        "/v1/chat/completions",
        json=_chat_body(model="paddleocr-vl-1.6-formula"),
        headers=_headers(),
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["model"] == "paddleocr-vl-1.6-formula"
    content = payload["choices"][0]["message"]["content"]
    assert "\\sum" in content and "\\alpha" in content


def test_seal_alias_uses_seal_prompt(client):
    response = client.post(
        "/v1/chat/completions",
        json=_chat_body(model="paddleocr-vl-1.6-seal"),
        headers=_headers(),
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["model"] == "paddleocr-vl-1.6-seal"
    assert "Official seal: Acme Corp." in payload["choices"][0]["message"]["content"]


def test_chart_alias_uses_chart_prompt(client):
    response = client.post(
        "/v1/chat/completions",
        json=_chat_body(model="paddleocr-vl-1.6-chart"),
        headers=_headers(),
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["model"] == "paddleocr-vl-1.6-chart"
    assert "bar chart" in payload["choices"][0]["message"]["content"]


def test_unknown_model_rejected(client):
    """Model names outside the six aliases return 404 model_not_found."""
    response = client.post(
        "/v1/chat/completions",
        json=_chat_body(model="some-unknown-model"),
        headers=_headers(),
    )
    assert response.status_code == 404
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "model"
    assert error["code"] == "model_not_found"
    assert "paddleocr-vl-1.6-doc" in error["message"]


def test_missing_model_defaults_to_doc(client):
    response = client.post("/v1/chat/completions", json=_chat_body(), headers=_headers())
    assert response.status_code == 200
    payload = response.json()
    assert payload["model"] == "paddleocr-vl-1.6-doc"
    assert "measured value" in payload["choices"][0]["message"]["content"]


# -- response extras -----------------------------------------------------------


def test_docmore_extension_sections(client):
    body = _chat_body(
        model="paddleocr-vl-1.6-text",
        docmore={"return": ["blocks", "images"]},
    )
    response = client.post("/v1/chat/completions", json=body, headers=_headers())
    payload = response.json()
    assert payload["docmore"]["pages"] == 1
    assert payload["docmore"]["errors"] == []
    assert payload["docmore"]["blocks"][0][0]["label"] == "text"
    # Single-block modes intentionally drop the whole-page crop.
    assert payload["docmore"]["images"] == []


def test_multi_image_pages_joined(client):
    body = _chat_body(model="paddleocr-vl-1.6-text")
    body["messages"][0]["content"].append(
        {"type": "image_url", "image_url": {"url": DATA_URI}}
    )
    response = client.post("/v1/chat/completions", json=body, headers=_headers())
    payload = response.json()
    assert payload["docmore"]["pages"] == 2
    content = payload["choices"][0]["message"]["content"]
    assert content.count("measured value") == 2


# -- upstream failure -----------------------------------------------------------


def test_dead_upstream_returns_502():
    """A dead upstream yields an OpenAI-shaped 502 (empty recognitions)."""
    dead_client = VLMClient(base_url="http://127.0.0.1:1/v1", max_retries=0, timeout=2.0)
    app = create_app(ServeSettings(), client=dead_client)
    from fastapi.testclient import TestClient

    settings.USE_LAYOUT_DETECTION = False
    try:
        with TestClient(app, raise_server_exceptions=False) as test_client:
            response = test_client.post("/v1/chat/completions", json=_chat_body())
        assert response.status_code == 502
        assert response.json()["error"]["type"] == "upstream_error"
    finally:
        settings.USE_LAYOUT_DETECTION = True
