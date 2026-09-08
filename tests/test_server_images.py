"""Tests for docmore.paddleocr_vl.server.images (image_url decoding)."""

from __future__ import annotations

import io
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image

pytest.importorskip("httpx")

from docmore.paddleocr_vl.server.images import ImageDecodeError, decode_image_url  # noqa: E402
from docmore_utility import pil_to_base64  # noqa: E402


def _png_data_uri(width: int = 64, height: int = 48) -> str:
    return pil_to_base64(Image.new("RGB", (width, height), "white"), with_data_uri=True)


def test_decode_data_uri():
    """A plain data URI round-trips into a PIL image."""
    image = decode_image_url(_png_data_uri(), max_bytes=1024 * 1024)
    assert image.size == (64, 48)
    assert image.mode == "RGB"


def test_decode_bare_base64():
    """A base64 payload without the data-URI prefix also decodes."""
    raw = _png_data_uri().split(",", 1)[1]
    image = decode_image_url(raw, max_bytes=1024 * 1024)
    assert image.size == (64, 48)


def test_decode_bad_base64():
    """Undecodable payloads raise ImageDecodeError mapped to 400."""
    with pytest.raises(ImageDecodeError) as excinfo:
        decode_image_url("data:image/png;base64,@@@not-base64@@@", max_bytes=1024)
    assert excinfo.value.status == 400


def test_decode_local_path_rejected():
    """A filesystem path is rejected (no file access from the service)."""
    with pytest.raises(ImageDecodeError):
        decode_image_url(r"C:\Windows\win.png", max_bytes=1024 * 1024)


# -- http(s) fetch -----------------------------------------------------------


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # noqa: D102 - silence access logs
        pass

    def do_GET(self):  # noqa: N802 - http.server API
        if self.path == "/img.png":
            buf = io.BytesIO()
            Image.new("RGB", (32, 32), "red").save(buf, format="PNG")
            data = buf.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_response(404)
            self.end_headers()


@pytest.fixture(scope="module")
def http_base():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_fetch_remote_image(http_base):
    image = decode_image_url(f"{http_base}/img.png", max_bytes=1024 * 1024)
    assert image.size == (32, 32)


def test_fetch_remote_missing(http_base):
    with pytest.raises(ImageDecodeError):
        decode_image_url(f"{http_base}/missing.png", max_bytes=1024 * 1024)
