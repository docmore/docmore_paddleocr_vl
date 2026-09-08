"""Decoding of ``image_url`` references into PIL images.

Supported URL forms:

* ``data:image/<x>;base64,…`` -- decoded via :func:`docmore_utility.base64_to_image`
  (tolerates stray whitespace/newlines mixed into the payload);
* bare base64 (no ``:`` scheme) -- same decoder, for clients that omit the
  data-URI prefix;
* ``http(s)://…`` -- fetched with httpx, streaming into a size-capped buffer.

Everything else (``file://``, local paths) is rejected -- file access from a
network service is a debug hazard, not a feature.
"""

from __future__ import annotations

import io

import httpx
from PIL import Image

from docmore_utility import base64_to_image


class ImageDecodeError(ValueError):
    """A request image could not be decoded.

    Attributes:
        status: HTTP status the server should map this to (400 or 413).
    """

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def decode_data_uri(url: str) -> Image.Image:
    """Decode a ``data:`` URI (or bare base64 string) into a PIL image."""
    try:
        raw = base64_to_image(url)
    except (TypeError, ValueError) as exc:
        raise ImageDecodeError(f"invalid image data: {exc}") from exc
    try:
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:  # noqa: BLE001 - PIL raises many types
        raise ImageDecodeError(f"invalid image data: {exc}") from exc


def fetch_remote_image(url: str, max_bytes: int) -> Image.Image:
    """Download an ``http(s)`` image, enforcing the per-image size cap."""
    try:
        with httpx.Client(timeout=30.0, follow_redirects=True) as http:
            with http.stream("GET", url) as response:
                if response.status_code >= 400:
                    raise ImageDecodeError(
                        f"image fetch failed with HTTP {response.status_code}",
                        status=400,
                    )
                content_type = response.headers.get("content-type", "")
                if content_type and not content_type.startswith(
                    ("image/", "application/octet-stream")
                ):
                    raise ImageDecodeError(
                        f"unsupported content-type {content_type!r}", status=400
                    )
                buffer = io.BytesIO()
                for chunk in response.iter_bytes():
                    if buffer.tell() + len(chunk) > max_bytes:
                        raise ImageDecodeError(
                            f"image exceeds {max_bytes} bytes", status=413
                        )
                    buffer.write(chunk)
    except httpx.HTTPError as exc:
        raise ImageDecodeError(f"image fetch failed: {exc}") from exc
    try:
        return Image.open(buffer).convert("RGB")
    except Exception as exc:  # noqa: BLE001 - PIL raises many types
        raise ImageDecodeError(f"invalid image data: {exc}") from exc


def decode_image_url(url: str, *, max_bytes: int) -> Image.Image:
    """Decode one ``image_url`` reference into an RGB PIL image.

    Raises:
        ImageDecodeError: on unsupported schemes, undecodable payloads, or
            oversized downloads (``status`` carries the HTTP mapping).
    """
    url = url.strip()
    if url.startswith("data:") or ("://" not in url and not url.startswith("http")):
        # data URI or bare base64 (local paths fail b64 decoding below).
        return decode_data_uri(url)
    if url.startswith(("http://", "https://")):
        return fetch_remote_image(url, max_bytes)
    raise ImageDecodeError(
        "image_url must be a data URI, base64 payload, or http(s) URL"
    )
