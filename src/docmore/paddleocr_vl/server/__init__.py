"""OpenAI-compatible HTTP service for docmore_paddleocr_vl.

Exposes ``POST /v1/chat/completions`` (image in, Markdown out) with model
aliases selecting the pipeline mode (``paddleocr-vl-1.6-doc`` / ``-table`` /
``-text`` / ``-formula`` / ``-seal`` / ``-chart``; unknown names fall back to
the two-stage doc pipeline).

Requires the ``[server]`` extra (fastapi / uvicorn / httpx)::

    docmore-paddleocr-vl-serve --port 8110
    # or: python -m docmore.paddleocr_vl.server
"""


def __getattr__(name):
    """Lazily import the server modules so the extra stays optional."""
    if name == "create_app":
        from docmore.paddleocr_vl.server.app import create_app

        return create_app
    if name == "ServeSettings":
        from docmore.paddleocr_vl.server.config import ServeSettings

        return ServeSettings
    if name == "serve":
        from docmore.paddleocr_vl.server.cli import serve

        return serve
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["create_app", "ServeSettings", "serve"]
