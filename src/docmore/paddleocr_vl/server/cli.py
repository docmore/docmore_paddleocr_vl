"""``docmore-paddleocr-vl-serve`` command -- run the OpenAI-compatible server."""

from __future__ import annotations

from pathlib import Path

import click

from docmore.paddleocr_vl.server.config import ServeSettings


@click.command()
@click.option("--host", default=None, help="Bind address (default from settings).")
@click.option("--port", type=int, default=None, help="Bind port (default from settings).")
@click.option(
    "--api-key",
    "api_keys",
    multiple=True,
    help="Enable Bearer auth (repeatable; empty = open).",
)
@click.option(
    "--max-concurrent",
    type=int,
    default=None,
    help="Max requests inside the pipeline at once.",
)
def serve(
    host: str | None,
    port: int | None,
    api_keys: tuple[str, ...],
    max_concurrent: int | None,
) -> None:
    """Serve the docmore-paddleocr-vl OpenAI-compatible API."""
    import uvicorn

    overrides = {}
    if host is not None:
        overrides["HOST"] = host
    if port is not None:
        overrides["PORT"] = port
    if api_keys:
        overrides["API_KEYS"] = list(api_keys)
    if max_concurrent is not None:
        overrides["MAX_CONCURRENT"] = max_concurrent
    serve_settings = ServeSettings(**overrides)

    from docmore.paddleocr_vl.server.app import create_app

    app = create_app(serve_settings)

    _warn_layout_dir()
    uvicorn.run(app, host=serve_settings.HOST, port=serve_settings.PORT)


def _warn_layout_dir() -> None:
    """Warn when the ONNX layout model cannot be found relative to the CWD."""
    from docmore.paddleocr_vl.settings import settings

    model_path = Path(settings.LAYOUT_MODEL_DIR) / "inference.onnx"
    if settings.USE_LAYOUT_DETECTION and not model_path.exists():
        click.echo(
            f"warning: layout model not found at {model_path.resolve()!s}; "
            "doc mode will degrade to whole-page OCR "
            "(run from the package root or set LAYOUT_MODEL_DIR)",
            err=True,
        )


if __name__ == "__main__":
    serve()
