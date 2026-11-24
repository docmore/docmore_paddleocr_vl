"""``docmore-paddleocr-vl`` command-line interface (thin wrapper over
:func:`docmore.paddleocr_vl.api.convert`).
"""

from __future__ import annotations

from pathlib import Path

import click

from docmore.paddleocr_vl.api import convert as _convert
from docmore.paddleocr_vl.api import get_supported_files, save_merged_output  # re-export

__all__ = ["main", "get_supported_files", "save_merged_output"]


@click.command()
@click.argument("input_path", type=click.Path(exists=True, path_type=Path))
@click.argument("output_path", type=click.Path(path_type=Path))
@click.option(
    "--page-range",
    default=None,
    help="PDF page range, e.g. '1-5,7' (1-based).",
)
@click.option("--max-output-tokens", type=int, default=None, help="max_tokens per generation.")
@click.option("--max-workers", type=int, default=None, help="block-extraction thread pool size.")
@click.option(
    "--include-images/--no-images",
    default=True,
    help="Crop and emit figure/table images.",
)
@click.option(
    "--include-headers-footers/--no-headers-footers",
    default=False,
    help="Keep header/footer/aside blocks in the markdown.",
)
@click.option(
    "--save-middle-json/--no-middle-json",
    default=True,
    help="Write the <stem>_middle.json document.",
)
@click.option(
    "--no-layout",
    "use_layout",
    is_flag=True,
    default=False,
    help="Skip ONNX layout detection (treat each page as one OCR block).",
)
@click.option(
    "--mode",
    "pipeline_mode",
    type=click.Choice(["doc", "table", "text", "formula", "seal", "chart"]),
    default=None,
    help="Pipeline mode. Default: derived from OPENAI_MODEL_NAME, which must be "
    "one of the six <prefix>-<mode> aliases (-doc when unset).",
)
@click.option(
    "--backend",
    type=click.Choice(["llama-cpp-server", "vllm-server"], case_sensitive=False),
    default=None,
    help="VLM backend (overrides settings.VLM_BACKEND).",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["default", "docling"], case_sensitive=False),
    default="default",
    help="Output format ('default' markdown, or 'docling').",
)
def main(
    input_path: Path,
    output_path: Path,
    page_range: str | None,
    max_output_tokens: int | None,
    max_workers: int | None,
    include_images: bool,
    include_headers_footers: bool,
    save_middle_json: bool,
    use_layout: bool,
    pipeline_mode: str | None,
    backend: str | None,
    output_format: str,
) -> None:
    """Convert PDF/image files to Markdown + middle_json + images.

    INPUT_PATH: a single file or a directory of supported files.
    OUTPUT_PATH: output directory (created if missing).
    """
    click.echo("docmore-paddleocr-vl - PaddleOCR-VL two-stage OCR")
    try:
        from docmore.paddleocr_vl.settings import settings as _settings

        if use_layout:
            _settings.USE_LAYOUT_DETECTION = False
        if backend is not None:
            _settings.VLM_BACKEND = backend.lower()
        if pipeline_mode is not None:
            _settings.PIPELINE_MODE = pipeline_mode
        _convert(
            input_path,
            output_path,
            page_range=page_range,
            max_output_tokens=max_output_tokens,
            max_workers=max_workers,
            include_images=include_images,
            include_headers_footers=include_headers_footers,
            save_middle_json=save_middle_json,
            output_format=output_format,
            progress=click.echo,
        )
    except ValueError as exc:
        raise click.UsageError(str(exc))
    except FileNotFoundError as exc:
        raise click.UsageError(str(exc))


if __name__ == "__main__":
    main()
