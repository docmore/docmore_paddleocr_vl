"""High-level orchestration for docmore_paddleocr_vl.

This module is the single source of truth shared by the CLI and the library
API. :func:`convert` resolves input files, runs the two-stage pipeline per
page via :class:`InferenceManager`, and writes merged markdown / middle_json
/ metadata / image artifacts.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from PIL import Image  # noqa: F401  (re-exported for downstream consumers)

from docmore.paddleocr_vl.input import load_file
from docmore.paddleocr_vl.model import InferenceManager
from docmore.paddleocr_vl.schema import PageResult

SUPPORTED_EXTENSIONS = {
    ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".tiff", ".bmp",
}


def get_supported_files(input_path: Path) -> list[Path]:
    """Resolve an input path to a sorted list of supported files.

    Args:
        input_path: a single file or a directory.

    Returns:
        Sorted unique list of paths with supported extensions.

    Raises:
        FileNotFoundError: if the path does not exist.
        ValueError: if the path is not a file or directory.
    """
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"input path does not exist: {path}")
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise ValueError(f"input path is neither file nor directory: {path}")
    files: set[Path] = set()
    for ext in SUPPORTED_EXTENSIONS:
        files.update(path.glob(f"*{ext}"))
        files.update(path.glob(f"*{ext.upper()}"))
    return sorted(files)


def _page_to_middle_json(result: PageResult, page_index: int) -> dict:
    """Build a lightweight middle-json record for one page."""
    w = result.page_box[2]
    h = result.page_box[3]
    return {
        "page_index": page_index,
        "width": w,
        "height": h,
        "blocks": [
            {
                "block_label": block.label,
                "block_content": block.content,
                "block_bbox": block.bbox,
                "group_id": block.group_id if block.group_id is not None else idx,
                "merged": block.merged,
            }
            for idx, block in enumerate(result.blocks)
        ],
    }


def save_merged_output(
    output_dir: Path,
    file_name: str,
    results: list[PageResult],
    *,
    save_images: bool = True,
    save_middle_json: bool = True,
    progress: Callable[[str], None] = print,
) -> Path:
    """Write merged per-file artifacts for one source document.

    Args:
        output_dir: directory to write into (created if missing).
        file_name: stem (without extension) for the output files.
        results: one :class:`PageResult` per page.
        save_images: write cropped figure/table images.
        save_middle_json: write the ``<stem>_middle.json`` document.
        progress: status callback.

    Returns:
        Path to the written ``<stem>.md`` file.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Merge per-page markdown.
    markdown = "\n\n".join(r.markdown for r in results if r.markdown)
    md_path = out_dir / f"{file_name}.md"
    md_path.write_text(markdown, encoding="utf-8")

    # Middle JSON (full document).
    if save_middle_json:
        middle = {
            "pages": [_page_to_middle_json(r, idx) for idx, r in enumerate(results)],
            "_backend": "openai",
        }
        (out_dir / f"{file_name}_middle.json").write_text(
            json.dumps(middle, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # Cropped images. Keys are relative paths like ``imgs/img_in_...jpg`` so
    # they resolve next to the markdown file; let PIL infer the save format.
    if save_images:
        for result in results:
            for rel_name, img in result.images.items():
                rel_path = out_dir / rel_name
                rel_path.parent.mkdir(parents=True, exist_ok=True)
                if img.mode in ("RGBA", "P", "LA"):
                    img = img.convert("RGB")
                img.save(rel_path)

    # Metadata.
    metadata = {
        "file": file_name,
        "num_pages": len(results),
        "total_tokens": sum(r.token_count for r in results),
        "pages": [
            {
                "page_num": idx,
                "page_box": r.page_box,
                "token_count": r.token_count,
                "num_images": len(r.images),
                "num_blocks": len(r.blocks),
                "error": r.error,
            }
            for idx, r in enumerate(results)
        ],
    }
    (out_dir / f"{file_name}_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    progress(f"  wrote {md_path}")
    return md_path


def convert(
    input_path: str | Path,
    output_path: str | Path,
    *,
    page_range: str | None = None,
    max_output_tokens: int | None = None,
    max_workers: int | None = None,
    include_images: bool = True,
    include_headers_footers: bool = False,
    save_middle_json: bool = True,
    output_format: str = "default",
    pipeline_mode: str | None = None,
    model: InferenceManager | None = None,
    progress: Callable[[str], None] = print,
) -> Path:
    """Convert PDF/image files to Markdown + middle_json + images.

    Args:
        input_path: a single file or a directory of supported files.
        output_path: output directory (created if missing).
        page_range: optional ``"1-5,7"`` page range for PDFs.
        max_output_tokens: override ``max_tokens`` per generation.
        max_workers: override block-extraction thread pool size.
        include_images: crop and emit figure/table images.
        include_headers_footers: keep header/footer/aside blocks.
        save_middle_json: write the ``<stem>_middle.json`` document.
        output_format: ``"default"`` (markdown) or ``"docling"``.
        pipeline_mode: force a pipeline mode (``"doc"`` / ``"table"`` /
            ``"text"`` / ``"formula"`` / ``"seal"`` / ``"chart"``); default
            derives from ``OPENAI_MODEL_NAME`` (one of the six model aliases).
        model: an optional pre-built :class:`InferenceManager`.
        progress: status callback (defaults to print).

    Returns:
        Path to the output directory.

    Raises:
        ValueError: on an unsupported output format.
        FileNotFoundError: if the input path does not exist.
    """
    if output_format not in ("default", "docling"):
        raise ValueError(f"unsupported output_format {output_format!r}")

    out_dir = Path(output_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = get_supported_files(Path(input_path))
    if not files:
        progress(f"no supported files under {input_path}")
        return out_dir

    mgr = model or InferenceManager(max_workers=max_workers)
    if pipeline_mode is not None:
        mgr.mode = pipeline_mode
    if max_output_tokens is not None:
        mgr.client.max_output_tokens = max_output_tokens

    progress(f"docmore-paddleocr-vl: {len(files)} file(s) -> {out_dir}")
    for file_path in files:
        stem = file_path.stem
        progress(f"- {file_path.name}")
        try:
            config = {"page_range": page_range} if page_range else {}
            pages = load_file(str(file_path), config)
            results: list[PageResult] = []
            for page_idx, page in enumerate(pages):
                progress(f"  page {page_idx + 1}/{len(pages)} ...")
                result = mgr.analyze_page(
                    page,
                    page_index=page_idx,
                    include_headers_footers=include_headers_footers,
                )
                if not include_images:
                    result.images = {}
                results.append(result)
            file_out_dir = out_dir / stem
            save_merged_output(
                file_out_dir,
                stem,
                results,
                save_images=include_images,
                save_middle_json=save_middle_json,
                progress=progress,
            )
            if output_format == "docling":
                try:
                    from docmore.paddleocr_vl.docling_bridge import to_docling_document

                    doc = to_docling_document(
                        results,
                        name=stem,
                        include_images=include_images,
                    )
                    doc_path = file_out_dir / f"{stem}.docling.json"
                    doc.save_as_json(doc_path, ensure_ascii=False)
                    progress(f"  wrote {doc_path}")
                except ImportError:
                    progress("  (docling extra not installed; skipping docling export)")
        except Exception as exc:  # noqa: BLE001 - never abort the whole batch
            progress(f"  Error processing {file_path.name}: {exc}")
            continue

    progress("done.")
    return out_dir
