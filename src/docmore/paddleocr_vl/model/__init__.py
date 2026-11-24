"""Inference manager -- orchestrates the PaddleOCR-VL two-stage pipeline.

The manager is the seam between the low-level :class:`VLMClient` (which only
knows how to send an image + prompt to the OpenAI endpoint) and the layout /
post-processing layer. For each page it runs:

1. **Layout detection** (PP-DocLayoutV3 ONNX, 25 classes) -> LayoutBox list,
   or a single whole-page box when layout detection is disabled.
2. **Block construction** (crop + line-merge + figure-token painting).
3. **Per-block VLM extraction** (concurrent, type-specific prompts).
4. **Content post-processing** (formula normalization, repetition
   truncation, OTSL->HTML, figure-token untokenization).
5. **Markdown assembly**.

The public entry point is :meth:`InferenceManager.analyze_page`.
"""

from __future__ import annotations

import platform
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from docmore.paddleocr_vl.constants import NON_MERGE_LABELS
from docmore.paddleocr_vl.content import _normalize_vlm_result, _truncate_repetitive_content
from docmore.paddleocr_vl.geometry import _filter_overlap_boxes
from docmore.paddleocr_vl.layout import (
    PADDLEOCR_VL_LAYOUT_MERGE_MODE,
    PPDocLayoutV3Onnx,
    resolve_layout_providers,
)
from docmore.paddleocr_vl.markdown import markdown_from_blocks, prettify_markdown
from docmore.paddleocr_vl.mode import PipelineMode, resolve_pipeline_mode
from docmore.paddleocr_vl.model.client import VLMClient
from docmore.paddleocr_vl.preprocess import (
    _construct_img_path,
    _gather_imgs_for_table_tokens,
    _make_blocks,
    _merge_blocks,
    _tokenize_figure_of_table,
    _untokenize_figure_of_table,
)
from docmore.paddleocr_vl.imageio import _crop_margin
from docmore.paddleocr_vl.prompts import prompt_for_label
from docmore.paddleocr_vl.schema import LayoutBox, PageResult
from docmore.paddleocr_vl.settings import settings
from docmore.paddleocr_vl.table import convert_otsl_to_html


class InferenceManager:
    """Two-stage layout-then-extract manager backed by a VLMClient.

    Args:
        client: an optional pre-built :class:`VLMClient` (a fresh one is
            created from settings if omitted).
        max_workers: thread pool size for concurrent block extraction.
        mode: an explicit :class:`PipelineMode`; when omitted it is resolved
            from :attr:`settings.PIPELINE_MODE` (or, if that is empty, from
            the client's model name, which must be one of the six
            ``<prefix>-<mode>`` aliases).
    """

    def __init__(
        self,
        client: VLMClient | None = None,
        max_workers: int | None = None,
        mode: PipelineMode | None = None,
    ) -> None:
        self.client = client or VLMClient()
        self.max_workers = max_workers or settings.MAX_WORKERS
        self._layout_model: PPDocLayoutV3Onnx | None = None
        # Resolve pipeline mode.
        if mode is not None:
            self._mode = mode
        elif settings.PIPELINE_MODE:
            self._mode = resolve_pipeline_mode(override=settings.PIPELINE_MODE)
        else:
            self._mode = resolve_pipeline_mode(
                model_name=self.client.model_name,
                override=None,
            )

    # -- mode access --------------------------------------------------------

    @property
    def mode(self) -> PipelineMode:
        """The resolved :class:`PipelineMode` for this manager."""
        return self._mode

    @mode.setter
    def mode(self, value: PipelineMode | str) -> None:
        """Set the pipeline mode (a :class:`PipelineMode` or a mode name)."""
        if isinstance(value, str):
            self._mode = resolve_pipeline_mode(override=value)
        else:
            self._mode = value

    # -- layout backend ----------------------------------------------------

    def _layout(self) -> PPDocLayoutV3Onnx:
        """Lazily build (and cache) the ONNX layout detector."""
        if self._layout_model is None:
            import onnxruntime

            available = onnxruntime.get_available_providers()
            providers = resolve_layout_providers(
                available, settings.LAYOUT_PROVIDER, platform.system()
            )
            self._layout_model = PPDocLayoutV3Onnx(
                model_dir=settings.LAYOUT_MODEL_DIR,
                providers=providers,
                requested_provider=settings.LAYOUT_PROVIDER,
                target_size=settings.LAYOUT_TARGET_SIZE,
            )
        return self._layout_model

    # -- public API --------------------------------------------------------

    def analyze_page(
        self,
        image: Image.Image,
        page_index: int = 0,
        include_headers_footers: bool | None = None,
    ) -> PageResult:
        """Run the full two-stage pipeline on a single page image.

        Args:
            image: full-resolution page PIL image.
            page_index: 0-based page index (for metadata).
            include_headers_footers: keep header/footer/aside blocks in the
                markdown (default from settings).

        Returns:
            A :class:`PageResult` with markdown, blocks, and image crops.
        """
        include_headers_footers = (
            settings.INCLUDE_HEADERS_FOOTERS
            if include_headers_footers is None
            else include_headers_footers
        )
        full = image.convert("RGB")
        width, height = full.size
        page_box = [0, 0, width, height]
        mode = self._mode

        # Step 1: layout detection (or a single whole-page box).
        use_layout = mode.use_layout and settings.USE_LAYOUT_DETECTION
        if use_layout:
            try:
                layout = self._layout()
                boxes, _ = layout.predict_image(
                    full,
                    threshold=settings.LAYOUT_THRESHOLD,
                    layout_nms=settings.LAYOUT_NMS,
                    layout_unclip_ratio=(1.0, 1.0),
                    layout_merge_bboxes_mode=PADDLEOCR_VL_LAYOUT_MERGE_MODE,
                )
            except Exception as exc:  # noqa: BLE001 - fall back to whole-page OCR
                print(f"[paddleocr-vl] layout detection failed ({exc}); using whole-page OCR")
                use_layout = False
                boxes = []
        if not use_layout:
            # Single-block modes use their own label; the doc fallback keeps
            # the legacy whole-page OCR label.
            label = (
                mode.block_label
                if mode.block_label is not None
                else settings.PROMPT_LABEL.lower()
            )
            boxes = [
                LayoutBox(
                    cls_id=0,
                    label=label,
                    score=1.0,
                    coordinate=[0, 0, width, height],
                    order=0,
                )
            ]
        figures_in_doc = _gather_imgs_for_table_tokens(boxes) if use_layout else []

        # Step 2: block construction + line-merge.
        if use_layout:
            blocks = _merge_blocks(
                _make_blocks(full, _filter_overlap_boxes(boxes), bgr_image=None),
                non_merge_labels=NON_MERGE_LABELS,
            )
        else:
            blocks = _make_blocks(full, boxes, bgr_image=None)

        # Step 3: per-block VLM extraction (concurrent).
        token_count, drop_figures_set = self._extract_blocks(blocks, figures_in_doc)

        # Drop figures consumed by tables.
        if drop_figures_set:
            blocks = [
                block
                for block in blocks
                if _construct_img_path(block.label, block.bbox) not in drop_figures_set
            ]

        # Collect image crops referenced by the markdown (doc mode only). In
        # single-block modes the "crop" is the whole page, so the recognized
        # content is the deliverable: drop the block image BEFORE markdown
        # assembly so seal/chart blocks render their text instead of an
        # image link.
        images: dict[str, Image.Image] = {}
        if mode.use_layout:
            for block in blocks:
                if block.label in {"image", "chart", "seal"} and block.image is not None:
                    images[_construct_img_path(block.label, block.bbox)] = block.image
        else:
            for block in blocks:
                block.image = None

        # Step 5: markdown assembly.
        ignore_labels = set() if include_headers_footers else None
        markdown = markdown_from_blocks(
            blocks,
            width,
            include_formula_numbers=settings.SHOW_FORMULA_NUMBER,
            ignore_labels=ignore_labels,
        )
        if settings.PRETTIFY_MARKDOWN:
            markdown = prettify_markdown(markdown)

        return PageResult(
            page_box=page_box,
            blocks=blocks,
            markdown=markdown,
            images=images,
            token_count=token_count,
            error=False,
        )

    # -- internals ---------------------------------------------------------

    def _extract_blocks(
        self,
        blocks: list,
        figures_in_doc: list,
    ) -> tuple[int, set[str]]:
        """Crop, recognize, and post-process every non-skipped block.

        Args:
            blocks: layout blocks (updated in place with ``content``).
            figures_in_doc: figure descriptors for table token painting.

        Returns:
            ``(total_tokens, drop_figures_set)``.
        """
        tasks: list = []
        drop_figures_set: set[str] = set()
        mode = self._mode
        # Single-block seal/chart modes always enable their recognition path.
        use_chart = settings.USE_CHART_RECOGNITION or mode.name == "chart"
        use_seal = settings.USE_SEAL_RECOGNITION or mode.name == "seal"
        for block in blocks:
            prompt = prompt_for_label(
                block.label,
                use_chart_recognition=use_chart,
                use_seal_recognition=use_seal,
            )
            if prompt is None or block.image is None:
                block.content = ""
                continue
            image_for_vlm = block.image
            if block.label == "table":
                image_for_vlm, block.figure_token_map, drop_figures = (
                    _tokenize_figure_of_table(image_for_vlm, block.bbox, figures_in_doc)
                )
                drop_figures_set.update(drop_figures)
            if "formula" in block.label and block.label != "formula_number":
                image_for_vlm = _crop_margin(image_for_vlm)
            tasks.append((block, prompt, image_for_vlm))

        if not tasks:
            return 0, drop_figures_set

        worker_count = min(max(1, self.max_workers), len(tasks))

        def _do(task):
            block, prompt, image_for_vlm = task
            result = self.client.complete_image(prompt, image=image_for_vlm)
            return block, result

        total_tokens = 0
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            for block, result in pool.map(_do, tasks):
                if result.error:
                    block.content = ""
                    continue
                total_tokens += result.token_count
                content = _truncate_repetitive_content(
                    result.raw, min_count=5000 if block.label == "table" else 50
                )
                content = _normalize_vlm_result(block.label, content)
                if block.label == "table":
                    table_html = convert_otsl_to_html(content)
                    if table_html:
                        content = table_html
                    if block.figure_token_map:
                        content = _untokenize_figure_of_table(content, block.figure_token_map)
                block.content = content
        return total_tokens, drop_figures_set
