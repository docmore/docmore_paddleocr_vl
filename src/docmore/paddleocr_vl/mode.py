"""Pipeline-mode resolution for docmore_paddleocr_vl.

A single VLM endpoint can serve several model aliases, each selecting a
different pipeline behaviour:

========================  ==============================  ======================
model                     pipeline behaviour              final prompt
========================  ==============================  ======================
paddleocr-vl-1.6-doc      full two-stage layout + VLM     derived per block label
paddleocr-vl-1.6-table    whole-page single block         Table Recognition:
paddleocr-vl-1.6-text     whole-page single block         OCR:
paddleocr-vl-1.6-formula  whole-page single block         Formula Recognition:
paddleocr-vl-1.6-seal     whole-page single block         Seal Recognition:
paddleocr-vl-1.6-chart    whole-page single block         Chart Recognition:
========================  ==============================  ======================

The mode is derived from the configured model name suffix by default, and can
be forced with an explicit ``PIPELINE_MODE`` / ``mode=`` override.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PipelineMode:
    """A pipeline configuration resolved from the model name.

    Attributes:
        name: canonical mode name (``"doc"`` / ``"table"`` / ...).
        block_label: layout label applied to the whole page in single-block
            modes (``None`` for ``"doc"``, which runs per-block layout).
        use_layout: run the PP-DocLayoutV3 two-stage pipeline.
    """

    name: str
    block_label: str | None
    use_layout: bool


#: Whole-document two-stage mode (PP-DocLayoutV3 layout + per-block VLM).
DOC = PipelineMode(name="doc", block_label=None, use_layout=True)
#: Single-block modes: the whole page is recognized as one element.
TABLE = PipelineMode(name="table", block_label="table", use_layout=False)
TEXT = PipelineMode(name="text", block_label="text", use_layout=False)
FORMULA = PipelineMode(name="formula", block_label="display_formula", use_layout=False)
SEAL = PipelineMode(name="seal", block_label="seal", use_layout=False)
CHART = PipelineMode(name="chart", block_label="chart", use_layout=False)

MODES_BY_NAME: dict[str, PipelineMode] = {
    mode.name: mode for mode in (DOC, TABLE, TEXT, FORMULA, SEAL, CHART)
}

#: Model-name suffixes that mark a non-default mode (longest match wins).
_MODEL_SUFFIXES = {
    "doc": DOC,
    "table": TABLE,
    "text": TEXT,
    "formula": FORMULA,
    "seal": SEAL,
    "chart": CHART,
}

#: Model-file extensions stripped before suffix matching.
_MODEL_EXTS = (".gguf", ".ggml", ".ggmf", ".bin", ".safetensors")


def _derive_mode_name(model_name: str) -> str:
    """Extract a mode name from a model name like ``paddleocr-vl-1.6-table``.

    The final ``-<suffix>`` segment selects the mode; any other model name
    (e.g. ``paddleocr-vl`` or ``PaddleOCR-VL-1.6-GGUF.gguf``) maps to ``"doc"``.
    """
    stem = model_name.strip().lower()
    for ext in _MODEL_EXTS:
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
            break
    parts = stem.rsplit("-", 1)
    if len(parts) == 2 and parts[1] in _MODEL_SUFFIXES:
        return parts[1]
    return "doc"


def resolve_pipeline_mode(
    model_name: str | None = None,
    override: str | None = None,
) -> PipelineMode:
    """Resolve the pipeline mode for a model name / explicit override.

    Args:
        model_name: served model name; the trailing ``-<suffix>`` segment
            selects the mode (``None`` falls back to the doc mode).
        override: an explicit mode name (``"doc"``/``"table"``/...) that wins
            over any model-name inference.

    Returns:
        The matching :class:`PipelineMode`.

    Raises:
        ValueError: if ``override`` is not a known mode name.
    """
    if override:
        name = override.strip().lower()
        if name not in MODES_BY_NAME:
            raise ValueError(
                f"Unknown pipeline mode {override!r}; expected one of "
                f"{sorted(MODES_BY_NAME)}"
            )
        return MODES_BY_NAME[name]
    if model_name is None:
        return DOC
    return MODES_BY_NAME[_derive_mode_name(model_name)]
