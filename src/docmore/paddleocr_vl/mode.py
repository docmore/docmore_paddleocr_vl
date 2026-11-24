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

The mode is derived from the configured model name by default (only the six
aliases above are accepted; anything else is an error), and can be forced with
an explicit ``PIPELINE_MODE`` / ``mode=`` override.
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

#: Default served model-alias prefix (``<prefix>-<mode>``).
DEFAULT_MODEL_PREFIX = "paddleocr-vl-1.6"


def model_aliases(prefix: str = DEFAULT_MODEL_PREFIX) -> dict[str, PipelineMode]:
    """Return the six supported model aliases for ``prefix``.

    The returned mapping preserves :data:`MODES_BY_NAME` order, i.e.
    ``-doc`` / ``-table`` / ``-text`` / ``-formula`` / ``-seal`` / ``-chart``.
    """
    return {f"{prefix}-{name}": mode for name, mode in MODES_BY_NAME.items()}


def default_model_alias(prefix: str = DEFAULT_MODEL_PREFIX) -> str:
    """Return the default model alias, ``<prefix>-doc``."""
    return f"{prefix}-doc"


def resolve_pipeline_mode(
    model_name: str | None = None,
    override: str | None = None,
    *,
    prefix: str = DEFAULT_MODEL_PREFIX,
) -> PipelineMode:
    """Resolve the pipeline mode for a model name / explicit override.

    Only the six ``<prefix>-<mode>`` aliases are accepted; any other model
    name is rejected instead of silently falling back to the doc mode.

    Args:
        model_name: served model alias (``None`` / blank defaults to the doc
            mode).
        override: an explicit mode name (``"doc"``/``"table"``/...) that wins
            over any model-name inference.
        prefix: model-alias prefix (defaults to ``paddleocr-vl-1.6``).

    Returns:
        The matching :class:`PipelineMode`.

    Raises:
        ValueError: if ``override`` is not a known mode name, or ``model_name``
            is not one of the six supported aliases.
    """
    if override:
        name = override.strip().lower()
        if name not in MODES_BY_NAME:
            raise ValueError(
                f"Unknown pipeline mode {override!r}; expected one of "
                f"{sorted(MODES_BY_NAME)}"
            )
        return MODES_BY_NAME[name]
    if model_name is None or not model_name.strip():
        return DOC
    aliases = model_aliases(prefix)
    mode = aliases.get(model_name.strip())
    if mode is None:
        raise ValueError(
            f"Unknown model {model_name!r}; supported models: "
            f"{', '.join(aliases)}"
        )
    return mode
