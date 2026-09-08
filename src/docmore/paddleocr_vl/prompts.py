"""Per-label prompt selection for the VLM extraction step.

Each layout label maps to a short type-specific prompt string (image-first,
text-second multimodal request). Image-only labels are skipped (their content
is derived structurally from crops). Formula labels share a single prompt.
"""

from __future__ import annotations

from docmore.paddleocr_vl.constants import IMAGE_LABELS, PROMPTS


def prompt_for_label(
    label: str,
    use_chart_recognition: bool = False,
    use_seal_recognition: bool = False,
) -> str | None:
    """Return the VLM prompt for a block label, or ``None`` to skip.

    Args:
        label: layout label (one of the 25 PP-DocLayoutV3 classes).
        use_chart_recognition: send chart blocks to the VLM.
        use_seal_recognition: send seal blocks to the VLM.

    Returns:
        Prompt string, or ``None`` when the label is image-only or a disabled
        chart/seal block (no VLM call needed for that block).
    """
    if label in IMAGE_LABELS:
        return None
    if label == "chart" and not use_chart_recognition:
        return None
    if label == "seal" and not use_seal_recognition:
        return None
    if "formula" in label and label != "formula_number":
        return "Formula Recognition:"
    return PROMPTS.get(label, "OCR:")
