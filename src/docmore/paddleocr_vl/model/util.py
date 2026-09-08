"""Repetition detection and cache-key helpers for the VLM client.

These helpers have no dependency on the OpenAI client, so they can be unit-
tested in isolation. Ported from the navidc convention.
"""

from __future__ import annotations

import hashlib
import json


def detect_repeat_token(
    predicted_tokens: str,
    base_max_repeats: int = 4,
    window_size: int = 500,
    scaling_factor: float = 3.0,
) -> bool:
    """Detect degenerate single-token repetition in a generation.

    Shorter sequences require more repeats to count as degenerate:
    ``max_repeats = base_max_repeats * (1 + scaling_factor / seq_len)``.

    Args:
        predicted_tokens: the model's raw text output.
        base_max_repeats: baseline repeat threshold for long sequences.
        window_size: only the last ``window_size`` chars are inspected.
        scaling_factor: extra strictness for short sequences.

    Returns:
        True if a degenerate repetition is detected (worth retrying).
    """
    text = predicted_tokens[-window_size:]
    seq_len = len(text)
    if seq_len == 0:
        return False
    tokens = text.split()
    stream = tokens if tokens else list(text)
    if len(stream) < 2:
        return False
    max_repeats = int(base_max_repeats * (1 + scaling_factor / seq_len))
    last = stream[-1]
    count = 0
    for tok in reversed(stream):
        if tok == last:
            count += 1
        else:
            break
    return count >= max_repeats


def sha256_hex(data: bytes) -> str:
    """Hex digest of ``data`` (used for cache keys)."""
    return hashlib.sha256(data).hexdigest()


def vlm_cache_key(
    model: str,
    prompt: str,
    image_sha256: str,
    max_new_tokens: int | None,
    seed: int,
    repeat_penalty: float | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
) -> str:
    """Canonical JSON cache key for one VLM image request."""
    return json.dumps(
        {
            "schema": "paddleocr-vl-cache-v1",
            "model": model,
            "prompt": prompt,
            "image_sha256": image_sha256,
            "max_new_tokens": max_new_tokens,
            "seed": seed,
            "repeat_penalty": repeat_penalty,
            "temperature": temperature,
            "top_p": top_p,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
