"""OpenAI-compatible VLM client for the PaddleOCR-VL per-block extraction step.

A single :class:`VLMClient` wraps an ``openai.OpenAI`` client configured
against the remote endpoint (default ``http://127.0.0.1:8000/v1``). It builds
a multimodal chat-completion request (image before text) and retries on
repetition / transient errors with an escalating temperature, mirroring the
chandra / navidc retry strategy.

Two backends are supported, selected by ``backend``:

* ``"llama-cpp-server"`` -- sends PNG images; backend-specific knobs
  (``top_k``, ``min_p``, ``repeat_penalty``, ``cache_prompt``,
  ``skip_special_tokens``) are forwarded via ``extra_body``.
* ``"vllm-server"`` -- sends JPEG images; ``mm_processor_kwargs``
  (``min_pixels`` / ``max_pixels``) and ``skip_special_tokens`` are forwarded
  via ``extra_body``.

Encoding reuses :func:`docmore_utility.pil_to_base64` (no local encoding
module). An in-memory cache deduplicates identical image + prompt requests.
"""

from __future__ import annotations

import io
from typing import Any

from openai import OpenAI
from PIL import Image

from docmore_utility import pil_to_base64

from docmore.paddleocr_vl.model.util import detect_repeat_token, sha256_hex, vlm_cache_key
from docmore.paddleocr_vl.schema import GenerationResult
from docmore.paddleocr_vl.settings import settings


def _encode_image(image: Image.Image, backend: str) -> tuple[str, str]:
    """Encode a PIL image to a data URL + its sha256, per-backend format.

    Args:
        image: PIL image.
        backend: ``"llama-cpp-server"`` (PNG) or ``"vllm-server"`` (JPEG).

    Returns:
        ``(data_url, sha256_hex)`` of the encoded image bytes.
    """
    fmt = "JPEG" if backend == "vllm-server" else "PNG"
    data_url = pil_to_base64(image, format=fmt, with_data_uri=True)
    # Recompute bytes for the cache key (cheap; keeps the key format-agnostic).
    buf = io.BytesIO()
    img = image
    if fmt == "JPEG" and img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    img.save(buf, format=fmt)
    return data_url, sha256_hex(buf.getvalue())


def _build_content(image_url: str, prompt: str) -> list[dict[str, Any]]:
    """Build a multimodal user-content list (image first, then text)."""
    return [
        {"type": "image_url", "image_url": {"url": image_url}},
        {"type": "text", "text": prompt},
    ]


class VLMClient:
    """Thin wrapper over ``openai.OpenAI`` for PaddleOCR-VL block extraction.

    Args:
        api_key: OpenAI API key (default from settings).
        base_url: OpenAI-compatible base URL (default from settings).
        model_name: model name served at the endpoint (default from settings).
        backend: ``"llama-cpp-server"`` or ``"vllm-server"``.
        max_output_tokens: ``max_tokens`` per request.
        temperature: base sampling temperature.
        top_p: nucleus sampling probability.
        seed: deterministic seed (llama-cpp-server).
        repeat_penalty: llama-cpp-server repeat penalty.
        min_pixels / max_pixels: vllm-server mm_processor_kwargs bounds.
        max_retries: per-request retries on repetition / error.
        timeout: per-request HTTP timeout in seconds.
        cache: optional pre-seeded mapping for cache hits (compat cache).
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model_name: str | None = None,
        backend: str | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        repeat_penalty: float | None = None,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        max_retries: int | None = None,
        timeout: float | None = None,
        cache: dict[str, str] | None = None,
    ) -> None:
        if (backend or settings.VLM_BACKEND) not in {"llama-cpp-server", "vllm-server"}:
            raise ValueError(
                "backend must be 'llama-cpp-server' or 'vllm-server', got: "
                f"{backend!r}"
            )
        self.backend = backend or settings.VLM_BACKEND
        self.api_key = api_key or settings.OPENAI_API_KEY
        self.base_url = base_url or settings.OPENAI_API_BASE
        self.model_name = model_name or settings.OPENAI_MODEL_NAME
        self.max_output_tokens = max_output_tokens or settings.MAX_OUTPUT_TOKENS
        self.temperature = 0.0 if temperature is None else temperature
        self.top_p = 1.0 if top_p is None else top_p
        self.seed = seed if seed is not None else settings.SEED
        self.repeat_penalty = (
            repeat_penalty if repeat_penalty is not None else settings.REPEAT_PENALTY
        )
        self.min_pixels = min_pixels if min_pixels is not None else settings.MIN_PIXELS
        self.max_pixels = max_pixels if max_pixels is not None else settings.MAX_PIXELS
        self.max_retries = max_retries if max_retries is not None else settings.MAX_RETRIES
        self.timeout = timeout if timeout is not None else settings.TIMEOUT
        self._cache: dict[str, str] = dict(cache) if cache else {}
        self._client = OpenAI(
            api_key=self.api_key, base_url=self.base_url, timeout=self.timeout
        )

    # -- internals ---------------------------------------------------------

    def _extra_body(self) -> dict[str, Any]:
        """Backend-specific parameters forwarded via ``extra_body``."""
        if self.backend == "llama-cpp-server":
            return {
                "seed": self.seed,
                "top_k": 1,
                "min_p": 0.0,
                "repeat_penalty": self.repeat_penalty,
                "cache_prompt": False,
                "skip_special_tokens": True,
            }
        # vllm-server
        extra = {"skip_special_tokens": True}
        mm: dict[str, int] = {}
        if self.min_pixels is not None:
            mm["min_pixels"] = self.min_pixels
        if self.max_pixels is not None:
            mm["max_pixels"] = self.max_pixels
        if mm:
            extra["mm_processor_kwargs"] = mm
        return extra

    def _max_tokens_kwarg(self) -> dict[str, int]:
        if self.max_output_tokens is None:
            return {}
        if self.backend == "vllm-server":
            return {"max_completion_tokens": self.max_output_tokens}
        return {"max_tokens": self.max_output_tokens}

    # -- public API --------------------------------------------------------

    def complete_image(
        self,
        prompt: str,
        image: Image.Image,
        max_new_tokens: int | None = None,
        use_cache: bool = True,
    ) -> GenerationResult:
        """Complete one image request with escalating-temperature retry.

        Args:
            prompt: type-specific prompt string.
            image: cropped block image to recognize.
            max_new_tokens: override ``max_output_tokens`` for this call.
            use_cache: consult / populate the in-memory cache.

        Returns:
            A :class:`GenerationResult` (``error=True`` if all retries fail).
        """
        image_url, image_sha256 = _encode_image(image, self.backend)
        max_tokens = max_new_tokens if max_new_tokens is not None else self.max_output_tokens
        cache_key = vlm_cache_key(
            self.model_name,
            prompt=prompt,
            image_sha256=image_sha256,
            max_new_tokens=max_tokens,
            seed=self.seed,
            repeat_penalty=self.repeat_penalty,
            temperature=self.temperature,
            top_p=self.top_p,
        )
        if use_cache and cache_key in self._cache:
            return GenerationResult(raw=self._cache[cache_key], token_count=0, error=False)

        for attempt in range(self.max_retries + 1):
            temperature = min(self.temperature + 0.2 * attempt, 0.8)
            top_p = self.top_p if attempt == 0 else 0.95
            try:
                create_kwargs: dict[str, Any] = {
                    "model": self.model_name,
                    "messages": [
                        {"role": "user", "content": _build_content(image_url, prompt)}
                    ],
                    "temperature": temperature,
                    "top_p": top_p,
                    "extra_body": self._extra_body(),
                }
                if max_tokens is not None:
                    if self.backend == "vllm-server":
                        create_kwargs["max_completion_tokens"] = max_tokens
                    else:
                        create_kwargs["max_tokens"] = max_tokens
                completion = self._client.chat.completions.create(**create_kwargs)
                msg = completion.choices[0].message
                raw = msg.content or ""
                token_count = (
                    completion.usage.completion_tokens if completion.usage else 0
                )
                if detect_repeat_token(raw):
                    continue  # degenerate repetition -> retry hotter
                if use_cache:
                    self._cache[cache_key] = raw
                return GenerationResult(raw=raw, token_count=token_count, error=False)
            except Exception as exc:  # noqa: BLE001 - retry any transient error
                if attempt >= self.max_retries:
                    print(f"[paddleocr-vl] completion failed after {attempt + 1} tries: {exc}")
                    return GenerationResult(raw="", token_count=0, error=True)
        return GenerationResult(raw="", token_count=0, error=True)
