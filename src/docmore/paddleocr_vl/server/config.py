"""Server-specific settings for the docmore_paddleocr_vl OpenAI service.

Kept separate from the pipeline :class:`~docmore.paddleocr_vl.settings.Settings`
singleton: the server reads (never mutates) pipeline settings for upstream VLM
configuration, and carries its own HTTP-facing knobs here. All fields can be
overridden via environment variables prefixed ``PADDLEOCR_VL_SERVER_``, a
``.env`` file, or a ``local.env`` file (later files take precedence:
environment > ``local.env`` > ``.env``).
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class ServeSettings(BaseSettings):
    """HTTP service configuration.

    Attributes:
        HOST / PORT: Bind address for uvicorn.
        API_KEYS: Inbound Bearer tokens; empty disables authentication.
        MAX_PAGES: Maximum number of images per request.
        MAX_IMAGE_BYTES: Maximum decoded size per image.
        REQUEST_TIMEOUT: Passed to the upstream VLM client as its timeout.
        MAX_CONCURRENT: Semaphore bound on requests inside the pipeline.
        PAGE_SEPARATOR: Markdown joiner between per-page results.
        MODEL_PREFIX: Served model-alias prefix (``<prefix>-<mode>``).
    """

    HOST: str = "0.0.0.0"
    PORT: int = 8110

    # Authentication (empty list = open, deploy behind an intranet/proxy)
    API_KEYS: list[str] = []

    # Request limits
    MAX_PAGES: int = 32
    MAX_IMAGE_BYTES: int = 25 * 1024 * 1024
    REQUEST_TIMEOUT: float = 300.0
    MAX_CONCURRENT: int = 4
    PAGE_SEPARATOR: str = "\n\n"

    # Served alias prefix: ``paddleocr-vl-1.6-doc`` / ``-table`` / ...
    MODEL_PREFIX: str = "paddleocr-vl-1.6"

    model_config = SettingsConfigDict(
        env_prefix="PADDLEOCR_VL_SERVER_",
        # Later files override earlier ones: local.env wins over .env.
        env_file=(".env", "local.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )
