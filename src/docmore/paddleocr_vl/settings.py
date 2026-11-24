"""Runtime settings for docmore_paddleocr_vl.

All defaults can be overridden via environment variables, a ``.env`` file
(shared, usually committed as ``.env.example``) or a ``local.env`` file
(machine-local overrides), discovered by pydantic-settings relative to the
current working directory. Precedence: real environment variables >
``local.env`` > ``.env``. The ``settings`` singleton is imported everywhere and
used as default-argument values (chandra / navidc convention).
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Package-wide configuration.

    Attributes:
        IMAGE_DPI: PDF rasterization resolution (delegated to docmore_utility).
        MIN_PDF_IMAGE_DIM: Minimum rendered short-side pixels per PDF page.
        MIN_IMAGE_DIM: Minimum short-side pixels for standalone images.
        LAYOUT_MODEL_DIR: Directory containing the PP-DocLayoutV3 ONNX model.
        LAYOUT_TARGET_SIZE: Square edge the layout model resizes inputs to.
        LAYOUT_THRESHOLD: Score threshold for layout detection boxes.
        LAYOUT_NMS: Apply per-class NMS to layout boxes.
        LAYOUT_PROVIDER: ONNX Runtime EP ("auto" / "directml" / "cuda" / "cpu").
        USE_LAYOUT_DETECTION: Run ONNX layout; False treats the whole page as
            one block of type ``prompt_label``.
        PROMPT_LABEL: Block label used when layout detection is disabled.
        USE_CHART_RECOGNITION: Send chart blocks to the VLM.
        USE_SEAL_RECOGNITION: Send seal blocks to the VLM.
        VLM_BACKEND: "llama-cpp-server" (PNG) or "vllm-server" (JPEG).
        OPENAI_API_KEY: API key for the OpenAI-compatible endpoint.
        OPENAI_API_BASE: Base URL of the VLM endpoint.
        OPENAI_MODEL_NAME: Model alias sent to the endpoint; one of the six
            ``<prefix>-<mode>`` names (default ``paddleocr-vl-1.6-doc``). It
            also selects the pipeline mode unless ``PIPELINE_MODE`` is set.
        MAX_OUTPUT_TOKENS: ``max_tokens`` for each generation.
        TEMPERATURE: Base sampling temperature.
        TOP_P: Nucleus sampling probability.
        SEED: Deterministic seed passed to llama-cpp-server.
        REPEAT_PENALTY: llama-cpp-server repeat penalty.
        MAX_RETRIES: Per-request retries on repetition / transient error.
        MAX_WORKERS: Thread pool size for concurrent block extraction.
        TIMEOUT: Per-request HTTP timeout in seconds.
        MIN_PIXELS / MAX_PIXELS: vllm-server mm_processor_kwargs bounds.
        SHOW_FORMULA_NUMBER: Emit formula_number blocks in markdown.
        PRETTIFY_MARKDOWN: Collapse blank lines / strip trailing whitespace.
        INCLUDE_HEADERS_FOOTERS: Keep header/footer/aside blocks in markdown.
    """

    # PDF rendering (delegated to docmore_utility)
    IMAGE_DPI: int = 200
    MIN_PDF_IMAGE_DIM: int = 1024
    MIN_IMAGE_DIM: int = 1536

    # Layout detection (PP-DocLayoutV3 ONNX)
    LAYOUT_MODEL_DIR: str = "models/PP-DocLayoutV3-onnx"
    LAYOUT_TARGET_SIZE: int = 800
    LAYOUT_THRESHOLD: float = 0.3
    LAYOUT_NMS: bool = True
    LAYOUT_PROVIDER: str = "auto"
    USE_LAYOUT_DETECTION: bool = True
    PROMPT_LABEL: str = "ocr"
    USE_CHART_RECOGNITION: bool = False
    USE_SEAL_RECOGNITION: bool = False

    # OpenAI-compatible VLM endpoint
    VLM_BACKEND: str = "llama-cpp-server"  # "llama-cpp-server" | "vllm-server"
    OPENAI_API_KEY: str = "EMPTY"
    OPENAI_API_BASE: str = "http://10.3.1.16:8113/v1"
    OPENAI_MODEL_NAME: str = "paddleocr-vl-1.6-doc"

    # Generation
    MAX_OUTPUT_TOKENS: int = 4096
    TEMPERATURE: float = 0.0
    TOP_P: float = 1.0
    SEED: int = 1
    REPEAT_PENALTY: float = 1.0
    MAX_RETRIES: int = 4
    MAX_WORKERS: int = 8
    TIMEOUT: float = 300.0

    # vllm-server mm_processor_kwargs
    MIN_PIXELS: int = 112896
    MAX_PIXELS: int = 1003520

    # Pipeline mode
    # Empty string = auto-detect from model name suffix (``-doc`` / ``-table`` /
    # ``-text`` / ``-formula`` / ``-seal`` / ``-chart``).
    # Explicit values override model-name inference.
    PIPELINE_MODE: str = ""

    # Output policy
    SHOW_FORMULA_NUMBER: bool = True
    PRETTIFY_MARKDOWN: bool = False
    INCLUDE_HEADERS_FOOTERS: bool = False

    model_config = SettingsConfigDict(
        # Later files override earlier ones: local.env wins over .env.
        env_file=(".env", "local.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
