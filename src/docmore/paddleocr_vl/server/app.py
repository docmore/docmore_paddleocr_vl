"""FastAPI application factory for the OpenAI-compatible OCR service.

The server is a thin protocol-translation layer: request validation, image
decoding, and response shaping live here, while all recognition work is
delegated to the existing :class:`~docmore.paddleocr_vl.model.InferenceManager`
pipeline. One manager is cached per pipeline mode (``doc`` / ``table`` / ...);
the mode is resolved from the requested ``model`` alias by
:func:`~docmore.paddleocr_vl.mode.resolve_pipeline_mode`. Only the six
``<prefix>-<mode>`` aliases are accepted — unknown names return 404
``model_not_found`` — and a missing ``model`` defaults to ``<prefix>-doc``.

Handlers are synchronous (FastAPI dispatches them to its worker threadpool);
pipeline concurrency is bounded by a semaphore so the nested block-extraction
thread pool cannot multiply out of control.
"""

from __future__ import annotations

import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from docmore.paddleocr_vl import __version__
from docmore.paddleocr_vl.mode import (
    MODES_BY_NAME,
    PipelineMode,
    default_model_alias,
    model_aliases,
    resolve_pipeline_mode,
)
from docmore.paddleocr_vl.model import InferenceManager
from docmore.paddleocr_vl.model.client import VLMClient
from docmore.paddleocr_vl.server.config import ServeSettings
from docmore.paddleocr_vl.server.images import ImageDecodeError, decode_image_url
from docmore.paddleocr_vl.server.openai_schema import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    Usage,
)
from docmore.paddleocr_vl.schema import PageResult
from docmore.paddleocr_vl.server.parse import build_parse_result
from docmore.paddleocr_vl.server.parse_schema import ParseRequest
from docmore.paddleocr_vl.settings import settings


def _error_body(
    message: str,
    error_type: str,
    param: str | None = None,
    code: str | None = None,
) -> dict:
    """Shape any error as the OpenAI error envelope."""
    return {
        "error": {"message": message, "type": error_type, "param": param, "code": code}
    }


def _model_not_found(exc: ValueError) -> JSONResponse:
    """Shape an unknown-model rejection as an OpenAI 404 error."""
    return JSONResponse(
        status_code=404,
        content=_error_body(
            str(exc),
            "invalid_request_error",
            param="model",
            code="model_not_found",
        ),
    )


def create_app(
    serve_settings: ServeSettings | None = None,
    *,
    client: VLMClient | None = None,
) -> FastAPI:
    """Build the FastAPI app.

    Args:
        serve_settings: HTTP-facing configuration (defaults from env / .env /
            local.env).
        client: an optional pre-built :class:`VLMClient` shared by every mode's
            manager (used by tests to point at a mock endpoint). When omitted,
            one is built from the pipeline settings.
    """
    serve_settings = serve_settings or ServeSettings()

    aliases = list(model_aliases(serve_settings.MODEL_PREFIX))
    default_alias = default_model_alias(serve_settings.MODEL_PREFIX)

    def resolve_model(requested: str | None) -> tuple[str, PipelineMode]:
        """Map a request ``model`` to ``(alias, mode)``; missing = default.

        Raises:
            ValueError: when ``requested`` is not one of the six aliases.
        """
        alias = (requested or "").strip() or default_alias
        return alias, resolve_pipeline_mode(
            alias, prefix=serve_settings.MODEL_PREFIX
        )

    # One manager per pipeline mode; built lazily and cached for the app's
    # lifetime (the doc manager owns the ONNX layout session).
    managers: dict[str, InferenceManager] = {}
    managers_lock = threading.Lock()
    pipeline_semaphore = threading.Semaphore(max(1, serve_settings.MAX_CONCURRENT))

    def get_manager(mode_name: str) -> InferenceManager:
        with managers_lock:
            manager = managers.get(mode_name)
            if manager is None:
                manager = InferenceManager(
                    client=client, mode=MODES_BY_NAME[mode_name]
                )
                managers[mode_name] = manager
            return manager

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # Warm the ONNX layout session once (skipped when layout detection is
        # disabled or the extra is missing -- analyze_page degrades on its own).
        if settings.USE_LAYOUT_DETECTION:
            try:
                get_manager("doc")._layout()
            except Exception as exc:  # noqa: BLE001 - surfaced via /health
                print(f"[docmore-paddleocr-vl-server] layout warm-up failed: {exc}")
        yield

    app = FastAPI(
        title="docmore-paddleocr-vl",
        version=__version__,
        lifespan=lifespan,
    )

    # -- error shaping -------------------------------------------------------

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=400,
            content=_error_body(
                f"invalid request body: {exc.errors()[:3]}",
                "invalid_request_error",
                param="body",
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(_: Request, exc: StarletteHTTPException):
        error_type = (
            "authentication_error" if exc.status_code == 401 else "invalid_request_error"
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_body(str(exc.detail), error_type),
        )

    # -- auth ----------------------------------------------------------------

    async def verify_auth(
        authorization: str | None = Header(default=None),
    ) -> None:
        if not serve_settings.API_KEYS:
            return
        for key in serve_settings.API_KEYS:
            if authorization == f"Bearer {key}":
                return
        raise StarletteHTTPException(status_code=401, detail="invalid API key")

    # -- routes --------------------------------------------------------------

    @app.get("/v1/models")
    @app.get("/models")
    def list_models(_: None = Depends(verify_auth)):
        return {
            "object": "list",
            "data": [
                {"id": alias, "object": "model", "owned_by": "docmore"}
                for alias in aliases
            ],
        }

    @app.get("/health")
    def health():
        layout_ok = False
        if settings.USE_LAYOUT_DETECTION:
            model_path = Path(settings.LAYOUT_MODEL_DIR) / "inference.onnx"
            try:
                import onnxruntime  # noqa: F401

                layout_ok = model_path.exists()
            except ImportError:
                layout_ok = False
        return {
            "status": "ok",
            "backend": settings.VLM_BACKEND,
            "upstream": settings.OPENAI_API_BASE,
            "layout_available": layout_ok,
        }

    @app.post("/v1/chat/completions")
    @app.post("/chat/completions")
    def chat_completions(
        request: ChatCompletionRequest, _: None = Depends(verify_auth)
    ) -> JSONResponse:
        images = request.images()
        if not images:
            return JSONResponse(
                status_code=400,
                content=_error_body(
                    "chat completion requires at least one image_url part",
                    "invalid_request_error",
                    param="messages",
                ),
            )
        if len(images) > serve_settings.MAX_PAGES:
            return JSONResponse(
                status_code=413,
                content=_error_body(
                    f"too many images ({len(images)} > {serve_settings.MAX_PAGES})",
                    "invalid_request_error",
                    param="messages",
                    code="request_too_large",
                ),
            )

        try:
            decoded = [
                decode_image_url(part.url, max_bytes=serve_settings.MAX_IMAGE_BYTES)
                for part in images
            ]
        except ImageDecodeError as exc:
            return JSONResponse(
                status_code=exc.status,
                content=_error_body(str(exc), "invalid_request_error", param="messages"),
            )

        # Only the six model aliases are accepted; a missing model means
        # ``<prefix>-doc``. Unknown names are rejected (404 model_not_found).
        try:
            model_alias, mode = resolve_model(request.model)
        except ValueError as exc:
            return _model_not_found(exc)
        manager = get_manager(mode.name)

        with pipeline_semaphore:
            page_results: dict[int, PageResult] = {}
            page_errors: list[dict] = []
            for index, image in enumerate(decoded):
                try:
                    page_results[index] = manager.analyze_page(image, page_index=index)
                except Exception as exc:  # noqa: BLE001 - per-page isolation
                    page_errors.append({"page": index, "error": str(exc)})

        if page_errors and not page_results:
            return JSONResponse(
                status_code=502,
                content=_error_body(
                    "all pages failed: " + page_errors[0]["error"],
                    "upstream_error",
                    code="pipeline_failed",
                ),
            )
        succeeded = list(page_results.values())
        total_tokens = sum(page.token_count for page in succeeded)
        if succeeded and total_tokens == 0 and all(
            not page.markdown.strip() for page in succeeded
        ):
            return JSONResponse(
                status_code=502,
                content=_error_body(
                    "upstream produced no recognitions for any page",
                    "upstream_error",
                    code="empty_output",
                ),
            )

        separator = serve_settings.PAGE_SEPARATOR
        content = separator.join(
            page_results[index].markdown
            if index in page_results
            else f"<!-- docmore: page {index} failed -->"
            for index in range(len(decoded))
        )

        # Best-effort prompt-token estimate (28px patch grid, Qwen-VL style).
        prompt_tokens = sum(
            max(1, (image.size[0] * image.size[1]) // 784) for image in decoded
        )

        docmore_extra: dict = {"pages": len(decoded), "errors": page_errors}
        wanted = request.docmore.return_ if request.docmore else []
        if "blocks" in wanted:
            docmore_extra["blocks"] = [
                [
                    {
                        "label": block.label,
                        "content": block.content,
                        "bbox": block.bbox,
                        "score": block.score,
                        "merged": block.merged,
                    }
                    for block in page.blocks
                ]
                for page in succeeded
            ]
        if "images" in wanted:
            from docmore_utility import pil_to_base64

            docmore_extra["images"] = [
                pil_to_base64(image, format="JPEG", with_data_uri=True)
                for page in succeeded
                for image in page.images.values()
            ]

        response = ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
            created=int(time.time()),
            model=model_alias,
            choices=[
                Choice(message=ChatMessage(content=content)),
            ],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=total_tokens,
                total_tokens=prompt_tokens + total_tokens,
            ),
            docmore=docmore_extra,
        )
        headers = {"X-Docmore-Partial": "1"} if page_errors else None
        return JSONResponse(
            status_code=200,
            content=response.model_dump(),
            headers=headers,
        )

    @app.get("/v1/parse")
    def parse_get() -> JSONResponse:
        return JSONResponse(
            status_code=405,
            content=_error_body(
                "use POST for /v1/parse",
                "invalid_request_error",
                param="method",
                code="method_not_allowed",
            ),
        )

    @app.post("/v1/parse")
    @app.post("/parse")
    def parse_endpoint(
        request: ParseRequest, _: None = Depends(verify_auth)
    ) -> JSONResponse:
        if request.stream:
            return JSONResponse(
                status_code=400,
                content=_error_body(
                    "streaming is not supported",
                    "invalid_request_error",
                    param="stream",
                    code="streaming_not_supported",
                ),
            )

        # Only the six model aliases are accepted; a missing model means
        # ``<prefix>-doc``. Unknown names are rejected (404 model_not_found).
        try:
            model_alias, mode = resolve_model(request.model)
        except ValueError as exc:
            return _model_not_found(exc)
        manager = get_manager(mode.name)

        # Extract images from unified content[] or legacy messages[]
        image_parts: list[tuple[str | None, str]] = []  # (detail, url)
        for block in request.content:
            if block.type == "image" and block.source:
                if block.source.type == "base64" and block.source.data:
                    url = f"data:image/png;base64,{block.source.data}"
                    image_parts.append((block.source.type, url))
                elif block.source.type == "url" and block.source.url:
                    image_parts.append((block.source.type, block.source.url))

        # Fallback: try legacy OpenAI messages format
        if not image_parts and request.messages:
            for msg in request.messages:
                if msg.get("role") != "user":
                    continue
                msg_content = msg.get("content")
                if isinstance(msg_content, str):
                    continue
                if isinstance(msg_content, list):
                    for part in msg_content:
                        if part.get("type") == "image_url" and part.get("image_url"):
                            image_parts.append(("image_url", part["image_url"].get("url", "")))
                            break

        if not image_parts:
            return JSONResponse(
                status_code=400,
                content=_error_body(
                    "no image content found; provide image blocks with base64 or url source",
                    "missing_content",
                    param="content",
                    code="missing_content",
                ),
            )

        if len(image_parts) > serve_settings.MAX_PAGES:
            return JSONResponse(
                status_code=413,
                content=_error_body(
                    f"too many images ({len(image_parts)} > {serve_settings.MAX_PAGES})",
                    "invalid_request_error",
                    param="content",
                    code="request_too_large",
                ),
            )

        try:
            from docmore.paddleocr_vl.server.images import decode_image_url
            decoded = [
                decode_image_url(url, max_bytes=serve_settings.MAX_IMAGE_BYTES)
                for _, url in image_parts
            ]
        except ImageDecodeError as exc:
            return JSONResponse(
                status_code=exc.status,
                content=_error_body(str(exc), "invalid_request_error", param="content"),
            )

        include_lines = request.options.include_lines
        include_images = request.options.include_images
        include_hf = request.options.include_headers_footers

        with pipeline_semaphore:
            page_results: dict[int, PageResult] = {}
            page_errors: list[dict] = []
            for index, image in enumerate(decoded):
                try:
                    page_results[index] = manager.analyze_page(
                        image,
                        page_index=index,
                        include_headers_footers=include_hf,
                    )
                except Exception as exc:  # noqa: BLE001 - per-page isolation
                    page_errors.append({"page": index, "error": str(exc)})

        if page_errors and not page_results:
            return JSONResponse(
                status_code=502,
                content=_error_body(
                    "all pages failed: " + page_errors[0]["error"],
                    "upstream_error",
                    code="pipeline_failed",
                ),
            )
        succeeded = list(page_results.values())
        total_tokens = sum(page.token_count for page in succeeded)
        if succeeded and total_tokens == 0 and all(
            not page.markdown.strip() for page in succeeded
        ):
            return JSONResponse(
                status_code=502,
                content=_error_body(
                    "upstream produced no recognitions for any page",
                    "upstream_error",
                    code="empty_output",
                ),
            )

        # Report the resolved alias (default applied when model was omitted).
        model_id = model_alias

        parse_result = build_parse_result(
            succeeded,
            model_id=model_id,
            include_lines=include_lines,
            include_images=include_images,
        )

        headers = {"X-Docmore-Partial": "1"} if page_errors else None
        return JSONResponse(
            status_code=200,
            content=parse_result,
            headers=headers,
        )

    return app
