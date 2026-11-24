"""Unified /v1/parse request/response models for PaddleOCR-VL server.

Supports both the unified-parse input schema (``content[]`` array) and the
legacy OpenAI chat-completions shape (``messages[]``) for backwards
compatibility.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ImageSource(BaseModel):
    type: Literal["base64", "url"]
    data: str | None = None
    url: str | None = None


class ContentBlock(BaseModel):
    type: Literal["text", "image", "file"]
    text: str | None = None
    source: ImageSource | None = None
    mime_type: str | None = None


class ParseOptions(BaseModel):
    output_format: str = "markdown"
    include_bounding_boxes: bool = False
    include_lines: bool = False
    include_images: bool = True
    language: str = "auto"
    pages: str | None = None
    table_format: str = "html"
    include_headers_footers: bool = False


class ParseRequest(BaseModel):
    # Served model alias; omitted = ``<MODEL_PREFIX>-doc`` (e.g.
    # ``paddleocr-vl-1.6-doc``). Only the six ``<prefix>-<mode>`` aliases are
    # accepted.
    model: str | None = None
    content: list[ContentBlock] = Field(default_factory=list)
    options: ParseOptions = Field(default_factory=ParseOptions)
    stream: bool = False
    response_schema: dict | None = None

    # Legacy OpenAI-compatible fields (ignored but accepted)
    messages: list[dict] | None = None
    ocr_options: dict | None = None
