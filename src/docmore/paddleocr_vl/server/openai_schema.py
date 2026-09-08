"""Pydantic v2 models for the OpenAI Chat Completions surface.

"Lenient in, strict out": request models ignore unknown fields (``extra=
"ignore"``) so standard and future OpenAI clients pass through untouched; the
response is a regular-shape superset (an extra top-level ``docmore`` object).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ImageURL(BaseModel):
    """The ``image_url`` payload of a multimodal content part."""

    model_config = ConfigDict(extra="ignore")

    url: str
    detail: str | None = None  # accepted, ignored


class ContentPart(BaseModel):
    """One multimodal content part (``text`` or ``image_url``)."""

    model_config = ConfigDict(extra="ignore")

    type: Literal["text", "image_url"]
    text: str | None = None
    image_url: ImageURL | None = None


class Message(BaseModel):
    """A chat message; ``content`` may be a plain string or a part list."""

    model_config = ConfigDict(extra="ignore")

    role: str
    content: str | list[ContentPart] | None = None
    name: str | None = None


class DocmoreOptions(BaseModel):
    """Non-standard ``docmore`` request extension (all fields optional)."""

    return_: list[str] = Field(
        default_factory=list,
        alias="return",
        description="Extra payload sections: 'blocks' and/or 'images'.",
    )

    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class ChatCompletionRequest(BaseModel):
    """Subset of the OpenAI chat-completion request that this service uses."""

    model_config = ConfigDict(extra="ignore")

    model: str | None = None
    messages: list[Message] = Field(min_length=1)
    n: int = 1
    stream: bool = False
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float | None = None
    docmore: DocmoreOptions | None = None

    @model_validator(mode="after")
    def _validate_flags(self) -> "ChatCompletionRequest":
        if self.n != 1:
            raise ValueError("only n=1 is supported")
        if self.stream:
            raise ValueError("streaming is not supported")
        return self

    @property
    def max_output_tokens(self) -> int | None:
        """Effective output-token cap (both OpenAI spellings)."""
        return self.max_tokens if self.max_tokens is not None else self.max_completion_tokens

    def images(self) -> list[ImageURL]:
        """Collect every ``image_url`` part from the last user message."""
        for message in reversed(self.messages):
            if message.role != "user":
                continue
            if isinstance(message.content, str) or message.content is None:
                return []
            return [
                part.image_url
                for part in message.content
                if part.type == "image_url" and part.image_url is not None
            ]
        return []


class ChatMessage(BaseModel):
    """The assistant message in a completion response."""

    role: Literal["assistant"] = "assistant"
    content: str


class Choice(BaseModel):
    """One completion choice."""

    index: int = 0
    message: ChatMessage
    finish_reason: Literal["stop", "length"] = "stop"


class Usage(BaseModel):
    """Standard token accounting (prompt side is a best-effort estimate)."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    """OpenAI chat-completion response plus the optional ``docmore`` extra."""

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[Choice]
    usage: Usage
    docmore: dict[str, Any] | None = None
