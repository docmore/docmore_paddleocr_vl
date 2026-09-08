"""Tests for docmore.paddleocr_vl.server.openai_schema (request validation)."""

from __future__ import annotations

import pydantic
import pytest

from docmore.paddleocr_vl.server.openai_schema import (
    ChatCompletionRequest,
    DocmoreOptions,
)


def _request(**overrides):
    body = {
        "model": "paddleocr-vl-1.6-doc",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    {"type": "text", "text": "ignored"},
                ],
            }
        ],
        "stream": False,
        "temperature": 0.0,
        "user": "u-1",  # unknown-to-us field, must be ignored
    }
    body.update(overrides)
    return ChatCompletionRequest(**body)


def test_accepts_standard_and_unknown_fields():
    request = _request()
    assert request.model == "paddleocr-vl-1.6-doc"
    assert len(request.images()) == 1


def test_images_collected_from_last_user_message():
    body = {
        "model": "m",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,OLD"}}
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,NEW"}},
                    {"type": "image_url", "image_url": {"url": "http://x/y.png"}},
                ],
            },
        ],
    }
    request = ChatCompletionRequest(**body)
    urls = [part.url for part in request.images()]
    assert urls == ["data:image/png;base64,NEW", "http://x/y.png"]


def test_images_empty_for_string_content():
    body = {"model": "m", "messages": [{"role": "user", "content": "hello"}]}
    assert ChatCompletionRequest(**body).images() == []


def test_n_not_one_rejected():
    with pytest.raises(pydantic.ValidationError):
        _request(n=2)


def test_stream_rejected():
    with pytest.raises(pydantic.ValidationError):
        _request(stream=True)


def test_max_tokens_aliases():
    assert _request(max_tokens=77).max_output_tokens == 77
    assert _request(max_completion_tokens=88).max_output_tokens == 88
    assert _request().max_output_tokens is None


def test_docmore_return_alias():
    request = _request(docmore={"return": ["blocks", "images"]})
    assert request.docmore is not None
    assert request.docmore.return_ == ["blocks", "images"]
    assert DocmoreOptions().return_ == []
