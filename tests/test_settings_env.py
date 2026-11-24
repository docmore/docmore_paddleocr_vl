"""Tests for `.env` / `local.env` loading by pydantic-settings."""

from __future__ import annotations

import pytest

from docmore.paddleocr_vl.server.config import ServeSettings
from docmore.paddleocr_vl.settings import Settings

_PIPELINE_ENV = (
    "OPENAI_API_BASE",
    "OPENAI_MODEL_NAME",
    "VLM_BACKEND",
    "USE_LAYOUT_DETECTION",
)
_SERVE_ENV = ("PADDLEOCR_VL_SERVER_PORT", "PADDLEOCR_VL_SERVER_MAX_CONCURRENT")


@pytest.fixture
def env_isolated(monkeypatch):
    """Strip real environment variables that would otherwise win over files."""
    for name in (*_PIPELINE_ENV, *_SERVE_ENV):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_dotenv_is_loaded(tmp_path, env_isolated):
    env_isolated.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "OPENAI_API_BASE=http://from-dotenv:9000/v1\n"
        "OPENAI_MODEL_NAME=dotenv-model\n"
        "PADDLEOCR_VL_SERVER_PORT=9123\n",
        encoding="utf-8",
    )

    settings = Settings()
    assert settings.OPENAI_API_BASE == "http://from-dotenv:9000/v1"
    assert settings.OPENAI_MODEL_NAME == "dotenv-model"
    assert ServeSettings().PORT == 9123


def test_local_env_overrides_dotenv(tmp_path, env_isolated):
    env_isolated.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "OPENAI_MODEL_NAME=dotenv-model\nPADDLEOCR_VL_SERVER_PORT=9123\n",
        encoding="utf-8",
    )
    (tmp_path / "local.env").write_text(
        "OPENAI_MODEL_NAME=local-model\nPADDLEOCR_VL_SERVER_PORT=9456\n",
        encoding="utf-8",
    )

    assert Settings().OPENAI_MODEL_NAME == "local-model"
    assert ServeSettings().PORT == 9456


def test_environment_wins_over_files(tmp_path, env_isolated):
    env_isolated.chdir(tmp_path)
    (tmp_path / ".env").write_text("OPENAI_MODEL_NAME=dotenv-model\n", encoding="utf-8")
    (tmp_path / "local.env").write_text("OPENAI_MODEL_NAME=local-model\n", encoding="utf-8")
    env_isolated.setenv("OPENAI_MODEL_NAME", "process-model")

    assert Settings().OPENAI_MODEL_NAME == "process-model"


def test_defaults_apply_without_env_files(tmp_path, env_isolated):
    env_isolated.chdir(tmp_path)

    settings = Settings()
    assert settings.OPENAI_MODEL_NAME == "paddleocr-vl-1.6-doc"
    assert settings.VLM_BACKEND == "llama-cpp-server"