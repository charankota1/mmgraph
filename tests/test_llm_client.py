"""Unit tests for LLM client JSON repair, retries, Gemini fallback, and health endpoints."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.config import Settings
from app.llm_client import (
    JSONParseError,
    LLMClient,
    LLMConfigError,
    LLMModelNotFoundError,
    OllamaStatus,
    extract_first_json_object,
    parse_json_object,
    repair_json_text,
    strip_code_fences,
)
from app.main import create_app


class _SamplePayload(BaseModel):
    entities: list[dict[str, str]]


def test_strip_code_fences() -> None:
    raw = 'Here is the result:\n```json\n{"entities": []}\n```\nDone.'
    assert strip_code_fences(raw) == '{"entities": []}'


def test_extract_first_json_object_handles_braces_in_strings() -> None:
    raw = 'prefix {"note": "use {x} here", "ok": true} trailing {"other": 1}'
    assert extract_first_json_object(raw) == '{"note": "use {x} here", "ok": true}'


def test_repair_json_trailing_commas() -> None:
    raw = '{"entities": [{"name": "Ravi",},],}'
    assert parse_json_object(raw) == {"entities": [{"name": "Ravi"}]}
    assert repair_json_text('{"a": 1,}') == '{"a": 1}'


def test_parse_json_object_salvages_truncated_output() -> None:
    truncated = '{"entities":[{"name":"Ravi","type":"PERSON"},{"name":"Infosys","type":"ORG"}],"relations":[{"subject":"Ravi","predicate":"worked_at","object":"Infosys"},{"subject":"Inf'
    parsed = parse_json_object(truncated)
    assert len(parsed["entities"]) == 2
    assert parsed["relations"][0]["predicate"] == "worked_at"


def test_parse_json_object_raises_on_garbage() -> None:
    with pytest.raises(JSONParseError):
        parse_json_object("no json anywhere")


def test_generate_json_retries_and_succeeds() -> None:
    settings = Settings(llm_max_retries=2)
    client = LLMClient(settings)
    client.complete = AsyncMock(
        side_effect=[
            "not valid json at all",
            '```json\n{"entities": [{"name": "Infosys",}],}\n```',
        ]
    )
    result = asyncio.run(
        client.generate_json(
            prompt="Extract entities",
            schema=_SamplePayload,
            context_label="test_retry",
        )
    )
    assert result is not None
    assert result.entities == [{"name": "Infosys"}]
    assert client.complete.call_count == 2


def test_generate_json_returns_none_after_max_retries() -> None:
    settings = Settings(llm_max_retries=1)
    client = LLMClient(settings)
    client.complete = AsyncMock(return_value="broken output")
    result = asyncio.run(
        client.generate_json(
            prompt="Extract",
            schema=_SamplePayload,
            max_json_retries=2,
            context_label="test_exhaust",
        )
    )
    assert result is None
    assert client.complete.call_count == 3


def test_gemini_requires_api_key() -> None:
    client = LLMClient(Settings())
    with pytest.raises(LLMConfigError):
        asyncio.run(client.complete(prompt="hi", provider="gemini", api_key=""))


def test_gemini_model_fallback_on_404() -> None:
    settings = Settings(
        gemini_model="bad-model",
        gemini_fallback_models=["good-model"],
        llm_max_retries=1,
    )
    client = LLMClient(settings)

    fake_response = MagicMock()
    fake_response.text = "Hello from fallback"

    async def fake_generate_content(model, contents, config):
        if model == "bad-model":
            raise RuntimeError("404 model not found")
        return fake_response

    mock_genai_client = MagicMock()
    mock_genai_client.aio.models.generate_content = AsyncMock(side_effect=fake_generate_content)

    with patch("app.llm_client.genai.Client", return_value=mock_genai_client):
        result = asyncio.run(client.complete(prompt="hi", provider="gemini", api_key="secret-key-123"))
    assert result == "Hello from fallback"


def test_gemini_all_models_missing_raises_clear_error() -> None:
    settings = Settings(
        gemini_model="missing-a",
        gemini_fallback_models=["missing-b"],
        llm_max_retries=1,
    )
    client = LLMClient(settings)
    mock_genai_client = MagicMock()
    mock_genai_client.aio.models.generate_content = AsyncMock(side_effect=RuntimeError("404 NOT_FOUND"))

    with patch("app.llm_client.genai.Client", return_value=mock_genai_client):
        with pytest.raises(LLMModelNotFoundError) as exc_info:
            asyncio.run(client.complete(prompt="hi", provider="gemini", api_key="super-secret-key"))
    assert "super-secret-key" not in str(exc_info.value)


def test_ollama_backoff_retries_on_429() -> None:
    settings = Settings(llm_max_retries=3)
    client = LLMClient(settings)
    mock_ollama = MagicMock()
    mock_ollama.chat = AsyncMock(
        side_effect=[
            RuntimeError("429 rate limit"),
            {"message": {"content": "ok"}},
        ]
    )
    with patch.object(client, "_make_ollama_client", return_value=mock_ollama), patch(
        "app.llm_client.asyncio.sleep", new=AsyncMock()
    ):
        result = asyncio.run(client.complete(prompt="hello", provider="ollama"))
    assert result == "ok"
    assert mock_ollama.chat.call_count == 2


def test_health_and_ai_engine_endpoints(tmp_path) -> None:
    settings = Settings(data_dir=tmp_path)
    client = LLMClient(settings)
    client.check_ollama_health = AsyncMock(
        return_value=OllamaStatus(
            reachable=True,
            base_url="http://localhost:11434",
            configured_model="llama3.2",
            model_available=True,
            installed_models=["llama3.2:latest"],
            vision_model=None,
        )
    )
    app = create_app(app_settings=settings, llm_client=client)
    http = TestClient(app)

    r_health = http.get("/health", headers={"X-Gemini-API-Key": "test-key"})
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["ollama"]["reachable"] is True
    assert body["gemini"]["key_configured"] is True

    r_engine = http.get("/ai-engine")
    assert r_engine.status_code == 200
    engine = r_engine.json()
    assert engine["providers"]["ollama"]["installed_models"] == ["llama3.2:latest"]
    assert engine["providers"]["gemini"]["key_configured"] is False
