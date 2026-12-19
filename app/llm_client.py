"""Unified LLM client for Ollama (local) and Google Gemini (BYOK cloud).

This module is the single boundary in GraphLens that communicates with LLM APIs.
API keys are accepted per call, never persisted, and never logged.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

import httpx
from google import genai
from google.genai import types as genai_types
from ollama import AsyncClient as OllamaAsyncClient
from pydantic import BaseModel, ValidationError

from app.config import Settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

VISION_MODEL_HINTS = ("vision", "llava", "moondream", "bakllava", "gemma3", "minicpm-v", "-vl")
_CODE_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)\s*```", re.DOTALL)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


class LLMError(RuntimeError):
    """Base error raised for LLM invocation failures."""


class LLMConfigError(LLMError):
    """Raised when provider configuration or credentials are invalid."""


class LLMModelNotFoundError(LLMError):
    """Raised when a requested model is unavailable on the provider."""


class JSONParseError(ValueError):
    """Raised when an LLM response cannot be repaired into valid JSON."""


@dataclass
class OllamaStatus:
    """Health information for the configured Ollama instance."""

    reachable: bool
    base_url: str
    configured_model: str
    model_available: bool = False
    installed_models: list[str] = field(default_factory=list)
    vision_model: str | None = None
    error: str | None = None


def strip_code_fences(text: str) -> str:
    """Strip markdown code fences from an LLM response if present."""
    match = _CODE_FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return stripped


def extract_first_json_object(text: str) -> str:
    """Extract the first balanced JSON object from arbitrary text."""
    start = text.find("{")
    if start == -1:
        raise JSONParseError("No opening brace '{' found in LLM output.")

    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]

    raise JSONParseError("Unbalanced braces while extracting JSON object from LLM output.")


def repair_json_text(text: str) -> str:
    """Repair common JSON formatting errors emitted by small local models."""
    cleaned = _CONTROL_CHAR_RE.sub("", text)
    cleaned = _TRAILING_COMMA_RE.sub(r"\1", cleaned)
    return cleaned.strip()


def _salvage_truncated_json(text: str) -> dict[str, Any] | None:
    """Attempt to recover complete array items from a truncated JSON object."""
    start = text.find("{")
    if start == -1:
        return None
    snippet = text[start:]
    # Trim back to the last complete object closing brace inside an array.
    last_brace = snippet.rfind("}")
    while last_brace > 0:
        candidate = repair_json_text(snippet[: last_brace + 1])
        for suffix in ("]}", "}", "]}]}"):
            try:
                parsed = json.loads(candidate + suffix)
                if isinstance(parsed, dict) and (
                    "entities" in parsed or "relations" in parsed
                ):
                    return parsed
            except json.JSONDecodeError:
                continue
        last_brace = snippet.rfind("}", 0, last_brace)
    return None


def parse_json_object(raw_text: str) -> dict[str, Any]:
    """Parse an LLM response into a Python dictionary with progressive repair."""
    if not raw_text or not raw_text.strip():
        raise JSONParseError("Empty LLM response.")

    candidates = [raw_text.strip(), strip_code_fences(raw_text)]
    last_error: Exception | None = None

    for candidate in candidates:
        if not candidate:
            continue
        # 1. Direct parse
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError as exc:
            last_error = exc

        # 2. Extract first balanced object + repair
        try:
            obj_text = extract_first_json_object(candidate)
            repaired = repair_json_text(obj_text)
            parsed = json.loads(repaired)
            if isinstance(parsed, dict):
                return parsed
        except (JSONParseError, json.JSONDecodeError) as exc:
            last_error = exc

        # 3. Salvage complete items if output was truncated mid-object
        salvaged = _salvage_truncated_json(candidate)
        if salvaged is not None:
            return salvaged

    raise JSONParseError(f"Failed to parse JSON object from LLM output: {last_error}")


def _is_rate_limit_or_transient(exc: Exception) -> bool:
    """Return True if an exception represents a retryable 429/5xx/network error."""
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status_code, int) and (status_code == 429 or 500 <= status_code < 600):
        return True
    msg = str(exc).lower()
    tokens = (
        "429",
        "rate limit",
        "resource_exhausted",
        "quota",
        "500",
        "502",
        "503",
        "504",
        "temporarily unavailable",
        "overloaded",
        "timeout",
        "timed out",
        "connection reset",
    )
    return any(token in msg for token in tokens)


def _is_model_not_found(exc: Exception) -> bool:
    """Return True if an exception indicates the requested model does not exist."""
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status_code == 404:
        return True
    msg = str(exc).lower()
    return (
        "not found" in msg
        or "404" in msg
        or "does not exist" in msg
        or "is not supported for generatecontent" in msg
    )


def _sanitize_error_message(msg: str, api_key: str | None) -> str:
    """Ensure API keys never leak into exception messages or logs."""
    sanitized = msg
    if api_key:
        sanitized = sanitized.replace(api_key, "[REDACTED]")
    return sanitized


def _detect_vision_model(installed: Sequence[str], configured: str) -> str | None:
    """Find a vision-capable Ollama model from the installed list."""
    if configured:
        for name in installed:
            if name == configured or name.startswith(f"{configured}:"):
                return name
    for name in installed:
        lower = name.lower()
        if any(hint in lower for hint in VISION_MODEL_HINTS):
            return name
    return None


class LLMClient:
    """Provider-agnostic async LLM client supporting Ollama and Google Gemini."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._semaphore = asyncio.Semaphore(max(1, settings.llm_max_concurrency))

    def _normalize_provider(self, provider: str | None) -> str:
        resolved = (provider or self.settings.default_llm_provider or "ollama").strip().lower()
        if resolved not in {"ollama", "gemini"}:
            raise LLMConfigError(f"Unsupported LLM provider: {resolved!r}. Use 'ollama' or 'gemini'.")
        return resolved

    def _gemini_model_candidates(self, requested_model: str | None) -> list[str]:
        candidates: list[str] = []
        for candidate in [requested_model, self.settings.gemini_model, *self.settings.gemini_fallback_models]:
            if candidate:
                clean = candidate.strip()
                if clean and clean not in candidates:
                    candidates.append(clean)
        if not candidates:
            raise LLMConfigError("No Gemini model configured.")
        return candidates

    def _make_ollama_client(self) -> OllamaAsyncClient:
        return OllamaAsyncClient(
            host=self.settings.ollama_base_url,
            timeout=self.settings.llm_request_timeout,
        )

    def _make_gemini_client(self, api_key: str | None) -> genai.Client:
        key = (api_key or "").strip()
        if not key:
            raise LLMConfigError(
                "Gemini API key is required. Add your key in the sidebar settings (stored only in your browser)."
            )
        return genai.Client(api_key=key)

    async def _retry_with_backoff(self, coro_factory, api_key: str | None = None):
        """Execute an async call with exponential backoff on 429/5xx/transient errors."""
        max_retries = max(1, self.settings.llm_max_retries)
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            try:
                return await coro_factory()
            except Exception as exc:
                last_exc = exc
                if _is_model_not_found(exc) or not _is_rate_limit_or_transient(exc):
                    raise
                if attempt >= max_retries - 1:
                    break
                delay = min(8.0, 0.5 * (2**attempt))
                logger.warning(
                    "Transient LLM error (%s). Retrying in %.1fs (attempt %d/%d).",
                    _sanitize_error_message(str(exc), api_key),
                    delay,
                    attempt + 1,
                    max_retries,
                )
                await asyncio.sleep(delay)
        assert last_exc is not None
        raise last_exc

    async def complete(
        self,
        prompt: str,
        system: str = "",
        json_mode: bool = False,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.1,
    ) -> str:
        """Generate a single text completion from Ollama or Gemini."""
        resolved_provider = self._normalize_provider(provider)
        async with self._semaphore:
            if resolved_provider == "ollama":
                return await self._complete_ollama(
                    prompt=prompt,
                    system=system,
                    json_mode=json_mode,
                    model=model or self.settings.ollama_model,
                    temperature=temperature,
                )
            return await self._complete_gemini(
                prompt=prompt,
                system=system,
                json_mode=json_mode,
                model=model,
                api_key=api_key,
                temperature=temperature,
            )

    async def _complete_ollama(
        self,
        prompt: str,
        system: str,
        json_mode: bool,
        model: str,
        temperature: float,
    ) -> str:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        options: dict[str, Any] = {"temperature": temperature, "num_ctx": 4096}
        if json_mode:
            # Enough room for ~12-15 triples while stopping runaway JSON loops.
            options["num_predict"] = 900
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "options": options,
            "keep_alive": "10m",
        }
        if json_mode:
            kwargs["format"] = "json"

        client = self._make_ollama_client()
        try:
            response = await self._retry_with_backoff(lambda: client.chat(**kwargs))
        except Exception as exc:
            if _is_model_not_found(exc):
                raise LLMModelNotFoundError(
                    f"Ollama model '{model}' was not found. Pull it with `ollama pull {model}`."
                ) from exc
            detail = str(exc).strip() or type(exc).__name__
            raise LLMError(f"Ollama request failed for model '{model}': {detail}") from exc

        if isinstance(response, dict):
            return str(response.get("message", {}).get("content", ""))
        message = getattr(response, "message", None)
        return str(getattr(message, "content", "")) if message is not None else ""

    async def _complete_gemini(
        self,
        prompt: str,
        system: str,
        json_mode: bool,
        model: str | None,
        api_key: str | None,
        temperature: float,
    ) -> str:
        client = self._make_gemini_client(api_key)
        candidates = self._gemini_model_candidates(model)
        errors: list[str] = []

        config_kwargs: dict[str, Any] = {"temperature": temperature}
        if system:
            config_kwargs["system_instruction"] = system
        if json_mode:
            config_kwargs["response_mime_type"] = "application/json"
        config = genai_types.GenerateContentConfig(**config_kwargs)

        for candidate in candidates:
            try:
                async def _call(selected_model: str = candidate):
                    return await asyncio.wait_for(
                        client.aio.models.generate_content(
                            model=selected_model,
                            contents=prompt,
                            config=config,
                        ),
                        timeout=self.settings.llm_request_timeout,
                    )

                response = await self._retry_with_backoff(_call, api_key=api_key)
                text = getattr(response, "text", None)
                return str(text or "")
            except Exception as exc:
                safe_msg = _sanitize_error_message(str(exc), api_key)
                errors.append(f"{candidate}: {safe_msg}")
                if _is_model_not_found(exc):
                    logger.warning("Gemini model '%s' not found; trying fallback.", candidate)
                    continue
                raise LLMError(f"Gemini request failed ({candidate}): {safe_msg}") from exc

        raise LLMModelNotFoundError(
            "All Gemini models failed or were not found. Tried: " + "; ".join(errors)
        )

    async def stream(
        self,
        prompt: str,
        system: str = "",
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.2,
    ) -> AsyncIterator[str]:
        """Yield text chunks incrementally from Ollama or Gemini."""
        resolved_provider = self._normalize_provider(provider)
        if resolved_provider == "ollama":
            async for chunk in self._stream_ollama(
                prompt=prompt,
                system=system,
                model=model or self.settings.ollama_model,
                temperature=temperature,
            ):
                yield chunk
        else:
            async for chunk in self._stream_gemini(
                prompt=prompt,
                system=system,
                model=model,
                api_key=api_key,
                temperature=temperature,
            ):
                yield chunk

    async def _stream_ollama(
        self,
        prompt: str,
        system: str,
        model: str,
        temperature: float,
    ) -> AsyncIterator[str]:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        client = self._make_ollama_client()
        try:
            async_stream = await client.chat(
                model=model,
                messages=messages,
                stream=True,
                options={"temperature": temperature, "num_ctx": 4096},
                keep_alive="10m",
            )
            async for part in async_stream:
                if isinstance(part, dict):
                    content = part.get("message", {}).get("content", "")
                else:
                    message = getattr(part, "message", None)
                    content = getattr(message, "content", "") if message is not None else ""
                if content:
                    yield str(content)
        except Exception as exc:
            if _is_model_not_found(exc):
                raise LLMModelNotFoundError(
                    f"Ollama model '{model}' was not found. Pull it with `ollama pull {model}`."
                ) from exc
            raise LLMError(f"Ollama streaming failed for model '{model}': {exc}") from exc

    async def _stream_gemini(
        self,
        prompt: str,
        system: str,
        model: str | None,
        api_key: str | None,
        temperature: float,
    ) -> AsyncIterator[str]:
        client = self._make_gemini_client(api_key)
        candidates = self._gemini_model_candidates(model)
        errors: list[str] = []

        config_kwargs: dict[str, Any] = {"temperature": temperature}
        if system:
            config_kwargs["system_instruction"] = system
        config = genai_types.GenerateContentConfig(**config_kwargs)

        for candidate in candidates:
            emitted_any = False
            try:
                stream_obj = await client.aio.models.generate_content_stream(
                    model=candidate,
                    contents=prompt,
                    config=config,
                )
                async for chunk in stream_obj:
                    text = getattr(chunk, "text", None)
                    if text:
                        emitted_any = True
                        yield str(text)
                return
            except Exception as exc:
                safe_msg = _sanitize_error_message(str(exc), api_key)
                errors.append(f"{candidate}: {safe_msg}")
                if not emitted_any and _is_model_not_found(exc):
                    logger.warning("Gemini model '%s' not found; trying fallback.", candidate)
                    continue
                raise LLMError(f"Gemini streaming failed ({candidate}): {safe_msg}") from exc

        raise LLMModelNotFoundError(
            "All Gemini models failed during streaming. Tried: " + "; ".join(errors)
        )

    async def generate_json(
        self,
        prompt: str,
        schema: type[T],
        system: str = "",
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        max_json_retries: int = 2,
        context_label: str = "task",
    ) -> T | None:
        """Request JSON, repair common errors, validate with Pydantic, and retry on failure.

        Returns None (and logs a warning) instead of crashing if all attempts fail.
        """
        current_prompt = prompt
        total_attempts = 1 + max(0, max_json_retries)

        for attempt in range(total_attempts):
            try:
                raw = await self.complete(
                    prompt=current_prompt,
                    system=system,
                    json_mode=True,
                    provider=provider,
                    model=model,
                    api_key=api_key,
                    temperature=0.0,
                )
            except LLMError as exc:
                logger.warning("LLM call failed during %s: %s", context_label, _sanitize_error_message(str(exc), api_key))
                return None

            try:
                parsed = parse_json_object(raw)
                return schema.model_validate(parsed)
            except (JSONParseError, ValidationError) as exc:
                logger.warning(
                    "Invalid JSON for %s (attempt %d/%d): %s",
                    context_label,
                    attempt + 1,
                    total_attempts,
                    exc,
                )
                current_prompt = (
                    f"{prompt}\n\n"
                    "IMPORTANT: Your previous response was invalid JSON or did not match the schema "
                    f"({exc}). Return ONLY a single valid JSON object matching the requested schema, "
                    "with no markdown fences, no commentary, and no trailing commas."
                )

        logger.warning("Skipping %s after %d invalid JSON attempts.", context_label, total_attempts)
        return None

    async def complete_batch(
        self,
        prompts: Sequence[str],
        system: str = "",
        json_mode: bool = False,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> list[str | None]:
        """Execute a batch of prompts respecting configured concurrency limits."""

        async def _run_one(item_prompt: str) -> str | None:
            try:
                return await self.complete(
                    prompt=item_prompt,
                    system=system,
                    json_mode=json_mode,
                    provider=provider,
                    model=model,
                    api_key=api_key,
                )
            except LLMError as exc:
                logger.warning("Batch item failed: %s", _sanitize_error_message(str(exc), api_key))
                return None

        return list(await asyncio.gather(*[_run_one(p) for p in prompts]))

    async def caption_image(
        self,
        image_bytes: bytes,
        mime_type: str,
        prompt: str,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> str | None:
        """Caption an image using Gemini vision or an installed local Ollama vision model."""
        if not self.settings.enable_vision_captioning:
            return None

        resolved_provider = self._normalize_provider(provider)
        if resolved_provider == "gemini" and api_key:
            client = self._make_gemini_client(api_key)
            candidates = self._gemini_model_candidates(model)
            part = genai_types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
            for candidate in candidates:
                try:
                    response = await asyncio.wait_for(
                        client.aio.models.generate_content(
                            model=candidate,
                            contents=[prompt, part],
                        ),
                        timeout=self.settings.llm_request_timeout,
                    )
                    text = getattr(response, "text", None)
                    if text and str(text).strip():
                        return str(text).strip()
                except Exception as exc:
                    if _is_model_not_found(exc):
                        continue
                    logger.warning(
                        "Gemini image captioning failed (%s): %s",
                        candidate,
                        _sanitize_error_message(str(exc), api_key),
                    )
                    return None
            return None

        # Fallback to local Ollama vision model if one is installed
        status = await self.check_ollama_health()
        if not status.reachable or not status.vision_model:
            return None
        try:
            client = self._make_ollama_client()
            response = await client.chat(
                model=status.vision_model,
                messages=[{"role": "user", "content": prompt, "images": [image_bytes]}],
            )
            if isinstance(response, dict):
                text = str(response.get("message", {}).get("content", "")).strip()
            else:
                msg = getattr(response, "message", None)
                text = str(getattr(msg, "content", "")).strip() if msg else ""
            return text or None
        except Exception as exc:
            logger.warning("Ollama image captioning failed: %s", exc)
            return None

    async def check_ollama_health(self) -> OllamaStatus:
        """Check whether the configured Ollama server is reachable and list models."""
        url = f"{self.settings.ollama_base_url}/api/tags"
        try:
            async with httpx.AsyncClient(timeout=3.0) as http:
                resp = await http.get(url)
                resp.raise_for_status()
                payload = resp.json()
            models_raw = payload.get("models", []) if isinstance(payload, dict) else []
            installed = [str(m.get("name", "")) for m in models_raw if m.get("name")]
            configured = self.settings.ollama_model
            available = any(
                name == configured or name.startswith(f"{configured}:") for name in installed
            )
            vision_model = _detect_vision_model(installed, self.settings.ollama_vision_model)
            return OllamaStatus(
                reachable=True,
                base_url=self.settings.ollama_base_url,
                configured_model=configured,
                model_available=available,
                installed_models=installed,
                vision_model=vision_model,
            )
        except Exception as exc:
            return OllamaStatus(
                reachable=False,
                base_url=self.settings.ollama_base_url,
                configured_model=self.settings.ollama_model,
                error=str(exc),
            )

    @staticmethod
    def has_gemini_key(api_key: str | None) -> bool:
        """Check whether a non-empty Gemini API key was supplied without storing it."""
        return bool(api_key and api_key.strip())
