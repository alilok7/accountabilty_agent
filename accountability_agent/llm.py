"""
llm.py — Provider-agnostic LLM client.

Gemini is the default (free tier). The interface is kept generic so Groq/Anthropic
can be swapped in by implementing the same protocol.

Key design decisions:
  - complete_json() extracts the first JSON object and repairs malformed output
    (Learned Rule #4: treat LLM JSON as untrusted).
  - describe_media() uses Gemini's native multimodal capability.
  - Every call is wrapped in try/except with a graceful fallback string so the
    bot never goes silent on a quota/auth blip.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Protocol

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Protocol — any provider implements this
# ---------------------------------------------------------------------------

class LLMClient(Protocol):
    def complete(self, system: str, messages: list[dict]) -> str:
        """Chat completion. messages = [{role: user|model, content: str}]."""
        ...

    def complete_json(self, system: str, prompt: str) -> dict:
        """Single-turn call expecting a JSON object back (parse + repair)."""
        ...

    def describe_media(self, prompt: str, media: list[dict]) -> str:
        """Multimodal: media = [{mime_type: str, data: bytes}]. Returns text."""
        ...


# ---------------------------------------------------------------------------
# JSON extraction / repair (Learned Rule #4)
# ---------------------------------------------------------------------------

def _is_transient(err: Exception) -> bool:
    """True if the error is worth retrying (rate limit / overload / unavailable)."""
    msg = str(err).lower()
    return any(
        token in msg
        for token in (
            "503", "429", "500", "unavailable", "resource_exhausted",
            "overloaded", "rate limit", "demand", "deadline", "internal",
        )
    )


def _safe_text(response) -> str:
    """Return response.text or '' — never raises (some finish reasons make .text throw)."""
    try:
        return (response.text or "").strip()
    except Exception:
        return ""


def _extract_json(text: str) -> dict:
    """Extract the first JSON object from text, tolerating markdown fences etc."""
    # Strip markdown code fences
    text = re.sub(r"```(?:json)?\s*", "", text)
    text = text.replace("```", "")

    # Find the first { ... } block (greedy, but handles nested braces)
    depth = 0
    start = None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                candidate = text[start : i + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    # Try basic repairs: trailing commas, single quotes
                    repaired = candidate.replace("'", '"')
                    repaired = re.sub(r",\s*}", "}", repaired)
                    repaired = re.sub(r",\s*]", "]", repaired)
                    return json.loads(repaired)
    raise ValueError("No JSON object found in LLM output")


# ---------------------------------------------------------------------------
# Gemini implementation
# ---------------------------------------------------------------------------

class GeminiClient:
    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        fallback_model: str = "gemini-2.5-flash-lite",
    ):
        self._client = genai.Client(api_key=api_key)
        self._model = model
        # Only keep a fallback if it differs from the primary model.
        self._fallback_model = fallback_model if fallback_model != model else None

    def _generate_with_retry(
        self,
        contents: list | types.Content,
        config: types.GenerateContentConfig,
        max_attempts: int = 3,
        initial_delay: float = 2.0,
    ):
        """Generate with retries on transient errors, then fall back to a
        secondary model. An empty `.text` response is treated as a failure too
        (gemini-2.5-flash is a *thinking* model — when the token budget is tight,
        thinking can consume it all and leave the text empty)."""
        delay = initial_delay
        last_err: Exception | None = None

        for attempt in range(max_attempts):
            try:
                response = self._client.models.generate_content(
                    model=self._model,
                    contents=contents,
                    config=config,
                )
                if _safe_text(response):
                    return response
                last_err = RuntimeError("empty response text (thinking may have eaten the token budget)")
            except Exception as e:
                last_err = e
                if not _is_transient(e):
                    break  # non-transient (404/400/auth) — retrying won't help

            if attempt < max_attempts - 1:
                logger.warning(
                    "Gemini attempt %d/%d failed (%s). Retrying in %.1fs...",
                    attempt + 1, max_attempts, last_err, delay,
                )
                time.sleep(delay)
                delay *= 2

        # Primary exhausted — try the fallback model once.
        if self._fallback_model:
            logger.warning(
                "Primary model '%s' failed (%s). Falling back to '%s'...",
                self._model, last_err, self._fallback_model,
            )
            try:
                response = self._client.models.generate_content(
                    model=self._fallback_model,
                    contents=contents,
                    config=config,
                )
                if _safe_text(response):
                    return response
                last_err = RuntimeError(f"fallback '{self._fallback_model}' also returned empty text")
            except Exception as fallback_err:
                logger.error("Fallback model '%s' failed: %s", self._fallback_model, fallback_err)
                last_err = fallback_err

        raise last_err if last_err is not None else RuntimeError("Gemini generation failed")

    def complete(self, system: str, messages: list[dict]) -> str:
        """Multi-turn chat completion."""
        try:
            contents = []
            for msg in messages:
                role = "user" if msg["role"] == "user" else "model"
                contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))

            response = self._generate_with_retry(
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=0.7,
                    max_output_tokens=1024,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )
            return _safe_text(response) or "(no response)"
        except Exception as e:
            logger.error("Gemini complete() error: %s", e, exc_info=True)
            return "I'm having trouble thinking right now. Try again in a moment."

    def complete_json(self, system: str, prompt: str) -> dict:
        """Single-turn call expecting JSON. Extracts + repairs (Rule #4)."""
        try:
            response = self._generate_with_retry(
                contents=[types.Content(role="user", parts=[types.Part.from_text(text=prompt)])],
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=0.3,
                    max_output_tokens=1024,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )
            return _extract_json(_safe_text(response))
        except ValueError:
            logger.warning("JSON extraction failed; returning empty dict.")
            return {}
        except Exception as e:
            logger.error("Gemini complete_json() error: %s", e, exc_info=True)
            return {}

    def describe_media(self, prompt: str, media: list[dict]) -> str:
        """Multimodal: send images/PDFs to Gemini for interpretation."""
        try:
            parts = []
            for m in media:
                parts.append(types.Part.from_bytes(data=m["data"], mime_type=m["mime_type"]))
            parts.append(types.Part.from_text(text=prompt))

            response = self._generate_with_retry(
                contents=[types.Content(role="user", parts=parts)],
                config=types.GenerateContentConfig(
                    temperature=0.4,
                    max_output_tokens=1024,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )
            return _safe_text(response) or "I couldn't interpret this media."
        except Exception as e:
            logger.error("Gemini describe_media() error: %s", e, exc_info=True)
            return "I had trouble reading that file. Could you describe it in text instead?"


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_client(settings) -> LLMClient:
    """Return the configured LLM client. Only Gemini is implemented for v1."""
    provider = settings.llm_provider.lower()
    if provider == "gemini":
        return GeminiClient(api_key=settings.gemini_api_key, model=settings.llm_model)
    else:
        raise SystemExit(
            f"❌ Unknown LLM_PROVIDER '{provider}'. "
            f"Only 'gemini' is supported in v1. "
            f"(Groq/Anthropic stubs exist as extension points.)"
        )
