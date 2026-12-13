"""Thin chat-model interface. One OpenAI-compatible implementation covers DeepSeek, OpenAI, Groq,
vLLM, Ollama and Google Gemini; tests swap in a scripted fake."""
from __future__ import annotations

import random
import re
import time
from typing import Any, Protocol


class ChatModel(Protocol):
    def chat(self, messages: list[dict], tools: list[dict] | None = None, json_mode: bool = False) -> dict:
        """Return an assistant message dict: {"role": "assistant", "content": str|None, "tool_calls": [...]}."""
        ...


class OpenAICompatibleChat:
    def __init__(self, base_url: str, api_key: str, model: str, temperature: float = 0.0, max_retries: int = 6):
        from openai import OpenAI

        # We back off ourselves (below) so we can honour the server's retry hint; disable the SDK's own retries.
        self.client = OpenAI(base_url=base_url, api_key=api_key, max_retries=0)
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries

    def _create(self, kwargs: dict):
        """Call the API, retrying rate limits and transient 5xx with exponential backoff.
        An agentic question fires many calls, so free tiers (e.g. Gemini ~10 req/min) rate-limit easily."""
        from openai import APIConnectionError, InternalServerError, RateLimitError

        delay = 2.0
        for attempt in range(self.max_retries + 1):
            try:
                return self.client.chat.completions.create(**kwargs)
            except (RateLimitError, InternalServerError, APIConnectionError) as err:
                hint = self._retry_after(err)
                # A multi-minute hint means a daily/quota cap, not a transient limit: fail fast
                # rather than sleep for hours.
                if attempt == self.max_retries or (hint is not None and hint > 120):
                    raise
                time.sleep(hint if hint is not None else min(delay, 45.0) + random.uniform(0, 1))
                delay *= 2

    @staticmethod
    def _retry_after(err: Exception) -> float | None:
        # Gemini returns a RetryInfo like "retryDelay": "34s"; prefer it over blind backoff.
        m = re.search(r'retryDelay[\"\':\s]+(\d+(?:\.\d+)?)s', str(err))
        return float(m.group(1)) + 1.0 if m else None

    def chat(self, messages: list[dict], tools: list[dict] | None = None, json_mode: bool = False) -> dict:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if tools:
            kwargs["tools"] = tools
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        msg = self._create(kwargs).choices[0].message
        out: dict[str, Any] = {"role": "assistant", "content": msg.content}
        if msg.tool_calls:
            calls = []
            for tc in msg.tool_calls:
                call: dict[str, Any] = {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                # Preserve provider extras (e.g. Gemini's thought_signature) so the tool call
                # can be sent back verbatim; Gemini rejects follow-up turns without it.
                extra = tc.model_dump().get("extra_content")
                if extra:
                    call["extra_content"] = extra
                calls.append(call)
            out["tool_calls"] = calls
        return out
