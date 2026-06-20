"""Thin OpenAI-compatible client for the local LM Studio endpoint.

Wraps chat completions, captures token usage, and retries transient errors.
No real API key is needed for LM Studio; the placeholder satisfies the SDK.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .config import Config


@dataclass(frozen=True)
class LLMResult:
    """Immutable result of a chat completion."""

    text: str
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMClient:
    """Minimal chat client around the OpenAI SDK pointed at LM Studio."""

    def __init__(self, cfg: Config):
        from openai import OpenAI

        self._cfg = cfg
        self._client = OpenAI(
            base_url=cfg.base_url,
            api_key=cfg.api_key,
            timeout=cfg.request_timeout,
            max_retries=0,  # we handle retries ourselves for clearer errors
        )

    def chat(
        self,
        model: str,
        messages,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> LLMResult:
        """Run a chat completion, returning text and usage.

        Retries up to ``cfg.max_retries`` times on any exception, with a short
        backoff. Raises the last error if all attempts fail.
        """
        last_error = None
        for attempt in range(self._cfg.max_retries + 1):
            try:
                response = self._client.chat.completions.create(
                    model=model,
                    messages=list(messages),
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                choice = response.choices[0]
                message = choice.message
                text = (message.content or "").strip()
                # Reasoning models (e.g. gemma-4-e4b) may emit nothing in
                # content and put the answer in reasoning_content. Fall back to
                # it so thinking models remain usable as scorers if chosen.
                if not text:
                    text = (getattr(message, "reasoning_content", "") or "").strip()
                usage = response.usage
                prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
                completion_tokens = getattr(usage, "completion_tokens", 0) or 0
                return LLMResult(
                    text=text,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )
            except Exception as error:  # noqa: BLE001 - surface any client/server failure
                last_error = error
                if attempt < self._cfg.max_retries:
                    time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"LLM chat failed after retries: {last_error}") from last_error

    def model_available(self, model: str) -> bool:
        """Return True if a one-token call to ``model`` succeeds (model loads)."""
        try:
            self.chat(model=model, messages=[{"role": "user", "content": "ok"}], max_tokens=1)
            return True
        except Exception:  # noqa: BLE001 - availability probe, failure means unavailable
            return False
