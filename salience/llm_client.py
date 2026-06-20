"""Re-export the LLM client from the existing saliencecompact package.

All LoCoMo benchmark code imports from here so that if the underlying
implementation changes, only this file needs updating.
"""

from __future__ import annotations

from saliencecompact.llm import LLMClient, LLMResult  # noqa: F401

from .config import BenchConfig


def chat_single(
    client: LLMClient,
    cfg: BenchConfig,
    prompt: str,
    max_tokens: int,
) -> str:
    """Convenience wrapper: send a single user message, return the text."""
    result = client.chat(
        model=cfg.model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=max_tokens,
    )
    return result.text
