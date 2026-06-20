"""Consistent token counting across all compaction modes.

We use one tokenizer (tiktoken cl100k_base) for every mode so token counts
are comparable. Exact per-model token counts matter less than comparability:
the success-vs-tokens graph is about relative cost between modes B, C and D.
"""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def _encoder():
    import tiktoken

    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Return the token count of a string (empty string -> 0)."""
    if not text:
        return 0
    return len(_encoder().encode(text))


def count_message_tokens(messages) -> int:
    """Sum token counts across a list of {role, content} messages.

    Adds a small per-message overhead to approximate chat formatting cost,
    matching the rough accounting OpenAI documents for chat models.
    """
    total = 0
    for message in messages:
        total += 4  # per-message structural overhead
        total += count_tokens(str(message.get("role", "")))
        total += count_tokens(str(message.get("content", "")))
    return total
