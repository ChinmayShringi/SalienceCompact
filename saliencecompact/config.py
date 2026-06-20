"""Central configuration for SalienceCompact.

All values can be overridden via environment variables so that the gemma
load issue (or any model swap) never requires code changes. The defaults
point at a local LM Studio OpenAI-compatible endpoint.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import Tuple


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


# LM Studio needs no real key, but the OpenAI client requires a non-empty string.
LMSTUDIO_PLACEHOLDER_KEY = "lm-studio"


@dataclass(frozen=True)
class Config:
    """Immutable run configuration.

    Use :meth:`with_overrides` to derive a modified copy rather than mutating.
    """

    base_url: str = field(default_factory=lambda: _env("SC_BASE_URL", "http://localhost:1234/v1"))
    api_key: str = field(default_factory=lambda: _env("SC_API_KEY", LMSTUDIO_PLACEHOLDER_KEY))

    # Cheap model that scores each segment (the novel, frequently-invoked piece).
    # Default is qwen2.5-coder-7b: fast, non-reasoning, clean JSON, which keeps
    # the scorer genuinely cheap (the cost axis depends on this). Gemma-4-e4b is
    # supported via SC_SCORER_MODEL but is a reasoning model that spends ~650
    # tokens / ~18s per segment, inflating compaction overhead.
    scorer_model: str = field(
        default_factory=lambda: _env("SC_SCORER_MODEL", "qwen2.5-coder-7b-instruct-mlx")
    )
    # Fallback used by preflight when the preferred scorer fails to load.
    scorer_fallback_model: str = field(
        default_factory=lambda: _env("SC_SCORER_FALLBACK", "google/gemma-4-e4b")
    )
    # Capable model that reads compacted history and answers the probe (judges success).
    consumer_model: str = field(
        default_factory=lambda: _env("SC_CONSUMER_MODEL", "qwen2.5-coder-7b-instruct-mlx")
    )
    # Model used for naive summarization in baseline B.
    summarizer_model: str = field(
        default_factory=lambda: _env("SC_SUMMARIZER_MODEL", "qwen2.5-coder-7b-instruct-mlx")
    )

    # Deliberately small budget so recency/uniform compaction lose the early
    # clue and real separation appears between modes.
    context_budget_tokens: int = field(default_factory=lambda: _env_int("SC_BUDGET", 500))

    # Policy thresholds (plan.md Section 4D). Action chosen by importance score.
    discard_below: float = 0.20
    compress_below: float = 0.50
    summarize_below: float = 0.80
    # >= summarize_below -> preserve_exact

    # Scorer call settings.
    scorer_temperature: float = 0.0
    # Generous cap so reasoning scorers (gemma) can finish; non-reasoning models
    # stop early and are not billed for the unused budget.
    scorer_max_tokens: int = 800
    # Segments scored per call. Batching amortizes the fixed prompt so D's
    # overhead approaches "read the history once" (what naive summary also pays).
    scorer_batch_size: int = field(default_factory=lambda: _env_int("SC_BATCH", 6))

    # Consumer / summarizer call settings.
    consumer_temperature: float = 0.0
    consumer_max_tokens: int = 400
    summarizer_max_tokens: int = 512

    request_timeout: float = 120.0
    max_retries: int = 2

    def with_overrides(self, **changes) -> "Config":
        return replace(self, **changes)


def action_for_score(cfg: Config, importance: float) -> str:
    """Map an importance score to a compaction action using config thresholds."""
    if importance < cfg.discard_below:
        return "discard"
    if importance < cfg.compress_below:
        return "compress"
    if importance < cfg.summarize_below:
        return "summarize"
    return "preserve_exact"


# Canonical action set, shared across modules.
ACTIONS: Tuple[str, ...] = ("discard", "compress", "summarize", "preserve_exact")
