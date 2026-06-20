"""Central configuration for the LoCoMo benchmark.

Loaded from a YAML file via load_config(). All fields are env-overridable
via SC_* variables for convenience on the Prime Intellect instance.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Tuple

ACTIONS: Tuple[str, ...] = ("discard", "compress", "summarize", "preserve_exact")


def _env(name: str, default: str) -> str:
    v = os.environ.get(name)
    return v if v else default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class BenchConfig:
    """Immutable benchmark configuration.

    Use with_overrides(**changes) to derive a modified copy.
    """

    base_url: str = field(default_factory=lambda: _env("SC_BASE_URL", "http://localhost:8000/v1"))
    api_key: str = field(default_factory=lambda: _env("SC_API_KEY", "local"))
    model: str = field(
        default_factory=lambda: _env("SC_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    )

    # Salience thresholds (plan.md Section 7.3)
    preserve_above: float = field(default_factory=lambda: _env_float("SC_PRESERVE_ABOVE", 0.85))
    summarize_above: float = field(default_factory=lambda: _env_float("SC_SUMMARIZE_ABOVE", 0.60))
    compress_above: float = field(default_factory=lambda: _env_float("SC_COMPRESS_ABOVE", 0.30))
    # below compress_above -> discard

    # Diversity budget allocation (plan.md Section 7.4)
    diversity_global_frac: float = 0.70
    diversity_session_frac: float = 0.20
    diversity_anchor_frac: float = 0.10

    # Scorer settings
    scorer_batch_size: int = field(default_factory=lambda: _env_int("SC_BATCH", 6))
    scorer_max_tokens: int = field(default_factory=lambda: _env_int("SC_SCORER_MAX_TOKENS", 400))
    scorer_temperature: float = 0.0

    # Answer model settings
    answer_max_tokens: int = field(default_factory=lambda: _env_int("SC_ANSWER_MAX_TOKENS", 200))
    answer_temperature: float = 0.0

    # Summary baseline settings
    summary_max_tokens: int = field(default_factory=lambda: _env_int("SC_SUMMARY_MAX_TOKENS", 512))

    # Chunking
    turns_per_chunk: int = field(default_factory=lambda: _env_int("SC_TURNS_PER_CHUNK", 1))

    request_timeout: float = 120.0
    max_retries: int = 2

    def with_overrides(self, **changes) -> "BenchConfig":
        return replace(self, **changes)


def action_for_score(cfg: BenchConfig, importance: float) -> str:
    """Map an importance score to a compaction action using config thresholds."""
    if importance >= cfg.preserve_above:
        return "preserve_exact"
    if importance >= cfg.summarize_above:
        return "summarize"
    if importance >= cfg.compress_above:
        return "compress"
    return "discard"


def load_config(path: str | Path) -> BenchConfig:
    """Load a BenchConfig from a YAML file.

    YAML keys map directly to BenchConfig field names. Missing keys fall back
    to environment variables, then to the dataclass defaults.
    """
    import yaml  # type: ignore

    data = yaml.safe_load(Path(path).read_text()) or {}
    valid_fields = {f.name for f in BenchConfig.__dataclass_fields__.values()}  # type: ignore
    filtered = {k: v for k, v in data.items() if k in valid_fields}
    return BenchConfig(**filtered)
