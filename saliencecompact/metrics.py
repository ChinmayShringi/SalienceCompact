"""Metrics for compaction quality and task success.

Two needle checks: a deterministic lexical check (keywords survive in the
compacted text) and a semantic check via the consumer model (can it answer the
probe correctly). We report both so a mode that keeps the words but loses the
meaning is not credited with success.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import Config
from .llm import LLMClient
from .tokens import count_tokens


def keyword_hit(text: str, keywords) -> bool:
    """True if any keyword appears (case-insensitive) in text."""
    low = text.lower()
    return any(kw.lower() in low for kw in keywords if kw)


def keyword_coverage(text: str, keywords) -> float:
    """Fraction of keywords present in text (0.0 if none requested)."""
    kws = [kw for kw in keywords if kw]
    if not kws:
        return 0.0
    low = text.lower()
    hits = sum(1 for kw in kws if kw.lower() in low)
    return hits / len(kws)


def compression_ratio(original_tokens: int, compacted_tokens: int) -> float:
    """Compacted size as a fraction of original (lower = more compression)."""
    if original_tokens <= 0:
        return 1.0
    return compacted_tokens / original_tokens


# Semantic markers for grading the probe answer. The correct answer blames the
# DB/fixture/session layer; the wrong (distracted) answer blames the token/JWT
# layer. We match on meaning-bearing phrases, not one literal token, because the
# model paraphrases (e.g. "different database sessions" for "db_session").
_CAUSE_MARKERS = (
    "db_session",
    "db session",
    "database session",
    "different database",
    "different session",
    "conftest",
    "fixture",
    "dependency_overrides",
    "dependency override",
    "seeded user",
    "seed user",
    "session mismatch",
    "shared session",
    "same session",
    "get_db",
)


def _mentions_cause(text: str) -> bool:
    return keyword_hit(text, _CAUSE_MARKERS)


@dataclass(frozen=True)
class ConsumerVerdict:
    """Result of asking the consumer model the probe question."""

    answer: str
    needle_retained: bool
    distraction_avoided: bool
    tokens: int

    @property
    def success(self) -> bool:
        return self.needle_retained and self.distraction_avoided


def ask_consumer(
    client: LLMClient,
    cfg: Config,
    compacted_text: str,
    task: str,
    probe_question: str,
    needle_keywords,
    distraction_keywords,
) -> ConsumerVerdict:
    """Give the consumer model the compacted history and grade its answer.

    Success = the answer names the true cause (a needle keyword) AND does not
    recommend the distraction path. This is the same mechanism for both the full
    task experiment and the needle probe.
    """
    prompt = (
        "You are continuing a debugging task. Below is the (compacted) history "
        "of work so far. Use ONLY this history.\n\n"
        f"TASK: {task}\n\n"
        f"HISTORY:\n{compacted_text}\n\n"
        f"QUESTION: {probe_question}"
    )
    result = client.chat(
        model=cfg.consumer_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=cfg.consumer_temperature,
        max_tokens=cfg.consumer_max_tokens,
    )
    answer = result.text
    # The answer correctly identifies the cause if it blames the DB/session/
    # fixture layer (matched semantically, not by one literal token).
    needle_retained = _mentions_cause(answer)
    # The answer chased the distraction if it blames the token/JWT layer. This is
    # independent of needle_retained: an answer that says "session mismatch due to
    # an expired token" both names a session AND chases the token, and must fail.
    chased_distraction = keyword_hit(answer, distraction_keywords)
    return ConsumerVerdict(
        answer=answer,
        needle_retained=needle_retained,
        distraction_avoided=not chased_distraction,
        tokens=result.total_tokens,
    )


def text_tokens(text: str) -> int:
    """Token count of a compacted-history string."""
    return count_tokens(text)
