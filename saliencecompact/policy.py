"""Compaction policy: turn scores + rules into actions and a compacted history.

This module is pure (no model calls). It takes each segment together with its
scorer result, applies the deterministic override, records the decision, and
renders the compacted history in original order. The per-segment decision log is
a first-class output: it is the artifact proving per-segment effort allocation
(plan.md R3).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .config import Config, action_for_score
from .rules import force_action
from .scorer import ScoreResult
from .tokens import count_tokens
from .trajectory import Segment


@dataclass(frozen=True)
class Decision:
    """Immutable per-segment compaction decision (the log row)."""

    seg_id: int
    seg_type: str
    importance: float
    model_action: str
    threshold_action: str
    rule_override: str | None
    final_action: str
    tokens_before: int
    tokens_after: int

    def as_dict(self) -> dict:
        return asdict(self)


def _first_sentences(text: str, max_sentences: int = 2) -> str:
    """Return the first few sentences of text (cheap deterministic summary)."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(parts[:max_sentences]).strip()


def _first_words(text: str, max_words: int = 14) -> str:
    """Return a one-line truncation of text (cheap deterministic compression)."""
    flat = " ".join(text.split())
    words = flat.split(" ")
    if len(words) <= max_words:
        return flat
    return " ".join(words[:max_words]) + " ..."


def render_segment(segment: Segment, action: str, score: ScoreResult) -> str:
    """Render a segment under the chosen action.

    Falls back to deterministic truncation when the scorer gave no compressed
    text (e.g. when a rule changed the action after scoring).
    """
    if action == "discard":
        return ""
    if action == "preserve_exact":
        return f"[{segment.type}] {segment.content}"
    if action == "summarize":
        body = score.compressed or _first_sentences(segment.content, 2)
        return f"[summary] {body}"
    if action == "compress":
        body = score.compressed or _first_words(segment.content, 14)
        return f"[note] {body}"
    # Unknown action: be safe and keep the content.
    return f"[{segment.type}] {segment.content}"


def decide(cfg: Config, segment: Segment, score: ScoreResult):
    """Combine the score-driven action and rule override into a final decision.

    Returns (Decision, rendered_text). The policy action comes from the
    importance SCORE via thresholds (plan.md Section 4D), not the model's
    free-text action field, so action and score are always consistent. A
    deterministic rule override wins over both. Rendering happens once here so
    the logged ``tokens_after`` always matches the emitted text.
    """
    threshold_action = action_for_score(cfg, score.importance)
    override = force_action(segment)
    final_action = override if override is not None else threshold_action

    tokens_before = count_tokens(segment.content)
    rendered = render_segment(segment, final_action, score)
    tokens_after = count_tokens(rendered)

    decision = Decision(
        seg_id=segment.id,
        seg_type=segment.type,
        importance=score.importance,
        model_action=score.action,
        threshold_action=threshold_action,
        rule_override=override,
        final_action=final_action,
        tokens_before=tokens_before,
        tokens_after=tokens_after,
    )
    return decision, rendered


def assemble(cfg: Config, scored):
    """Build the compacted history from (segment, score) pairs.

    Returns (compacted_text, decisions). Segments are kept in original order;
    discarded ones contribute nothing.
    """
    decisions = []
    rendered_parts = []
    for segment, score in scored:
        decision, rendered = decide(cfg, segment, score)
        decisions.append(decision)
        if rendered:
            rendered_parts.append(rendered)
    compacted_text = "\n".join(rendered_parts)
    return compacted_text, decisions
