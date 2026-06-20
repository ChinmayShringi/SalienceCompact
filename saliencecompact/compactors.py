"""The four compaction modes compared in the experiment.

Each mode takes the same history (a list of Segments that has overflowed the
context budget) and returns a CompactionResult: the compacted text, the model
token overhead spent doing the compaction, and (for mode D) the per-segment
decision log.

  A: no compaction (reference, expensive)
  B: naive uniform summarization (standard single-pass compaction)
  C: recency cut (keep most recent segments raw, drop the rest)
  D: SalienceCompact (per-segment importance -> per-segment effort)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from .chunker import chunk
from .config import Config
from .llm import LLMClient
from .policy import Decision, assemble
from .scorer import score_segments
from .tokens import count_tokens
from .trajectory import Segment, segments_to_text


@dataclass(frozen=True)
class CompactionResult:
    """Immutable output of a compaction mode."""

    mode: str
    compacted_text: str
    overhead_tokens: int
    decisions: tuple = field(default_factory=tuple)

    @property
    def compacted_tokens(self) -> int:
        return count_tokens(self.compacted_text)


def mode_A_none(segments) -> CompactionResult:
    """Keep the full history verbatim. No compaction, no overhead."""
    return CompactionResult(
        mode="A_none",
        compacted_text=segments_to_text(segments),
        overhead_tokens=0,
    )


def mode_C_recency_cut(cfg: Config, segments) -> CompactionResult:
    """Keep the most recent segments whose tokens fit the budget; drop the rest.

    This is the pi / Claude-Code style baseline. It is content-blind: it drops
    old segments regardless of importance, so an early clue is lost.
    """
    budget = cfg.context_budget_tokens
    kept_reversed: List[Segment] = []
    used = 0
    for seg in reversed(list(segments)):
        seg_tokens = count_tokens(seg.content)
        if used + seg_tokens > budget:
            # Keep at least one (the most recent) segment even if it alone
            # exceeds the budget; otherwise stop at the budget boundary.
            if not kept_reversed:
                kept_reversed.append(seg)
            break
        kept_reversed.append(seg)
        used += seg_tokens
    kept = list(reversed(kept_reversed))
    return CompactionResult(
        mode="C_recency",
        compacted_text=segments_to_text(kept),
        overhead_tokens=0,
    )


_NAIVE_SUMMARY_PROMPT = (
    "Summarize the following agent debugging history into a concise summary that "
    "preserves the key facts needed to finish the task. Be uniform: do not single "
    "out any one part. Keep it under {budget} tokens.\n\nTASK: {task}\n\nHISTORY:\n{history}"
)


def mode_B_naive_summary(client: LLMClient, cfg: Config, task: str, segments) -> CompactionResult:
    """Summarize the whole history uniformly in one pass (standard compaction).

    Lossy by design: it compresses the critical clue at the same rate as noise.
    """
    history = segments_to_text(segments)
    prompt = _NAIVE_SUMMARY_PROMPT.format(
        budget=cfg.context_budget_tokens, task=task, history=history
    )
    result = client.chat(
        model=cfg.summarizer_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=cfg.consumer_temperature,
        max_tokens=cfg.summarizer_max_tokens,
    )
    return CompactionResult(
        mode="B_naive",
        compacted_text=result.text,
        overhead_tokens=result.total_tokens,
    )


def mode_D_salience(client: LLMClient, cfg: Config, task: str, segments) -> CompactionResult:
    """SalienceCompact: score each segment, apply rules, allocate effort.

    Overhead is the sum of cheap-scorer tokens across segments. The decision log
    records score + model action + rule override + final action per segment.
    """
    chunks = chunk(segments)
    scores, overhead = score_segments(client, cfg, task, [s.content for s in chunks])
    scored = list(zip(chunks, scores))
    compacted_text, decisions = assemble(cfg, scored)
    return CompactionResult(
        mode="D_salience",
        compacted_text=compacted_text,
        overhead_tokens=overhead,
        decisions=tuple(decisions),
    )


def decisions_to_dicts(decisions) -> list:
    """Serialize a tuple of Decision objects to plain dicts for JSON output."""
    return [d.as_dict() for d in decisions]
