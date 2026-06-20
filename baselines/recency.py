"""Recency baseline: keep the most recent turns until budget is full.

Question-agnostic. Expected to be strong on recent facts, weak on old facts
and multi-hop questions requiring early context.
"""

from __future__ import annotations

from salience.compactors import ContextBuilder
from salience.tokens import count_tokens


class RecencyBuilder(ContextBuilder):
    """Keep the most recent dialogue turns that fit within budget_tokens."""

    @property
    def method_name(self) -> str:
        return "recency"

    def build_memory(self, conv, budget_tokens: int) -> str:
        turns = list(conv.turns)
        if not turns:
            return ""

        # Iterate from newest to oldest, accumulating until budget is full.
        kept: list[str] = []
        used = 0
        for turn in reversed(turns):
            line = f"{turn.speaker}: {turn.text}"
            cost = count_tokens(line)
            if used + cost > budget_tokens and kept:
                break
            kept.append(line)
            used += cost

        # Reverse back to chronological order.
        kept.reverse()
        return "\n".join(kept)
