"""Uniform baseline: keep evenly spaced turns across the full timeline.

Question-agnostic. Serves as a coverage control: if salience does not beat
uniform, the scorer may not be adding value beyond timeline coverage.
"""

from __future__ import annotations

from salience.compactors import ContextBuilder
from salience.tokens import count_tokens


class UniformBuilder(ContextBuilder):
    """Sample turns at a uniform stride to fill budget_tokens."""

    @property
    def method_name(self) -> str:
        return "uniform"

    def build_memory(self, conv, budget_tokens: int) -> str:
        turns = list(conv.turns)
        if not turns:
            return ""

        # Estimate how many turns fit in the budget using the average token cost.
        sample_size = min(20, len(turns))
        sample_tokens = sum(
            count_tokens(f"{t.speaker}: {t.text}") for t in turns[:sample_size]
        )
        avg_tokens = max(1, sample_tokens // sample_size)
        estimated_fit = max(1, budget_tokens // avg_tokens)

        # Compute stride; if all turns fit, use stride 1.
        stride = max(1, len(turns) // estimated_fit)
        selected_turns = turns[::stride]

        # Greedily accumulate selected turns within the hard budget.
        lines: list[str] = []
        used = 0
        for turn in selected_turns:
            line = f"{turn.speaker}: {turn.text}"
            cost = count_tokens(line)
            if used + cost > budget_tokens and lines:
                break
            lines.append(line)
            used += cost

        return "\n".join(lines)
