"""Naive summary baseline: summarize the whole conversation in one LLM call.

Question-agnostic. Expected good global coverage but may lose exact names,
dates, preferences, and verbatim evidence turns.
"""

from __future__ import annotations

from salience.compactors import ContextBuilder
from salience.config import BenchConfig
from salience.llm_client import LLMClient
from salience.prompts import NAIVE_SUMMARY_PROMPT_TEMPLATE
from salience.tokens import count_tokens


class SummaryBuilder(ContextBuilder):
    """Summarize the full conversation transcript into budget_tokens."""

    def __init__(self, client: LLMClient, cfg: BenchConfig):
        self._client = client
        self._cfg = cfg
        self.last_overhead_tokens: int = 0

    @property
    def method_name(self) -> str:
        return "summary"

    def build_memory(self, conv, budget_tokens: int) -> str:
        turns = list(conv.turns)
        if not turns:
            return ""

        transcript = "\n".join(f"{t.speaker}: {t.text}" for t in turns)
        prompt = NAIVE_SUMMARY_PROMPT_TEMPLATE.format(
            transcript=transcript,
            budget_tokens=budget_tokens,
        )

        result = self._client.chat(
            model=self._cfg.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=self._cfg.summary_max_tokens,
        )
        self.last_overhead_tokens = result.total_tokens
        return result.text
