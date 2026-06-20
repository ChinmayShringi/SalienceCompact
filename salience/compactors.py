"""ContextBuilder interface and SalienceCompactBuilder.

The ContextBuilder interface is the shared contract for all Phase 1 methods.
SalienceCompactBuilder orchestrates: chunk -> score -> select -> render.
"""

from __future__ import annotations

from .chunking import chunk_conversation
from .config import BenchConfig
from .diversity import select_chunks
from .llm_client import LLMClient
from .renderer import render_memory
from .salience_scorer import score_chunks
from .tokens import count_tokens


class ContextBuilder:
    """Question-agnostic memory builder interface.

    Called once per conversation per budget. The returned string is cached
    to disk and reused for all QA items from that conversation.
    """

    def build_memory(self, conv, budget_tokens: int) -> str:
        raise NotImplementedError

    @property
    def method_name(self) -> str:
        raise NotImplementedError


class SalienceCompactBuilder(ContextBuilder):
    """Builds compact memory using per-chunk importance scoring + diversity allocation.

    After each build_memory() call, last_preserved_dia_ids and
    last_compressed_dia_ids are set for evidence metric computation.
    """

    def __init__(self, client: LLMClient, cfg: BenchConfig):
        self._client = client
        self._cfg = cfg
        self.last_preserved_dia_ids: frozenset = frozenset()
        self.last_compressed_dia_ids: frozenset = frozenset()
        self.last_overhead_tokens: int = 0

    def build_memory(self, conv, budget_tokens: int) -> str:
        """Compact conv to at most budget_tokens, question-agnostically."""
        chunks = chunk_conversation(conv, self._cfg.turns_per_chunk)
        if not chunks:
            self.last_preserved_dia_ids = frozenset()
            self.last_compressed_dia_ids = frozenset()
            self.last_overhead_tokens = 0
            return ""

        scores, overhead = score_chunks(self._client, self._cfg, chunks)
        self.last_overhead_tokens = overhead

        selected = select_chunks(chunks, scores, budget_tokens, self._cfg)

        memory_str, preserved, compressed = render_memory(
            all_chunks=chunks,
            all_scores=scores,
            selected_chunks=selected,
            cfg=self._cfg,
        )

        self.last_preserved_dia_ids = preserved
        self.last_compressed_dia_ids = compressed

        # Hard cap: if rendering exceeded the budget, truncate trailing content.
        if count_tokens(memory_str) > budget_tokens:
            memory_str = _truncate_to_budget(memory_str, budget_tokens)

        return memory_str

    @property
    def method_name(self) -> str:
        return "salience"


def _truncate_to_budget(text: str, budget_tokens: int) -> str:
    """Truncate text to fit within budget_tokens by dropping trailing lines."""
    lines = text.split("\n")
    kept: list[str] = []
    for line in lines:
        candidate = "\n".join(kept + [line])
        if count_tokens(candidate) > budget_tokens:
            break
        kept.append(line)
    return "\n".join(kept)
