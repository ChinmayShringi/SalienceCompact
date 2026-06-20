"""Render selected chunks into structured compact memory (plan.md Section 7.5).

Three sections:
  ## Preserved Verbatim Evidence   (preserve_exact)
  ## Compressed Memory             (compress or summarize)
  ## Timeline Anchors              (anchor chunks - one-liners)

Returns (memory_str, preserved_dia_ids, compressed_dia_ids) so the caller
can track which dia_ids ended up verbatim vs. compressed for evidence metrics.
"""

from __future__ import annotations

from .config import BenchConfig, action_for_score
from .tokens import count_tokens


def _score_for_chunk(chunk, scores: list, chunk_index_map: dict) -> object:
    """Return the ScoreResult for a chunk by its chunk_id, or None."""
    idx = chunk_index_map.get(chunk.chunk_id)
    if idx is None:
        return None
    return scores[idx]


def render_memory(
    all_chunks: list,
    all_scores: list,
    selected_chunks: list,
    cfg: BenchConfig,
) -> tuple:
    """Render selected chunks into a structured memory string.

    Parameters:
        all_chunks: full list of chunks in this conversation.
        all_scores: aligned ScoreResult list for all_chunks.
        selected_chunks: subset chosen by select_chunks(), in chronological order.

    Returns:
        (memory_str, preserved_dia_ids, compressed_dia_ids)
        - preserved_dia_ids: frozenset of dia_ids kept verbatim
        - compressed_dia_ids: frozenset of dia_ids in compressed/summarized form
    """
    if len(all_chunks) != len(all_scores):
        raise ValueError("all_chunks and all_scores must be the same length")

    # Build a lookup from chunk_id -> index in all_chunks/all_scores.
    chunk_index_map = {ch.chunk_id: i for i, ch in enumerate(all_chunks)}

    verbatim_parts: list[str] = []
    compressed_parts: list[str] = []
    anchor_parts: list[str] = []

    preserved_dia_ids: set[str] = set()
    compressed_dia_ids: set[str] = set()

    for chunk in selected_chunks:
        score = _score_for_chunk(chunk, all_scores, chunk_index_map)
        importance = score.importance if score else 0.5
        action = action_for_score(cfg, importance)

        session_label = f"Session {chunk.session_num}"
        if chunk.turn_start == chunk.turn_end:
            turn_label = f"Turn {chunk.turn_start + 1}"
        else:
            turn_label = f"Turns {chunk.turn_start + 1}-{chunk.turn_end + 1}"
        dia_label = ", ".join(chunk.dia_ids) if len(chunk.dia_ids) <= 3 else chunk.dia_ids[0]

        if action == "preserve_exact":
            header = f"[{session_label}, {turn_label}, dia_id {dia_label}]"
            verbatim_parts.append(f"{header}\n{chunk.text}")
            preserved_dia_ids.update(chunk.dia_ids)

        elif action in ("compress", "summarize"):
            compressed_text = (score.compressed or "").strip() if score else ""
            if not compressed_text:
                # Fallback: first sentence of the chunk text.
                first_line = chunk.text.split("\n")[0]
                compressed_text = first_line[:120]
            header = f"[{session_label}, {turn_label}]"
            compressed_parts.append(f"{header}\n- {compressed_text}")
            compressed_dia_ids.update(chunk.dia_ids)

        else:
            # discard: include as a brief timeline anchor if it's the first chunk
            # of a session (ensures the timeline section is never empty).
            first_line = chunk.text.split("\n")[0][:80]
            anchor_parts.append(f"- {session_label}: {first_line}")
            # Dia_ids from discarded chunks are neither preserved nor compressed.

    # Assemble the structured output.
    sections: list[str] = []

    if verbatim_parts:
        sections.append("## Preserved Verbatim Evidence")
        sections.extend(verbatim_parts)

    if compressed_parts:
        sections.append("## Compressed Memory")
        sections.extend(compressed_parts)

    if anchor_parts:
        sections.append("## Timeline Anchors")
        sections.extend(anchor_parts)

    memory_str = "\n\n".join(sections) if sections else "## Compact Memory\n(no content selected)"

    return memory_str, frozenset(preserved_dia_ids), frozenset(compressed_dia_ids)
