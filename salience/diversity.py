"""Session-diversity budget allocator (plan.md Section 7.4).

Three-pass selection:
  70% of budget: globally highest salience chunks
  20% of budget: best chunk per session not yet represented
  10% of budget: chronological anchors (first chunk of earliest sessions)

After selection, chunks are returned in chronological order.
All inputs are treated as immutable - no mutation of scores or chunk lists.
"""

from __future__ import annotations

from .config import BenchConfig
from .tokens import count_tokens


def select_chunks(
    chunks: list,
    scores: list,
    budget_tokens: int,
    cfg: BenchConfig,
) -> list:
    """Return selected DialogueChunks within budget_tokens, in chronological order.

    chunks and scores must be the same length and aligned by index.
    """
    if len(chunks) != len(scores):
        raise ValueError(
            f"chunks ({len(chunks)}) and scores ({len(scores)}) must be same length"
        )
    if not chunks:
        return []

    # Pre-compute token cost per chunk (immutable).
    token_costs = [count_tokens(ch.text) for ch in chunks]

    global_budget = int(cfg.diversity_global_frac * budget_tokens)
    session_budget = int(cfg.diversity_session_frac * budget_tokens)
    anchor_budget = budget_tokens - global_budget - session_budget  # remaining ~10%

    selected_indices: set[int] = set()
    used_global = 0
    used_session = 0
    used_anchor = 0

    # Pass 1: global top-salience (greedy by importance descending).
    ranked = sorted(range(len(chunks)), key=lambda i: scores[i].importance, reverse=True)
    for i in ranked:
        cost = token_costs[i]
        if used_global + cost <= global_budget:
            selected_indices.add(i)
            used_global += cost

    # Pass 2: session coverage - best chunk per session not yet represented.
    sessions_covered: set[str] = {chunks[i].session_id for i in selected_indices}
    # Build per-session sorted list of chunk indices by importance.
    session_map: dict[str, list[int]] = {}
    for i, ch in enumerate(chunks):
        session_map.setdefault(ch.session_id, []).append(i)
    for sid, indices in session_map.items():
        if sid in sessions_covered:
            continue
        # Pick highest-scoring chunk in this session.
        best = max(indices, key=lambda i: scores[i].importance)
        cost = token_costs[best]
        if used_session + cost <= session_budget:
            selected_indices.add(best)
            sessions_covered.add(sid)
            used_session += cost

    # Pass 3: chronological anchors - first chunk of earliest sessions not yet selected.
    earliest_sessions = sorted(
        set(ch.session_num for ch in chunks),
        key=lambda n: n,
    )
    for session_num in earliest_sessions:
        session_chunks = [
            i for i, ch in enumerate(chunks) if ch.session_num == session_num
        ]
        if not session_chunks:
            continue
        # First chunk in session (lowest turn_start).
        anchor = min(session_chunks, key=lambda i: chunks[i].turn_start)
        if anchor in selected_indices:
            continue
        cost = token_costs[anchor]
        if used_anchor + cost <= anchor_budget:
            selected_indices.add(anchor)
            used_anchor += cost

    # Return selected chunks sorted chronologically: session_num then turn_start.
    selected = sorted(
        selected_indices,
        key=lambda i: (chunks[i].session_num, chunks[i].turn_start),
    )
    return [chunks[i] for i in selected]
