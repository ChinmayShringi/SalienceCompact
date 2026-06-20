"""Chunker: split overflowing history into scorer-sized segments.

Our recorded trajectories are already authored at natural-boundary granularity
(one user turn, one tool call, one tool result, one reasoning step). The chunker
keeps those boundaries: it never splits a segment mid-block, and it can merge a
bare tool_call with its immediately following tool_result so the scorer judges a
call together with its outcome.
"""

from __future__ import annotations

from .trajectory import Segment


def chunk(segments, merge_call_result: bool = True):
    """Return a list of segments to score.

    With ``merge_call_result`` (default), a tool_call immediately followed by a
    tool_result is merged into one segment so the scorer sees the action and its
    outcome together. The merged segment keeps the tool_call id and a combined
    'tool_call' type. Input is never mutated; new Segments are returned.
    """
    seq = list(segments)
    if not merge_call_result:
        return seq

    merged = []
    i = 0
    while i < len(seq):
        current = seq[i]
        nxt = seq[i + 1] if i + 1 < len(seq) else None
        if current.type == "tool_call" and nxt is not None and nxt.type == "tool_result":
            combined = Segment(
                id=current.id,
                role=current.role,
                type="tool_call",
                content=f"{current.content}\n{nxt.content}",
            )
            merged.append(combined)
            i += 2
        else:
            merged.append(current)
            i += 1
    return merged
