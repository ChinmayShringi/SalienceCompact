"""Dialogue-aware chunker for LoCoMo conversations.

Converts a LoCoMoConversation into DialogueChunk objects. Rules:
- Never mix turns from different sessions in one chunk.
- Default turns_per_chunk=1 (one turn = one chunk).
- Invariant: set of all dia_ids across all chunks == set of all turn dia_ids.
"""

from __future__ import annotations

from dataclasses import dataclass

from eval.locomo_loader import DialogueTurn, LoCoMoConversation


@dataclass(frozen=True)
class DialogueChunk:
    chunk_id: str            # "conv_0_session_3_turns_4_8"
    conversation_id: str
    session_id: str
    session_num: int
    turn_start: int          # inclusive index within session
    turn_end: int            # inclusive index within session
    dia_ids: tuple           # tuple[str, ...]
    speaker_names: tuple     # tuple[str, ...]
    text: str                # "Speaker A: ...\nSpeaker B: ..."


def chunk_conversation(
    conv: LoCoMoConversation,
    turns_per_chunk: int = 1,
) -> list:
    """Convert a conversation into a list of DialogueChunk objects.

    Chunks never cross session boundaries. When turns_per_chunk > 1, turns
    are grouped into consecutive windows within each session; the last window
    in a session may be smaller.
    """
    if turns_per_chunk < 1:
        raise ValueError(f"turns_per_chunk must be >= 1, got {turns_per_chunk}")

    # Group turns by session, preserving order.
    sessions: dict[str, list[DialogueTurn]] = {}
    for turn in conv.turns:
        sessions.setdefault(turn.session_id, []).append(turn)

    chunks: list[DialogueChunk] = []
    for session_id, session_turns in sessions.items():
        session_num = session_turns[0].session_num
        # Slide a window of size turns_per_chunk over this session's turns.
        for window_start in range(0, len(session_turns), turns_per_chunk):
            window = session_turns[window_start: window_start + turns_per_chunk]
            turn_start = window_start
            turn_end = window_start + len(window) - 1
            dia_ids = tuple(t.dia_id for t in window)
            speaker_names = tuple(dict.fromkeys(t.speaker for t in window))
            text = "\n".join(f"{t.speaker}: {t.text}" for t in window)
            chunk_id = (
                f"{conv.conversation_id}_{session_id}"
                f"_turns_{turn_start}_{turn_end}"
            )
            chunks.append(DialogueChunk(
                chunk_id=chunk_id,
                conversation_id=conv.conversation_id,
                session_id=session_id,
                session_num=session_num,
                turn_start=turn_start,
                turn_end=turn_end,
                dia_ids=dia_ids,
                speaker_names=speaker_names,
                text=text,
            ))

    return chunks
